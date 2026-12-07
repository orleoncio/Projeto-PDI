import csv
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from data.inception_v3_split import SPLIT_FILENAME, load_manifest
from optimizers.optimizer_factory import create_optimizer
from preprocessing import PREPROCESSING_OPTIONS
from training.inception_v3_v2_checkpoints import BEST, JOURNAL, LATEST, PREVIOUS, CheckpointStore
from training.inception_v3_v2_paths import InceptionV3Paths, REPOSITORY_ROOT, VERSIONED_RESULTS
from training.reproducibility import set_seed
from training.train_inception_v3_v2 import _rank, create_training_loaders, train_model


class ToyDataset(Dataset):
    def __init__(self, augment):
        self.augment = augment

    def __len__(self):
        return 12

    def __getitem__(self, index):
        offset = random.random() + np.random.random() if self.augment else 0.0
        return torch.tensor([index / 12, offset]), index % 6


class TrainingTest(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.config = {"amp": False, "epochs": 4, "milestones": [2, 4], "split_sha256": "frozen"}

    def run_epochs(self, store, *, stop_after=None, log=lambda _: None):
        set_seed(42)
        loaders = {
            name: DataLoader(
                ToyDataset(augment=name == "train"), batch_size=3, shuffle=name == "train",
                generator=torch.Generator().manual_seed(seed),
            )
            for name, seed in (("train", 42), ("validation", 43))
        }
        model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Dropout(0.25), nn.Linear(8, 6))
        optimizer = create_optimizer("adam", model)
        with store.writer():
            return train_model(
                model, optimizer, loaders, self.device, self.config, store,
                stop_after=stop_after, log=log,
            )

    def read_state(self, store):
        with store.writer():
            return store.load(self.config)

    def test_resumed_training_matches_continuous_and_rotates_files(self):
        with TemporaryDirectory() as temp:
            paths = InceptionV3Paths(temp)
            continuous = CheckpointStore(paths, "continuous")
            resumed = CheckpointStore(paths, "resumed")
            expected = self.run_epochs(continuous)
            self.run_epochs(resumed, stop_after=2)
            resumed.path("history.csv", kind="metrics").write_text("incomplete", encoding="utf-8")
            observed = self.run_epochs(resumed)
            for uninterrupted, restarted in zip(expected, observed, strict=True):
                self.assertEqual(
                    {key: value for key, value in uninterrupted.items() if key != "seconds"},
                    {key: value for key, value in restarted.items() if key != "seconds"},
                )
            original, _ = self.read_state(continuous)
            recovered, _ = self.read_state(resumed)
            torch.testing.assert_close(original["model"], recovered["model"], rtol=0, atol=0)
            torch.testing.assert_close(original["optimizer"], recovered["optimizer"], rtol=0, atol=0)
            with resumed.path("history.csv", kind="metrics").open(encoding="utf-8") as stream:
                self.assertEqual([int(row["epoch"]) for row in csv.DictReader(stream)], [1, 2, 3, 4])
            self.assertEqual({path.name for path in resumed.path(LATEST).parent.glob("*.pth")}, {LATEST, PREVIOUS})
            model_dir = resumed.path(BEST, kind="models").parent
            self.assertEqual({path.name for path in model_dir.glob("*.pth")}, {BEST, "epoch_2.pth", "epoch_4.pth"})
            best = torch.load(model_dir / BEST, map_location="cpu", weights_only=True)
            self.assertEqual(best["epoch"], max(expected, key=_rank)["epoch"])
            previous = torch.load(resumed.path(PREVIOUS), map_location="cpu", weights_only=True)
            self.assertEqual(previous["epoch"], 3)
            with resumed.writer(), self.assertRaisesRegex(ValueError, "incompatível"):
                resumed.load({**self.config, "split_sha256": "changed"})

    def test_recovers_after_interruption_during_rotation(self):
        with TemporaryDirectory() as temp:
            store = CheckpointStore(InceptionV3Paths(temp), "interrupted")
            self.run_epochs(store, stop_after=1)
            promote = store._promote

            def interrupt_after_previous(operation):
                promote(operation)
                if operation["target"] == PREVIOUS:
                    raise InterruptedError("simulated stop during publication")

            with patch.object(store, "_promote", side_effect=interrupt_after_previous):
                with self.assertRaises(InterruptedError):
                    self.run_epochs(store, stop_after=2)
            self.assertTrue(store.path(JOURNAL).is_file())
            self.assertFalse(store.path(LATEST).exists())
            payload, _ = self.read_state(store)
            self.assertEqual(payload["epoch"], 2)
            self.assertTrue(store.path("epoch_2.pth", kind="models").is_file())
            self.assertFalse(store.path(JOURNAL).exists())
            self.assertEqual(len(self.run_epochs(store)), 4)

    def test_discards_unconfirmed_staging_and_falls_back_from_corruption(self):
        with TemporaryDirectory() as temp:
            store = CheckpointStore(InceptionV3Paths(temp), "fallback")
            self.run_epochs(store, stop_after=1)
            stage = store._stage

            def interrupt_after_staging(name, payload, kind):
                result = stage(name, payload, kind)
                if name == LATEST:
                    raise InterruptedError("simulated stop before publication")
                return result

            with patch.object(store, "_stage", side_effect=interrupt_after_staging):
                with self.assertRaises(InterruptedError):
                    self.run_epochs(store, stop_after=2)
            self.assertTrue(store.path(f".pending_{LATEST}").is_file())
            payload, _ = self.read_state(store)
            self.assertEqual(payload["epoch"], 1)
            self.assertFalse(store.path(f".pending_{LATEST}").exists())
            self.run_epochs(store, stop_after=3)
            store.path(LATEST).write_bytes(b"corrupt")
            logs = []
            history = self.run_epochs(store, log=logs.append)
            self.assertIn("após a época 2 pelo checkpoint anterior íntegro", logs[0])
            self.assertEqual([row["epoch"] for row in history], [1, 2, 3, 4])

    def test_writer_rejects_second_process_lock(self):
        with TemporaryDirectory() as temp:
            store = CheckpointStore(InceptionV3Paths(temp), "lock")
            with store.writer(), self.assertRaisesRegex(RuntimeError, "Já existe um escritor"):
                with store.writer():
                    self.fail("writer lock was granted twice")

    def test_all_scenarios_consume_the_same_training_and_validation_records(self):
        dataset = REPOSITORY_ROOT / "dataset"
        records, _ = load_manifest(VERSIONED_RESULTS / "splits" / SPLIT_FILENAME, dataset)
        expected = {
            split: [Path(record.path).name for record in records if record.split == split]
            for split in ("train", "validation")
        }
        for preprocessing in PREPROCESSING_OPTIONS:
            for optimizer in ("sgd", "adam"):
                with self.subTest(preprocessing=preprocessing, optimizer=optimizer):
                    loaders = create_training_loaders(
                        dataset, records, {"preprocessing": preprocessing, "optimizer": optimizer,
                                           "mode": "official", "batch_size": 32, "num_workers": 0, "seed": 42},
                        self.device,
                    )
                    for split, loader in loaders.items():
                        subset = loader.dataset
                        self.assertEqual(
                            subset.dataset.data.iloc[subset.indices]["filename"].tolist(), expected[split]
                        )
                    image, label = loaders["validation"].dataset[0]
                    self.assertEqual(image.shape, (3, 224, 224))
                    self.assertIn(label, range(6))

    def test_validation_ranking_uses_loss_then_earliest_epoch(self):
        metrics = [
            {"epoch": 1, "validation_accuracy": 0.5, "validation_loss": 0.4},
            {"epoch": 2, "validation_accuracy": 0.7, "validation_loss": 0.9},
            {"epoch": 3, "validation_accuracy": 0.7, "validation_loss": 0.6},
            {"epoch": 4, "validation_accuracy": 0.7, "validation_loss": 0.6},
        ]
        self.assertEqual(max(metrics, key=_rank)["epoch"], 3)


if __name__ == "__main__":
    unittest.main()

from collections import Counter
import csv
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training import evaluate_inception_v3_v2 as evaluation
from training.inception_v3_v2_checkpoints import BEST, STATE, CheckpointStore, _digest
from training.inception_v3_v2_paths import InceptionV3Paths
from training.inception_v3_v2_report import ARTICLE_PERCENT, DESIGNS, export_report, factorial


class SmallModel(nn.Module):
    def __init__(self, num_classes=6, n_batchnorm=94):
        super().__init__()
        self.features = nn.Sequential(*(nn.BatchNorm2d(2) for _ in range(n_batchnorm)), nn.Dropout())
        self.classifier = nn.Linear(2, num_classes)
        self.register_buffer("constant", torch.tensor([1.0, 2.0]))

    def forward(self, images):
        return self.classifier(self.features(images).mean(dim=(2, 3)) + self.constant)


class FakeData:
    digest = "test-manifest"

    def __init__(self):
        self.loader_calls = Counter()
        images = torch.arange(48, dtype=torch.float32).reshape(6, 2, 2, 2)
        self.dataset = TensorDataset(images, torch.arange(6))

    def loader(self, preprocessing, split, device):
        self.loader_calls[split] += 1
        return DataLoader(self.dataset, batch_size=3)


class ScientificEvaluationTest(unittest.TestCase):
    def test_batchnorm_changes_only_copy_statistics_with_dropout_disabled(self):
        original = SmallModel(n_batchnorm=1)
        data = FakeData()
        dropout_modes = []
        original.features[-1].register_forward_pre_hook(lambda module, inputs: dropout_modes.append(module.training))
        with patch.object(nn.Dropout, "forward", autospec=True,
                          side_effect=lambda module, x: x if not module.training else self.fail("dropout ativo")):
            adjusted = evaluation.recalibrate_batchnorm(
                original, data.loader("none", "train", torch.device("cpu")), torch.device("cpu")
            )
        self.assertFalse(adjusted.training)
        self.assertEqual(dropout_modes, [False, False])
        self.assertEqual(original.features[0].num_batches_tracked.item(), 0)
        self.assertEqual(adjusted.features[0].num_batches_tracked.item(), 2)
        self.assertFalse(torch.equal(original.features[0].running_mean, adjusted.features[0].running_mean))
        torch.testing.assert_close(dict(original.named_parameters()), dict(adjusted.named_parameters()), atol=0, rtol=0)
        torch.testing.assert_close(original.constant, adjusted.constant, atol=0, rtol=0)
        self.assertTrue(all(parameter.grad is None for parameter in adjusted.parameters()))

    def set_up_completed_scenarios(self, paths):
        for preprocessing, optimizer in evaluation.SCENARIOS:
            store = CheckpointStore(paths, f"official--fixture--{preprocessing}--{optimizer}")
            configuration = {
                "mode": "official", "preprocessing": preprocessing, "optimizer": optimizer,
                "split_sha256": FakeData.digest, "epochs": 60, "environment": {"device": "cpu"},
            }
            config = store.path("config.json", kind="configs", create_parent=True)
            config.write_text(json.dumps({"configuration": configuration}), encoding="utf-8")
            model = SmallModel()
            exports = {}
            for filename, epoch in (("epoch_30.pth", 30), ("epoch_60.pth", 60), (BEST, 30)):
                artifact = store.path(filename, kind="models", create_parent=True)
                torch.save({"format_version": 1, "epoch": epoch, "configuration": configuration,
                            "model": model.state_dict()}, artifact)
                exports[filename] = {"epoch": epoch, "sha256": _digest(artifact)}
            store.path(STATE, create_parent=True).write_text(
                json.dumps({"latest": {"epoch": 60}, "exports": exports}), encoding="utf-8"
            )
            with store.path("history.csv", kind="metrics", create_parent=True).open("w", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy", "seconds"))
                writer.writerows((epoch, 0.5, 0.6, 0.7, 0.7 if epoch == 30 else 0.6, 1)
                                 for epoch in range(1, 61))

    def test_prepare_freezes_choices_and_final_reuses_models_and_exports_report(self):
        device = torch.device("cpu")
        data = FakeData()
        with TemporaryDirectory() as temp, patch.object(evaluation, "create_inception_v3", SmallModel):
            paths = InceptionV3Paths(temp)
            output = CheckpointStore(paths, "evaluation--fixture")
            self.set_up_completed_scenarios(paths)
            with output.writer():
                evaluation.prepare_selection(paths, "fixture", data, device, output)
                selection = output.path(evaluation.SELECTION, kind="configs")
                digest = _digest(selection)
                self.assertEqual(data.loader_calls["test"], 0)
                with self.assertRaisesRegex(ValueError, "SHA-256 da seleção"):
                    evaluation.evaluate_frozen(paths, "fixture", data, device, output, "wrong")
                self.assertEqual(data.loader_calls["test"], 0)
                with patch.object(evaluation, "evaluate_model", wraps=evaluation.evaluate_model) as infer:
                    results = evaluation.evaluate_frozen(paths, "fixture", data, device, output, digest)
                    self.assertEqual(infer.call_count, 48)  # treino e teste, 6 cenários × 2 épocas × 2 variantes
                self.assertEqual(len(results), 36)
                with patch.object(evaluation, "evaluate_model", side_effect=AssertionError("repeated")):
                    self.assertEqual(results, evaluation.evaluate_frozen(paths, "fixture", data, device, output, digest))
                export_report(paths, "fixture", output, results)
                with output.path("summary.csv", kind="metrics").open(encoding="utf-8") as stream:
                    summary = list(csv.DictReader(stream))
                self.assertEqual(sum(row["preferred"] == "True" for row in summary), 6)
                self.assertEqual(len(list(output.path("unused", kind="figures").parent.glob("*.png"))), 12)
                self.assertTrue(output.path("factorial.csv", kind="metrics").is_file())
                self.assertTrue(output.path("comparisons.csv", kind="metrics").is_file())
                self.assertTrue(output.path("details.json", kind="metrics").is_file())

    def test_article_factorial_and_constant_response(self):
        expected = {"I": (0.66, 96.11, 3.24), "II": (0.24, 98.21, 1.56)}
        for experiment, values in DESIGNS.items():
            estimates = factorial(ARTICLE_PERCENT[prep, opt][0] / 100
                                  for prep in values for opt in ("sgd", "adam"))
            self.assertEqual(tuple(round(estimates[f"contribution_{factor}_percent"], 2)
                                   for factor in ("A", "B", "AB")), expected[experiment])
        self.assertIsNone(factorial([0.5] * 4)["contribution_A_percent"])


if __name__ == "__main__":
    unittest.main()

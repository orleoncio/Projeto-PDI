import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from training.inception_v3_v2_checkpoints import BEST, JOURNAL, LATEST, PREVIOUS, STATE, _digest
from training.inception_v3_v2_immutable import (
    LEGACY_LAUNCHER_SHA256, ImmutableCheckpointStore, compatible_configuration,
)
from training.inception_v3_v2_paths import InceptionV3Paths


class ImmutableCheckpointTest(unittest.TestCase):
    configuration = {"split_sha256": "frozen"}

    def payload(self, epoch, best=None):
        best = epoch if best is None else best
        return {
            "format_version": 1, "epoch": epoch, "configuration": self.configuration,
            "history": [{"epoch": number} for number in range(1, epoch + 1)],
            "best": {"epoch": best}, "model": {"weights": torch.tensor([epoch])},
            "best_model": None if best == epoch else {"weights": torch.tensor([best])},
        }

    def test_migrates_pending_epoch_even_when_legacy_previous_rotation_is_impossible(self):
        with TemporaryDirectory() as root:
            store = ImmutableCheckpointStore(InceptionV3Paths(root), "example")
            with store.writer():
                # The old path named latest carries the bytes of epoch 35.
                torch.save(self.payload(35), store.path(LATEST))
                torch.save(self.payload(34), store.path(PREVIOUS))
                staged = store.path(f".pending_{LATEST}")
                torch.save(self.payload(37, best=33), staged)
                milestone = store.path("epoch_30.pth", kind="models", create_parent=True)
                torch.save(self.payload(30), milestone)
                missing = {"epoch": 36, "sha256": "missing"}
                exports = {BEST: {"epoch": 33, "sha256": "stale"},
                           "epoch_30.pth": {"epoch": 30, "sha256": _digest(milestone)}}
                store.path(STATE).write_text(json.dumps({
                    "latest": missing,
                    "previous": {"epoch": 35, "sha256": _digest(store.path(LATEST))},
                    "exports": exports,
                }))
                store.path(JOURNAL).write_text(json.dumps({"state": {
                    "latest": {"epoch": 37, "sha256": _digest(staged)}, "previous": missing,
                    "exports": exports,
                }}))
                payload, base = store.load(self.configuration)
                state = store.read_published_state()
                self.assertEqual(payload["epoch"], 37)
                self.assertEqual(state["previous"]["epoch"], 35)
                self.assertEqual(state["exports"][BEST]["epoch"], 33)
                self.assertEqual(state["exports"]["epoch_30.pth"]["file"], "epoch_30.pth")
                saved = store.save(self.payload(38, best=33), base, [30, 60])
                self.assertEqual(store.read_published_state()["latest"], saved)
                self.assertEqual(len(list(staged.parent.glob("snapshot-*.pth"))), 2)
                self.assertTrue(staged.exists())

    def test_interruption_before_publication_keeps_both_confirmed_checkpoints(self):
        with TemporaryDirectory() as root:
            store = ImmutableCheckpointStore(InceptionV3Paths(root), "example")
            with store.writer():
                first = store.save(self.payload(1), None, [30, 60])
                second = store.save(self.payload(2), first, [30, 60])
                confirmed_before = store.read_published_state()
                with patch.object(store, "_confirm", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        store.save(self.payload(3), second, [30, 60])
                self.assertEqual(store.read_published_state(), confirmed_before)
                self.assertTrue(store.path(first["file"]).exists())
                self.assertTrue(store.path(second["file"]).exists())
                payload, base = store.load(self.configuration)
                self.assertEqual(payload["epoch"], 2)
                store.save(self.payload(3), base, [30, 60])
                self.assertEqual(len(list(store.path(first["file"]).parent.glob("snapshot-*.pth"))), 2)

    def test_only_known_storage_upgrade_is_allowed_on_resume(self):
        old_sources = {
            "main_inception_v3_60epochs.py": LEGACY_LAUNCHER_SHA256,
            "training/train_inception_v3_v2.py": "training-hash",
        }
        old = {"source_sha256": old_sources, "split_sha256": "split"}
        current = {"split_sha256": "split", "source_sha256": {
            **old_sources, "main_inception_v3_60epochs.py": "new",
            "training/inception_v3_v2_immutable.py": "storage",
        }}
        self.assertTrue(compatible_configuration(old, current))
        self.assertFalse(compatible_configuration(old, {**current, "split_sha256": "different"}))
        current["source_sha256"]["training/train_inception_v3_v2.py"] = "different"
        self.assertFalse(compatible_configuration(old, current))

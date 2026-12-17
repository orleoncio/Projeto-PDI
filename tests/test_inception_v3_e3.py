"""Exercise the E3-specific guards against the immutable store."""

import ast
import csv
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from scripts.package_inception_v3_e3 import portable_notebook
from training import evaluate_inception_v3_e3 as evaluation
from training.inception_v3_e3_protocol import (
    OUTPUT_ROOT, REPOSITORY_ROOT, SCENARIOS, SPLIT_SHA256, TRAINING_PROTOCOL,
    digest, optimizer_settings, output_paths, report_key, run_key,
)
from training.inception_v3_e3_report import factorial_results, historical_results, summarize
from training.inception_v3_v2_checkpoints import FORMAT_VERSION
from training.inception_v3_v2_immutable import ImmutableCheckpointStore
from training.inception_v3_v2_paths import DEFAULT_OUTPUT_ROOT, DRIVE_PROJECT
from training.train_inception_v3_e3_models_only import POLICY, ModelExportsStore, model_run_key


class EvaluationGateTest(unittest.TestCase):
    def _finish(self, paths, group, prep, optimizer, *, models_only=False):
        config = {
            **TRAINING_PROTOCOL, **optimizer_settings(optimizer), "preprocessing": prep, "optimizer": optimizer,
            "mode": "official", "transform_input": False, "early_stopping": False, "environment": {"device": "cuda"},
            "initialization": evaluation.INITIALIZATION,
            "pretrained_weights": {"version": evaluation.INITIALIZATION, "sha256": evaluation.WEIGHTS_SHA256},
            "classifier": {"method": "fixture"}, "source_sha256": {},
        }
        history = [{
            "epoch": epoch, "train_loss": 0.9, "train_accuracy": 0.6, "validation_loss": 0.5,
            "validation_accuracy": 0.9 if epoch in (30, 45, 60) else 0.2, "seconds": 1.0,
        } for epoch in range(1, 61)]
        history[44]["validation_loss"] = 0.6
        model = torch.nn.Linear(2, 6).state_dict()
        if models_only:
            config["storage_policy"] = POLICY
            store = ModelExportsStore(paths, model_run_key(group, prep, optimizer))
        else:
            store = ImmutableCheckpointStore(paths, run_key(group, prep, optimizer))
        with store.writer():
            store.path("config.json", kind="configs", create_parent=True).write_text(
                json.dumps({"configuration": config})
            )
            with store.path("history.csv", kind="metrics", create_parent=True).open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=history[0])
                writer.writeheader()
                writer.writerows(history)
            base = None
            for epoch in (30, 60):
                base = store.save({
                    "format_version": FORMAT_VERSION, "configuration": config, "epoch": epoch,
                    "model": model, "best_model": model, "history": history[:epoch], "best": history[29],
                }, base, [30, 60])
            if models_only:
                self.assertFalse(list(store.paths.directory("models", run_id=store.run_id).glob("*.pth")))
                self.assertFalse(list(store.paths.directory("checkpoints", run_id=store.run_id).glob("*.pth")))
                self.assertEqual(len(store.publish()["exports"]), 3)
                self.assertEqual(len(list(store.paths.directory("models", run_id=store.run_id).glob("*.pth"))), 3)
        return store

    def test_requires_six_complete_runs_and_frozen_untampered_selection(self):
        with TemporaryDirectory() as folder, patch.object(evaluation, "EvaluationData") as data:
            paths = output_paths(folder)
            device = torch.device("cpu")
            group = "validation"
            for prep, opt in SCENARIOS[:-1]:
                self._finish(paths, group, prep, opt)
            with self.assertRaisesRegex(ValueError, "requer a seleção"):
                evaluation.evaluate_frozen(paths, group, Path(folder), device, "0" * 64)
            with self.assertRaisesRegex(ValueError, "sem checkpoint confirmado"):
                evaluation.freeze_selection(paths, group)
            store = self._finish(paths, group, *SCENARIOS[-1], models_only=True)
            checksum = evaluation.freeze_selection(paths, group)
            selection_path = paths.file("configs", "selection.json", run_id=report_key(group))
            frozen = json.loads(selection_path.read_text())
            self.assertEqual(len(frozen["scenarios"]), 6)
            self.assertTrue(all(row["roles"]["best"]["epoch"] == 30 for row in frozen["scenarios"]))
            self.assertEqual(frozen["scenarios"][-1]["storage"], POLICY)
            self.assertNotIn("latest", frozen["scenarios"][-1])
            self.assertEqual(digest(selection_path), checksum)
            with self.assertRaises(FileExistsError):
                evaluation.freeze_selection(paths, group)
            with self.assertRaisesRegex(ValueError, "requer a seleção"):
                evaluation.evaluate_frozen(paths, group, Path(folder), device, "0" * 64)
            data.assert_not_called()
            with patch.object(evaluation, "_evaluate_run", return_value=[]) as evaluate, patch.object(
                evaluation, "export_report"
            ):
                data.return_value.digest = SPLIT_SHA256
                evaluation.evaluate_frozen(paths, group, Path(folder), device, checksum)
                self.assertEqual(evaluate.call_count, 6)
                data.assert_called_once()
            data.reset_mock()
            filename = frozen["scenarios"][-1]["roles"]["best"]["file"]
            store.path(filename, kind="models").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "alterado após a seleção"):
                evaluation.evaluate_frozen(paths, group, Path(folder), device, checksum)
            data.assert_not_called()

    def test_rejects_historical_destinations_and_aliases(self):
        for protected in (DRIVE_PROJECT / "InceptionV3", DEFAULT_OUTPUT_ROOT,
                          REPOSITORY_ROOT / "results/inception_v3/30_epochs",
                          REPOSITORY_ROOT / "results/inception_v3/60_epochs"):
            for target in (protected, protected / "configs", protected.parent):
                with self.subTest(target=target), self.assertRaises(ValueError):
                    output_paths(target)
        self.assertEqual(output_paths(OUTPUT_ROOT).root, OUTPUT_ROOT)
        with TemporaryDirectory() as folder:
            alias = Path(folder) / "alias"
            alias.symlink_to(DEFAULT_OUTPUT_ROOT, target_is_directory=True)
            with self.assertRaises(ValueError):
                output_paths(alias)


class NotebookAndReportTest(unittest.TestCase):
    def test_default_report_with_plain_python_and_all_scenario_guards(self):
        path = REPOSITORY_ROOT / "notebooks" / "treinamento_inception_v3_transfer_learning_colab.ipynb"
        portable = portable_notebook(path)
        cells = json.loads(portable)["cells"]
        self.assertEqual(len(cells), 15)
        subprocess.run(["python3", "-c", """
import json
import sys
namespace = {}
for cell in json.load(sys.stdin)["cells"]:
    if cell["cell_type"] == "code":
        exec(compile("".join(cell["source"]), cell["id"], "exec"), namespace)
assert "torch" not in sys.modules
"""], cwd=REPOSITORY_ROOT, check=True, capture_output=True, text=True, input=portable)
        namespace = {}
        for cell in cells[1:3]:
            exec("".join(cell["source"]), namespace)
        self.assertIs(namespace["SAVE_SNAPSHOTS"], False)
        namespace["SAVE_SNAPSHOTS"] = True
        calls = []
        namespace["run_module"] = lambda *args: calls.append(args)
        trainers = []
        for cell in cells:
            source = "".join(cell["source"])
            if source.startswith("# ") and "train_scenario(" in source:
                node = ast.parse(source).body[0].value
                trainers.append((tuple(arg.value for arg in node.args), source))
        original_adam = "none", "adam"
        cell_order = tuple(scenario for scenario, _ in trainers)
        self.assertEqual(cell_order, (original_adam, *(scenario for scenario in SCENARIOS if scenario != original_adam)))
        for _, source in trainers:
            exec(source, namespace)
        self.assertFalse(calls)
        for selected in SCENARIOS:
            namespace.update(MODE="train", SCENARIO="--".join(selected), CONFIRM_TRAINING=True, RESUME=True)
            calls.clear()
            for _, source in trainers:
                exec(source, namespace)
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0][0:2], ("training.train_inception_v3_e3", "train"))
            self.assertEqual(calls[0][-6:], ("--preprocessing", selected[0], "--optimizer", selected[1],
                                            "--confirm-training", "--resume"))

        first = "none", "adam"
        complete = "none", "sgd"
        pending = "contrast_expansion", "sgd"
        with TemporaryDirectory() as directory:
            paths = output_paths(directory)
            store = ImmutableCheckpointStore(paths, run_key(namespace["RUN_ID"], *complete))
            status = namespace["sequence_status"]
            self.assertEqual(status(paths, complete), "new")
            store.path("config.json", kind="configs", create_parent=True).write_text("{}")
            self.assertEqual(status(paths, complete), "pending")
            snapshot = store.path("snapshot-060-test.pth", create_parent=True)
            snapshot.write_bytes(b"valid snapshot")
            store.path("confirmed-060-test.json").write_text(json.dumps({
                "latest": {"epoch": 60, "file": snapshot.name, "sha256": digest(snapshot)},
            }))
            history = store.path("history.csv", kind="metrics", create_parent=True)
            history.write_text("epoch\n" + "".join(f"{epoch}\n" for epoch in range(1, 61)))
            self.assertEqual(status(paths, complete), "complete")
            snapshot.write_bytes(b"incomplete snapshot")
            self.assertEqual(status(paths, complete), "pending")

        states = {complete: "complete", pending: "pending"}
        namespace.update(
            SCENARIO="--".join(first), TRAIN_SEQUENCE=True, RESUME=False,
            sequence_status=lambda paths, scenario: states.get(scenario, "new"),
        )
        calls.clear()
        with self.assertRaisesRegex(RuntimeError, "Cenários já iniciados"):
            namespace["train_scenario"](*first)
        self.assertFalse(calls)
        namespace["RESUME"] = True
        for _, source in trainers:
            exec(source, namespace)
        expected = (first, *(scenario for scenario in cell_order if scenario not in (complete, first)))
        actual = tuple((call[call.index("--preprocessing") + 1], call[call.index("--optimizer") + 1])
                       for call in calls)
        self.assertEqual(actual, expected)
        self.assertEqual(["--resume" in call for call in calls],
                         [scenario == pending for scenario in expected])
        namespace["SAVE_SNAPSHOTS"] = False
        calls.clear()
        namespace["train_scenario"](*first)
        self.assertEqual(len(calls), len(expected))
        self.assertTrue(all(call[0].endswith("_models_only") and "--resume" not in call for call in calls))
        def failed_training(*args):
            calls.append(args)
            raise RuntimeError("falha no treinador")

        with patch.dict(namespace, {"run_module": failed_training}):
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "falha no treinador"):
                namespace["train_scenario"](*first)
            self.assertEqual(len(calls), 1)

    def test_factorial_control_and_initialization_effect(self):
        details, histories, _ = historical_results()
        e2 = summarize("E2", details, histories)
        e3 = [{**row, "edition": "E3", "test_accuracy": row["test_accuracy"] + 0.01} for row in e2]
        effects = factorial_results(e2 + e3)
        self.assertEqual(len(effects), 52)
        for row in effects:
            if "C" in row["term"]:
                self.assertAlmostEqual(row["effect_pp"], 1.0 if row["term"] == "C" else 0.0)
        self.assertAlmostEqual(sum(
            row["contribution_percent"] for row in effects
            if row["design"] == "2³" and row["experiment"] == "I" and row["role"] == "epoch_60"
        ), 100.0)

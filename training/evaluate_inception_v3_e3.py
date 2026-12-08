"""Freeze E3 runs by validation and evaluate their original BatchNorm states."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re

import torch

from training.evaluate_inception_v3_v2 import EvaluationData, evaluate_model
from training.inception_v3_e3_protocol import (
    MANIFEST, REPOSITORY_ROOT, ROLES, SCENARIOS, SPLIT_SHA256, TRAINING_PROTOCOL,
    digest, identifier, optimizer_settings, output_paths, read_csv, read_json, report_key, run_key,
)
from training.inception_v3_e3_report import export_report
from training.inception_v3_v2_checkpoints import FORMAT_VERSION, write_text
from training.inception_v3_v2_immutable import ImmutableCheckpointStore
from training.train_inception_v3_e3 import INITIALIZATION, WEIGHTS_SHA256, environment, inference_model
from training.train_inception_v3_e3_models_only import (
    POLICY, ModelExportsStore, finished_snapshot_run, model_run_key,
)
from training.train_inception_v3_v2 import _rank


def _write_json(path, document):
    write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")


def _history(path):
    rows = [{name: int(value) if name == "epoch" else float(value) for name, value in row.items()}
            for row in read_csv(path)]
    required = {"epoch", "train_loss", "train_accuracy", "validation_loss", "validation_accuracy", "seconds"}
    if ([row["epoch"] for row in rows] != list(range(1, 61))
            or any(row.keys() != required or not all(map(math.isfinite, row.values())) for row in rows)):
        raise ValueError(f"Histórico incompleto ou inválido: {path}")
    return rows


def _model_payload(store, entry, configuration):
    path = store.path(entry["file"], kind="models")
    if digest(path) != entry["sha256"]:
        raise ValueError(f"SHA-256 do modelo diverge: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload["format_version"] != FORMAT_VERSION or payload["epoch"] != entry["epoch"]
            or payload["configuration"] != configuration):
        raise ValueError(f"Metadados do modelo divergem: {path}")
    return payload


def _inventory(store, preprocessing, optimizer, *, validate_payloads):
    config_path = store.path("config.json", kind="configs")
    history_path = store.path("history.csv", kind="metrics")
    if isinstance(store, ModelExportsStore):
        state = store.read_publication()
        storage = {"storage": POLICY, "publication_sha256": digest(store.publication_path())}
    else:
        state = store.read_published_state()
        if not state or state["latest"]["epoch"] != 60 or "file" not in state["latest"]:
            raise ValueError(f"Cenário E3 sem checkpoint confirmado da época 60: {store.run_id}")
        latest = state["latest"]
        if validate_payloads and digest(store.path(latest["file"])) != latest["sha256"]:
            raise ValueError(f"Snapshot final inválido: {store.run_id}")
        storage = {"latest": latest}
    provenance = read_json(config_path)
    configuration = provenance["configuration"]
    expected = {**TRAINING_PROTOCOL, **optimizer_settings(optimizer), "mode": "official",
                "initialization": INITIALIZATION, "preprocessing": preprocessing, "optimizer": optimizer,
                "transform_input": False, "early_stopping": False}
    if (any(configuration[key] != value for key, value in expected.items())
            or configuration["environment"]["device"] != "cuda"
            or configuration["pretrained_weights"]["version"] != INITIALIZATION
            or configuration["pretrained_weights"]["sha256"] != WEIGHTS_SHA256
            or configuration.get("storage_policy") != storage.get("storage")):
        raise ValueError(f"Protocolo E3 incompatível: {store.run_id}")
    history = _history(history_path)
    best = max(history, key=_rank)
    epochs = {"epoch_30": 30, "epoch_60": 60, "best": best["epoch"]}
    roles = {}
    for role, filename in ROLES.items():
        metadata = state["exports"][filename]
        if metadata["epoch"] != epochs[role]:
            raise ValueError(f"Seleção da época diverge do histórico: {store.run_id}/{role}")
        model_path = store.path(metadata["file"], kind="models")
        if validate_payloads:
            if _model_payload(store, metadata, configuration)["validation"] != history[metadata["epoch"] - 1]:
                raise ValueError(f"Métricas do modelo divergem do histórico: {model_path}")
        elif digest(model_path) != metadata["sha256"]:
            raise ValueError(f"Artefato alterado após a seleção: {model_path}")
        roles[role] = metadata
    return {
        "preprocessing": preprocessing, "optimizer": optimizer, "roles": roles, **storage,
        "history_sha256": digest(history_path), "config_sha256": digest(config_path),
        "training_environment": configuration["environment"], "validation_selection": best,
        "pretrained_weights": configuration["pretrained_weights"], "classifier": configuration["classifier"],
        "source_sha256": configuration["source_sha256"],
    }


def _selection_document(paths, group, *, validate_payloads):
    scenarios = []
    for scenario in SCENARIOS:
        legacy = ImmutableCheckpointStore(paths, run_key(group, *scenario))
        models = ModelExportsStore(paths, model_run_key(group, *scenario))
        if models.publication_path().is_file():
            if finished_snapshot_run(legacy):
                raise ValueError(f"Duas execuções completas para o mesmo cenário: {legacy.run_id}")
            store = models
        else:
            store = legacy
        scenarios.append(_inventory(store, *scenario, validate_payloads=validate_payloads))
    for key in ("pretrained_weights", "classifier", "source_sha256"):
        if any(row[key] != scenarios[0][key] for row in scenarios):
            raise ValueError(f"Os seis cenários precisam compartilhar a mesma procedência de {key}")
    return {"protocol_version": 1, "run_id": group, "split_sha256": SPLIT_SHA256,
            "batchnorm": "original", "scenarios": scenarios}


def freeze_selection(paths, group):
    output = ImmutableCheckpointStore(paths, report_key(group))
    with output.writer():
        path = output.path("selection.json", kind="configs", create_parent=True)
        if path.exists():
            raise FileExistsError(f"Seleção já congelada em {path}. SHA-256: {digest(path)}")
        # Keep scenario locks through publication so a resume cannot race with freezing.
        with ExitStack() as locks:
            for scenario in SCENARIOS:
                store = ImmutableCheckpointStore(paths, run_key(group, *scenario))
                locks.enter_context(store.writer())
                models = ModelExportsStore(paths, model_run_key(group, *scenario))
                locks.enter_context(models.writer())
            document = _selection_document(paths, group, validate_payloads=True)
            _write_json(path, document)
        return digest(path)


def _selected_store(paths, group, scenario):
    prep, opt = scenario["preprocessing"], scenario["optimizer"]
    if scenario.get("storage") == POLICY:
        return ModelExportsStore(paths, model_run_key(group, prep, opt))
    return ImmutableCheckpointStore(paths, run_key(group, prep, opt))


def _evaluate_run(paths, group, scenario, data, device, output, selection_sha256):
    prep, opt = scenario["preprocessing"], scenario["optimizer"]
    store = _selected_store(paths, group, scenario)
    config = read_json(store.path("config.json", kind="configs"))["configuration"]
    result = []
    by_file = {}
    for role, artifact in scenario["roles"].items():
        checksum = artifact["sha256"]
        if checksum not in by_file:
            cache = output.path(f"{prep}--{opt}--{role}.json", kind="metrics", create_parent=True)
            identity = {"selection_sha256": selection_sha256, "model_sha256": checksum,
                        "environment": environment(device),
                        "sources": {name: digest(REPOSITORY_ROOT / name) for name in (
                            "training/evaluate_inception_v3_e3.py", "training/evaluate_inception_v3_v2.py",
                            "training/train_inception_v3_e3.py", "data/hep2_dataset.py",
                            "preprocessing/contrast_expansion.py", "preprocessing/histogram_equalization.py",
                        )}}
            if cache.exists():
                entry = read_json(cache)
                if entry["identity"] != identity:
                    raise ValueError(f"Cache de teste pertence a outra seleção ou ambiente: {cache}")
            else:
                payload = _model_payload(store, artifact, config)
                model = inference_model()
                model.load_state_dict(payload["model"])
                del payload
                model.to(device)
                entry = {"identity": identity, **{
                    split: evaluate_model(model, data.loader(prep, split, device), device)
                    for split in ("train", "validation", "test")
                }}
                del model
                _write_json(cache, entry)
            by_file[checksum] = entry
        result.append({"preprocessing": prep, "optimizer": opt, "role": role,
                       "epoch": artifact["epoch"], "variant": "original", **by_file[checksum]})
    return result


def evaluate_frozen(paths, group, dataset_root, device, selection_sha256):
    output = ImmutableCheckpointStore(paths, report_key(group))
    path = output.path("selection.json", kind="configs")
    if (not re.fullmatch(r"[0-9a-f]{64}", selection_sha256 or "")
            or not path.is_file() or digest(path) != selection_sha256):
        raise ValueError("A avaliação requer a seleção congelada e seu SHA-256 correto")
    with output.writer():
        document = read_json(path)
        if document != _selection_document(paths, group, validate_payloads=False):
            raise ValueError("As execuções atuais divergem da seleção congelada")
        if digest(MANIFEST) != SPLIT_SHA256:
            raise ValueError("Manifesto diferente da divisão publicada")
        data = EvaluationData(dataset_root.resolve(), MANIFEST)
        if data.digest != SPLIT_SHA256:
            raise ValueError("A divisão da avaliação diverge da seleção congelada")
        results, histories = [], {}
        for scenario in document["scenarios"]:
            prep, opt = scenario["preprocessing"], scenario["optimizer"]
            results.extend(_evaluate_run(paths, group, scenario, data, device, output, selection_sha256))
            history = _selected_store(paths, group, scenario).path("history.csv", kind="metrics")
            histories[f"{prep}--{opt}"] = _history(history)
        export_report(output, group, results, histories, document, selection_sha256)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "final"))
    parser.add_argument("--run-id", required=True, type=identifier)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--selection-sha256")
    args = parser.parse_args()
    paths = output_paths()
    if args.action == "freeze":
        print(f"Seleção congelada. SHA-256: {freeze_selection(paths, args.run_id)}")
    else:
        if args.device == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA indisponível")
        torch.set_num_threads(1)
        evaluate_frozen(paths, args.run_id, args.dataset_root, torch.device(args.device), args.selection_sha256)


if __name__ == "__main__":
    main()

"""Freeze validation-based choices and evaluate the frozen models on HEp-2."""

import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path

from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from data.hep2_dataset import Hep2Dataset, get_original_transform
from data.inception_v3_split import SPLIT_FILENAME, load_manifest
from models.inception_v3 import create_inception_v3
from preprocessing import PREPROCESSING_OPTIONS
from training.inception_v3_v2_checkpoints import (
    BEST, FORMAT_VERSION, JOURNAL, CheckpointStore, _atomic_file, _digest, write_text,
)
from training.inception_v3_v2_immutable import ImmutableCheckpointStore, protocol_configuration
from training.inception_v3_v2_paths import DEFAULT_OUTPUT_ROOT, REPOSITORY_ROOT, InceptionV3Paths


SCENARIOS = tuple((prep, opt) for prep in PREPROCESSING_OPTIONS for opt in ("sgd", "adam"))
ROLES = {"epoch_30": "epoch_30.pth", "epoch_60": "epoch_60.pth", "best": BEST}
CLASSES = list(range(6))
SELECTION = "selection.json"
PROTOCOL_VERSION = 1


def _write_json(path, document):
    write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")


def _ranking(metrics):
    return (metrics["accuracy"], -metrics["loss"])


class EvaluationData:
    def __init__(self, root, manifest):
        self.root = root
        records, self.digest = load_manifest(manifest, root)
        self.indices = defaultdict(list)
        source_indices = defaultdict(int)
        for record in records:
            source = record.path.split("/", 1)[0]
            self.indices[record.split].append(source_indices[source])
            source_indices[source] += 1

    def loader(self, preprocessing, split, device):
        source = "test" if split == "test" else "train"
        dataset = Hep2Dataset(self.root / f"{source}.csv", self.root / source,
                              get_original_transform(preprocessing))
        return DataLoader(
            Subset(dataset, self.indices[split]), batch_size=32, shuffle=False,
            num_workers=0, pin_memory=device.type == "cuda",
        )


@torch.no_grad()
def recalibrate_batchnorm(original, training_loader, device):
    recalibrated = deepcopy(original).eval()
    allowed = set()
    for name, layer in recalibrated.named_modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.reset_running_stats()
            layer.momentum = None
            layer.train()
            prefix = f"{name}." if name else ""
            allowed.update(prefix + key for key in ("running_mean", "running_var", "num_batches_tracked"))
    if not allowed:
        raise ValueError("Nenhuma BatchNorm encontrada no modelo")
    for images, _ in training_loader:
        recalibrated(images.to(device, non_blocking=device.type == "cuda"))
    recalibrated.eval()
    original_parameters = dict(original.named_parameters())
    for name, parameter in recalibrated.named_parameters():
        if not torch.equal(parameter, original_parameters[name]):
            raise ValueError(f"Parâmetro alterado durante a recalibração: {name}")
    original_buffers = dict(original.named_buffers())
    for name, buffer in recalibrated.named_buffers():
        if name not in allowed and not torch.equal(buffer, original_buffers[name]):
            raise ValueError(f"Buffer externo à BatchNorm alterado: {name}")
    return recalibrated


@torch.inference_mode()
def evaluate_model(model, loader, device):
    model.eval()
    truth, predicted = [], []
    loss = 0.0
    for images, labels in loader:
        logits = model(images.to(device, non_blocking=device.type == "cuda"))
        loss += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
        truth.extend(labels.tolist())
        predicted.extend(logits.argmax(1).cpu().tolist())
    report = classification_report(truth, predicted, labels=CLASSES, output_dict=True, zero_division=0)
    macro = report["macro avg"]
    return {
        "loss": loss / len(truth),
        "accuracy": report["accuracy"],
        "precision_macro": macro["precision"],
        "recall_macro": macro["recall"],
        "f1_macro": macro["f1-score"],
        "per_class": {str(label): report[str(label)] for label in CLASSES},
        "confusion": confusion_matrix(truth, predicted, labels=CLASSES).tolist(),
    }


def _scenario_store(paths, group, preprocessing, optimizer):
    return ImmutableCheckpointStore(paths, f"official--{group}--{preprocessing}--{optimizer}")


def _read_verified(store, name, digest, kind="models"):
    path = store.path(name, kind=kind)
    if _digest(path) != digest:
        raise ValueError(f"SHA-256 divergente para {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format_version"] != FORMAT_VERSION:
        raise ValueError(f"Formato de pesos incompatível: {path}")
    return payload


def _completed_inventory(paths, group, digest):
    inventories = []
    common = None
    for prep, opt in SCENARIOS:
        store = _scenario_store(paths, group, prep, opt)
        state = store.read_published_state()
        if not state or ("file" not in state["latest"] and store.path(JOURNAL).exists()):
            raise ValueError(f"Cenário sem publicação completa de checkpoints: {store.run_id}")
        if state["latest"]["epoch"] != 60:
            raise ValueError(f"Cenário ainda não chegou à época 60: {store.run_id}")
        config = json.loads(store.path("config.json", kind="configs").read_text(encoding="utf-8"))["configuration"]
        if (
            config["mode"] != "official" or config["preprocessing"] != prep or config["optimizer"] != opt
            or config["epochs"] != 60 or config["split_sha256"] != digest
        ):
            raise ValueError(f"Configuração experimental incompatível: {store.run_id}")
        comparable = {key: value for key, value in protocol_configuration(config).items()
                      if key not in {"preprocessing", "optimizer", "learning_rate", "momentum", "environment"}}
        if common is not None and common != comparable:
            raise ValueError("Há diferenças de protocolo entre os seis cenários")
        common = comparable
        for name in ROLES.values():
            export = state["exports"][name]
            if _digest(store.path(export.get("file", name), kind="models")) != export["sha256"]:
                raise ValueError(f"Exportação científica corrompida: {store.run_id}/{name}")
        if any(state["exports"][f"epoch_{epoch}.pth"]["epoch"] != epoch for epoch in (30, 60)):
            raise ValueError(f"Épocas de comparação divergentes: {store.run_id}")
        with store.path("history.csv", kind="metrics").open(encoding="utf-8", newline="") as stream:
            history = list(csv.DictReader(stream))
        if [int(row["epoch"]) for row in history] != list(range(1, 61)):
            raise ValueError(f"Histórico incompleto: {store.run_id}. Retome o treino para reconstruí-lo.")
        ranked = max(history, key=lambda row: (float(row["validation_accuracy"]),
                                                -float(row["validation_loss"]), -int(row["epoch"])))
        if int(ranked["epoch"]) != state["exports"][BEST]["epoch"]:
            raise ValueError(f"Melhor checkpoint diverge da seleção por validação: {store.run_id}")
        inventories.append((prep, opt, store, state["exports"], config))
    return inventories


def prepare_selection(paths, group, data, device, output):
    selection_path = output.path(SELECTION, kind="configs", create_parent=True)
    if selection_path.exists():
        raise FileExistsError(f"A seleção já está congelada em {selection_path}")
    scenarios = []
    for prep, opt, store, exports, config in _completed_inventory(paths, group, data.digest):
        train = data.loader(prep, "train", device)
        validation = data.loader(prep, "validation", device)
        by_epoch = {}
        roles = {}
        for role, filename in ROLES.items():
            metadata = exports[filename]
            filename = metadata.get("file", filename)
            epoch = metadata["epoch"]
            payload = _read_verified(store, filename, metadata["sha256"])
            if payload["epoch"] != epoch or payload["configuration"] != config:
                raise ValueError(f"Metadados divergentes: {store.run_id}/{filename}")
            roles[role] = epoch
            if epoch in by_epoch:
                first = by_epoch[epoch]["original"]
                reference = _read_verified(store, first["file"], first["sha256"])
                if payload["model"].keys() != reference["model"].keys() or any(
                       not torch.equal(tensor, reference["model"][name])
                       for name, tensor in payload["model"].items()):
                    raise ValueError(f"Os papéis da época {epoch} apontam para pesos diferentes")
                del reference, payload
                continue

            original = create_inception_v3(num_classes=6)
            original.load_state_dict(payload["model"])
            original = original.to(device).eval()
            if sum(isinstance(layer, nn.BatchNorm2d) for layer in original.modules()) != 94:
                raise ValueError("A arquitetura diverge das 94 camadas BatchNorm do protocolo")
            del payload
            adjusted = recalibrate_batchnorm(original, train, device)
            variants = {
                "original": {"file": filename, "sha256": metadata["sha256"],
                             "validation": evaluate_model(original, validation, device)},
            }
            target = store.path(f"recalibrated_epoch_{epoch}_{metadata['sha256'][:12]}.pth", kind="models")
            with _atomic_file(target, "wb") as stream:
                torch.save({
                    "format_version": FORMAT_VERSION, "epoch": epoch, "configuration": config,
                    "source_sha256": metadata["sha256"], "model": adjusted.cpu().state_dict(),
                }, stream)
            variants["recalibrated"] = {"file": target.name, "sha256": _digest(target),
                                        "validation": evaluate_model(adjusted.to(device), validation, device)}
            by_epoch[epoch] = variants
            del original, adjusted
        best = by_epoch[roles["best"]]
        preferred = max(("original", "recalibrated"), key=lambda variant: _ranking(best[variant]["validation"]))
        scenarios.append({"preprocessing": prep, "optimizer": opt, "roles": roles,
                          "preferred": preferred, "epochs": by_epoch, "source_exports": exports,
                          "training_environment": config["environment"]})

    document = {"protocol_version": PROTOCOL_VERSION, "run_id": group, "split_sha256": data.digest,
                "evaluation_device": _device_metadata(device), "scenarios": scenarios}
    _write_json(selection_path, document)
    print(f"Seleção congelada em {selection_path}\nSHA-256 da seleção: {_digest(selection_path)}")


def _device_metadata(device):
    return {"device": device.type, "torch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}


def _frozen_selection(path, expected_digest, group, data, device):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != expected_digest:
        raise ValueError("SHA-256 da seleção final divergente")
    document = json.loads(content)
    if (
        document["protocol_version"] != PROTOCOL_VERSION or document["run_id"] != group
        or document["split_sha256"] != data.digest or document["evaluation_device"] != _device_metadata(device)
        or tuple((row["preprocessing"], row["optimizer"]) for row in document["scenarios"]) != SCENARIOS
    ):
        raise ValueError("A seleção não corresponde ao protocolo, conjunto ou ambiente de avaliação")
    return document


def evaluate_frozen(paths, group, data, device, output, selection_sha256):
    document = _frozen_selection(output.path(SELECTION, kind="configs"), selection_sha256, group, data, device)
    _completed_inventory(paths, group, data.digest)
    for scenario in document["scenarios"]:
        store = _scenario_store(paths, group, scenario["preprocessing"], scenario["optimizer"])
        for filename, metadata in scenario["source_exports"].items():
            if _digest(store.path(metadata.get("file", filename), kind="models")) != metadata["sha256"]:
                raise ValueError(f"Exportação original mudou após congelar a seleção: {filename}")
        for variants in scenario["epochs"].values():
            for artifact in variants.values():
                if _digest(store.path(artifact["file"], kind="models")) != artifact["sha256"]:
                    raise ValueError(f"Artefato alterado após congelar a seleção: {artifact['file']}")

    results = []
    for scenario in document["scenarios"]:
        prep, opt = scenario["preprocessing"], scenario["optimizer"]
        store = _scenario_store(paths, group, prep, opt)
        train = data.loader(prep, "train", device)
        test = data.loader(prep, "test", device)
        results_by_model = {}
        for epoch, variants in scenario["epochs"].items():
            for variant, artifact in variants.items():
                cache = output.path(f"{prep}--{opt}--{epoch}--{variant}.json", kind="metrics", create_parent=True)
                identity = {"selection_sha256": selection_sha256, "model_sha256": artifact["sha256"]}
                if cache.exists():
                    entry = json.loads(cache.read_text(encoding="utf-8"))
                    if entry["identity"] != identity:
                        raise ValueError(f"O resultado existente pertence a outra seleção: {cache}")
                else:
                    payload = _read_verified(store, artifact["file"], artifact["sha256"])
                    model = create_inception_v3(num_classes=6)
                    model.load_state_dict(payload["model"])
                    model = model.to(device)
                    del payload
                    entry = {"identity": identity, "validation": artifact["validation"],
                             "train": evaluate_model(model, train, device),
                             "test": evaluate_model(model, test, device)}
                    _write_json(cache, entry)
                    del model
                results_by_model[int(epoch), variant] = entry
        for role, epoch in scenario["roles"].items():
            for variant in ("original", "recalibrated"):
                results.append({"preprocessing": prep, "optimizer": opt, "role": role, "epoch": epoch,
                                "variant": variant, "preferred": role == "best" and variant == scenario["preferred"],
                                **results_by_model[epoch, variant]})
    return results


def _device(value):
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    if value == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA solicitada, mas indisponível")
    return torch.device(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "final"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--selection-sha256")
    args = parser.parse_args()
    if args.action == "final" and not args.selection_sha256:
        parser.error("A avaliação final exige --selection-sha256, retornado por prepare")
    paths = InceptionV3Paths(args.output_root)
    data = EvaluationData(args.dataset_root.resolve(), paths.file("splits", SPLIT_FILENAME))
    output = CheckpointStore(paths, f"evaluation--{args.run_id}")
    device = _device(args.device)
    with output.writer():
        if args.action == "prepare":
            prepare_selection(paths, args.run_id, data, device, output)
        else:
            from training.inception_v3_v2_report import export_report

            results = evaluate_frozen(paths, args.run_id, data, device, output, args.selection_sha256)
            export_report(paths, args.run_id, output, results)


if __name__ == "__main__":
    main()

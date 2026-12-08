"""Shared E3 identifiers, paths and evidence that can be read without PyTorch."""

import csv
import hashlib
import json
from pathlib import Path
import re

from data.inception_v3_split import COUNTS, SPLIT_FILENAME, load_manifest
from training.inception_v3_v2_paths import (
    DEFAULT_OUTPUT_ROOT, DRIVE_PROJECT, REPOSITORY_ROOT, VERSIONED_RESULTS, InceptionV3Paths,
)


OUTPUT_ROOT = DRIVE_PROJECT / "InceptionV3_TransferLearning"
MANIFEST = VERSIONED_RESULTS / "splits" / SPLIT_FILENAME
SPLIT_SHA256 = "0d8a77c5cc66720758c391467142fb566e2e7079a7d900b0e997472e92d07dce"
E2_DATASET_SHA256 = "4acd99a980234d2732d0c6c38f23b82cd46d58979b7cb3d2b6cdeae956be0ee4"
E2_GROUP = "v2-60epochs"
SCENARIOS = tuple(
    (prep, optimizer)
    for prep in ("none", "contrast_expansion", "histogram_equalization")
    for optimizer in ("sgd", "adam")
)
LABELS = {
    "none": "Original",
    "contrast_expansion": "Expansão de contraste",
    "histogram_equalization": "Equalização de histograma",
}
ROLES = {"epoch_30": "epoch_30.pth", "epoch_60": "epoch_60.pth", "best": "best_validation.pth"}
METRICS = ("loss", "accuracy", "precision_macro", "recall_macro", "f1_macro")
TRAINING_PROTOCOL = {
    "architecture": "inception_v3", "epochs": 60, "milestones": [30, 60],
    "batch_size": 32, "num_workers": 2, "seed": 42, "input_size": 224, "classes": 6,
    "augmentation": "horizontal_vertical_flips_and_rotation_90", "normalize": False,
    "aux_logits": False, "loss": "CrossEntropyLoss", "scheduler": None, "weight_decay": 0.0,
    "amp": True, "split_sha256": SPLIT_SHA256,
}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", value):
        raise ValueError(f"Identificador inválido: {value!r}")
    return value


def output_paths(root=OUTPUT_ROOT):
    requested = Path(root).expanduser().absolute()
    protected = (DRIVE_PROJECT / "InceptionV3", DEFAULT_OUTPUT_ROOT,
                 VERSIONED_RESULTS.parent)
    resolved = requested.resolve()
    for historical in protected:
        for base in (historical, historical.resolve()):
            if any(path.is_relative_to(base) or base.is_relative_to(path)
                   for path in (requested, resolved)):
                raise ValueError(f"Destino E3 conflita com os dados históricos: {requested}")
    if resolved != requested:
        raise ValueError(f"Destino E3 redirecionado: {requested}")
    return InceptionV3Paths(requested)


def run_key(group, preprocessing, optimizer):
    if (preprocessing, optimizer) not in SCENARIOS:
        raise ValueError(f"Cenário inválido: {(preprocessing, optimizer)!r}")
    return f"official--{identifier(group)}--{preprocessing}--{optimizer}"


def report_key(group):
    return f"evaluation--{identifier(group)}"


def optimizer_settings(optimizer):
    return {"learning_rate": 0.01 if optimizer == "sgd" else 0.001,
            "momentum": 0.9 if optimizer == "sgd" else None}


def audit_manifest(dataset_root):
    if digest(MANIFEST) != SPLIT_SHA256:
        raise ValueError("O manifesto local diverge do SHA-256 publicado da E2")
    records, checksum = load_manifest(MANIFEST, dataset_root)
    if checksum != SPLIT_SHA256:
        raise ValueError("O manifesto mudou durante a auditoria")
    return records


def historical_files():
    provenance = read_json(VERSIONED_RESULTS / "configs/provenance.json")
    indexed = {entry["path"]: entry["sha256"] for entry in provenance["artifacts"]}
    prefix = f"metrics/evaluation--{E2_GROUP}"
    paths = {
        "selection": f"configs/evaluation--{E2_GROUP}/selection.json",
        "summary": f"{prefix}/summary.csv",
        "details": f"{prefix}/details.json",
        "baselines": f"{prefix}/baselines.csv",
        **{f"{prep}--{opt}": f"{prefix}/{prep}--{opt}--history.csv" for prep, opt in SCENARIOS},
    }
    checked = {}
    for name, relative in paths.items():
        path = VERSIONED_RESULTS / relative
        if digest(path) != indexed[relative]:
            raise ValueError(f"Artefato histórico diverge da procedência publicada: {relative}")
        checked[name] = path
    return checked


def historical_configuration(preprocessing, optimizer):
    path = VERSIONED_RESULTS / "configs" / run_key(E2_GROUP, preprocessing, optimizer) / "config.json"
    config = read_json(path)["configuration"]
    expected = {**TRAINING_PROTOCOL, **optimizer_settings(optimizer), "mode": "official",
                "preprocessing": preprocessing, "optimizer": optimizer,
                "initialization": "random_torchvision"}
    if any(config[key] != value for key, value in expected.items()):
        raise ValueError(f"Configuração E2 incompatível: {path}")
    return config


def manifest_status():
    if digest(MANIFEST) != SPLIT_SHA256:
        raise ValueError("O manifesto local diverge do SHA-256 publicado da E2")
    return {"sha256": SPLIT_SHA256, **COUNTS}

"""Run one Inception V3 V2 scenario with the frozen HEp-2 split."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess

import numpy as np
import pandas as pd
from PIL import __version__ as pillow_version
import torch
import torchvision

from data.inception_v3_split import SEED, SPLIT_FILENAME, load_manifest, write_manifest
from models.inception_v3 import create_inception_v3
from optimizers.optimizer_factory import create_optimizer
from preprocessing import PREPROCESSING_OPTIONS
from training.inception_v3_v2_checkpoints import write_text
from training.inception_v3_v2_immutable import ImmutableCheckpointStore, compatible_configuration
from training.inception_v3_v2_paths import (
    DEFAULT_OUTPUT_ROOT,
    REPOSITORY_ROOT,
    VERSIONED_RESULTS,
    InceptionV3Paths,
)
from training.reproducibility import set_seed
from training.train_inception_v3_v2 import create_training_loaders, train_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preprocessing", choices=PREPROCESSING_OPTIONS, required=True)
    parser.add_argument("--optimizer", choices=("sgd", "adam"), required=True)
    parser.add_argument("--run-id", required=True, help="Identificador para agrupar os cenários.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--resume", action="store_true", help="Reutiliza a execução identificada.")
    parser.add_argument("--pause-after-first-epoch", action="store_true",
                        help="Interrompe um novo teste curto ao fim da primeira época.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-test", action="store_true", help="Duas épocas com seis imagens por partição.")
    mode.add_argument("--confirm-training", action="store_true", help="Autoriza 60 épocas neste cenário.")
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers deve ser maior ou igual a zero")
    if args.pause_after_first_epoch and (not args.smoke_test or args.resume):
        parser.error("--pause-after-first-epoch exige um novo --smoke-test")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA foi solicitada, mas está indisponível")
    return args


def _source_fingerprint():
    filenames = [
        "main_inception_v3_60epochs.py", "data/hep2_dataset.py", "data/inception_v3_split.py",
        "models/inception_v3.py", "optimizers/optimizer_factory.py", "optimizers/sgd.py",
        "training/inception_v3_v2_checkpoints.py", "training/inception_v3_v2_paths.py",
        "training/inception_v3_v2_immutable.py",
        "training/reproducibility.py", "training/train_inception_v3_v2.py",
    ]
    sources = [REPOSITORY_ROOT / filename for filename in filenames]
    sources.extend(sorted((REPOSITORY_ROOT / "preprocessing").glob("*.py")))
    return {
        str(path.relative_to(REPOSITORY_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }


def _configuration(args, device, split_digest):
    cuda = device.type == "cuda"
    return {
        "architecture": "inception_v3",
        "mode": "smoke" if args.smoke_test else "official",
        "preprocessing": args.preprocessing,
        "optimizer": args.optimizer,
        "learning_rate": 0.01 if args.optimizer == "sgd" else 0.001,
        "momentum": 0.9 if args.optimizer == "sgd" else None,
        "weight_decay": 0.0,
        "epochs": 2 if args.smoke_test else 60,
        "milestones": [2] if args.smoke_test else [30, 60],
        "batch_size": 2 if args.smoke_test else 32,
        "num_workers": args.num_workers,
        "seed": SEED,
        "input_size": 224,
        "classes": 6,
        "initialization": "random_torchvision",
        "augmentation": "horizontal_vertical_flips_and_rotation_90",
        "normalize": False,
        "aux_logits": False,
        "loss": "CrossEntropyLoss",
        "scheduler": None,
        "amp": cuda,
        "split_sha256": split_digest,
        "source_sha256": _source_fingerprint(),
        "environment": {
            "device": device.type,
            "gpu": torch.cuda.get_device_name(device) if cuda else None,
            "cuda_devices": torch.cuda.device_count() if cuda else 0,
            "python": platform.python_version(),
            "platform": platform.machine(),
            "torch": str(torch.__version__),
            "torchvision": str(torchvision.__version__),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pillow": pillow_version,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version() if cuda else None,
            "torch_threads": torch.get_num_threads(),
        },
    }


def _git_commit():
    if archived_commit := os.environ.get("PDI_SOURCE_COMMIT"):
        return archived_commit
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    args = parse_args()
    paths = InceptionV3Paths(args.output_root)
    scenario = f"{args.preprocessing}--{args.optimizer}"
    mode = "smoke" if args.smoke_test else "official"
    run_id = f"{mode}--{args.run_id}--{scenario}"
    dataset_root = args.dataset_root.resolve()
    versioned_manifest = InceptionV3Paths(VERSIONED_RESULTS).file("splits", SPLIT_FILENAME)
    records, split_digest = load_manifest(versioned_manifest, dataset_root)
    manifest_content = versioned_manifest.read_bytes()
    if hashlib.sha256(manifest_content).hexdigest() != split_digest:
        raise RuntimeError("O manifesto versionado mudou durante a validação")
    shared_manifest = paths.file("splits", SPLIT_FILENAME, create_parent=True)
    if not shared_manifest.exists() or shared_manifest.read_bytes() != manifest_content:
        write_manifest(shared_manifest, manifest_content)

    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    configuration = _configuration(args, device, split_digest)
    store = ImmutableCheckpointStore(paths, run_id)
    with store.writer():
        config_path = store.path("config.json", kind="configs", create_parent=True)
        if config_path.exists() != args.resume:
            raise ValueError("Use --resume apenas para uma execução existente com o mesmo identificador")
        git_commit = _git_commit()
        if args.resume:
            persisted = json.loads(config_path.read_text(encoding="utf-8"))
            if not compatible_configuration(persisted["configuration"], configuration):
                raise ValueError("A configuração atual diverge da configuração persistida")
            configuration = persisted["configuration"]
        else:
            write_text(config_path, json.dumps({
                "configuration": configuration, "initial_git_commit": git_commit,
            }, indent=2) + "\n")

        log_path = store.path("training.log", kind="logs", create_parent=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as log_stream:
            def log(message):
                print(message, flush=True)
                log_stream.write(message + "\n")

            free_gib = shutil.disk_usage(paths.root).free / 2**30
            log(f"{run_id} | {device} | commit {git_commit} | split {split_digest} | {free_gib:.2f} GiB livres")
            set_seed(SEED)
            loaders = create_training_loaders(dataset_root, records, configuration, device)
            model = create_inception_v3(num_classes=configuration["classes"]).to(device)
            optimizer = create_optimizer(
                args.optimizer, model, lr=configuration["learning_rate"],
                momentum=configuration["momentum"] or 0.0, weight_decay=configuration["weight_decay"],
            )
            train_model(
                model, optimizer, loaders, device, configuration, store,
                stop_after=1 if args.pause_after_first_epoch else None, log=log,
            )


if __name__ == "__main__":
    main()

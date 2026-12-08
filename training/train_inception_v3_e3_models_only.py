"""Run one E3 scenario and publish only its three scientific model exports."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from data.inception_v3_split import SPLIT_FILENAME, write_manifest
from optimizers.optimizer_factory import create_optimizer
from training.inception_v3_e3_protocol import (
    MANIFEST, REPOSITORY_ROOT, ROLES, SPLIT_SHA256, TRAINING_PROTOCOL,
    audit_manifest, digest, historical_configuration, identifier, output_paths, read_csv,
    read_json, report_key, run_key,
)
from training.inception_v3_v2_checkpoints import write_text
from training.inception_v3_v2_immutable import ImmutableCheckpointStore
from training.reproducibility import set_seed
from training.train_inception_v3_e3 import E2_DATASET_DEFINITIONS, E2_DATASET_SHA256, _configuration, initialized_model
from training.train_inception_v3_v2 import create_training_loaders, train_model


PUBLICATION = "model_exports.json"
POLICY = "models_only"


def model_run_key(group, preprocessing, optimizer):
    return "models-only--" + run_key(group, preprocessing, optimizer)


def _epochs_complete(path):
    return path.is_file() and [row["epoch"] for row in read_csv(path)] == [
        str(epoch) for epoch in range(1, TRAINING_PROTOCOL["epochs"] + 1)
    ]


def finished_snapshot_run(store):
    state = store.read_published_state()
    if not state or not _epochs_complete(store.path("history.csv", kind="metrics")):
        return False
    latest = state["latest"]
    if latest["epoch"] != TRAINING_PROTOCOL["epochs"] or "file" not in latest:
        return False
    paths = [(store.path(latest["file"]), latest["sha256"])]
    for filename in ROLES.values():
        entry = state["exports"].get(filename)
        if entry is None or "file" not in entry:
            return False
        paths.append((store.path(entry["file"], kind="models"), entry["sha256"]))
    return all(path.is_file() and digest(path) == checksum for path, checksum in paths)


class ModelExportsStore(ImmutableCheckpointStore):
    """Keep epoch 30 in memory and commit the scientific weights after epoch 60."""

    def __init__(self, paths, run_id):
        super().__init__(paths, run_id)
        self.epoch_30 = None
        self.final = None

    def publication_path(self, *, create_parent=False):
        return self.path(PUBLICATION, kind="configs", create_parent=create_parent)

    def read_publication(self, *, verify_models=False):
        document = read_json(self.publication_path())
        config = self.path("config.json", kind="configs")
        history = self.path("history.csv", kind="metrics")
        if (document["storage"] != POLICY or document["epoch"] != TRAINING_PROTOCOL["epochs"]
                or document["history_sha256"] != digest(history)
                or document["config_sha256"] != digest(config)
                or set(document["exports"]) != set(ROLES.values())):
            raise ValueError(f"Publicação científica incompleta: {self.run_id}")
        if verify_models:
            for entry in document["exports"].values():
                weights = self.path(entry["file"], kind="models")
                if not weights.is_file() or digest(weights) != entry["sha256"]:
                    raise ValueError(f"Modelo ausente ou alterado após a publicação: {weights}")
        return document

    def load(self, configuration):
        return None, None

    def save(self, payload, base, milestones):
        if payload["epoch"] == milestones[0]:
            self.epoch_30 = {name: tensor.detach().to("cpu", copy=True) for name, tensor in payload["model"].items()}
        if payload["epoch"] == milestones[-1]:
            self.final = payload
        return None

    def publish(self):
        history = self.path("history.csv", kind="metrics")
        if self.final is None or self.epoch_30 is None or not _epochs_complete(history):
            raise ValueError("O histórico e os três modelos exigem 60 épocas completas")
        path = self.publication_path(create_parent=True)
        if path.exists():
            raise FileExistsError(f"Esta execução já publicou os modelos: {path}")
        payload = self.final
        exports = {
            ROLES["epoch_30"]: self._model_export(ROLES["epoch_30"], 30, self.epoch_30, payload),
            ROLES["epoch_60"]: self._model_export(ROLES["epoch_60"], 60, payload["model"], payload),
            ROLES["best"]: self._best_export(payload),
        }
        document = {"storage": POLICY, "epoch": payload["epoch"], "exports": exports,
                    "history_sha256": digest(history),
                    "config_sha256": digest(self.path("config.json", kind="configs"))}
        write_text(path, json.dumps(document, indent=2, allow_nan=False) + "\n")
        if read_json(path) != document:
            raise RuntimeError(f"A publicação dos modelos não foi confirmada: {path}")
        self.epoch_30 = self.final = None
        return document


def run_scenario(paths, group, preprocessing, optimizer, dataset_root, records, device):
    torch.set_num_threads(1)
    historical = historical_configuration(preprocessing, optimizer)
    legacy = ImmutableCheckpointStore(paths, run_key(group, preprocessing, optimizer))
    store = ModelExportsStore(paths, model_run_key(group, preprocessing, optimizer))
    with legacy.writer(), store.writer():
        if paths.file("configs", "selection.json", run_id=report_key(group)).exists():
            raise ValueError("As escolhas desta execução estão congeladas")
        if store.publication_path().exists() or finished_snapshot_run(legacy):
            raise ValueError("O cenário já tem uma execução concluída neste RUN_ID")

        configuration = _configuration(preprocessing, optimizer, device, historical, smoke=False)
        configuration["storage_policy"] = POLICY
        configuration["storage_source_sha256"] = digest(Path(__file__))
        set_seed(configuration["seed"])
        loaders = create_training_loaders(dataset_root, records, configuration, device)
        model, post_init_rng, head_hashes = initialized_model()
        torch.set_rng_state(post_init_rng)
        configuration["classifier"] = {"method": "E2 CPU reconstruction", "sha256": head_hashes}
        write_text(store.path("config.json", kind="configs", create_parent=True), json.dumps({
            "configuration": configuration, "e2_environment": historical["environment"],
            "e2_dataset_sha256": E2_DATASET_SHA256,
            "e2_dataset_definitions_sha256": E2_DATASET_DEFINITIONS,
        }, indent=2) + "\n")
        model.to(device)
        optim = create_optimizer(optimizer, model, lr=configuration["learning_rate"],
                                 momentum=configuration["momentum"] or 0.0,
                                 weight_decay=configuration["weight_decay"])
        log_path = store.path("training.log", kind="logs", create_parent=True)
        with log_path.open("a", encoding="utf-8", buffering=1) as stream:
            def log(message):
                print(message, flush=True)
                stream.write(message + "\n")

            log(f"{store.run_id} | início da época 1 | {configuration['environment']}")
            train_model(model, optim, loaders, device, configuration, store, log=log)
            store.publish()
            log("Três modelos verificados e publicação confirmada no Drive.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train",))
    parser.add_argument("--run-id", required=True, type=identifier)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--preprocessing", choices=("none", "contrast_expansion", "histogram_equalization"), required=True)
    parser.add_argument("--optimizer", choices=("sgd", "adam"), required=True)
    parser.add_argument("--confirm-training", action="store_true")
    args = parser.parse_args()
    if not args.confirm_training or not torch.cuda.is_available():
        parser.error("Treino oficial exige CUDA e --confirm-training")
    records = audit_manifest(args.dataset_root)
    paths = output_paths()
    manifest = paths.file("splits", SPLIT_FILENAME, create_parent=True)
    content = MANIFEST.read_bytes()
    if sha256(content).hexdigest() != SPLIT_SHA256:
        raise ValueError("O manifesto mudou depois da auditoria")
    write_manifest(manifest, content)
    run_scenario(paths, args.run_id, args.preprocessing, args.optimizer,
                 args.dataset_root, records, torch.device("cuda"))


if __name__ == "__main__":
    main()

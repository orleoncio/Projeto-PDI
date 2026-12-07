"""Publish immutable model and checkpoint files on a mounted Google Drive."""

import hashlib
import json
import os
import shutil
from tempfile import TemporaryFile
from time import time_ns
from uuid import uuid4

import torch

from training.inception_v3_v2_checkpoints import (
    BEST, FORMAT_VERSION, JOURNAL, LATEST, PREVIOUS, STATE, CheckpointStore, _digest, _matches,
)


STORAGE_SOURCES = {
    "main_inception_v3_60epochs.py",
    "training/inception_v3_v2_immutable.py",
}
LEGACY_LAUNCHER_SHA256 = "79563bfc7e399e21f3d657f32f78a1f10e4bfb18b2e8eb7b71ee28c411018272"
MARKER_PREFIX = "confirmed-"


def protocol_configuration(configuration):
    hashes = configuration.get("source_sha256", {})
    return {**configuration, "source_sha256": {
        name: value for name, value in hashes.items() if name not in STORAGE_SOURCES
    }}


def compatible_configuration(saved, current):
    if saved == current:
        return True
    hashes = saved.get("source_sha256", {})
    return (
        hashes.get("main_inception_v3_60epochs.py") == LEGACY_LAUNCHER_SHA256
        and "training/inception_v3_v2_immutable.py" not in hashes
        and "training/inception_v3_v2_immutable.py" in current.get("source_sha256", {})
        and protocol_configuration(saved) == protocol_configuration(current)
    )


class ImmutableCheckpointStore(CheckpointStore):
    def _markers(self):
        folder = self.paths.directory("checkpoints", run_id=self.run_id)
        return sorted(folder.glob(f"{MARKER_PREFIX}*.json"), reverse=True)

    def read_published_state(self):
        for path in self._markers():
            try:
                return json.loads(self.path(path.name).read_text(encoding="utf-8"))
            except (FileNotFoundError, json.JSONDecodeError):
                continue
        return self._read_state()

    def _publish(self, kind, stem, epoch, input_stream):
        name = f"{stem}-{epoch:03d}-{uuid4().hex}.pth"
        path = self.path(name, kind=kind, create_parent=True)
        input_stream.seek(0)
        digest = hashlib.file_digest(input_stream, "sha256").hexdigest()
        input_stream.seek(0)
        with path.open("xb") as output:
            shutil.copyfileobj(input_stream, output, length=4 * 1024 * 1024)
            output.flush()
            os.fsync(output.fileno())
        if not _matches(path, digest):
            raise RuntimeError(f"SHA-256 divergente após upload: {path}")
        return {"file": name, "epoch": epoch, "sha256": digest}

    def _serialize(self, kind, stem, payload):
        # Serialize locally so the checksum describes the source bytes, not the mount cache.
        with TemporaryFile() as stream:
            torch.save(payload, stream)
            stream.flush()
            return self._publish(kind, stem, payload["epoch"], stream)

    def _confirm(self, latest, previous, exports):
        for entry in (latest, previous):
            if entry is not None and not _matches(self.path(entry["file"]), entry["sha256"]):
                raise RuntimeError(f"Checkpoint incompleto: {entry['file']}")
        state = {"latest": latest, "previous": previous, "exports": exports}
        marker = self.path(f"{MARKER_PREFIX}{latest['epoch']:03d}-{time_ns()}-{uuid4().hex}.json",
                           create_parent=True)
        raw = (json.dumps(state, indent=2) + "\n").encode()
        with marker.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        if marker.read_bytes() != raw:
            raise RuntimeError(f"Falha ao confirmar a publicação: {marker}")
        return state

    def _load_verified(self, entry, configuration):
        path = self.path(entry["file"])
        if not _matches(path, entry["sha256"]):
            return None
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["format_version"] != FORMAT_VERSION or checkpoint["epoch"] != entry["epoch"]
                or checkpoint["configuration"] != configuration):
            raise ValueError("O checkpoint diverge da configuração ou época confirmada.")
        return checkpoint

    def _best_export(self, payload):
        epoch = payload["best"]["epoch"]
        weights = payload["model"] if epoch == payload["epoch"] else payload["best_model"]
        if not weights:
            raise ValueError(f"Os pesos da melhor época {epoch} estão ausentes.")
        return self._model_export(BEST, epoch, weights, payload)

    def _model_export(self, filename, epoch, weights, payload):
        return self._serialize("models", filename.removesuffix(".pth"), {
            "format_version": FORMAT_VERSION, "epoch": epoch, "model": weights,
            "configuration": payload["configuration"], "validation": payload["history"][epoch - 1],
        })

    def _import_legacy(self, configuration, state):
        journal = self.path(JOURNAL)
        pending = json.loads(journal.read_text(encoding="utf-8"))["state"] if journal.exists() else state
        expected = {entry["sha256"]: entry for generation in (state, pending)
                    for entry in (generation["latest"], generation["previous"]) if entry}
        # Old names may point to the wrong epoch in the mounted filesystem.
        available = []
        for filename in (LATEST, PREVIOUS, f".pending_{LATEST}"):
            source = self.path(filename)
            if source.is_file() and (entry := expected.get(_digest(source))):
                available.append({**entry, "file": filename})
        available.sort(key=lambda entry: entry["epoch"], reverse=True)
        if not available:
            raise RuntimeError("Nenhum checkpoint legado corresponde aos hashes registrados.")
        selected = available[0]
        payload = self._load_verified(selected, configuration)
        exports = {}
        for name, entry in pending["exports"].items():
            if name == BEST or entry["epoch"] > selected["epoch"]:
                continue
            options = (self.path(name, kind="models"), self.path(f".pending_{name}", kind="models"))
            match = next((path for path in options if _matches(path, entry["sha256"])), None)
            if match is None:
                raise RuntimeError(f"O artefato científico {name} não passou no SHA-256.")
            exports[name] = {**entry, "file": match.name}
        exports[BEST] = self._best_export(payload)

        unique_epochs = {row["epoch"]: row for row in available}
        imported = []
        for epoch in sorted(unique_epochs, reverse=True)[:2]:
            entry = unique_epochs[epoch]
            with self.path(entry["file"]).open("rb") as stream:
                copied = self._publish("checkpoints", "snapshot", entry["epoch"], stream)
            if copied["sha256"] != entry["sha256"]:
                raise RuntimeError(f"O checkpoint da época {entry['epoch']} mudou durante a importação.")
            imported.append(copied)
        latest, *older = imported
        self._confirm(latest, older[0] if older else None, exports)
        # Keep the original legacy files as a recovery record. New rotations only prune snapshots.
        print(f"Checkpoints legados migrados; época confirmada: {latest['epoch']}.", flush=True)
        return payload, {**latest, "name": LATEST}

    def load(self, configuration):
        state = self.read_published_state()
        if state is None:
            return None, None
        if "file" not in state["latest"]:
            return self._import_legacy(configuration, state)
        for name, entry in ((LATEST, state["latest"]), (PREVIOUS, state["previous"])):
            if entry and (payload := self._load_verified(entry, configuration)) is not None:
                return payload, {**entry, "name": name}
        raise RuntimeError("Os dois checkpoints publicados falharam na verificação de integridade.")

    def save(self, payload, base, milestones):
        state = self.read_published_state()
        exports = dict(state["exports"]) if state else {}
        epoch = payload["epoch"]
        if epoch in milestones:
            name = f"epoch_{epoch}.pth"
            exports[name] = self._model_export(name, epoch, payload["model"], payload)
        best = exports.get(BEST)
        if (
            best is None or best["epoch"] != payload["best"]["epoch"] or payload["best"]["epoch"] == epoch
            or not _matches(self.path(best["file"], kind="models"), best["sha256"])
        ):
            exports[BEST] = self._best_export(payload)
        latest = self._serialize("checkpoints", "snapshot", payload)
        self._confirm(latest, base, exports)
        if state and state["latest"].get("file"):
            retained = {row["file"] for row in (latest, base) if row}
            folder = self.paths.directory("checkpoints", run_id=self.run_id)
            obsolete = [self.path(path.name) for path in folder.glob("snapshot-*.pth")
                        if path.name not in retained]
            for name, row in state["exports"].items():
                if row["file"] != exports[name]["file"] and not row["file"].startswith((".", name)):
                    obsolete.append(self.path(row["file"], kind="models"))
            for path in obsolete:
                try:
                    path.unlink(missing_ok=True)
                except OSError as error:
                    print(f"Checkpoint confirmado. Não foi possível limpar {path.name}: {error}", flush=True)
        return latest

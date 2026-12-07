"""Recoverable epoch checkpoint rotation for the Inception V3 V2."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


LATEST = "latest_checkpoint.pth"
PREVIOUS = "previous_checkpoint.pth"
BEST = "best_validation.pth"
STATE = "checkpoint_state.json"
JOURNAL = "checkpoint_rotation.json"
FORMAT_VERSION = 1


@contextmanager
def _atomic_file(path, mode):
    temporary = None
    try:
        text_options = {} if "b" in mode else {"encoding": "utf-8", "newline": ""}
        with NamedTemporaryFile(
            mode, dir=path.parent, prefix=".writing-", delete=False, **text_options
        ) as stream:
            temporary = Path(stream.name)
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_text(path, text):
    with _atomic_file(path, "w") as stream:
        stream.write(text)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _matches(path, digest):
    return path.is_file() and _digest(path) == digest


class CheckpointStore:
    def __init__(self, paths, run_id):
        self.paths = paths
        self.run_id = run_id

    def path(self, name, *, kind="checkpoints", create_parent=False):
        return self.paths.file(kind, name, run_id=self.run_id, create_parent=create_parent)

    @contextmanager
    def writer(self):
        lock_path = self.path(".writer.lock", create_parent=True)
        with lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Já existe um escritor para {self.run_id}") from error
            yield

    def _read_state(self):
        path = self.path(STATE)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def _promote(self, operation):
        target = self.path(operation["target"], kind=operation["kind"])
        digest = operation["sha256"]
        source = self.path(operation["source"], kind=operation["kind"])
        source.replace(target)
        if not _matches(target, digest):
            raise RuntimeError(f"Falha de integridade após gravar {target}")

    def recover_rotation(self):
        """Finish a verified publication interrupted by a session restart."""
        journal = self.path(JOURNAL)
        if journal.exists():
            transaction = json.loads(journal.read_text(encoding="utf-8"))
            remaining = []
            for operation in transaction["operations"]:
                source = self.path(operation["source"], kind=operation["kind"])
                target = self.path(operation["target"], kind=operation["kind"])
                digest = operation["sha256"]
                if not _matches(target, digest):
                    if not _matches(source, digest):
                        raise RuntimeError(f"Rotação interrompida sem cópia íntegra de {target}")
                    remaining.append(operation)
            for operation in remaining:
                self._promote(operation)
            write_text(self.path(STATE), json.dumps(transaction["state"], indent=2) + "\n")
            journal.unlink()

    def _discard_staging(self):
        for kind in ("checkpoints", "models", "metrics", "configs"):
            directory = self.paths.directory(kind, run_id=self.run_id)
            for pattern in (".writing-*", ".pending_*.pth"):
                for path in directory.glob(pattern):
                    self.path(path.name, kind=kind).unlink()

    def _stage(self, name, payload, kind):
        pending = self.path(f".pending_{name}", kind=kind, create_parent=True)
        with _atomic_file(pending, "wb") as stream:
            torch.save(payload, stream)
        verified = torch.load(pending, map_location="cpu", weights_only=True)
        if verified.keys() != payload.keys() or verified["epoch"] != payload["epoch"]:
            raise RuntimeError(f"Checkpoint gravado com conteúdo inesperado: {pending}")
        return {"kind": kind, "source": pending.name, "target": name, "sha256": _digest(pending)}

    def load(self, configuration):
        self.recover_rotation()
        self._discard_staging()
        state = self._read_state()
        if state is None:
            return None, None
        for name, entry in ((LATEST, state["latest"]), (PREVIOUS, state["previous"])):
            path = self.path(name)
            if entry is None or not _matches(path, entry["sha256"]):
                continue
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if payload["format_version"] != FORMAT_VERSION or payload["configuration"] != configuration:
                raise ValueError("A configuração atual é incompatível com o checkpoint")
            if payload["epoch"] != entry["epoch"]:
                raise ValueError("A época do checkpoint diverge do registro de integridade")
            return payload, {**entry, "name": name}
        raise RuntimeError("Nenhum checkpoint completo íntegro disponível para retomada")

    def save(self, payload, base, milestones):
        state = self._read_state()
        exports = dict(state["exports"]) if state else {}
        epoch = payload["epoch"]
        best_epoch = payload["best"]["epoch"]
        candidates = []
        if epoch in milestones:
            candidates.append((f"epoch_{epoch}.pth", epoch, payload["model"]))
        best_export = exports.get(BEST)
        if (
            best_epoch == epoch
            or best_export is None
            or best_export["epoch"] != best_epoch
            or not _matches(self.path(BEST, kind="models"), best_export["sha256"])
        ):
            best_model = payload["model"] if best_epoch == epoch else payload["best_model"]
            candidates.append((BEST, best_epoch, best_model))

        operations = []
        for name, export_epoch, weights in candidates:
            export = {
                "format_version": FORMAT_VERSION,
                "epoch": export_epoch,
                "configuration": payload["configuration"],
                "validation": payload["history"][export_epoch - 1],
                "model": weights,
            }
            operation = self._stage(name, export, "models")
            operations.append(operation)
            exports[name] = {"epoch": export_epoch, "sha256": operation["sha256"]}

        pending = self._stage(LATEST, payload, "checkpoints")
        previous = None
        if base is not None:
            previous = {"epoch": base["epoch"], "sha256": base["sha256"]}
            if base["name"] == LATEST:
                operations.append({
                    "kind": "checkpoints", "source": LATEST, "target": PREVIOUS,
                    "sha256": base["sha256"],
                })
        operations.append(pending)
        latest = {"epoch": epoch, "sha256": pending["sha256"]}
        transaction = {"operations": operations, "state": {
            "latest": latest, "previous": previous, "exports": exports,
        }}
        write_text(self.path(JOURNAL), json.dumps(transaction, indent=2) + "\n")
        self.recover_rotation()
        self._discard_staging()
        return {**latest, "name": LATEST}

"""Storage locations and write boundaries for the Inception V3 V2."""

from pathlib import Path


DRIVE_MOUNT = Path("/content/drive")
DRIVE_PROJECT = DRIVE_MOUNT / "MyDrive/Projeto-PDI"
DEFAULT_OUTPUT_ROOT = DRIVE_PROJECT / "InceptionV3_60epochs"
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
VERSIONED_RESULTS = REPOSITORY_ROOT / "results/inception_v3/60_epochs"
PROTECTED_ROOTS = (
    DRIVE_PROJECT / "InceptionV3",
    REPOSITORY_ROOT / "results/inception_v3/30_epochs",
)
ARTIFACT_DIRECTORIES = (
    "checkpoints", "models", "configs", "metrics", "figures", "splits", "logs",
)


def _protect_history(path, *, reject_ancestors=False):
    absolute = path.absolute()
    resolved = path.resolve()
    for protected in PROTECTED_ROOTS:
        for candidate in (absolute, resolved):
            for historical in (protected, protected.resolve()):
                if candidate.is_relative_to(historical) or (
                    reject_ancestors and historical.is_relative_to(candidate)
                ):
                    raise ValueError(f"O caminho da V2 conflita com a V1: {path}")
    return resolved


class InceptionV3Paths:
    def __init__(self, output_root=DEFAULT_OUTPUT_ROOT):
        requested = Path(output_root).expanduser().absolute()
        self.root = _protect_history(requested, reject_ancestors=True)
        self._uses_drive = requested.is_relative_to(DRIVE_MOUNT) or self.root.is_relative_to(
            DRIVE_MOUNT.resolve()
        )

    def _checked_path(self, path):
        resolved = _protect_history(path)
        if resolved != path or not resolved.is_relative_to(self.root):
            raise ValueError(f"Destino redirecionado dentro da estrutura da V2: {path}")
        return resolved

    def _ensure_directory(self, path):
        self._checked_path(path)
        if self._uses_drive and not DRIVE_MOUNT.is_mount():
            raise RuntimeError(f"Monte o Google Drive antes de gravar em {path}")
        path.mkdir(parents=True, exist_ok=True)

    def directory(self, kind, *, run_id=None, create=False):
        if kind not in ARTIFACT_DIRECTORIES:
            raise ValueError(f"Diretório de artefatos desconhecido: {kind}")
        path = self._checked_path(self.root / kind)
        if run_id is not None:
            path = self._checked_path(path / self._component(run_id))
        if create:
            self._ensure_directory(path)
        return path

    def file(self, kind, filename, *, run_id=None, create_parent=False):
        directory = self.directory(kind, run_id=run_id)
        path = self._checked_path(directory / self._component(filename))
        if create_parent:
            self._ensure_directory(directory)
        return path

    @staticmethod
    def _component(value):
        if not isinstance(value, str) or value in {"", ".", ".."} or Path(value).name != value:
            raise ValueError(f"Nome inválido para o caminho da V2: {value!r}")
        return value

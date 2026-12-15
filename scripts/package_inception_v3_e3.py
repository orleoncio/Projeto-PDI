"""Build the Colab ZIP from the audited dataset and E3 working tree."""

import argparse
import json
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from training.inception_v3_e3_protocol import (
    E2_GROUP, MANIFEST, SCENARIOS, VERSIONED_RESULTS, audit_manifest, digest, historical_files, run_key,
)


NOTEBOOK = "notebooks/treinamento_inception_v3_transfer_learning_colab.ipynb"
SOURCES = (
    NOTEBOOK, "scripts/package_inception_v3_e3.py",
    "data/__init__.py", "data/hep2_dataset.py", "data/inception_v3_split.py",
    "models/__init__.py", "models/inception_v3.py", "models/resnet50.py", "models/vgg16.py",
    "optimizers/__init__.py", "optimizers/optimizer_factory.py", "optimizers/sgd.py",
    "preprocessing/__init__.py", "preprocessing/contrast_expansion.py", "preprocessing/histogram_equalization.py",
    "training/__init__.py", "training/train_inception_v3_e3.py", "training/evaluate_inception_v3_e3.py",
    "training/train_inception_v3_e3_models_only.py",
    "training/inception_v3_e3_protocol.py", "training/inception_v3_e3_report.py",
    "training/evaluate_inception_v3_v2.py", "training/inception_v3_v2_report.py",
    "training/inception_v3_v2_paths.py", "training/inception_v3_v2_checkpoints.py",
    "training/inception_v3_v2_immutable.py", "training/train_inception_v3_v2.py", "training/reproducibility.py",
    "docs/inception_v3/inception_v3_transfer_learning.md", "docs/inception_v3/tabelas_apresentacao_inception_v3_e3.md",
    "docs/inception_v3/inception_v3_60epochs.md", "docs/inception_v3/tabelas_apresentacao_inception_v3_e2.md",
    "results/inception_v3/transfer_learning/README.md",
)


def portable_notebook(path):
    """Strip session state and keep the packaged notebook safe to run on open."""
    notebook = json.loads(path.read_text(encoding="utf-8"))
    defaults = {
        "MODE": '"report"', "REPO_DIR": "None", "SOURCE_ARCHIVE": 'Path("/content/Projeto-PDI-E3.zip")',
        "DATASET_ROOT": "None", "MOUNT_DRIVE": "False", "CONFIRM_TRAINING": "False", "TRAIN_SEQUENCE": "False",
        "RESUME": "False", "SAVE_SNAPSHOTS": "False", "SMOKE_OPTIMIZER": "None", "SELECTION_SHA256": '""',
    }
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        if cell["id"] == "configuracao":
            source = "".join(cell["source"])
            for name, value in defaults.items():
                source = re.sub(rf"^{name} = [^\n#]*", f"{name} = {value} ", source, flags=re.MULTILINE)
            cell["source"] = [line.rstrip() + "\n" for line in source.splitlines()]
    return json.dumps(notebook, ensure_ascii=False, indent=1) + "\n"


def package(target):
    dataset = ROOT / "dataset"
    records = audit_manifest(dataset)
    sources = {ROOT / path for path in SOURCES} | set(historical_files().values()) | {
        MANIFEST, VERSIONED_RESULTS / "configs/provenance.json", dataset / "train.csv", dataset / "test.csv",
    }
    sources.update(VERSIONED_RESULTS / "configs" / run_key(E2_GROUP, *scenario) / "config.json"
                   for scenario in SCENARIOS)
    sources.update(dataset / record.path for record in records)
    target = target.expanduser().resolve()
    if target.suffix.lower() != ".zip" or target in sources:
        raise ValueError("O destino precisa ser um novo caminho com extensão .zip")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=target.parent, suffix=".zip", delete=False) as stream:
            temporary = Path(stream.name)
            with ZipFile(stream, "w", compression=ZIP_DEFLATED) as archive:
                for path in sorted(sources):
                    relative = path.relative_to(ROOT)
                    member = Path("Projeto-PDI-E3") / relative
                    if relative.as_posix() == NOTEBOOK:
                        archive.writestr(member.as_posix(), portable_notebook(path))
                    else:
                        archive.write(path, member)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"{target} · {len(sources)} arquivos · {target.stat().st_size / 2**20:.1f} MiB")
    print(f"SHA-256: {digest(target)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/colab/Projeto-PDI-E3.zip")
    package(parser.parse_args().output)

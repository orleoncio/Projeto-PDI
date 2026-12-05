"""Audit the HEp-2 inputs and freeze the split shared by the six V2 scenarios."""

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from training.inception_v3_v2_paths import DEFAULT_OUTPUT_ROOT, REPOSITORY_ROOT, InceptionV3Paths


SPLIT_FILENAME = "hep2_split.jsonl"
SCHEMA_VERSION = 1
SEED = 42
VALIDATION_FRACTION = 0.10
CLASSES = set(range(6))
COUNTS = {"train": 9788, "validation": 1088, "test": 2720, "excluded": 1}
DUPLICATE_SHA256 = "cd51b54d460beefb3f29aee12866a628151bfecf09dbe4a782c47b48b3928de1"
EXCLUDED_PATH = "train/0.png"


@dataclass(frozen=True)
class ImageRecord:
    path: str
    label: int
    sha256: str


@dataclass(frozen=True)
class SplitRecord(ImageRecord):
    split: str


def _sha256(content):
    return hashlib.sha256(content).hexdigest()


def _read_source(root, source):
    records = []
    names = set()
    with (root / f"{source}.csv").open(encoding="utf-8", newline="") as stream:
        for line, row in enumerate(csv.reader(stream, strict=True), 1):
            if len(row) != 2 or row[1] not in {"0", "1", "2", "3", "4", "5"}:
                raise ValueError(f"Linha inválida em {source}.csv:{line}")
            filename, label = row
            path = root / source / filename
            if (
                Path(filename).name != filename
                or path.suffix != ".png"
                or filename in names
                or path.resolve() != path
                or not path.is_file()
            ):
                raise ValueError(f"Arquivo inválido, ausente ou repetido em {source}.csv:{line}")
            names.add(filename)
            records.append(ImageRecord(f"{source}/{filename}", int(label), _sha256(path.read_bytes())))

    actual = {path.name for path in (root / source).glob("*.png")}
    if actual != names:
        raise ValueError(f"O diretório {source} tem imagens ausentes do CSV")
    return records


def _unique_hashes(records):
    hashes = {}
    for record in records:
        if previous := hashes.get(record.sha256):
            raise ValueError(f"Duplicidade binária interna: {previous.path} e {record.path}")
        hashes[record.sha256] = record
    return hashes


def audit_dataset(dataset_root):
    """Read source data and require precisely the documented binary overlap."""
    root = Path(dataset_root).resolve()
    train = _read_source(root, "train")
    test = _read_source(root, "test")
    train_hashes = _unique_hashes(train)
    test_hashes = _unique_hashes(test)
    overlap = train_hashes.keys() & test_hashes.keys()
    if (
        overlap != {DUPLICATE_SHA256}
        or train_hashes[DUPLICATE_SHA256].path != EXCLUDED_PATH
        or test_hashes[DUPLICATE_SHA256].path != "test/0.png"
        or train_hashes[DUPLICATE_SHA256].label != 0
        or test_hashes[DUPLICATE_SHA256].label != 0
    ):
        raise ValueError("A sobreposição SHA-256 diverge da duplicata documentada da V1")
    return train, test


def _validate_partition(records):
    counts = Counter(record.split for record in records)
    if counts != COUNTS:
        raise ValueError(f"Contagens da divisão divergentes: {dict(counts)}")
    partitions = {}
    for name in ("train", "validation", "test"):
        selected = [record for record in records if record.split == name]
        if {record.label for record in selected} != CLASSES:
            raise ValueError(f"Classes incompletas em {name}")
        partitions[name] = Counter(record.label for record in selected)
    for label in CLASSES:
        available = partitions["train"][label] + partitions["validation"][label]
        expected = available * COUNTS["validation"] / (COUNTS["train"] + COUNTS["validation"])
        if abs(partitions["validation"][label] - expected) > 1:
            raise ValueError(f"Proporção da classe {label} incompatível com a estratificação")
    _unique_hashes(record for record in records if record.split != "excluded")


def _metadata(dataset_root):
    root = Path(dataset_root)
    return {
        "schema_version": SCHEMA_VERSION,
        "method": "sklearn.model_selection.train_test_split/stratify",
        "seed": SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "source_csv_sha256": {source: _sha256((root / f"{source}.csv").read_bytes()) for source in ("train", "test")},
        "excluded_train": EXCLUDED_PATH,
        "exclusion_reason": "sha256_match_with_preserved_test_image",
        "group_mapping": None,
    }


def build_manifest(dataset_root):
    from sklearn import __version__ as sklearn_version
    from sklearn.model_selection import train_test_split

    train, test = audit_dataset(dataset_root)
    eligible = [record for record in train if record.path != EXCLUDED_PATH]
    _, validation = train_test_split(
        eligible,
        test_size=VALIDATION_FRACTION,
        random_state=SEED,
        stratify=[record.label for record in eligible],
    )
    split_by_path = {record.path: "validation" for record in validation}
    split_by_path[EXCLUDED_PATH] = "excluded"
    records = [
        SplitRecord(record.path, record.label, record.sha256, split_by_path.get(record.path, "train"))
        for record in train
    ] + [SplitRecord(record.path, record.label, record.sha256, "test") for record in test]
    _validate_partition(records)
    metadata = {**_metadata(dataset_root), "sklearn_version": sklearn_version}
    return metadata, records


def _encode_manifest(metadata, records):
    lines = [json.dumps(metadata, sort_keys=True)]
    lines.extend(json.dumps(asdict(record), sort_keys=True) for record in records)
    return ("\n".join(lines) + "\n").encode("utf-8")


def load_manifest(path, dataset_root):
    """Verify the exact manifest bytes and source image identities before use."""
    content = Path(path).read_bytes()
    lines = iter(content.splitlines())
    metadata = json.loads(next(lines, b"null"))
    if (
        not isinstance(metadata, dict)
        or not isinstance(metadata.get("sklearn_version"), str)
        or {key: value for key, value in metadata.items() if key != "sklearn_version"} != _metadata(dataset_root)
    ):
        raise ValueError("Metadados do manifesto incompatíveis com este protocolo ou dataset")
    records = [SplitRecord(**json.loads(line)) for line in lines]
    train, test = audit_dataset(dataset_root)
    if [ImageRecord(record.path, record.label, record.sha256) for record in records] != train + test:
        raise ValueError("O manifesto diverge dos identificadores, classes ou hashes de origem")
    for record in records:
        if record.path == EXCLUDED_PATH:
            allowed = {"excluded"}
        elif record.path.startswith("test/"):
            allowed = {"test"}
        else:
            allowed = {"train", "validation"}
        if record.split not in allowed:
            raise ValueError(f"Partição inválida para {record.path}: {record.split}")
    _validate_partition(records)
    return records, _sha256(content)


def _write_manifest(path, content):
    lock = path.with_name(f".{path.name}.lock")
    lock.mkdir()
    temporary = None
    try:
        if path.exists():
            if path.read_bytes() != content:
                raise FileExistsError(f"Manifesto existente diverge da nova divisão: {path}")
            return
        with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=REPOSITORY_ROOT / "dataset")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--check", action="store_true", help="Valida um manifesto existente sem gravar arquivos.")
    args = parser.parse_args()
    paths = InceptionV3Paths(args.output_root)
    manifest = paths.file("splits", SPLIT_FILENAME)
    if args.check or manifest.exists():
        records, digest = load_manifest(manifest, args.dataset_root)
    else:
        metadata, records = build_manifest(args.dataset_root)
        content = _encode_manifest(metadata, records)
        manifest = paths.file("splits", SPLIT_FILENAME, create_parent=True)
        _write_manifest(manifest, content)
        digest = _sha256(content)
    print(f"{manifest}\nSHA-256: {digest}\n{dict(Counter(record.split for record in records))}")


if __name__ == "__main__":
    main()

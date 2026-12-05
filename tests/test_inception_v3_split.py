from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from data.inception_v3_split import (
    COUNTS,
    DUPLICATE_SHA256,
    SPLIT_FILENAME,
    audit_dataset,
    load_manifest,
    _write_manifest,
)
from training import inception_v3_v2_paths as storage


class StorageTest(unittest.TestCase):
    def test_read_does_not_create_and_write_creates_only_requested_directories(self):
        with TemporaryDirectory() as temp:
            root = Path(temp) / "v2"
            paths = storage.InceptionV3Paths(root)
            self.assertEqual(paths.file("splits", SPLIT_FILENAME), root / "splits" / SPLIT_FILENAME)
            self.assertFalse(root.exists())
            path = paths.file("metrics", "history.csv", run_id="run-1", create_parent=True)
            self.assertTrue(path.parent.is_dir())
            self.assertEqual(list(root.iterdir()), [root / "metrics"])

    def test_v1_and_redirected_destinations_are_rejected(self):
        with TemporaryDirectory() as temp:
            parent = Path(temp)
            v1 = parent / "v1"
            v1.mkdir()
            with patch.object(storage, "PROTECTED_ROOTS", (v1,)):
                alias = parent / "alias"
                alias.symlink_to(v1, target_is_directory=True)
                for root in (parent, v1, v1 / "child", alias):
                    with self.subTest(root=root), self.assertRaises(ValueError):
                        storage.InceptionV3Paths(root)
                paths = storage.InceptionV3Paths(parent / "v2")
                metrics = paths.directory("metrics", create=True)
                paths.directory("splits").symlink_to(v1, target_is_directory=True)
                (metrics / "artifact").symlink_to(v1 / "historic.csv")
                with self.assertRaises(ValueError):
                    paths.directory("splits", create=True)
                with self.assertRaises(ValueError):
                    paths.file("metrics", "artifact", create_parent=True)
                with self.assertRaises(ValueError):
                    paths.directory("logs", run_id="../v1", create=True)
                self.assertEqual(list(v1.iterdir()), [])

    def test_unmounted_drive_is_read_only_for_the_application(self):
        with TemporaryDirectory() as temp:
            drive = Path(temp) / "drive"
            with patch.object(storage, "DRIVE_MOUNT", drive):
                paths = storage.InceptionV3Paths(drive / "V2")
                self.assertFalse(paths.directory("splits").exists())
                with self.assertRaisesRegex(RuntimeError, "Monte o Google Drive"):
                    paths.directory("splits", create=True)
                self.assertFalse(drive.exists())


class ManifestTest(unittest.TestCase):
    dataset = storage.REPOSITORY_ROOT / "dataset"
    manifest = storage.VERSIONED_RESULTS / "splits" / SPLIT_FILENAME

    def test_published_manifest_preserves_test_and_excludes_only_the_duplicate(self):
        records, digest = load_manifest(self.manifest, self.dataset)
        self.assertEqual(Counter(record.split for record in records), COUNTS)
        duplicates = [record for record in records if record.sha256 == DUPLICATE_SHA256]
        self.assertEqual(
            [(record.path, record.label, record.split) for record in duplicates],
            [("train/0.png", 0, "excluded"), ("test/0.png", 0, "test")],
        )
        self.assertEqual(len(digest), 64)

    def test_rejects_manipulated_manifest(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / SPLIT_FILENAME
            header, *entries = self.manifest.read_text(encoding="utf-8").splitlines()
            record = json.loads(entries[0])
            record["sha256"] = "0" * 64
            path.write_text("\n".join([header, json.dumps(record), *entries[1:]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hashes de origem"):
                load_manifest(path, self.dataset)

    def test_rejects_unexpected_inner_and_cross_split_duplicates(self):
        with TemporaryDirectory() as temp:
            dataset = Path(temp)
            for split in ("train", "test"):
                (dataset / split).mkdir()
                (dataset / f"{split}.csv").write_text("0.png,0\n", encoding="utf-8")
                (dataset / split / "0.png").write_bytes((self.dataset / split / "0.png").read_bytes())
            audit_dataset(dataset)
            (dataset / "train.csv").write_text("0.png,0\n1.png,1\n", encoding="utf-8")
            (dataset / "train/1.png").write_bytes((dataset / "train/0.png").read_bytes())
            with self.assertRaisesRegex(ValueError, "Duplicidade binária interna"):
                audit_dataset(dataset)
            (dataset / "train/1.png").write_bytes(b"extra")
            (dataset / "test/1.png").write_bytes(b"extra")
            (dataset / "test.csv").write_text("0.png,0\n1.png,1\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "sobreposição SHA-256"):
                audit_dataset(dataset)

    def test_existing_manifest_cannot_be_replaced(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / SPLIT_FILENAME
            _write_manifest(path, b"original")
            _write_manifest(path, b"original")
            with self.assertRaises(FileExistsError):
                _write_manifest(path, b"different")
            self.assertEqual(path.read_bytes(), b"original")
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

from basketball_ai.model_bundle import export_bundle, import_bundle, verify_models


class ModelBundleTests(unittest.TestCase):
    def fixture(self, root):
        root.mkdir()
        files = {
            "detector.pth": b"detector",
            "pose.pt": b"pose",
            "easyocr/reader.pth": b"ocr",
        }
        for name, data in files.items():
            path = root / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        sha = lambda key: hashlib.sha256(files[key]).hexdigest()
        manifest = {
            "detector": {"filename": "detector.pth", "sha256": sha("detector.pth")},
            "pose": {"filename": "pose.pt", "sha256": sha("pose.pt")},
            "ocr": {"sha256": {"reader.pth": sha("easyocr/reader.pth")}},
        }
        (root / "manifest.json").write_text(json.dumps(manifest))
        return files

    def test_round_trip_checks_every_file_without_loading_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            source, target = base / "source", base / "target"
            files = self.fixture(source)
            target.mkdir()
            (target / "manifest.json").write_bytes(
                (source / "manifest.json").read_bytes()
            )
            export_bundle(source, base / "bundle.zip")
            import_bundle(target, base / "bundle.zip")
            self.assertEqual(verify_models(target), [])
            self.assertTrue(
                all(
                    (target / name).read_bytes() == data for name, data in files.items()
                )
            )

    def test_bad_archive_does_not_replace_previously_installed_weights(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "models"
            files = self.fixture(root)
            archive = Path(temp) / "bad.zip"
            with ZipFile(archive, "w") as output:
                for name, data in files.items():
                    output.writestr(
                        name, data if name != "easyocr/reader.pth" else b"wrong"
                    )
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                import_bundle(root, archive)
            self.assertEqual(verify_models(root), [])

    def test_archive_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "models"
            self.fixture(root)
            archive = Path(temp) / "unsafe.zip"
            with ZipFile(archive, "w") as output:
                output.writestr("../escaped.pth", b"bad")
            with self.assertRaisesRegex(ValueError, "Unsafe path"):
                import_bundle(root, archive)
            self.assertFalse((Path(temp) / "escaped.pth").exists())

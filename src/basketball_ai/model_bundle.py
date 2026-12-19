"""Allowlisted, hash-verified transfer of the four required model files."""

import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def expected_files(root):
    manifest = json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8"))
    return {
        manifest["detector"]["filename"]: manifest["detector"]["sha256"],
        manifest["pose"]["filename"]: manifest["pose"]["sha256"],
        **{"easyocr/" + name: sha for name, sha in manifest["ocr"]["sha256"].items()},
    }


def verify_models(root):
    root = Path(root)
    errors = []
    for name, sha in expected_files(root).items():
        file = root / name
        if not file.is_file():
            errors.append("Missing: " + name)
        elif digest(file) != sha:
            errors.append("Hash mismatch: " + name)
    return errors


def export_bundle(root, target):
    root, target = Path(root), Path(target)
    errors = verify_models(root)
    if errors:
        raise ValueError("; ".join(errors))
    target.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(target, "x", ZIP_DEFLATED, compresslevel=1) as archive:
        archive.write(root / "manifest.json", "manifest.json")
        for name in expected_files(root):
            archive.write(root / name, name)
    return digest(target)


def import_bundle(root, source):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    expected = expected_files(root)
    # Temporary files are created beneath the model directory; unrelated paths are never extracted.
    with tempfile.TemporaryDirectory(prefix="model-import-", dir=root) as temporary:
        staging = Path(temporary)
        with ZipFile(source) as archive:
            names = archive.namelist()
            if any(
                ".." in PurePosixPath(n).parts
                or PurePosixPath(n).is_absolute()
                or "\\" in n
                for n in names
            ):
                raise ValueError("Unsafe path in model archive")
            for name, sha in expected.items():
                if names.count(name) != 1:
                    raise ValueError("Missing or duplicate model in archive: " + name)
                info = archive.getinfo(name)
                if info.file_size > 512 * 1024 * 1024:
                    raise ValueError("Oversized model archive entry")
                output = staging / name
                output.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as incoming, output.open("wb") as stream:
                    shutil.copyfileobj(incoming, stream, 1024 * 1024)
                if digest(output) != sha:
                    raise ValueError("Model hash mismatch: " + name)
        # Only install after the complete bundle passes verification.
        for name in expected:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)
    return list(expected)

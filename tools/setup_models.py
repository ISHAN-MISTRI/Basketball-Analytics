"""Import existing model weights and verify hashes without loading them."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from basketball_ai.model_bundle import import_bundle, export_bundle


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Import the private Basketball-AI-models.zip bundle",
    )
    parser.add_argument(
        "--export",
        type=Path,
        help="Create a private transfer ZIP from verified installed weights",
    )
    parser.add_argument(
        "--source-dir",
        type=Path,
        help="Directory containing your licensed model files (searched recursively)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "models"
    if args.archive:
        for name in import_bundle(root, args.archive):
            print("Imported and verified:", name)
    if args.export:
        sha = export_bundle(root, args.export)
        print("Model bundle created:", args.export)
        print("SHA-256:", sha)
        return
    manifest = json.loads((root / "manifest.json").read_text())
    expected = {
        manifest["detector"]["filename"]: manifest["detector"]["sha256"],
        manifest["pose"]["filename"]: manifest["pose"]["sha256"],
        **manifest["ocr"]["sha256"],
    }
    missing = []
    for name, sha in expected.items():
        target = root / ("easyocr" if name in manifest["ocr"]["files"] else "") / name
        source = target
        if not source.is_file() and args.source_dir:
            matches = list(args.source_dir.resolve().rglob(name))
            if len(matches) == 1:
                source = matches[0]
        if not source.is_file():
            missing.append(name)
            continue
        if digest(source) != sha:
            raise SystemExit("Model hash mismatch: " + name)
        if source.resolve() != target.resolve():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        print("Verified:", target.relative_to(root))
    if missing:
        raise SystemExit(
            "Missing models: "
            + ", ".join(missing)
            + ". See models/manifest.json and docs/installation.md. The saved demo works without inference models."
        )


if __name__ == "__main__":
    main()

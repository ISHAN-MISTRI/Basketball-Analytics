"""Check a checkout without importing optional machine-learning libraries."""

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    checks = {
        "Python 3.12": sys.version_info[:2] == (3, 12),
        "Application installed": importlib.util.find_spec("basketball_ai") is not None,
        "Bundled demo": (
            root / "examples/france-canada/project.payload.json"
        ).is_file(),
        "Demo video": (root / "examples/france-canada/demo_share.mp4").is_file(),
    }
    if args.analysis:
        for program in ["ffmpeg", "ffprobe"]:
            checks[program] = shutil.which(program) is not None
        for package in [
            "torch",
            "cv2",
            "numpy",
            "scipy",
            "rfdetr",
            "easyocr",
            "trackers",
            "ultralytics",
        ]:
            checks[package] = importlib.util.find_spec(package) is not None
        for name in [
            "checkpoint_best_ema.pth",
            "yolo11n-pose.pt",
            "easyocr/craft_mlt_25k.pth",
            "easyocr/english_g2.pth",
        ]:
            checks[name] = (root / "models" / name).is_file()
    for label, ok in checks.items():
        print(("OK   " if ok else "MISS ") + label)
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()

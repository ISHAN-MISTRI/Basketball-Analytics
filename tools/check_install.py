"""Check demo prerequisites, or deeply check optional analysis libraries with --analysis."""

import argparse
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import subprocess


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
        try:
            from basketball_ai.media_runtime import ffmpeg_executable

            media = subprocess.run(
                [ffmpeg_executable(), "-version"], capture_output=True, timeout=15
            )
            checks["FFmpeg (system or packaged)"] = media.returncode == 0
        except (ImportError, RuntimeError, OSError, subprocess.TimeoutExpired):
            checks["FFmpeg (system or packaged)"] = False
        checks["Metadata reader (ffprobe or OpenCV)"] = (
            shutil.which("ffprobe") is not None
            or importlib.util.find_spec("cv2") is not None
        )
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
        from basketball_ai.model_bundle import verify_models

        checks["All model SHA-256 hashes"] = not verify_models(root / "models")
        os.environ.setdefault("USE_TF", "0")
        try:
            import torch
            import torchvision
            from torchvision.ops import nms

            nms(torch.tensor([[0.0, 0.0, 1.0, 1.0]]), torch.tensor([1.0]), 0.5)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            (torch.ones(1, device=device) + 1).cpu()
            print(
                "Execution device:",
                device,
                "Torch",
                torch.__version__,
                "torchvision",
                torchvision.__version__,
            )
            checks["Torch/torchvision operators and execution device"] = True
        except Exception as error:
            print("Torch readiness error:", str(error))
            checks["Torch/torchvision operators and execution device"] = False
        try:
            from rfdetr import RFDETRSmall
            from trackers import ByteTrackTracker
            from easyocr import Reader
            from ultralytics import YOLO

            checks["Detector, tracker, OCR and pose imports"] = all(
                value is not None
                for value in (RFDETRSmall, ByteTrackTracker, Reader, YOLO)
            )
        except Exception as error:
            print("Model-library readiness error:", str(error))
            checks["Detector, tracker, OCR and pose imports"] = False
    for label, ok in checks.items():
        print(("OK   " if ok else "MISS ") + label)
    raise SystemExit(0 if all(checks.values()) else 1)


if __name__ == "__main__":
    main()

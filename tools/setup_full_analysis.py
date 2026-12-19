"""One-command full analysis setup; model weights stay in a private transfer ZIP."""

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from basketball_ai.model_bundle import import_bundle, verify_models


def select_device(requested):
    if requested != "auto":
        return requested
    if sys.platform not in {"win32", "linux"} or platform.machine().lower() not in {
        "amd64",
        "x86_64",
    }:
        return "cpu"
    executable = shutil.which("nvidia-smi")
    if not executable:
        return "cpu"
    try:
        result = subprocess.run(
            [executable, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        capabilities = [
            float(line.strip()) for line in result.stdout.splitlines() if line.strip()
        ]
        # The validated Torch 2.6/cu126 stack predates Blackwell support.
        return (
            "cuda"
            if result.returncode == 0
            and capabilities
            and all(5 <= v < 10 for v in capabilities)
            else "cpu"
        )
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return "cpu"


def torch_command(python, device):
    command = [
        str(python),
        "-m",
        "pip",
        "install",
        "--force-reinstall",
        "torch==2.6.0",
        "torchvision==0.21.0",
    ]
    if device == "cuda":
        command += ["--index-url", "https://download.pytorch.org/whl/cu126"]
    elif sys.platform != "darwin":
        command += ["--index-url", "https://download.pytorch.org/whl/cpu"]
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models", type=Path, default=REPO / "Basketball-AI-models.zip"
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--plan", action="store_true", help="Show the plan without installing anything"
    )
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(
            "Python 3.12 is required. Windows: py -3.12 tools/setup_full_analysis.py"
        )
    device = select_device(args.device)
    print(
        "Setup mode:",
        device,
        "(CPU is slower; other GPU families use CPU in this tested stack)",
        flush=True,
    )
    if args.plan:
        print(
            "Verify/import model bundle -> create .venv -> matched Torch/torchvision -> analysis/report/packaged-FFmpeg dependencies -> readiness check"
        )
        return
    if args.models.is_file():
        import_bundle(REPO / "models", args.models)
    errors = verify_models(REPO / "models")
    if errors:
        raise SystemExit(
            "\n".join(errors)
            + "\nCopy Basketball-AI-models.zip into the repository folder, or pass --models /path/to/bundle.zip. The bundle is available from the original project machine."
        )
    subprocess.run(
        [sys.executable, str(REPO / "tools/setup_environment.py")], check=True
    )
    python = (
        REPO / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    )
    probe = subprocess.run(
        [
            str(python),
            "-c",
            "import torch,torchvision,json;print(json.dumps({'torch':torch.__version__.split('+')[0],'vision':torchvision.__version__.split('+')[0],'cuda':torch.cuda.is_available(),'cuda_build':bool(torch.version.cuda)}))",
        ],
        capture_output=True,
        text=True,
    )
    try:
        installed = json.loads(probe.stdout) if probe.returncode == 0 else {}
    except ValueError:
        installed = {}
    if (
        installed.get("torch") != "2.6.0"
        or installed.get("vision") != "0.21.0"
        or device == "cuda"
        and not installed.get("cuda")
        or device == "cpu"
        and installed.get("cuda_build")
    ):
        subprocess.run(torch_command(python, device), check=True)
    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "-e",
            str(REPO) + "[analysis,reports,media]",
        ],
        check=True,
    )
    subprocess.run(
        [str(python), str(REPO / "tools/check_install.py"), "--analysis"], check=True
    )
    print(
        "\nFull setup completed. Start Film Room.cmd (Windows), or sh start-film-room.sh."
    )
    print(
        "No training or API key is required. Start with a short clip to verify this machine before a five-minute job."
    )


if __name__ == "__main__":
    main()

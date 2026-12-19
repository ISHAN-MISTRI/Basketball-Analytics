"""Create a repo-local environment. Default saved-demo mode needs no GPU."""

import argparse
from pathlib import Path
import subprocess
import sys
import venv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", action="store_true")
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(
            "Use Python 3.12: py -3.12 tools/setup_environment.py (Windows), or python3.12 tools/setup_environment.py"
        )
    repo = Path(__file__).resolve().parents[1]
    if args.analysis:
        subprocess.run(
            [sys.executable, str(repo / "tools/setup_full_analysis.py")], check=True
        )
        if not args.test:
            return
    environment = repo / ".venv"
    if not environment.exists():
        venv.EnvBuilder(with_pip=True).create(environment)
    python = environment / (
        "Scripts/python.exe" if sys.platform == "win32" else "bin/python"
    )
    extras = ["test"] if args.test else []
    target = str(repo) + ("[" + ",".join(extras) + "]" if extras else "")
    subprocess.run([str(python), "-m", "pip", "install", "-e", target], check=True)
    print("Ready. Run:", python, "-m basketball_ai --open-browser")


if __name__ == "__main__":
    main()

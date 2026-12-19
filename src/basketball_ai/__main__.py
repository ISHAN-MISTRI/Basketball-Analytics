"""Start Film Room without loading machine-learning libraries."""

import argparse
import os
from pathlib import Path
from .workspace import serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--demo-dir", type=Path)
    parser.add_argument(
        "--repo", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    if args.demo_dir:
        os.environ["BASKETBALL_DEMO_DIR"] = str(args.demo_dir.resolve())
    serve(args.repo, args.port, args.open_browser)


if __name__ == "__main__":
    main()

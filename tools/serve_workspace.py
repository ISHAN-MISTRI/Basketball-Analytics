"""Start the local upload-and-analysis web application."""

import argparse
from pathlib import Path
from basketball_ai.workspace import serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8780)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    serve(Path(__file__).resolve().parents[1], args.port, args.open_browser)

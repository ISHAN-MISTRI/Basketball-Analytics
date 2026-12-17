"""Export a single all-stat player CSV, retaining source/time-scope boundaries."""

import argparse
import json
from pathlib import Path
from basketball_ai.combined_boxscore import combined_boxscore_rows
from basketball_ai.workspace import read_json, write_rows
from basketball_ai.model import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["official", "roster", "control", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    rows, manifest = combined_boxscore_rows(
        read_json(args.official), read_json(args.roster), read_json(args.control)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(args.output / "All player stats - combined box score.csv", rows)
    manifest.update(
        player_rows=len(rows),
        input_sha256={
            key: sha256(getattr(args, key)) for key in ["official", "roster", "control"]
        },
    )
    (args.output / "combined_boxscore_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

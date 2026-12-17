"""Export actual non-shooting reference totals with full-game/clip separation."""

import argparse
import json
from pathlib import Path

from basketball_ai.model import sha256
from basketball_ai.reference_stats import additional_reference_rows, ADDITIONAL_METRICS
from basketball_ai.workspace import read_json, write_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["official", "roster", "provenance", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    players, teams, comparison = additional_reference_rows(
        read_json(args.official), read_json(args.roster), read_json(args.provenance)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    write_rows(
        args.output / "Official player additional stats - full game.csv", players
    )
    write_rows(args.output / "Official team additional stats - full game.csv", teams)
    write_rows(args.output / "Clip vs full-game non-shooting stats.csv", comparison)
    manifest = dict(
        metrics=ADDITIONAL_METRICS,
        player_rows=len(players),
        team_rows=len(teams),
        source="official_reference_transcription",
        reference_scope="full_game",
        automatic=False,
        clip_counts_verified=False,
        event_timestamps_available=False,
        input_sha256={
            key: sha256(getattr(args, key))
            for key in ["official", "roster", "provenance"]
        },
    )
    (args.output / "additional_stats_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

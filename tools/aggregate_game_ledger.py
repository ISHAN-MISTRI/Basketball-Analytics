"""Calculate all requested box-score fields from a sourced event ledger."""

import argparse, csv, json
from pathlib import Path
from basketball_ai.game_ledger import aggregate_game


def main():
    p = argparse.ArgumentParser()
    for k in ["roster", "ledger", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.ledger.read_text())
    result = aggregate_game(
        json.loads(a.roster.read_text()),
        d["events"],
        d["source"],
        d.get("complete_metrics", []),
        d.get("lineup_complete", False),
    )
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "ledger_results.json").write_text(json.dumps(result, indent=2))
    with (a.output / "Player event-ledger statistics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(result["players"][0]))
        w.writeheader()
        w.writerows(result["players"])
    print("Calculated player rows:", len(result["players"]))


if __name__ == "__main__":
    main()

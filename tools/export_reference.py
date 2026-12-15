"""Validate a manually captured official box score and export reference-only data."""

import argparse, csv, json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    rows = list(csv.DictReader(a.input.open()))
    players = {}
    roster = []
    for r in rows:
        pid = r["team"] + ":" + r["jersey"]
        s = {
            k: int(r[k])
            for k in [
                "PTS",
                "OREB",
                "DREB",
                "REB",
                "AST",
                "PF",
                "TO",
                "STL",
                "BLK",
                "+/-",
                "EFF",
            ]
        }
        for column, prefix in [
            ("FG", "FG"),
            ("2PT", "2P"),
            ("3PT", "3P"),
            ("FT", "FT"),
        ]:
            made, attempts = map(int, r[column].split("/"))
            assert 0 <= made <= attempts
            s[prefix + "M"] = made
            s[prefix + "A"] = attempts
            s[prefix + "%"] = 100 * made / attempts if attempts else None
        assert s["FGM"] == s["2PM"] + s["3PM"] and s["FGA"] == s["2PA"] + s["3PA"], pid
        assert (
            s["PTS"] == 2 * s["2PM"] + 3 * s["3PM"] + s["FTM"]
            and s["REB"] == s["OREB"] + s["DREB"]
        ), pid
        assert pid not in players
        players[pid] = s
        roster.append(
            {
                "player_id": pid,
                "team": r["team"],
                "jersey": r["jersey"],
                "name": r["name"],
                "position": r["position"],
            }
        )
    assert sum(v["PTS"] for k, v in players.items() if k.startswith("CAN:")) == 76
    assert sum(v["PTS"] for k, v in players.items() if k.startswith("FRA:")) == 97
    a.output.mkdir(parents=True, exist_ok=True)
    (a.output / "official_full_game.json").write_text(
        json.dumps(
            {
                "kind": "official_reference_transcription",
                "scope": "full_game",
                "players": players,
            },
            indent=2,
        )
    )
    (a.output / "roster.json").write_text(json.dumps(roster, indent=2))
    print(f"Validated {len(players)} reference player rows")


if __name__ == "__main__":
    main()

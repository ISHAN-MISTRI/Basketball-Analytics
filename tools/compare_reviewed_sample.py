"""Export reviewed shooting counts and an explicitly review-assisted comparison."""

import argparse, csv, json
from pathlib import Path
from basketball_ai.stats import aggregate_events

METRICS = [
    "PTS",
    "FGM",
    "FGA",
    "2PM",
    "2PA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "FG%",
    "2P%",
    "3P%",
    "FT%",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True)
    a = p.parse_args()
    review = json.loads((a.data / "verified/reviewed_shots.json").read_text())
    events = review["events"]
    roster = json.loads(a.roster.read_text())
    ref = json.loads(
        (a.data / "evaluation/official_excerpt_shot_ledger.json").read_text()
    )
    official = json.loads(a.official.read_text())["players"]
    observed = aggregate_events(events)["players"]
    reference = aggregate_events(ref)["players"]
    zero = dict.fromkeys(METRICS, 0)
    zero.update({key: None for key in ["FG%", "2P%", "3P%", "FT%"]})
    comparisons = []
    summary = []
    for p in roster:
        pid = p["player_id"]
        got = observed.get(pid, zero)
        expected = reference.get(pid, zero)
        for metric in METRICS:
            x, y = got[metric], expected[metric]
            difference = x - y if x is not None and y is not None else None
            comparisons.append(
                {
                    "team": p["team"],
                    "jersey": p["jersey"],
                    "name": p["name"],
                    "metric": metric,
                    "reviewed_sample": x,
                    "official_same_interval": y,
                    "difference": difference,
                    "result": "match" if x == y else "mismatch",
                    "method": "video_and_official_reference_assisted_review",
                    "autonomous_ai_accuracy": None,
                }
            )
        summary.append(
            {
                "team": p["team"],
                "jersey": p["jersey"],
                "name": p["name"],
                "PTS": got["PTS"],
                "FG": f'{got["FGM"]}/{got["FGA"]}',
                "2PT": f'{got["2PM"]}/{got["2PA"]}',
                "3PT": f'{got["3PM"]}/{got["3PA"]}',
                "FT": f'{got["FTM"]}/{got["FTA"]}',
                "FG%": got["FG%"],
                "2P%": got["2P%"],
                "3P%": got["3P%"],
                "FT%": got["FT%"],
                "official_same_interval_check": (
                    "MATCH"
                    if all(got[k] == expected[k] for k in METRICS)
                    else "MISMATCH"
                ),
                "full_game_official_PTS_context_only": official[pid]["PTS"],
                "scope": "Opening 362s, Q1 to approximately 05:30",
                "other_statistics": "pending",
                "method": "review/reference-assisted",
            }
        )
    out = a.data / "presentation_v3"
    out.mkdir(exist_ok=True)
    for name, rows in [
        ("France Canada - Player Shooting Stats.csv", summary),
        ("France Canada - Reviewed vs Official.csv", comparisons),
    ]:
        with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    assert (
        len(events) == 18
        and sum(e["shot_value"] > 1 for e in events) == 16
        and sum(e["shot_value"] == 1 for e in events) == 2
    )
    assert sum(row["PTS"] for row in observed.values()) == 19
    assert all(r["result"] == "match" for r in comparisons)
    claims = {
        "scope": review["scope"],
        "reviewed_events": len(events),
        "field_goal_attempts": 16,
        "free_throw_attempts": 2,
        "field_goals_made": sum(e["made"] and e["shot_value"] > 1 for e in events),
        "points": {
            t: sum(
                row["PTS"] for pid, row in observed.items() if pid.startswith(t + ":")
            )
            for t in ["CAN", "FRA"]
        },
        "players_with_attempts": len(observed),
        "player_rows": len(roster),
        "compared_shooting_fields": len(comparisons),
        "all_reviewed_shooting_fields_match_reference": True,
        "automatic_accuracy_claim": None,
        "review_note": "Same-interval agreement after film/reference-assisted review; not an independent AI accuracy benchmark. Full-game totals are context only. Non-shooting statistics remain pending.",
    }
    (out / "reviewed_comparison.json").write_text(json.dumps(claims, indent=2))
    print(json.dumps(claims, indent=2))


if __name__ == "__main__":
    main()

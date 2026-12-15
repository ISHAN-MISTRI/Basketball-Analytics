"""Compare frozen proposals with a separately captured same-interval reference.

Temporal proximity is a review aid, never a claim of event/identity accuracy.
No full-game AI box score exists in this baseline; missing predictions stay null.
"""

import argparse, csv, json
from pathlib import Path
from basketball_ai.stats import aggregate_events, compare_stats, COUNT_KEYS
from basketball_ai.scoreboard import validate_scoreboard

SHOT_METRICS = [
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


def clock_s(clock):
    m, s = map(int, clock.split(":"))
    return m * 60 + s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--scoreboard", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    observations = json.loads(a.scoreboard.read_text())
    validated = validate_scoreboard(observations)
    (a.output / "scoreboard_validated.json").write_text(json.dumps(validated, indent=2))
    candidates = json.loads((a.run / "action_candidates.json").read_text())
    refs = list(csv.DictReader((a.data / "q1_shot_reference.csv").open()))
    ledger = []
    coverage = []
    for i, r in enumerate(refs):
        possible = [v for v in validated if v["status"] == "temporally_supported"]
        anchor = min(
            possible, key=lambda v: abs(clock_s(v["clock"]) - clock_s(r["game_clock"]))
        )
        # Local game-time interpolation; free-throw clock freezes cannot locate distinct attempts.
        estimate = (
            anchor["video_time_s"] + clock_s(anchor["clock"]) - clock_s(r["game_clock"])
        )
        value = int(r["shot_value"])
        pid = r["team"] + ":" + r["jersey"]
        ledger.append(
            {
                "id": r["id"],
                "video_time_s": estimate,
                "game_clock": r["game_clock"],
                "quarter": 1,
                "player_id": pid,
                "type": "shot",
                "shot_value": value,
                "made": r["made"] == "true",
                "status": "accepted",
                "provenance": "official_Q1_reference_transcription",
                "video_time_status": "estimated from OCR; not independently frame-annotated",
            }
        )
        if value > 1:
            nearby = [
                c["id"] for c in candidates if abs(c["video_time_s"] - estimate) <= 4
            ]
            coverage.append(
                {
                    "reference_id": r["id"],
                    "player_id": pid,
                    "game_clock": r["game_clock"],
                    "estimated_clip_time_s": estimate,
                    "candidate_ids": nearby,
                    "temporal_candidate_present": bool(nearby),
                }
            )
    # A proposal cannot receive credit for two neighboring reference events.
    edges = sorted(
        (abs(c["video_time_s"] - r["estimated_clip_time_s"]), i, c["id"])
        for i, r in enumerate(coverage)
        for c in candidates
        if abs(c["video_time_s"] - r["estimated_clip_time_s"]) <= 4
    )
    used_refs = set()
    used_candidates = set()
    for row in coverage:
        row["assigned_candidate_id"] = None
        row["temporal_candidate_present"] = False
    for distance, i, cid in edges:
        if i not in used_refs and cid not in used_candidates:
            used_refs.add(i)
            used_candidates.add(cid)
            coverage[i]["assigned_candidate_id"] = cid
            coverage[i]["temporal_candidate_present"] = True
    (a.output / "official_excerpt_shot_ledger.json").write_text(
        json.dumps(ledger, indent=2)
    )
    aggregated = aggregate_events(ledger)["players"]
    reference = {pid: {k: r[k] for k in SHOT_METRICS} for pid, r in aggregated.items()}
    (a.output / "official_excerpt_shooting.json").write_text(
        json.dumps(
            {
                "scope": "Q1 10:00 through 05:30",
                "source": "official reference, not AI",
                "players": reference,
            },
            indent=2,
        )
    )
    rows = compare_stats({}, reference, "Q1_10:00_05:30", "Q1_10:00_05:30")
    with (a.output / "AI_vs_official_excerpt.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "player_id",
                "metric",
                "ai",
                "reference",
                "difference",
                "status",
            ],
        )
        w.writeheader()
        w.writerows(rows)
    official = json.loads((a.data / "official_full_game.json").read_text())["players"]
    full = compare_stats({}, official, "full_game", "full_game")
    with (a.output / "AI_vs_official_full_game.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "player_id",
                "metric",
                "ai",
                "reference",
                "difference",
                "status",
            ],
        )
        w.writeheader()
        w.writerows(full)
    summary = {
        "scope": "Opening 362 seconds; Q1 approximately 10:00 through 05:30",
        "official_shot_events": len(ledger),
        "official_field_goal_attempts": sum(e["shot_value"] > 1 for e in ledger),
        "official_field_goals_made": sum(
            e["shot_value"] > 1 and e["made"] for e in ledger
        ),
        "official_free_throw_attempts": sum(e["shot_value"] == 1 for e in ledger),
        "official_points": {
            team: sum(
                e["shot_value"] * e["made"]
                for e in ledger
                if e["player_id"].startswith(team + ":")
            )
            for team in ["CAN", "FRA"]
        },
        "raw_action_proposals": len(candidates),
        "FG_events_with_temporally_nearby_proposal": sum(
            r["temporal_candidate_present"] for r in coverage
        ),
        "temporal_tolerance_s": 4,
        "free_throw_temporal_evaluation": "excluded because game clock is frozen",
        "complete_AI_player_statistics": False,
        "statistical_accuracy": None,
        "warning": "Candidate proximity uses estimated video alignment. It does not verify shooter, true shot attempt, shot value or outcome. This is development-set diagnostic coverage, not held-out accuracy.",
    }
    supported = [r for r in validated if r["status"] == "temporally_supported"]
    summary["video_scoreboard_points"] = {
        team: supported[-1][team] - supported[0][team] for team in ["CAN", "FRA"]
    }
    summary["team_score_difference"] = {
        team: summary["video_scoreboard_points"][team]
        - summary["official_points"][team]
        for team in ["CAN", "FRA"]
    }
    audit = list(csv.DictReader((a.data / "scoreboard_manual_audit.csv").open()))
    bytime = {r["video_time_s"]: r for r in validated}
    good = [r for r in audit if r["scorable_complete_graphic"] == "true"]
    correct = sum(
        bytime[float(r["video_time_s"])]["status"] == "temporally_supported"
        and all(
            str(bytime[float(r["video_time_s"])][k]) == r[k]
            for k in ["CAN", "FRA", "clock"]
        )
        for r in good
    )
    summary["scoreboard_development_audit"] = {
        "inspected_observations": len(audit),
        "fully_visible_observations": len(good),
        "fully_visible_correct_and_supported": correct,
        "warning": "Small development sample, not a held-out accuracy estimate.",
    }
    (a.output / "temporal_candidate_coverage.json").write_text(
        json.dumps(coverage, indent=2)
    )
    (a.output / "evaluation_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

"""Complete reviewed shooting exports and an explicit independent AI comparison.

Reference values never enter predictions; full-game and clip scopes stay apart.
"""

import argparse
import csv
import json
from pathlib import Path

from basketball_ai.model import sha256
from basketball_ai.stats import aggregate_events, METRICS
from evaluate_automatic_shooting import evaluate


def main():
    p = argparse.ArgumentParser()
    for key in ["events", "predictions", "roster", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--official-full-game", type=Path)
    p.add_argument("--end", type=float, default=300)
    a = p.parse_args()
    before = sha256(a.predictions)
    predictions = json.loads(a.predictions.read_text())
    reference = [
        e
        for e in json.loads(a.events.read_text())["events"]
        if 0 <= e["video_time_s"] < a.end
    ]
    roster = json.loads(a.roster.read_text())
    people = {r["player_id"]: r for r in roster}
    for e in reference:
        if (
            e.get("automatic") is not False
            or e["status"] != "accepted"
            or e.get("player_id") not in people
            or e.get("shot_value") not in (1, 2, 3)
            or not isinstance(e.get("made"), bool)
        ):
            raise ValueError("Fully reviewed, sourced shooting events required")
    a.output.mkdir(parents=True, exist_ok=False)

    def write(name, rows):
        if not rows:
            return
        with (a.output / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    event_rows = []
    for e in reference:
        r = people[e["player_id"]]
        v = e["shot_value"]
        made = int(e["made"])
        event_rows.append(
            dict(
                event_id=e["id"],
                reference_id=e.get("reference_id"),
                name=r["name"],
                team=r["team"],
                jersey=r["jersey"],
                player_id=r["player_id"],
                video_time_s=e["video_time_s"],
                game_clock=e.get("game_clock_official"),
                period=e.get("quarter"),
                shot_value=v,
                made=e["made"],
                PTS=v * made,
                FGA=int(v != 1),
                FGM=int(v != 1) * made,
                **{
                    "2PA": int(v == 2),
                    "2PM": int(v == 2) * made,
                    "3PA": int(v == 3),
                    "3PM": int(v == 3) * made,
                    "FTA": int(v == 1),
                    "FTM": int(v == 1) * made,
                },
                source="reviewed_film_with_reference_assistance",
                automatic=False,
                evidence=e.get("evidence_sheet"),
                review_method=e.get("review_method"),
                scope=f"Video [0,{a.end:g}) seconds",
            )
        )
    write("Complete reviewed shot events.csv", event_rows)
    counts = aggregate_events(reference)["players"]
    shooting = {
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
    }
    rows = []
    for r in roster:
        values = counts.get(r["player_id"], {})
        rows.append(
            {
                **r,
                **{
                    k: values.get(k, None if "%" in k else 0) if k in shooting else None
                    for k in METRICS
                },
                "DRIBBLES": None,
                "SUBSTITUTIONS": None,
                "scope": f"Video [0,{a.end:g}) seconds",
                "source": "reviewed_film_with_reference_assistance",
                "coverage": "All retained shooting events; non-shooting metrics not reviewed",
            }
        )
    write("Complete reviewed shooting box score.csv", rows)
    predicted = [e for e in predictions["events"] if 0 <= e["video_time_s"] < a.end]
    errors, summary = evaluate(predicted, reference)
    by_time = {e["video_time_s"]: e for e in reference}
    reconciled = []
    for error in errors:
        if error["reference_video_time_s"] is None:
            continue
        e = by_time[error["reference_video_time_s"]]
        name = people.get(error["AI_player_id"], {}).get("name")
        reconciled.append(
            dict(
                reference_event_id=e["id"],
                reference_name=people[e["player_id"]]["name"],
                reference_jersey=people[e["player_id"]]["jersey"],
                AI_name=name,
                **error,
                source="comparison_of_frozen_AI_predictions_with_reviewed_reference",
            )
        )
    write(
        "Every reviewed shot vs AI.csv",
        sorted(reconciled, key=lambda r: r["reference_video_time_s"]),
    )
    write(
        "Unmatched AI shot proposals.csv",
        [e for e in errors if e["reference_video_time_s"] is None],
    )
    if a.official_full_game:
        official = json.loads(a.official_full_game.read_text())
        if official.get("scope") != "full_game":
            raise ValueError("Full-game scope required")
        write(
            "Official full-game box score - reference.csv",
            [
                {
                    **r,
                    **{
                        k: official["players"].get(r["player_id"], {}).get(k)
                        for k in METRICS
                    },
                    "scope": "Full game, not the five-minute clip",
                    "source": "official_reference_transcription",
                }
                for r in roster
            ],
        )
    manifest = dict(
        reviewed_shot_events=len(reference),
        automatic_shot_proposals=len(predicted),
        scope_seconds=a.end,
        shooting_complete_for_retained_reference=True,
        non_shooting_clip_stats_complete=False,
        prediction_sha256=before,
        input_sha256={
            k: sha256(getattr(a, k))
            for k in ["events", "predictions", "roster"]
            + (["official_full_game"] if a.official_full_game else [])
        },
        summary=summary,
    )
    assert sha256(a.predictions) == before
    (a.output / "review_export_manifest.json").write_text(
        json.dumps(manifest, indent=2)
    )
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ["input_sha256", "summary"]},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

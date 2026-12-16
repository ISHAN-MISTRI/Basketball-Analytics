"""Compile a bounded demo with immutable AI predictions and a review workflow."""

import argparse, csv, hashlib, json, shutil
from pathlib import Path
from basketball_ai.automatic_shooting import aggregate_predictions
from basketball_ai.stats import aggregate_events
from evaluate_automatic_shooting import evaluate


def main():
    p = argparse.ArgumentParser()
    for k in ["shots", "control", "reference", "roster", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--end", type=float, default=300)
    p.add_argument("--candidates", type=Path)
    a = p.parse_args()
    shots = json.loads(a.shots.read_text())
    control = json.loads(a.control.read_text())
    reference = json.loads(a.reference.read_text())
    roster = json.loads(a.roster.read_text())
    if not 240 <= a.end <= 300:
        raise ValueError("Demo scope must be four to five minutes")
    a.output.mkdir(parents=True, exist_ok=False)
    cut = lambda es: [e for e in es if 0 <= e["video_time_s"] < a.end]
    se = cut(shots["events"])
    de = cut(control["events"])
    re = cut(reference["events"])
    proposed = []
    candidates = (
        cut(json.loads(a.candidates.read_text())["events"]) if a.candidates else []
    )
    for e in se + de + candidates:
        proposed.append(
            {
                k: e.get(k)
                for k in [
                    "id",
                    "type",
                    "video_time_s",
                    "player_id",
                    "team",
                    "made",
                    "shot_value",
                    "status",
                    "game_clock_video",
                ]
            }
        )

    def csvout(name, rows, fields=None):
        with (a.output / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    csvout(
        "AI shooting - five minute clip.csv",
        list(aggregate_predictions(se, roster).values()),
    )
    reviewed = aggregate_events(re)["players"]
    fields = [
        "player_id",
        "team",
        "jersey",
        "name",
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
        "source",
    ]
    csvout(
        "Reviewed shooting - five minute clip.csv",
        [
            {
                **{k: r[k] for k in fields[:4]},
                **{k: reviewed.get(r["player_id"], {}).get(k) for k in fields[4:-1]},
                "source": "reviewed_reference_assisted_shot_ledger",
            }
            for r in roster
        ],
        fields,
    )
    csvout(
        "Event review queue.csv",
        [{**e, "reviewer": "", "review_decision": "unreviewed"} for e in proposed],
    )
    state = {
        "scope": {"start_s": 0, "end_s": a.end, "kind": "half_open_clip"},
        "roster": roster,
        "proposals": proposed,
        "reference_shot_count": len(re),
        "all_stat_types": [
            "shot",
            "OREB",
            "DREB",
            "AST",
            "TO",
            "STL",
            "BLK",
            "PF",
            "DRIBBLE",
            "LINEUP",
            "SUB",
        ],
        "reviewed_events": [],
        "notes": {},
    }
    (a.output / "demo_state.json").write_text(json.dumps(state, indent=2))
    (a.output / "reference_events.json").write_text(
        json.dumps({"events": re}, indent=2)
    )
    manifest = {
        "scope": state["scope"],
        "AI_shot_proposals": len(se),
        "reviewed_reference_attempts": len(re),
        "detected_dribbles": sum(e["status"] == "detected" for e in de),
        "automatically_attributed_dribbles": sum(
            e["status"] == "detected" and bool(e["player_id"]) for e in de
        ),
        "non_shooting_review_candidates": len(candidates),
        "all_stats_validated": False,
        "original_video_modified": False,
        "input_sha256": {
            k: hashlib.sha256(getattr(a, k).read_bytes()).hexdigest()
            for k in ["shots", "control", "reference", "roster"]
        },
    }
    errors, summary = evaluate(se, re)
    summary["scope"] = state["scope"]
    summary["prediction_sha256"] = manifest["input_sha256"]["shots"]
    summary["reference_kind"] = (
        "Previously reviewed, reference-assisted excerpt ledger; development comparison"
    )
    csvout("Shot detection errors - five minute clip.csv", errors)
    (a.output / "evaluation.json").write_text(
        json.dumps({"summary": summary, "events": errors}, indent=2)
    )
    (a.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    shutil.copyfile(
        Path(__file__).resolve().parents[1] / "assets" / "clip_review.html",
        a.output / "index.html",
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

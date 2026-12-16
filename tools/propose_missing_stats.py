"""Export evidence-linked review candidates without filling unsupported totals."""

import argparse, csv, hashlib, json
from pathlib import Path
from basketball_ai.event_candidates import missing_stat_candidates, block_candidates


def main():
    p = argparse.ArgumentParser()
    for k in ["shots", "control", "ball", "roster", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--tracks", type=Path)
    p.add_argument("--detections", type=Path)
    p.add_argument("--shot-ball", type=Path)
    a = p.parse_args()
    if sum(bool(x) for x in [a.tracks, a.detections, a.shot_ball]) not in (0, 3):
        raise ValueError(
            "Block proposals require tracks, detections and shot-ball together"
        )
    s = json.loads(a.shots.read_text())
    c = json.loads(a.control.read_text())
    b = json.loads(a.ball.read_text())
    assert (
        s["reads_official_statistics"] is False and c["reads_reviewed_events"] is False
    )
    names = {r["player_id"]: r["name"] for r in json.loads(a.roster.read_text())}
    rows = missing_stat_candidates(s["events"], c["frames"], b["frames"])
    if a.tracks and a.detections and a.shot_ball:
        tracks = json.loads(a.tracks.read_text())
        assert tracks["identity_evidence"] == "raw-ocr"
        rows += block_candidates(
            s["events"],
            tracks["frames"],
            [json.loads(l) for l in a.detections.open()],
            json.loads(a.shot_ball.read_text())["frames"],
        )
    for row in rows:
        row["name"] = names.get(row["player_id"])
    a.output.mkdir(parents=True, exist_ok=False)
    fields = [
        "id",
        "type",
        "video_time_s",
        "player_id",
        "name",
        "team",
        "track_id",
        "status",
        "automatic_candidate",
        "counted_in_box_score",
        "evidence",
        "shot_id",
        "related_track_id",
    ]
    with (a.output / "Missing stats - review candidates.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    readiness = [
        {
            "stat": stat,
            "logic": (
                "Candidate proposal rules implemented"
                if stat in ["OREB", "DREB", "AST", "TO", "STL", "BLK"]
                else (
                    "Derived from validated rebound ledger"
                    if stat == "REB"
                    else "Not implemented"
                )
            ),
            "validated_automatic_totals": False,
            "reason": (
                "Requires independent event/identity validation"
                if stat in ["OREB", "DREB", "AST", "TO", "STL", "REB", "BLK"]
                else "Dedicated shot-deflection evidence, official signal or complete lineup evidence required"
            ),
        }
        for stat in [
            "OREB",
            "DREB",
            "REB",
            "AST",
            "TO",
            "STL",
            "BLK",
            "PF",
            "SUBSTITUTIONS",
            "+/-",
        ]
    ]
    with (a.output / "Missing stats - readiness.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        w = csv.DictWriter(f, fieldnames=list(readiness[0]))
        w.writeheader()
        w.writerows(readiness)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    (a.output / "candidate_events.json").write_text(
        json.dumps(
            {
                "events": rows,
                "counts_published": False,
                "reads_official_statistics": False,
                "input_sha256": {
                    k: sha(getattr(a, k))
                    for k in ["shots", "control", "ball", "roster"]
                    + (["tracks", "detections", "shot_ball"] if a.tracks else [])
                },
            },
            indent=2,
        )
    )
    print(json.dumps({"review_candidates": len(rows), "published_stat_counts": False}))


if __name__ == "__main__":
    main()

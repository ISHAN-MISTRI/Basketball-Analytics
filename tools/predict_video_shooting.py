"""Freeze video-only predictions before running the separate reference evaluator."""

import argparse, hashlib, json, csv
from pathlib import Path
from basketball_ai.automatic_shooting import predict_shooting
from basketball_ai.scoreboard import validate_scoreboard
from basketball_ai.shot_episodes import split_releases


def main():
    p = argparse.ArgumentParser()
    for name in [
        "detections",
        "tracks",
        "ball",
        "scoreboard",
        "court",
        "proposals",
        "roster",
        "output",
    ]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--causal-release", action="store_true")
    p.add_argument("--temporal-evidence", action="store_true")
    p.add_argument("--track-consensus", action="store_true")
    p.add_argument("--event-ownership", action="store_true")
    p.add_argument("--split-releases", action="store_true")
    p.add_argument("--prefer-later-release", action="store_true")
    p.add_argument("--control", type=Path)
    a = p.parse_args()
    inputs = {
        k: getattr(a, k)
        for k in [
            "detections",
            "tracks",
            "ball",
            "scoreboard",
            "court",
            "proposals",
            "roster",
        ]
    }
    if a.control:
        inputs["control"] = a.control
    forbidden = ("official", "verified", "reviewed_shots", "identity_intervals")
    if any(
        any(word in str(path).lower() for word in forbidden) for path in inputs.values()
    ):
        raise ValueError("Official/reviewed files cannot be prediction inputs")
    load = lambda key: json.loads(inputs[key].read_text())
    tracks = load("tracks")
    if tracks.get("identity_evidence") != "raw-ocr":
        raise ValueError("Tracking must be regenerated with raw-ocr evidence")
    roster = load("roster")
    allowed = {"player_id", "team", "jersey", "name"}
    if any(set(row) - allowed for row in roster):
        raise ValueError("Roster must contain identity metadata only")
    proposals = load("proposals")
    if proposals["reads_official_statistics"] or proposals["reads_reviewed_events"]:
        raise ValueError("Proposal provenance is not video-only")
    if a.split_releases:
        proposals = split_releases(proposals, validate_scoreboard(load("scoreboard")))
    control = load("control") if a.control else None
    if control and (
        control.get("automatic") is not True
        or any(
            control.get(k) is not False
            for k in [
                "reads_official_statistics",
                "reads_reviewed_events",
                "reads_reviewed_identities",
            ]
        )
    ):
        raise ValueError("Video-derived control required")
    result = predict_shooting(
        list(map(json.loads, inputs["detections"].open())),
        tracks,
        tracks["identity_observations"],
        load("ball")["frames"],
        validate_scoreboard(load("scoreboard")),
        load("court")["frames"],
        proposals,
        roster,
        causal_release=a.causal_release,
        temporal_evidence=a.temporal_evidence,
        track_consensus=a.track_consensus,
        event_ownership=a.event_ownership,
        prefer_later_release=a.prefer_later_release,
        control=control,
    )
    result["input_manifest"] = {
        k: {"file": v.name, "sha256": hashlib.sha256(v.read_bytes()).hexdigest()}
        for k, v in inputs.items()
    }
    if a.split_releases:
        result["release_split_count"] = proposals["release_split_count"]
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output / "predictions.json"
    if target.exists():
        raise FileExistsError("Preserve frozen predictions; choose a new run directory")
    target.write_text(json.dumps(result, indent=2))
    with (a.output / "AI Player Shooting Stats.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as f:
        rows = list(result["player_counts"].values())
        w = csv.DictWriter(
            f,
            fieldnames=(
                list(rows[0])
                if rows
                else ["player_id", "team", "jersey", "name", "detected_attempts"]
            ),
        )
        w.writeheader()
        w.writerows(rows)
    summary = {
        "predictions": len(result["events"]),
        "rejected": len(result["rejected"]),
        "identified_events": sum(bool(e["player_id"]) for e in result["events"]),
        "resolved_outcomes": sum(e["made"] is not None for e in result["events"]),
        "fully_resolved_events": sum(
            bool(e["player_id"])
            and e["made"] is not None
            and e["shot_value"] in (1, 2, 3)
            for e in result["events"]
        ),
        "prediction_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    (a.output / "prediction_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

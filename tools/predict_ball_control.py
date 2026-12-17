"""Frozen video-only possession and dribble estimates, without reference inputs."""

import argparse, csv, json, hashlib
from collections import defaultdict
from pathlib import Path
from basketball_ai.ball_control import (
    sample_players,
    control_candidates,
    infer_possession,
    detect_dribbles,
    finalize_control,
    bridge_observed_control,
    stabilize_uniform_teams,
)
from basketball_ai.scoreboard import validate_scoreboard
from basketball_ai.temporal_evidence import tracked_identity


def main():
    p = argparse.ArgumentParser()
    for k in ["tracks", "ball", "scoreboard", "roster", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--temporal-control", action="store_true")
    p.add_argument("--track-consensus", action="store_true")
    a = p.parse_args()
    paths = {k: getattr(a, k) for k in ["tracks", "ball", "scoreboard", "roster"]}
    if any(
        any(w in str(v).lower() for w in ["official", "verified", "reviewed_shots"])
        for v in paths.values()
    ):
        raise ValueError("Official or reviewed files cannot be prediction inputs")
    tracks = json.loads(a.tracks.read_text())
    ball = json.loads(a.ball.read_text())
    roster = json.loads(a.roster.read_text())
    if (
        tracks.get("identity_evidence") != "raw-ocr"
        or ball["reads_official_statistics"]
    ):
        raise ValueError("Video-only provenance required")
    if any(set(r) - {"player_id", "team", "name", "jersey"} for r in roster):
        raise ValueError("Identity-only roster required")
    frames = tracks["frames"]
    times = [f["t"] for f in frames]
    samples = []
    for b in ball["frames"]:
        f = sample_players(frames, times, b["t"])
        f["ball"] = b
        uniform = {u["track_id"]: u["team"] for u in b.get("uniform_observations", [])}
        for person in f["players"]:
            if person["track_id"] in uniform:
                person["team"] = uniform[person["track_id"]]
        f["contacts"] = control_candidates(f, b, b["handler_boxes"])
        samples.append(f)
    if a.temporal_control:
        stabilize_uniform_teams(samples)
        for f in samples:
            f["contacts"] = control_candidates(f, f["ball"], f["ball"]["handler_boxes"])
    scoreboard = validate_scoreboard(json.loads(a.scoreboard.read_text()))
    obs = tracks["identity_observations"]
    states = infer_possession(samples, scoreboard, obs)
    if a.temporal_control:
        bridge_observed_control(samples, states)
    events = detect_dribbles(samples, scoreboard, obs)
    if a.track_consensus:
        by_track = defaultdict(list)
        for row in obs:
            by_track[row["track_id"]].append(row)
        for row in states + events:
            if row.get("player_id") or not row.get("track_id"):
                continue
            t = row.get("video_time_s", row.get("t"))
            ident = tracked_identity(
                by_track, frames, row["track_id"], t, row.get("team")
            )
            if ident:
                row["player_id"] = ident["player_id"]
                row["identity_evidence"] = ident
    result = finalize_control(samples, states, events, roster)
    if a.temporal_control:
        result["temporal_control"] = (
            "Same-scene torso colour consensus and observed-ball controller contact bridges; no missing ball coordinates filled"
        )
    result["input_manifest"] = {
        k: {"file": v.name, "sha256": hashlib.sha256(v.read_bytes()).hexdigest()}
        for k, v in paths.items()
    }
    result["sample_fps"] = ball["sample_fps"]
    end_s = round(ball["frames"][-1]["t"] + 1 / ball["sample_fps"], 5)
    result["scope"] = {"clip_start_s": 0, "clip_end_s": end_s, "quarter": 1}
    result["visible_track_identity_gate"] = a.track_consensus
    result["summary"]["unidentified_detected_dribbles"] = sum(
        e["status"] == "detected" and not e["player_id"] for e in events
    )
    result["summary"]["unidentified_possible_dribbles"] = sum(
        e["status"] == "possible" and not e["player_id"] for e in events
    )
    a.output.mkdir(parents=True, exist_ok=True)
    target = a.output / "possession_dribbles.json"
    if target.exists():
        raise FileExistsError("Keep predictions frozen; choose a new output directory")
    target.write_text(json.dumps(result, indent=2))

    def write_csv(name, rows):
        if not rows:
            return
        with (a.output / name).open("w", newline="", encoding="utf-8-sig") as f:
            fields = list(dict.fromkeys(key for row in rows for key in row))
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(
                {
                    k: json.dumps(v) if isinstance(v, (dict, list)) else v
                    for k, v in row.items()
                }
                for row in rows
            )

    event_rows = [
        {**e, "uncertainty_reasons": "; ".join(e["uncertainty_reasons"])}
        for e in events
    ]
    write_csv("AI Dribble Events.csv", event_rows)
    write_csv("AI Player Dribble Counts.csv", result["player_dribbles"])
    intervals = []
    for i, s in enumerate(states):
        end = states[i + 1]["t"] if i + 1 < len(states) else end_s
        included = (
            s["mode"] == "wide"
            and s["clock_state"] == "running_clock"
            and s["status"] in ("supported", "trajectory_supported")
            and s["team"] in result["summary"]["control_time_s"]
        )
        key = (
            s["scene"],
            s["team"],
            s["player_id"],
            s["track_id"],
            s["status"],
            s["clock_state"],
            included,
        )
        if intervals and intervals[-1]["key"] == key:
            intervals[-1]["end_s"] = end
        else:
            intervals.append(
                {
                    "key": key,
                    "start_s": s["t"],
                    "end_s": end,
                    "scene": s["scene"],
                    "team": s["team"],
                    "player_id": s["player_id"],
                    "track_id": s["track_id"],
                    "status": s["status"],
                    "clock_state": s["clock_state"],
                    "included_in_control_time": included,
                }
            )
    for r in intervals:
        r.pop("key")
        r["duration_s"] = round(r["end_s"] - r["start_s"], 4)
    write_csv("AI Possession Intervals.csv", intervals)
    (a.output / "control_summary.json").write_text(
        json.dumps(result["summary"], indent=2)
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()

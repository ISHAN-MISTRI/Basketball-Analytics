"""Relink raw neural number crops to automatic tracks by unique torso overlap.

Old display track IDs, reviewed intervals and statistical reference are not used.
"""

import argparse, bisect, hashlib, json
from pathlib import Path
from basketball_ai.ball_control import sample_players
from basketball_ai.jersey_labels import label_intervals, unique_number_owner


def main():
    p = argparse.ArgumentParser()
    for k in ["tracks", "raw-ocr", "ball", "roster", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.tracks.read_text())
    raw = json.loads(a.raw_ocr.read_text())
    ball = json.loads(a.ball.read_text())
    assert (
        d["identity_evidence"] == "raw-ocr"
        and raw.get("manual_new_identities") is False
        and raw.get("display_only") is True
    )
    frames = d["frames"]
    times = [f["t"] for f in frames]
    bt = [f["t"] for f in ball["frames"]]
    roster = {
        (r["team"], str(r["jersey"])): r for r in json.loads(a.roster.read_text())
    }
    candidates = []
    for r in raw["observations"]:
        if r["confidence"] < 0.85:
            continue
        entry = roster.get((r["team"], str(r["jersey"])))
        if not entry:
            continue
        t = r["t"]
        f = sample_players(frames, times, t)
        if f["mode"] != "wide":
            continue
        b = r["number_box"]
        cx = (b[0] + b[2]) / 2
        cy = (b[1] + b[3]) / 2
        uniforms = {
            q["track_id"]: q["team"]
            for q in ball["frames"][max(0, bisect.bisect_right(bt, t) - 1)].get(
                "uniform_observations", []
            )
        }
        owner = unique_number_owner(f, b, r["team"], uniforms)
        if owner is None:
            continue
        candidates.append(
            {
                "t": t,
                "track_id": owner["track_id"],
                "player_id": entry["player_id"],
                "confidence": r["confidence"],
                "number_box": b,
            }
        )
    intervals = label_intervals(candidates)
    accepted = []
    for row in candidates:
        if any(
            q["track_id"] == row["track_id"]
            and q["player_id"] == row["player_id"]
            and q["start_s"] <= row["t"] < q["end_s"]
            for q in intervals
        ):
            accepted.append(
                {
                    "video_time_s": row["t"],
                    "track_id": row["track_id"],
                    "player_id": row["player_id"],
                    "jersey": row["player_id"].split(":")[1],
                    "ocr_confidence": row["confidence"],
                    "source": "neural_number_crop_uniquely_relinked_to_automatic_torso",
                    "status": "automatic_hypothesis",
                }
            )
    existing = d["identity_observations"]
    seen = {
        (r["track_id"], r["player_id"], round(r["video_time_s"], 3)) for r in existing
    }
    for r in accepted:
        key = (r["track_id"], r["player_id"], round(r["video_time_s"], 3))
        if key not in seen:
            existing.append(r)
            seen.add(key)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    d["relinked_jersey_evidence"] = {
        "candidate_readings": len(candidates),
        "consensus_readings": len(accepted),
        "consensus_intervals": len(intervals),
        "uses_reviewed_identities": False,
        "uses_official_statistics": False,
        "input_sha256": {
            k: sha(getattr(a, k)) for k in ["tracks", "raw_ocr", "ball", "roster"]
        },
    }
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(d))
    print(json.dumps(d["relinked_jersey_evidence"]))


if __name__ == "__main__":
    main()

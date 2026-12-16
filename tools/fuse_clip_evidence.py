"""Fuse bounded raw observations for analysis without touching presentation files."""

import argparse
import bisect
import json
from collections import Counter
from pathlib import Path

from basketball_ai.model import sha256
from basketball_ai.temporal_evidence import (
    recover_neural_gaps,
    recover_airborne_tracklets,
)
from prepare_shot_observations import choose_ball


def main():
    parser = argparse.ArgumentParser()
    for key in [
        "tracks",
        "old-ball",
        "dense-ball",
        "dense-detections",
        "roi",
        "base-detections",
        "output",
    ]:
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    tracks = json.loads(a.tracks.read_text())
    if tracks.get("identity_evidence") != "raw-ocr":
        raise ValueError("Raw automatic identities required")
    dense = json.loads(a.dense_ball.read_text())
    raw = [json.loads(line) for line in a.dense_detections.open()]
    roi = [json.loads(line) for line in a.roi.open()]
    if len(raw) != len(roi) or len(raw) != len(dense["frames"]):
        raise ValueError("Dense cadence mismatch")
    for r, e in zip(raw, roi):
        if r["video_time_s"] != e["video_time_s"]:
            raise ValueError("ROI time mismatch")
        r["entities"].extend(e["entities"])
    old_dense = dense["frames"]
    airborne = recover_airborne_tracklets(raw, old_dense, tracks["frames"])
    dense["frames"] = recover_neural_gaps(raw, airborne)
    recovered = sum(
        a.get("point") is None and b.get("point") is not None
        for a, b in zip(old_dense, dense["frames"])
    )
    old = json.loads(a.old_ball.read_text())["frames"]
    base = [json.loads(line) for line in a.base_detections.open()]
    if len(tracks["frames"]) != len(old) or len(base) != len(old):
        raise ValueError("Shot cadence mismatch")
    a.output.mkdir(parents=True, exist_ok=False)
    times = [b["t"] for b in dense["frames"]]
    balls = []
    with (a.output / "detections.jsonl").open("w") as out:
        for i, frame in enumerate(tracks["frames"]):
            t = frame["t"]
            j = bisect.bisect_left(times, t)
            j = min(
                range(max(0, j - 1), min(len(times), j + 2)),
                key=lambda k: abs(times[k] - t),
            )
            b = dense["frames"][j]
            balls.append(choose_ball(old[i], b, t, frame["scene"], frame["mode"]))
            # Repeated torso colour observations can correct one noisy box team.
            votes = {}
            for near in dense["frames"][max(0, j - 6) : j + 7]:
                if near["scene"] != frame["scene"]:
                    continue
                for u in near.get("uniform_observations", []):
                    if u["team"]:
                        votes.setdefault(u["track_id"], Counter())[u["team"]] += 1
            for person in frame["players"]:
                v = votes.get(person["track_id"])
                if v:
                    team, n = v.most_common(1)[0]
                    if n >= 3 and n / sum(v.values()) >= 0.85:
                        person["team"] = team
            if abs(raw[j]["video_time_s"] - t) > 0.04:
                raise ValueError("Dense observation time is too far away")
            additions = [
                {**e, "observation_time_s": raw[j]["video_time_s"]}
                for e in raw[j]["entities"]
                if e["class_id"] in (0, 1)
            ]
            out.write(
                json.dumps({**base[i], "entities": base[i]["entities"] + additions})
                + "\n"
            )
    meta = {
        "airborne_observations_recovered": sum(
            a.get("point") is None and b.get("point") is not None
            for a, b in zip(old_dense, airborne)
        ),
        "neural_gaps_recovered": recovered,
        "dense_status_counts": dict(Counter(b["status"] for b in dense["frames"])),
        "shot_status_counts": dict(Counter(b["status"] for b in balls)),
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
        "input_sha256": {
            k: sha256(getattr(a, k))
            for k in [
                "tracks",
                "old_ball",
                "dense_ball",
                "dense_detections",
                "roi",
                "base_detections",
            ]
        },
    }
    dense["temporal_recovery"] = meta
    (a.output / "ball_dense.json").write_text(json.dumps(dense))
    (a.output / "tracks.json").write_text(json.dumps(tracks))
    (a.output / "ball.json").write_text(json.dumps({"frames": balls, **meta}))
    (a.output / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

"""Align denser video observations with the existing six-FPS shot pipeline."""

import argparse, bisect, hashlib, json
from collections import Counter
from pathlib import Path
import numpy as np


def choose_ball(legacy, dense, t, scene, mode):
    if mode != "wide":
        return {
            "t": t,
            "scene": scene,
            "point": None,
            "status": "unknown",
            "source": "closeup_excluded",
        }
    usable = (
        dense
        and dense["scene"] == scene
        and abs(dense["t"] - t) <= 0.04
        and dense.get("point") is not None
        and dense["status"] in ("detected", "image_tracked")
    )
    observed = legacy.get("point") is not None and legacy["status"] in (
        "detected",
        "image_tracked",
    )
    pick = legacy
    if usable and (
        not observed
        or legacy["status"] == "image_tracked"
        and dense["status"] == "detected"
    ):
        pick = dense
    elif (
        usable
        and observed
        and dense["status"] == "detected"
        and legacy["status"] == "detected"
    ):
        if (
            np.linalg.norm(np.array(dense["point"]) - legacy["point"]) < 60
            and (dense.get("confidence") or 0) > (legacy.get("confidence") or 0) + 0.1
        ):
            pick = dense
    support = pick.get("temporal_support_frames")
    if (
        usable
        and dense.get("temporal_support_frames")
        and pick.get("point") is not None
        and np.linalg.norm(np.array(pick["point"]) - dense["point"]) < 30
    ):
        support = dense["temporal_support_frames"]
    return {
        "t": t,
        "scene": scene,
        "point": pick.get("point"),
        "status": pick["status"],
        "source": pick.get("source"),
        "confidence": pick.get("confidence"),
        "observation_time_s": pick.get("t", t),
        "temporal_support_frames": support,
        "selected_from": "dense_15fps" if pick is dense else "legacy_6fps",
    }


def main():
    p = argparse.ArgumentParser()
    for k in [
        "tracks",
        "legacy-ball",
        "dense-ball",
        "dense-detections",
        "base-detections",
        "rim-detections",
        "output",
    ]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    d = json.loads(a.tracks.read_text())
    assert d["identity_evidence"] == "raw-ocr"
    old = json.loads(a.legacy_ball.read_text())["frames"]
    dense = json.loads(a.dense_ball.read_text())["frames"]
    times = [f["t"] for f in dense]
    raw = [json.loads(l) for l in a.dense_detections.open()]
    base = [json.loads(l) for l in a.base_detections.open()]
    rim = [json.loads(l) for l in a.rim_detections.open()]
    assert len(d["frames"]) == len(old) == len(base) == len(rim)
    assert len(raw) == len(dense)
    a.output.mkdir(parents=True, exist_ok=False)
    balls = []
    with (a.output / "detections.jsonl").open("w") as stream:
        for i, f in enumerate(d["frames"]):
            t = f["t"]
            if (
                abs(base[i]["video_time_s"] - t) > 0.001
                or abs(rim[i]["video_time_s"] - t) > 0.001
            ):
                raise ValueError("Mismatched source-frame cadence")
            j = bisect.bisect_left(times, t)
            j = min(
                range(max(0, j - 1), min(len(times), j + 2)),
                key=lambda x: abs(times[x] - t),
            )
            b = dense[j]
            balls.append(choose_ball(old[i], b, t, f["scene"], f["mode"]))
            if b["scene"] == f["scene"] and abs(b["t"] - t) <= 0.04:
                uniform = {
                    v["track_id"]: v["team"] for v in b.get("uniform_observations", [])
                }
                for person in f["players"]:
                    if uniform.get(person["track_id"]) is not None:
                        person["team"] = uniform[person["track_id"]]
            entities = list(base[i]["entities"]) + list(rim[i]["entities"])
            if abs(raw[j]["video_time_s"] - t) <= 0.04:
                entities += [
                    {
                        **e,
                        "source": "dense_neural_near_frame",
                        "observation_time_s": raw[j]["video_time_s"],
                    }
                    for e in raw[j]["entities"]
                    if e["class_id"] in (0, 1)
                ]
            stream.write(json.dumps({**base[i], "entities": entities}) + "\n")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta = {
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
        "coordinate_interpolation": False,
        "maximum_dense_time_offset_s": 0.04,
        "ball_status_counts": dict(Counter(b["status"] for b in balls)),
        "input_sha256": {
            k: sha(getattr(a, k))
            for k in [
                "tracks",
                "legacy_ball",
                "dense_ball",
                "dense_detections",
                "base_detections",
                "rim_detections",
            ]
        },
    }
    d["shot_observation_alignment"] = meta
    (a.output / "tracks.json").write_text(json.dumps(d))
    (a.output / "ball.json").write_text(json.dumps({"frames": balls, **meta}))
    (a.output / "manifest.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

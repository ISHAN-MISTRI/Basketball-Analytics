"""Attach release cues from cached neural poses and newly measured ball points."""

import argparse, bisect, json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser()
    for k in ["tracks", "ball", "proposals", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    tracks = json.loads(a.tracks.read_text())
    proposals = json.loads(a.proposals.read_text())
    if (
        tracks.get("identity_evidence") != "raw-ocr"
        or proposals.get("reads_official_statistics") is not False
    ):
        raise ValueError("Automatic observations only")
    frames = tracks["frames"]
    balls = json.loads(a.ball.read_text())["frames"]
    if len(frames) != len(balls):
        raise ValueError("Cadence mismatch")
    cues = []
    for i, (f, b) in enumerate(zip(frames, balls)):
        if (
            f["mode"] != "wide"
            or b.get("point") is None
            or b["status"] not in ["detected", "image_tracked"]
        ):
            continue
        for person in f["players"]:
            kp = np.array(person.get("keypoints", []))
            if kp.shape != (17, 3):
                continue
            h = person["box"][3] - person["box"][1]
            shoulders = [kp[j, 1] for j in [5, 6] if kp[j, 2] > 0.35]
            if not shoulders:
                continue
            for wrist, elbow in [(9, 7), (10, 8)]:
                if kp[wrist, 2] < 0.35 or kp[elbow, 2] < 0.3:
                    continue
                distance = np.linalg.norm(np.array(b["point"]) - kp[wrist, :2]) / max(
                    h, 50
                )
                if (
                    distance > 0.28
                    or kp[wrist, 1] > np.mean(shoulders) + h * 0.08
                    or kp[wrist, 1] > kp[elbow, 1] + h * 0.05
                ):
                    continue
                launch = False
                for j in range(i + 1, min(len(frames), i + 5)):
                    if frames[j]["scene"] != f["scene"]:
                        break
                    after = balls[j]
                    if after.get("point") is None or after["status"] not in [
                        "detected",
                        "image_tracked",
                    ]:
                        continue
                    delta = np.array(after["point"]) - b["point"]
                    if delta[1] < -h * 0.12 and np.linalg.norm(delta) > h * 0.15:
                        launch = True
                if launch:
                    cues.append(
                        dict(
                            t=f["t"],
                            type="wrist_ball_release",
                            confidence=float(kp[wrist, 2]),
                            track_id=person["track_id"],
                            player_id=None,
                            point=b["point"],
                            wrist_distance_body_heights=float(distance),
                        )
                    )
                    break
    for cue in cues:
        options = [
            e
            for e in proposals["episodes"]
            if e["start_s"] - 3 <= cue["t"] <= e["end_s"] + 0.5
        ]
        if options:
            min(options, key=lambda e: abs(e["start_s"] - cue["t"]))["cues"].append(cue)
        else:
            proposals["episodes"].append(
                dict(
                    id=f"wrist-extra-{len(proposals['episodes'])}",
                    start_s=cue["t"],
                    end_s=cue["t"] + 2.5,
                    cues=[cue],
                )
            )
    proposals["refreshed_wrist_cues"] = len(cues)
    with a.output.open("x") as out:
        json.dump(proposals, out, indent=2)
    print(json.dumps({"wrist_cues": len(cues), "episodes": len(proposals["episodes"])}))


if __name__ == "__main__":
    main()

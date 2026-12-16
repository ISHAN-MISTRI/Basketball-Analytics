"""Local neural wrist/arm estimates for shooter association and release cues."""

import argparse, bisect, hashlib, json
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics import YOLO
from refine_sample import iou


def main():
    p = argparse.ArgumentParser()
    for k in [
        "video",
        "tracks",
        "ball",
        "proposals",
        "weights",
        "output",
        "output-proposals",
    ]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if not a.weights.exists():
        raise FileNotFoundError(a.weights)
    model = YOLO(str(a.weights))
    d = json.loads(a.tracks.read_text())
    frames = d["frames"]
    balls = json.loads(a.ball.read_text())["frames"]
    proposals = json.loads(a.proposals.read_text())
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    new = []
    linked = 0
    for i, f in enumerate(frames):
        target = round(f["t"] * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, img = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(f["t"])
        if f["mode"] == "closeup":
            continue
        r = model.predict(
            img, imgsz=1280, device=0, half=True, conf=0.3, iou=0.5, verbose=False
        )[0]
        for box, kps in zip(r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()):
            candidates = sorted(
                [(iou(box, np.array(p["box"])), j) for j, p in enumerate(f["players"])],
                reverse=True,
            )
            if (
                not candidates
                or candidates[0][0] < 0.45
                or (len(candidates) > 1 and candidates[0][0] - candidates[1][0] < 0.12)
            ):
                continue
            person = f["players"][candidates[0][1]]
            person["keypoints"] = kps.tolist()
            linked += 1
            point = balls[i].get("point")
            h = person["box"][3] - person["box"][1]
            if point is None or balls[i]["status"] not in ("detected", "image_tracked"):
                continue
            shoulders = [kps[j, 1] for j in [5, 6] if kps[j, 2] > 0.35]
            if not shoulders:
                continue
            shoulder = float(np.mean(shoulders))
            for wrist, elbow in [(9, 7), (10, 8)]:
                if kps[wrist, 2] < 0.35 or kps[elbow, 2] < 0.3:
                    continue
                dist = np.linalg.norm(np.array(point) - kps[wrist, :2]) / max(h, 50)
                if (
                    dist > 0.28
                    or kps[wrist, 1] > shoulder + h * 0.08
                    or kps[wrist, 1] > kps[elbow, 1] + h * 0.05
                ):
                    continue
                # Require the ball to move away/upward after the raised wrist.
                launches = []
                for ni in range(i + 1, min(len(frames), i + 5)):
                    nb = balls[ni]
                    if frames[ni]["scene"] != f["scene"]:
                        break
                    if nb.get("point") is not None and nb["status"] in (
                        "detected",
                        "image_tracked",
                    ):
                        delta = np.array(nb["point"]) - point
                        launches.append(
                            delta[1] < -h * 0.12 and np.linalg.norm(delta) > h * 0.15
                        )
                if not any(launches):
                    continue
                new.append(
                    {
                        "t": f["t"],
                        "type": "wrist_ball_release",
                        "confidence": float(kps[wrist, 2]),
                        "track_id": person["track_id"],
                        "player_id": None,
                        "point": list(point),
                        "wrist_distance_body_heights": float(dist),
                    }
                )
                break
        if i % 240 == 0:
            print(
                f"CUDA wrist pose {i}/{len(frames)}, {linked} linked poses, {len(new)} release cues",
                flush=True,
            )
    cap.release()
    d["pose_inference"] = {
        "model": a.weights.name,
        "sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        "input_size": 1280,
        "linked_poses": linked,
        "release_cues": len(new),
        "reads_official_statistics": False,
    }
    a.output.write_text(json.dumps(d))
    episodes = proposals["episodes"]
    for cue in new:
        overlapping = [
            e for e in episodes if e["start_s"] - 3 <= cue["t"] <= e["end_s"] + 0.5
        ]
        if overlapping:
            e = min(overlapping, key=lambda e: abs(e["start_s"] - cue["t"]))
            e["cues"].append(cue)
        else:
            episodes.append(
                {
                    "id": f"wrist-shot-{len(episodes)+1:03d}",
                    "start_s": cue["t"],
                    "end_s": cue["t"] + 0.3,
                    "cues": [cue],
                    "status": "pending_model_decision",
                    "player_id": None,
                    "made": None,
                    "shot_value": None,
                }
            )
    episodes.sort(key=lambda e: e["start_s"])
    proposals["pose_release_cues"] = new
    a.output_proposals.write_text(json.dumps(proposals, indent=2))
    print(json.dumps(d["pose_inference"]))


if __name__ == "__main__":
    main()

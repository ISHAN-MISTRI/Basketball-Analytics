"""Fuse global/basket detections and checked optical flow with short-gap abstention."""

import argparse, json
from pathlib import Path
import cv2, numpy as np


def brown(image, point):
    x, y = np.rint(point).astype(int)
    r = 8
    if x - r < 0 or y - r < 0 or x + r >= image.shape[1] or y + r >= image.shape[0]:
        return False
    crop = image[y - r : y + r + 1, x - r : x + r + 1]
    h = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return (
        np.mean(
            (h[:, :, 0] < 30)
            & (h[:, :, 1] > 75)
            & (h[:, :, 2] > 35)
            & (h[:, :, 2] < 248)
        )
        > 0.065
        and cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).std() > 12
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    raw = list(map(json.loads, (a.data / "baseline/detections.jsonl").open()))
    extra = list(
        map(
            json.loads,
            (a.data / "presentation_v3/ball/rim_ball_detections.jsonl").open(),
        )
    )
    frames = json.loads((a.data / "presentation_v3/refined_tracks.json").read_text())[
        "frames"
    ]
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    last_gray = None
    last_scene = None
    center = None
    velocity = np.zeros(2)
    last_supported = -100
    result = []
    for r, add, frame in zip(raw, extra, frames):
        t = frame["t"]
        target = round(t * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, image = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(t)
        gray = cv2.cvtColor(cv2.resize(image, (960, 540)), cv2.COLOR_BGR2GRAY)
        if frame["scene"] != last_scene or frame["mode"] == "closeup":
            center = None
            last_gray = None
        flow = None
        if center is not None and last_gray is not None:
            points = (
                (
                    center / 2
                    + np.array([[0, 0], [-3, -3], [3, -3], [-3, 3], [3, 3]], np.float32)
                )
                .astype(np.float32)
                .reshape(-1, 1, 2)
            )
            moved, valid, _ = cv2.calcOpticalFlowPyrLK(
                last_gray, gray, points, None, winSize=(21, 21), maxLevel=3
            )
            back, bvalid, _ = cv2.calcOpticalFlowPyrLK(
                gray, last_gray, moved, None, winSize=(21, 21), maxLevel=3
            )
            good = (
                (valid.ravel() == 1)
                & (bvalid.ravel() == 1)
                & (np.linalg.norm(back - points, axis=2).ravel() < 1.2)
            )
            if good.sum() >= 3:
                point = center + 2 * np.median(
                    (moved - points).reshape(-1, 2)[good], axis=0
                )
                if np.linalg.norm(point - center) < 200 and brown(image, point):
                    flow = point
        candidates = []
        reference = (
            flow
            if flow is not None
            else center + velocity / 6 if center is not None else None
        )
        for entity in [e for e in r["entities"] if e["class_id"] == 0] + add[
            "entities"
        ]:
            if entity["class_id"] != 0 or entity["confidence"] < 0.28:
                continue
            b = np.array(entity["box"])
            point = (b[:2] + b[2:]) / 2
            if not (
                7 < b[2] - b[0] < 75 and 7 < b[3] - b[1] < 75 and 150 < point[1] < 980
            ) or not brown(image, point):
                continue
            face = any(
                q["box"][0] < point[0] < q["box"][2]
                and q["box"][1]
                < point[1]
                < q["box"][1] + 0.19 * (q["box"][3] - q["box"][1])
                for q in frame["players"]
            )
            if face:
                continue
            distance = (
                float(np.linalg.norm(point - reference)) if reference is not None else 0
            )
            if (
                distance > 260
                and t - last_supported < 0.2
                and entity["confidence"] < 0.8
            ):
                continue
            candidates.append(
                (
                    entity["confidence"] - 0.001 * distance,
                    point,
                    entity["confidence"],
                    entity.get("source", "global_detector"),
                )
            )
        previous = center.copy() if center is not None else None
        status = "unknown"
        source = None
        confidence = None
        if candidates and frame["mode"] == "wide":
            _, center, confidence, source = max(candidates, key=lambda q: q[0])
            status = "detected"
            last_supported = t
        elif flow is not None and t - last_supported <= 0.5:
            center = flow
            status = "image_tracked"
            source = "forward_backward_optical_flow"
        elif center is not None and t - last_supported <= 0.18:
            center = center + velocity / 6
            status = "short_gap_estimate"
            source = "bounded_motion_prediction"
        else:
            center = None
        if center is not None and previous is not None:
            velocity = 0.4 * velocity + 0.6 * np.clip(
                (center - previous) * 6, -2000, 2000
            )
        if center is None:
            velocity = np.zeros(2)
        result.append(
            {
                "t": t,
                "scene": frame["scene"],
                "point": center.tolist() if center is not None else None,
                "status": status,
                "source": source,
                "confidence": confidence,
            }
        )
        last_gray = gray
        last_scene = frame["scene"]
    cap.release()
    supported = [i for i, r in enumerate(result) if r["point"] is not None]
    for left, right in zip(supported, supported[1:]):
        if (
            right - left <= 1
            or result[right]["t"] - result[left]["t"] > 0.5
            or result[left]["scene"] != result[right]["scene"]
        ):
            continue
        if any(frames[i]["mode"] != "wide" for i in range(left, right + 1)):
            continue
        p0 = np.array(result[left]["point"])
        p1 = np.array(result[right]["point"])
        if np.linalg.norm(p1 - p0) > 300:
            continue
        for i in range(left + 1, right):
            u = (i - left) / (right - left)
            result[i].update(
                point=((1 - u) * p0 + u * p1).tolist(),
                status="short_gap_estimate",
                source="bracketed_same_camera_interpolation",
            )
    counts = {
        s: sum(r["status"] == s for r in result)
        for s in ["detected", "image_tracked", "short_gap_estimate", "unknown"]
    }
    (a.data / "presentation_v3/ball/ball_path.json").write_text(
        json.dumps(
            {
                "frames": result,
                "status_counts": counts,
                "warning": "Observed detection/flow support and bounded estimates are separate. Coverage is not accuracy.",
            }
        )
    )
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

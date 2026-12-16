"""Dense neural ball detections with bounded, image-supported optical flow.

There is no coordinate interpolation or blind prediction in counting inputs.
"""

import argparse, bisect, json, hashlib
from pathlib import Path
import cv2, numpy as np
from basketball_ai.ball_control import sample_players
from merge_ball_path import brown


def uniform_observation(image, person):
    box = person["box"]
    h = box[3] - box[1]
    poly = None
    source = "central_torso_colour"
    if person.get("keypoints"):
        kp = np.array(person["keypoints"])
        ids = [5, 6, 12, 11]
        if min(kp[j, 2] for j in ids) > 0.35:
            poly = np.rint(kp[ids, :2]).astype(np.int32)
            source = "neural_pose_torso_colour"
    if poly is not None:
        x0, y0 = poly.min(axis=0)
        x1, y1 = poly.max(axis=0) + 1
    else:
        x0 = int(box[0] + (box[2] - box[0]) * 0.4)
        x1 = int(box[0] + (box[2] - box[0]) * 0.6)
        y0 = int(box[1] + h * 0.28)
        y1 = int(box[1] + h * 0.58)
    x0, y0 = max(0, int(x0)), max(0, int(y0))
    x1, y1 = min(image.shape[1], int(x1)), min(image.shape[0], int(y1))
    if x1 <= x0 or y1 <= y0:
        return {
            "track_id": person["track_id"],
            "team": None,
            "source": "uniform_unresolved",
        }
    crop = image[y0:y1, x0:x1]
    mask = np.full(crop.shape[:2], 255, np.uint8)
    if poly is not None:
        mask[:] = 0
        cv2.fillConvexPoly(mask, cv2.convexHull(poly - np.array([x0, y0])), 255)
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
    if np.count_nonzero(mask) < 35:
        return {
            "track_id": person["track_id"],
            "team": None,
            "source": "uniform_unresolved",
        }
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[mask > 0]
    white = float(np.mean((hsv[:, 1] < 85) & (hsv[:, 2] > 155)))
    dark = float(np.mean(hsv[:, 2] < 125))
    threshold = 0.48 if source == "neural_pose_torso_colour" else 0.68
    team = (
        "CAN"
        if white > threshold and white > dark * 1.5
        else "FRA" if dark > threshold and dark > white * 1.5 else None
    )
    return {
        "track_id": person["track_id"],
        "team": team,
        "white_fraction": round(white, 3),
        "dark_fraction": round(dark, 3),
        "source": source,
    }


def main():
    p = argparse.ArgumentParser()
    for key in ["video", "detections", "tracks", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument("--neural-appearance-fallback", action="store_true")
    a = p.parse_args()
    cv2.setNumThreads(2)
    records = list(map(json.loads, a.detections.open()))
    d = json.loads(a.tracks.read_text())
    if d.get("identity_evidence") != "raw-ocr":
        raise ValueError("Raw OCR tracks required")
    meta = json.loads(a.detections.with_name("detections.meta.json").read_text())
    expected = round(meta["duration_s"] * meta["sample_fps"])
    if len(records) != expected:
        raise ValueError("Dense detector run is incomplete")
    if a.extra:
        extra = list(map(json.loads, a.extra.open()))
        if len(extra) != len(records):
            raise ValueError("Incomplete ROI cache")
        for r, e in zip(records, extra):
            if r["video_time_s"] != e["video_time_s"]:
                raise ValueError("ROI timing mismatch")
            r["entities"].extend(e["entities"])
    frames = d["frames"]
    times = [f["t"] for f in frames]
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    center = None
    last_gray = None
    last_scene = None
    last_native = -100
    result = []
    for i, r in enumerate(records):
        t = r["video_time_s"]
        f = sample_players(frames, times, t)
        target = round(t * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, img = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(t)
        uniform = (
            [uniform_observation(img, p) for p in f["players"]]
            if f["mode"] == "wide"
            else []
        )
        gray = cv2.cvtColor(cv2.resize(img, (960, 540)), cv2.COLOR_BGR2GRAY)
        if f["scene"] != last_scene or f["mode"] != "wide":
            center = None
            last_gray = None
        flow = None
        fb_error = None
        if center is not None and last_gray is not None and t - last_native <= 0.21:
            pts = (
                (
                    center / 2
                    + np.array([[0, 0], [-3, -3], [3, -3], [-3, 3], [3, 3]], np.float32)
                )
                .astype(np.float32)
                .reshape(-1, 1, 2)
            )
            moved, valid, _ = cv2.calcOpticalFlowPyrLK(
                last_gray, gray, pts, None, winSize=(19, 19), maxLevel=3
            )
            back, bvalid, _ = cv2.calcOpticalFlowPyrLK(
                gray, last_gray, moved, None, winSize=(19, 19), maxLevel=3
            )
            error = np.linalg.norm(back - pts, axis=2).ravel()
            good = (valid.ravel() == 1) & (bvalid.ravel() == 1) & (error < 0.8)
            if good.sum() >= 3:
                point = center + 2 * np.median(
                    (moved - pts).reshape(-1, 2)[good], axis=0
                )
                if np.linalg.norm(point - center) < 160 and brown(img, point):
                    flow = point
                    fb_error = float(np.median(error[good]))
        reference = flow if flow is not None else center
        candidates = []
        for e in r["entities"]:
            if e["class_id"] != 0 or e["confidence"] < 0.3:
                continue
            b = np.array(e["box"])
            point = (b[:2] + b[2:]) / 2
            w, h = b[2:] - b[:2]
            if not (
                4 < w < 85
                and 4 < h < 85
                and 0.45 < w / h < 2.2
                and 150 < point[1] < 980
            ):
                continue
            colour_ok = brown(img, point)
            near = False
            face = False
            wrist_bonus = 0.0
            for person in f["players"]:
                q = person["box"]
                ph = q[3] - q[1]
                near = (
                    near
                    or q[0] - ph * 0.4 < point[0] < q[2] + ph * 0.4
                    and q[1] - 0.2 * ph < point[1] < q[3] + 0.18 * ph
                )
                if person.get("keypoints"):
                    kp = np.array(person["keypoints"])
                    wr = [kp[j, :2] for j in (9, 10) if kp[j, 2] > 0.4]
                    wd = min([np.linalg.norm(point - v) / ph for v in wr], default=10.0)
                    wrist_bonus = max(wrist_bonus, max(0.0, 0.2 - wd * 0.5))
                    if (
                        kp[0, 2] > 0.4
                        and np.linalg.norm(point - kp[0, :2]) < ph * 0.11
                        and wd > 0.22
                    ):
                        face = True
            near = near or any(
                np.linalg.norm(point - (np.array(e["box"][:2]) + e["box"][2:]) / 2)
                < 180
                for e in r["entities"]
                if e["class_id"] == 9
            )
            distance = (
                np.linalg.norm(point - reference) if reference is not None else 0.0
            )
            if face or not near and (reference is None or distance > 140):
                continue
            appearance_override = (
                a.neural_appearance_fallback
                and not colour_ok
                and e["confidence"] >= 0.85
                and (wrist_bonus >= 0.14 or t - last_native <= 0.14 and distance <= 40)
            )
            if not colour_ok and not appearance_override:
                continue
            if distance > 160 and t - last_native < 0.14 and e["confidence"] < 0.8:
                continue
            candidates.append(
                (
                    e["confidence"] + wrist_bonus - 0.0015 * distance,
                    point,
                    e["confidence"],
                    e["box"],
                    e.get("source", "RFDETR_15fps_ball")
                    + (
                        "_strong_neural_appearance_override"
                        if appearance_override
                        else ""
                    ),
                )
            )
        status = "unknown"
        source = None
        conf = None
        box = None
        if candidates and f["mode"] == "wide":
            _, center, conf, box, source = max(candidates, key=lambda q: q[0])
            last_native = t
            status = "detected"
        elif flow is not None and t - last_native <= 0.20:
            center = flow
            status = "image_tracked"
            source = "forward_backward_optical_flow"
        else:
            center = None
        result.append(
            {
                "t": t,
                "scene": f["scene"],
                "mode": f["mode"],
                "point": center.tolist() if center is not None else None,
                "status": status,
                "source": source,
                "confidence": conf,
                "detector_box": box,
                "flow_fb_error_px": fb_error if status == "image_tracked" else None,
                "uniform_observations": uniform,
                "handler_boxes": [
                    e["box"]
                    for e in r["entities"]
                    if e["class_id"] == 4 and e["confidence"] >= 0.45
                ],
            }
        )
        last_gray = gray
        last_scene = f["scene"]
        if i % 450 == 0:
            print(f"Dense image-supported ball {i}/{len(records)}", flush=True)
    cap.release()
    counts = {
        s: sum(r["status"] == s for r in result)
        for s in ["detected", "image_tracked", "unknown"]
    }
    out = {
        "frames": result,
        "status_counts": counts,
        "sample_fps": meta["sample_fps"],
        "video_sha256": meta["video_sha256"],
        "detector_sha256": meta["weights_sha256"],
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
        "note": "Flow is bounded to 0.20s after a neural observation. No coordinate interpolation or blind motion prediction enters count evidence.",
        "strong_neural_appearance_fallback": a.neural_appearance_fallback,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()

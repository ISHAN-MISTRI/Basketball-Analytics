"""Camera-compensated, class-agnostic tracks and bounded ball evidence.

Adapted from the accepted Serbia–Slovenia continuity pipeline. Identity evidence
defaults to raw OCR. Reviewed identities require an explicit separate mode.
"""

import argparse, json
from collections import defaultdict, Counter
from pathlib import Path
import cv2, numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.signal import savgol_filter


def iou(a, b):
    l = np.maximum(a[:2], b[:2])
    r = np.minimum(a[2:], b[2:])
    inter = np.prod(np.maximum(0, r - l))
    return float(
        inter / (np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter + 1e-6)
    )


def appearance(image, box):
    a, b, c, d = map(int, box)
    h = d - b
    w = c - a
    crop = image[
        max(0, b + int(h * 0.22)) : min(image.shape[0], b + int(h * 0.58)),
        max(0, a + int(w * 0.25)) : min(image.shape[1], c - int(w * 0.25)),
    ]
    if not crop.size:
        return np.array([0.3, 0.3])
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    return np.array(
        [
            np.mean((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 150)),
            np.mean(hsv[:, :, 2] < 115),
        ]
    )


def team(f):
    if f[0] > 0.40 and f[0] > f[1] * 1.6:
        return "CAN"
    if f[1] > 0.40 and f[1] > f[0] * 1.6:
        return "FRA"
    return None


def warp(box, matrix):
    return cv2.transform(np.array([[box[:2], box[2:]]], np.float32), matrix).reshape(4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--identity-evidence", choices=["raw-ocr", "reviewed"], default="raw-ocr"
    )
    a = p.parse_args()
    cv2.setNumThreads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    raw = list(map(json.loads, (a.data / "baseline/detections.jsonl").open()))
    legacy = list(map(json.loads, (a.data / "review_v2/tracks.jsonl").open()))
    observations = json.loads((a.data / "jersey/jersey_observations.json").read_text())
    reviews = (
        json.loads((a.data / "verified/identity_reviews.json").read_text())
        if a.identity_evidence == "reviewed"
        else None
    )
    anchors = defaultdict(list)
    for r in observations:
        if reviews is not None and r["track_id"] not in reviews["accepted_tracks"]:
            continue
        if reviews is None and r["ocr_confidence"] < 0.7:
            continue
        anchors[round(r["video_time_s"], 3)].append(r)
    cap = cv2.VideoCapture(str(a.data.parents[1] / "data/france-canada/q1_opening.mp4"))
    fps = cap.get(5)
    cursor = 0
    tracks = {}
    next_id = 1
    frames = []
    previous_gray = None
    previous_scene = None
    previous_boxes = []
    previous_image = None
    ball = None
    last_ball_seen = -100
    ball_velocity = np.zeros(2)
    idvotes = defaultdict(Counter)
    anchor_times = defaultdict(list)
    linked_ocr = []
    for index, (record, old) in enumerate(zip(raw, legacy)):
        t = record["video_time_s"]
        target = round(t * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, image = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(t)
        entities = record["entities"]
        scene = (
            int(old["tracks"][0]["track_id"].split("-")[0][1:])
            if old["tracks"]
            else previous_scene
        )
        if previous_scene is None:
            scene = 0
        gray = cv2.cvtColor(cv2.resize(image, (960, 540)), cv2.COLOR_BGR2GRAY)
        closeup = any(
            e["box"][3] - e["box"][1] > 510 for e in entities if 3 <= e["class_id"] <= 7
        )
        if scene != previous_scene:
            tracks = {}
            previous_gray = None
            ball = None
        matrix = np.array([[1.0, 0, 0], [0, 1.0, 0]])
        if previous_gray is not None and not closeup:
            mask = np.full(gray.shape, 255, np.uint8)
            mask[:170] = 0
            mask[455:] = 0
            for b in previous_boxes:
                x1, y1, x2, y2 = (np.array(b) / 2).astype(int)
                cv2.rectangle(
                    mask,
                    (max(0, x1 - 8), max(0, y1 - 8)),
                    (min(959, x2 + 8), min(539, y2 + 8)),
                    0,
                    -1,
                )
            pts = cv2.goodFeaturesToTrack(previous_gray, 180, 0.02, 12, mask=mask)
            if pts is not None and len(pts) > 15:
                moved, valid, _ = cv2.calcOpticalFlowPyrLK(
                    previous_gray, gray, pts, None, winSize=(21, 21), maxLevel=3
                )
                good = valid.ravel() == 1
                if good.sum() > 15:
                    fitted, keep = cv2.estimateAffinePartial2D(
                        pts[good],
                        moved[good],
                        method=cv2.RANSAC,
                        ransacReprojThreshold=2,
                    )
                    if (
                        fitted is not None
                        and keep.sum() > 12
                        and 0.88 < np.hypot(fitted[0, 0], fitted[0, 1]) < 1.12
                    ):
                        matrix = fitted
                        matrix[:, 2] *= 2
        selected = []
        for e in sorted(
            [e for e in entities if 3 <= e["class_id"] <= 7],
            key=lambda e: -e["confidence"],
        ):
            b = e["box"]
            h = b[3] - b[1]
            valid = (
                (h > 400) if closeup else (65 < h < 510 and b[3] < 990 and b[3] > 400)
            )
            if valid and all(
                iou(np.array(b), np.array(q["box"])) < 0.45 for q in selected
            ):
                selected.append(e)
        boxes = [np.array(e["box"]) for e in selected]
        features = [appearance(image, b) for b in boxes]
        keys = list(tracks)
        predicted = {
            k: warp(tracks[k]["box"], matrix)
            + np.tile(tracks[k]["velocity"] * min(t - tracks[k]["t"], 0.2), 2)
            for k in keys
        }
        cost = np.full((len(keys), len(boxes)), 100.0)
        for i, k in enumerate(keys):
            tr = tracks[k]
            b = predicted[k]
            for j, box in enumerate(boxes):
                scale = max(60, (b[3] - b[1] + box[3] - box[1]) / 2)
                distance = (
                    np.linalg.norm((b[:2] + b[2:] - box[:2] - box[2:]) / 2) / scale
                )
                if distance > 1.15 or (
                    team(tr["feature"])
                    and team(features[j])
                    and team(tr["feature"]) != team(features[j])
                ):
                    continue
                cost[i, j] = (
                    0.55 * (1 - iou(b, box))
                    + 0.30 * distance
                    + 0.45 * np.linalg.norm(tr["feature"] - features[j])
                )
        used_tracks = set()
        used_dets = set()
        people = []
        if cost.size:
            ri, ci = linear_sum_assignment(cost)
            for i, j in zip(ri, ci):
                if cost[i, j] > 0.86:
                    continue
                k = keys[i]
                tr = tracks[k]
                dt = max(0.001, t - tr["t"])
                oldb = warp(tr["box"], matrix)
                v = (boxes[j][:2] + boxes[j][2:] - oldb[:2] - oldb[2:]) / 2 / dt
                tr.update(
                    velocity=0.5 * tr["velocity"] + 0.5 * np.clip(v, -700, 700),
                    feature=0.85 * tr["feature"] + 0.15 * features[j],
                    box=boxes[j],
                    t=t,
                    last_seen=t,
                )
                used_tracks.add(k)
                used_dets.add(j)
                people.append(
                    {
                        "track_id": k,
                        "box": boxes[j].tolist(),
                        "team": team(tr["feature"]),
                        "source": "detected",
                    }
                )
        for j, b in enumerate(boxes):
            if j in used_dets:
                continue
            k = f"S{scene}-T{next_id}"
            next_id += 1
            tracks[k] = {
                "box": b,
                "velocity": np.zeros(2),
                "feature": features[j],
                "t": t,
                "last_seen": t,
            }
            people.append(
                {
                    "track_id": k,
                    "box": b.tolist(),
                    "team": team(features[j]),
                    "source": "detected",
                }
            )
        for k in keys:
            if k in used_tracks:
                continue
            tr = tracks[k]
            age = t - tr["last_seen"]
            if age > 0.6:
                del tracks[k]
                continue
            tr["box"] = predicted[k]
            tr["t"] = t
            if age <= 0.25:
                people.append(
                    {
                        "track_id": k,
                        "box": predicted[k].tolist(),
                        "team": team(tr["feature"]),
                        "source": "short_gap_estimate",
                    }
                )
        for anchor in anchors.get(round(t, 3), []):
            oldbox = next(
                (
                    q["box"]
                    for q in old["tracks"]
                    if q["track_id"] == anchor["track_id"]
                ),
                None,
            )
            if oldbox is None:
                continue
            overlaps = sorted(
                [(iou(np.array(oldbox), np.array(q["box"])), q) for q in people],
                key=lambda x: -x[0],
            )
            if (
                overlaps
                and overlaps[0][0] > 0.65
                and (len(overlaps) < 2 or overlaps[1][0] < 0.5)
            ):
                q = overlaps[0][1]
                idvotes[q["track_id"]][anchor["player_id"]] += 1
                anchor_times[q["track_id"]].append(t)
                linked_ocr.append(
                    {
                        **anchor,
                        "track_id": q["track_id"],
                        "old_track_id": anchor["track_id"],
                        "box_iou": overlaps[0][0],
                    }
                )
        balls = []
        for e in entities:
            if e["class_id"] not in [0, 1]:
                continue
            x1, y1, x2, y2 = e["box"]
            point = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            if 8 < x2 - x1 < 80 and 8 < y2 - y1 < 80 and 150 < point[1] < 970:
                near = any(
                    np.linalg.norm(
                        point - (np.array(q["box"][:2]) + np.array(q["box"][2:])) / 2
                    )
                    < (q["box"][3] - q["box"][1]) * 0.9
                    for q in people
                ) or any(
                    np.linalg.norm(
                        point - (np.array(r["box"][:2]) + np.array(r["box"][2:])) / 2
                    )
                    < 180
                    for r in entities
                    if r["class_id"] == 9
                )
                if near:
                    balls.append(
                        (
                            e["confidence"]
                            - (
                                0.0015 * np.linalg.norm(point - ball)
                                if ball is not None
                                else 0
                            ),
                            point,
                            e["confidence"],
                        )
                    )
        ball_status = "unknown"
        if balls and not closeup:
            _, point, confidence = max(balls, key=lambda v: v[0])
            if (
                ball is None
                or t - last_ball_seen > 0.4
                or np.linalg.norm(point - ball) < 300
            ):
                if ball is not None:
                    ball_velocity = 0.4 * ball_velocity + 0.6 * np.clip(
                        (point - ball) * 6, -2000, 2000
                    )
                ball = point
                last_ball_seen = t
                ball_status = "detected"
        if ball_status == "unknown" and ball is not None:
            if t - last_ball_seen <= 0.18 and not closeup:
                ball = ball + ball_velocity / 6
                ball_status = "short_gap_estimate"
            else:
                ball = None
        frames.append(
            {
                "t": t,
                "scene": scene,
                "mode": "closeup" if closeup else "wide",
                "players": people,
                "ball": {
                    "point": ball.tolist() if ball is not None else None,
                    "status": ball_status,
                },
                "rims": [e["box"] for e in entities if e["class_id"] == 9],
            }
        )
        previous_gray = gray
        previous_scene = scene
        previous_boxes = [q["box"] for q in people]
        previous_image = image
        if index % 240 == 0:
            print(f"Refined association {index}/{len(raw)}", flush=True)
    cap.release()
    locations = defaultdict(list)
    for i, f in enumerate(frames):
        for j, q in enumerate(f["players"]):
            locations[q["track_id"]].append((i, j))
    for indices in locations.values():
        if len(indices) < 5:
            continue
        runs = []
        run = []
        for ij in indices:
            if run and ij[0] - run[-1][0] > 2:
                runs.append(run)
                run = []
            run.append(ij)
        if run:
            runs.append(run)
        for run in runs:
            if len(run) < 5:
                continue
            v = np.array([frames[i]["players"][j]["box"] for i, j in run])
            s = savgol_filter(v, 5, 2, axis=0)
            s = v + np.clip(s - v, -12, 12)
            for (i, j), b in zip(run, s):
                frames[i]["players"][j]["box"] = b.tolist()
    identities = {}
    for k, v in idvotes.items():
        pid, n = v.most_common(1)[0]
        if n >= 2 and n / sum(v.values()) >= 0.95:
            identities[k] = {
                "player_id": pid,
                "start_s": min(anchor_times[k]) - 0.25,
                "end_s": max(anchor_times[k]) + 0.5,
                "supporting_observations": n,
                "source": a.identity_evidence + "_linked_by_unique_overlap",
            }
    (a.output / "refined_tracks.json").write_text(
        json.dumps(
            {
                "frames": frames,
                "identities": identities,
                "identity_observations": linked_ocr,
                "identity_evidence": a.identity_evidence,
                "track_count": next_id - 1,
                "source": "camera_compensated_colour_gated_class_agnostic_NMS",
                "prediction_limit_s": 0.25,
            }
        )
    )
    print(
        json.dumps(
            {
                "track_count": next_id - 1,
                "identity_hypothesis_tracks": len(identities),
                "named_players": len({r["player_id"] for r in identities.values()}),
            }
        )
    )


if __name__ == "__main__":
    main()

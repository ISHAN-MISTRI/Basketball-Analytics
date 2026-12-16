"""Additional neural ball observations around automatically proposed handlers."""

import argparse, bisect, hashlib, json, os
from pathlib import Path
import cv2, numpy as np, torch
from basketball_ai.ball_control import sample_players
from basketball_ai.model import Detector


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "detections", "tracks", "ball", "control", "weights", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    d = json.loads(a.tracks.read_text())
    frames = d["frames"]
    times = [f["t"] for f in frames]
    ball = json.loads(a.ball.read_text())["frames"]
    control = json.loads(a.control.read_text())["frames"]
    if d.get("identity_evidence") != "raw-ocr":
        raise ValueError("Automatic track input required")
    raw = list(map(json.loads, a.detections.open()))
    model = Detector(a.weights, 0.28, "cuda")
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    previous_tid = None
    last_anchor = -100
    crop_count = 0
    ball_count = 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w") as stream:
        for i, r in enumerate(raw):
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
            person = None
            reason = None
            state = control[i]
            if f["mode"] == "wide":
                if state["track_id"]:
                    person = next(
                        (p for p in f["players"] if p["track_id"] == state["track_id"]),
                        None,
                    )
                    reason = "automatic_control_hypothesis"
                if person is None and ball[i]["point"] is not None:
                    point = np.array(ball[i]["point"])
                    rank = []
                    for p in f["players"]:
                        b = np.array(p["box"])
                        h = b[3] - b[1]
                        nearest = np.clip(point, b[:2], b[2:])
                        distance = np.linalg.norm(point - nearest) / max(h, 75)
                        if distance < 0.4:
                            rank.append((distance, p))
                    if rank:
                        person = min(rank, key=lambda q: q[0])[1]
                        reason = "neural_ball_near_player"
                if person is None:
                    handlers = [
                        e
                        for e in r["entities"]
                        if e["class_id"] == 4
                        and e["confidence"] >= 0.45
                        and 75 < e["box"][3] - e["box"][1] < 510
                    ]
                    if handlers:
                        b = max(handlers, key=lambda e: e["confidence"])["box"]
                        center = (np.array(b[:2]) + b[2:]) / 2
                        person = min(
                            f["players"],
                            key=lambda p: np.linalg.norm(
                                (np.array(p["box"][:2]) + p["box"][2:]) / 2 - center
                            ),
                            default=None,
                        )
                        reason = "neural_handler_class"
                if person is not None:
                    last_anchor = t
                    previous_tid = person["track_id"]
                elif t - last_anchor <= 0.6:
                    person = next(
                        (p for p in f["players"] if p["track_id"] == previous_tid), None
                    )
                    reason = "bounded_same_track_followup"
            entities = []
            crop_box = None
            if person is not None:
                b = person["box"]
                h = b[3] - b[1]
                x = (b[0] + b[2]) / 2
                if 75 < h < 510:
                    l = max(0, int(x - h * 0.9))
                    rr = min(img.shape[1], int(x + h * 0.9))
                    top = max(0, int(b[1] - h * 0.22))
                    bot = min(img.shape[0], int(b[3] + h * 0.25))
                    if rr - l >= 100 and bot - top >= 120:
                        crop_box = [l, top, rr, bot]
                        crop_count += 1
                        for e in model.predict(img[top:bot, l:rr]):
                            if e["class_id"] != 0:
                                continue
                            q = e["box"]
                            e["box"] = [q[0] + l, q[1] + top, q[2] + l, q[3] + top]
                            e["source"] = "RFDETR_handler_ROI_15fps"
                            entities.append(e)
                            ball_count += 1
            stream.write(
                json.dumps(
                    {
                        "index": i,
                        "video_time_s": t,
                        "entities": entities,
                        "crop_box": crop_box,
                        "selected_by": reason,
                    }
                )
                + "\n"
            )
            stream.flush()
            if i % 450 == 0:
                print(
                    f"Handler ROI {i}/{len(raw)} · {crop_count} crops · {ball_count} raw ball observations",
                    flush=True,
                )
    cap.release()
    manifest = {
        "frames": len(raw),
        "inferred_crops": crop_count,
        "raw_ball_observations": ball_count,
        "reads_official_statistics": False,
        "weights_sha256": hashlib.sha256(a.weights.read_bytes()).hexdigest(),
        "source_control_sha256": hashlib.sha256(a.control.read_bytes()).hexdigest(),
        "selection": "Automatic body/ball/handler proposals only; no reviewed labels",
    }
    a.output.with_suffix(".meta.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()

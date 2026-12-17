"""High-resolution neural observations near video-proposed shots, never references."""

import argparse
import bisect
import json
import time
import os
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import cv2
import torch

from basketball_ai.ball_control import sample_players
from basketball_ai.model import Detector, sha256


def main():
    p = argparse.ArgumentParser()
    for key in ["video", "tracks", "detections", "proposals", "weights", "output"]:
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--end", type=float, default=300)
    p.add_argument("--score-windows-only", action="store_true")
    p.add_argument("--context-actions", action="store_true")
    p.add_argument("--stride", type=int, default=1)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    if not 1 <= a.stride <= 6:
        raise ValueError("Stride must be between one and six")
    tracks = json.loads(a.tracks.read_text())
    proposals = json.loads(a.proposals.read_text())
    if tracks.get("identity_evidence") != "raw-ocr" or any(
        proposals.get(k) is not False
        for k in ["reads_official_statistics", "reads_reviewed_events"]
    ):
        raise ValueError("Video-only tracks and proposals required")
    frames = tracks["frames"]
    times = [f["t"] for f in frames]
    episodes = proposals["episodes"]
    rows = [json.loads(line) for line in a.detections.open()]
    rows = [r for r in rows if r["video_time_s"] < a.end]
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    print("Loading local RF-DETR checkpoint", flush=True)
    detector = Detector(a.weights, 0.32, "cuda")
    print("Local detector ready", flush=True)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cursor = crops = observations = 0
    classes = Counter()
    started = time.monotonic()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as out:
        for i, row in enumerate(rows):
            t = row["video_time_s"]
            frame = sample_players(frames, times, t)
            frame["rims"] = frames[max(0, bisect.bisect_right(times, t) - 1)].get(
                "rims", []
            )
            windows = [e for e in episodes if e["start_s"] - 1.5 <= t <= e["end_s"] + 2]
            if a.score_windows_only:
                # OCR only selects pixels to inspect, never a scorer or event.
                windows = [
                    {"cues": []}
                    for change in proposals.get("score_changes", [])
                    if change.get("points_change") in (1, 2, 3)
                    and change["possible_interval_s"][0] - 15
                    <= t
                    <= change["possible_interval_s"][1] + 1
                ]
            additions, boxes = [], []
            if windows and frame["mode"] == "wide" and i % a.stride == 0:
                for rim in frame.get("rims", [])[:1]:
                    cx, cy = (rim[0] + rim[2]) / 2, (rim[1] + rim[3]) / 2
                    boxes.append(
                        [
                            max(0, int(cx - (450 if a.context_actions else 210))),
                            max(0, int(cy - (230 if a.context_actions else 200))),
                            min(1920, int(cx + (450 if a.context_actions else 210))),
                            min(1080, int(cy + (550 if a.context_actions else 240))),
                        ]
                    )
                # Extra resolution at the release hands, selected by neural cues.
                ids = {
                    c.get("track_id")
                    for e in windows
                    for c in e["cues"]
                    if c["type"] == "wrist_ball_release" and abs(c["t"] - t) < 0.3
                }
                for person in frame["players"]:
                    if person["track_id"] not in ids:
                        continue
                    b = person["box"]
                    h = b[3] - b[1]
                    cx = (b[0] + b[2]) / 2
                    boxes.append(
                        [
                            max(0, int(cx - h * 0.65)),
                            max(0, int(b[1] - h * 0.4)),
                            min(1920, int(cx + h * 0.65)),
                            min(1080, int(b[1] + h * 0.65)),
                        ]
                    )
                if boxes:
                    target = round(t * fps)
                    while cursor < target:
                        cap.grab()
                        cursor += 1
                    ok, image = cap.read()
                    cursor += 1
                    if not ok:
                        raise RuntimeError(f"Cannot decode {t}")
                    for l, top, r, bottom in boxes:
                        if r - l < 50 or bottom - top < 50:
                            continue
                        crops += 1
                        for e in detector.predict(image[top:bottom, l:r]):
                            if e["class_id"] not in (
                                (0, 1, 5, 6) if a.context_actions else (0, 1)
                            ):
                                continue
                            b = e["box"]
                            w, h = b[2] - b[0], b[3] - b[1]
                            if e["class_id"] in (0, 1) and not (
                                4 < w < 85 and 4 < h < 85 and 0.45 < w / h < 2.2
                            ):
                                continue
                            if e["class_id"] in (5, 6) and not (
                                75 < h < 510
                                and 25 < w < 350
                                and e["confidence"] >= 0.45
                            ):
                                continue
                            classes[e["class_id"]] += 1
                            additions.append(
                                {
                                    **e,
                                    "box": [b[0] + l, b[1] + top, b[2] + l, b[3] + top],
                                    "source": (
                                        "high_resolution_context_action"
                                        if e["class_id"] in (5, 6)
                                        else "high_resolution_shot_neural_ROI"
                                    ),
                                }
                            )
                observations += len(additions)
            out.write(
                json.dumps(
                    {"video_time_s": t, "entities": additions, "crop_boxes": boxes}
                )
                + "\n"
            )
            if i % 450 == 0:
                out.flush()
                print(
                    f"Shot ROI {i}/{len(rows)}: {crops} crops, {observations} observations",
                    flush=True,
                )
    cap.release()
    meta = {
        "frames": len(rows),
        "crops": crops,
        "raw_ball_observations": classes[0] + classes[1],
        "raw_action_observations": classes[5] + classes[6],
        "reads_official_statistics": False,
        "reads_reviewed_events": False,
        "score_windows_only": a.score_windows_only,
        "context_actions": a.context_actions,
        "stride": a.stride,
        "elapsed_s": time.monotonic() - started,
        "input_sha256": {
            k: sha256(getattr(a, k))
            for k in ["video", "tracks", "detections", "proposals", "weights"]
        },
    }
    a.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()

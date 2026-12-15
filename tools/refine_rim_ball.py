"""Re-run the existing detector on basket ROIs to recover small airborne balls."""

import argparse, json, os, time
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
import cv2, numpy as np
from basketball_ai.model import Detector, sha256


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    records = list(map(json.loads, a.detections.open()))
    frames = json.loads(a.tracks.read_text())["frames"]
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    detector = Detector(a.weights, 0.25, "cuda")
    last_rim = None
    last_scene = None
    added = 0
    start = time.perf_counter()
    with (a.output / "rim_ball_detections.jsonl").open("w") as stream:
        for i, (r, f) in enumerate(zip(records, frames)):
            target = round(f["t"] * fps)
            while cursor < target:
                cap.grab()
                cursor += 1
            ok, image = cap.read()
            cursor += 1
            if not ok:
                raise RuntimeError(f["t"])
            if f["scene"] != last_scene:
                last_rim = None
            rims = [e for e in r["entities"] if e["class_id"] == 9]
            if rims:
                last_rim = max(rims, key=lambda e: e["confidence"])["box"]
            additions = []
            if last_rim is not None and f["mode"] == "wide":
                cx = (last_rim[0] + last_rim[2]) / 2
                cy = (last_rim[1] + last_rim[3]) / 2
                x0 = max(0, int(cx - 350))
                y0 = max(0, int(cy - 210))
                x1 = min(1920, int(cx + 350))
                y1 = min(1080, int(cy + 390))
                crop = image[y0:y1, x0:x1]
                for e in detector.predict(crop):
                    if e["class_id"] not in [0, 1]:
                        continue
                    b = np.array(e["box"]) + np.array([x0, y0, x0, y0])
                    w = b[2] - b[0]
                    h = b[3] - b[1]
                    if not (7 < w < 85 and 7 < h < 85 and 0.45 < w / max(h, 1) < 2.1):
                        continue
                    additions.append(
                        {**e, "box": b.tolist(), "source": "basket_ROI_native_detector"}
                    )
            added += len(additions)
            stream.write(
                json.dumps({"video_time_s": f["t"], "entities": additions}) + "\n"
            )
            stream.flush()
            last_scene = f["scene"]
            if i % 180 == 0:
                print(
                    f"Basket ROI inference {i}/{len(records)} ({added} ball observations)",
                    flush=True,
                )
    cap.release()
    (a.output / "rim_ball_manifest.json").write_text(
        json.dumps(
            {
                "weights_sha256": sha256(a.weights),
                "video_sha256": sha256(a.video),
                "frames": len(records),
                "extra_ball_boxes": added,
                "reads_official_statistics": False,
                "runtime_s": time.perf_counter() - start,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

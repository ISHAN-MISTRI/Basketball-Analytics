"""Extract scoreboard observations without filling missing frames or inferring player stats."""

import argparse, json, re
from pathlib import Path
import cv2, easyocr
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", type=float, default=5)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    reader = easyocr.Reader(
        ["en"], gpu=False, model_storage_directory=str(a.models), download_enabled=False
    )
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    rows = []
    t = 5
    # Coordinates apply only to the fixed 1920x1080 broadcast graphic, scaled by resolution.
    regions = {
        "CAN": (0.451, 0.866, 0.490, 0.918),
        "FRA": (0.510, 0.866, 0.548, 0.918),
        "period": (0.655, 0.866, 0.697, 0.918),
        "clock": (0.713, 0.866, 0.760, 0.918),
    }
    while t < duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        row = {
            "video_time_s": t,
            "source": "video_scoreboard_ocr",
            "status": "unvalidated",
            "raw": {},
        }
        for name, (x1, y1, x2, y2) in regions.items():
            crop = frame[int(y1 * h) : int(y2 * h), int(x1 * w) : int(x2 * w)]
            crop = cv2.resize(crop, None, fx=2, fy=2)
            allowed = (
                "0123456789:stndrdthOT"
                if name == "period"
                else "0123456789:" if name == "clock" else "0123456789"
            )
            result = reader.readtext(crop, allowlist=allowed, detail=1, paragraph=False)
            raw = "".join(r[1] for r in result)
            row["raw"][name] = raw
            if name in ("CAN", "FRA"):
                row[name] = int(raw) if re.fullmatch(r"\d{1,3}", raw) else None
            elif name == "clock":
                row[name] = raw if re.fullmatch(r"\d{1,2}:[0-5]\d", raw) else None
            else:
                row[name] = raw or None
        rows.append(row)
        t += a.step
        if len(rows) % 10 == 0:
            print(f"OCR observations {len(rows)}", flush=True)
    cap.release()
    (a.output / "scoreboard_observations.json").write_text(json.dumps(rows, indent=2))
    print(f"Saved {len(rows)} unvalidated observations")


if __name__ == "__main__":
    main()

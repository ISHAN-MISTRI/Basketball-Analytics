"""Read clear neural number crops on automatic tracks; no display labels or stats."""

import argparse
import json
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np
import torch
import easyocr

from basketball_ai.model import sha256
from basketball_ai.jersey_labels import unique_number_owner


def main():
    parser = argparse.ArgumentParser()
    for key in ["video", "tracks", "detections", "roster", "models", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--end", type=float, default=300)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    data = json.loads(a.tracks.read_text())
    if data.get("identity_evidence") != "raw-ocr":
        raise ValueError("Raw OCR tracks required")
    roster = {
        (p["team"], str(p["jersey"])): p["player_id"]
        for p in json.loads(a.roster.read_text())
    }
    frames = [f for f in data["frames"] if f["t"] < a.end]
    raw = [json.loads(line) for line in a.detections.open()]
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cursor = 0
    # Keep the two clearest independent images per track/second, rather than
    # hundreds of nearly identical blurred votes. Stored crops are small.
    pools = defaultdict(list)
    for i, f in enumerate(frames):
        if f["mode"] != "wide":
            continue
        row = raw[i]
        if abs(row["video_time_s"] - f["t"]) > 0.001:
            raise ValueError("Detection cadence mismatch")
        boxes = [
            e for e in row["entities"] if e["class_id"] == 2 and e["confidence"] >= 0.4
        ]
        if not boxes:
            continue
        target = round(f["t"] * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, img = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(f["t"])
        for e in boxes:
            owner = unique_number_owner(f, e["box"], None, {})
            if owner is None:
                continue
            x, y, r, b = map(int, e["box"])
            if r - x < 8 or b - y < 13:
                continue
            crop = img[
                max(0, y - 3) : min(1080, b + 3), max(0, x - 3) : min(1920, r + 3)
            ]
            if not crop.size:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            white = np.mean((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 155))
            dark = np.mean(hsv[:, :, 2] < 125)
            team = (
                "CAN"
                if white > 0.48 and white > dark * 1.4
                else "FRA" if dark > 0.48 and dark > white * 1.4 else None
            )
            if not team:
                continue
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            quality = float(cv2.Laplacian(gray, cv2.CV_64F).var()) * min(
                1, (b - y) / 30
            )
            key = (owner["track_id"], int(f["t"]))
            pools[key].append((quality, f["t"], team, e["box"], gray.copy()))
            pools[key].sort(key=lambda v: -v[0])
            pools[key] = pools[key][:2]
    cap.release()
    reader = easyocr.Reader(
        ["en"],
        gpu=torch.cuda.is_available(),
        model_storage_directory=str(a.models),
        download_enabled=False,
    )
    extra = []
    readings = []
    for j, ((tid, _), choices) in enumerate(sorted(pools.items())):
        for quality, t, team, box, gray in choices:
            scale = max(2, 80 / gray.shape[0])
            crop = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            # CLAHE is an image normalization, not a synthetic identity label.
            variants = [crop, cv2.createCLAHE(2, (4, 4)).apply(crop)]
            votes = []
            for variant in variants:
                result = reader.recognize(
                    variant,
                    horizontal_list=[[0, variant.shape[1], 0, variant.shape[0]]],
                    free_list=[],
                    allowlist="0123456789",
                    detail=1,
                    paragraph=False,
                )
                if len(result) == 1:
                    _, digits, conf = result[0]
                    if (team, digits) in roster and conf >= 0.8:
                        # A wide two-digit crop read as one digit is ambiguous.
                        if (
                            len(digits) == 1
                            and (box[2] - box[0]) / (box[3] - box[1]) > 0.68
                        ):
                            continue
                        votes.append((digits, float(conf)))
            if not votes or len({v[0] for v in votes}) != 1:
                continue
            digits, conf = max(votes, key=lambda v: v[1])
            row = dict(
                video_time_s=t,
                track_id=tid,
                player_id=roster[team, digits],
                jersey=digits,
                ocr_confidence=conf,
                source="automatic_sharp_neural_number_keyframe_OCR",
                status="automatic_hypothesis",
                number_box=box,
                quality=quality,
            )
            extra.append(row)
            readings.append(row)
        if j % 100 == 0:
            print(
                f"Keyframe OCR {j}/{len(pools)} pools; {len(extra)} readings",
                flush=True,
            )
    merged = {}
    for row in data["identity_observations"] + extra:
        if row["video_time_s"] >= a.end:
            continue
        key = (row["track_id"], round(row["video_time_s"], 3), row["player_id"])
        if key not in merged or row["ocr_confidence"] > merged[key]["ocr_confidence"]:
            merged[key] = row
    data["frames"] = frames
    data["identity_observations"] = list(merged.values())
    data["keyframe_ocr"] = {
        "new_readings": len(extra),
        "pools": len(pools),
        "raw_readings": readings,
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
        "input_sha256": {
            key: sha256(getattr(a, key))
            for key in ["video", "tracks", "detections", "roster"]
        },
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as out:
        json.dump(data, out)
    print(
        json.dumps(
            {k: v for k, v in data["keyframe_ocr"].items() if k != "raw_readings"}
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

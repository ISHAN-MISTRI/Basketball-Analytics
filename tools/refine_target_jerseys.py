"""Neural jersey localization and OCR near unresolved automatic shot actors."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import easyocr
import numpy as np
import torch

from basketball_ai.jersey_ownership import number_owner
from basketball_ai.model import Detector, sha256


def main():
    parser = argparse.ArgumentParser()
    for key in ["video", "tracks", "shots", "roster", "weights", "models", "output"]:
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    data = json.loads(a.tracks.read_text())
    shots = json.loads(a.shots.read_text())
    if data.get("identity_evidence") != "raw-ocr" or any(
        shots.get(k) is not False
        for k in ["reads_official_statistics", "reads_reviewed_identities"]
    ):
        raise ValueError("Automatic video-derived inputs required")
    targets = [
        e for e in shots["events"] if e.get("track_id") and not e.get("player_id")
    ]
    roster = {
        (p["team"], str(p["jersey"])): p["player_id"]
        for p in json.loads(a.roster.read_text())
    }
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    print("Loading local jersey detector and OCR", flush=True)
    detector = Detector(a.weights, 0.35, "cuda")
    reader = easyocr.Reader(
        ["en"], gpu=False, model_storage_directory=str(a.models), download_enabled=False
    )
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cursor = crops = reads = 0
    extra, all_reads = [], []
    for i, frame in enumerate(data["frames"]):
        if i % 3 or frame["mode"] != "wide":
            continue
        ids = {
            e["track_id"] for e in targets if abs(e["video_time_s"] - frame["t"]) <= 4
        }
        people = [
            p
            for p in frame["players"]
            if p["track_id"] in ids and p["source"] == "detected"
        ]
        if not people:
            continue
        target = round(frame["t"] * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, image = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(frame["t"])
        for person in people:
            b = person["box"]
            h = b[3] - b[1]
            w = b[2] - b[0]
            l, r = max(0, int(b[0] + w * 0.05)), min(1920, int(b[2] - w * 0.05))
            top, bottom = max(0, int(b[1] + h * 0.15)), min(1080, int(b[1] + h * 0.66))
            if r - l < 25 or bottom - top < 35:
                continue
            crops += 1
            torso = image[top:bottom, l:r]
            entities = detector.predict(torso)
            # The detector may miss a number when the jersey fills its input.
            # A separate text detector can still localize measured digit pixels.
            enlarged = cv2.resize(
                torso, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC
            )
            for box, text, confidence in reader.readtext(
                enlarged,
                allowlist="0123456789",
                detail=1,
                paragraph=False,
                canvas_size=512,
            ):
                if confidence < 0.65 or not text.isdigit():
                    continue
                poly = np.array(box) / 2
                lo = poly.min(axis=0)
                hi = poly.max(axis=0)
                entities.append(
                    dict(
                        class_id=2,
                        confidence=float(confidence),
                        box=[float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])],
                    )
                )
            for entity in entities:
                if entity["class_id"] != 2:
                    continue
                q = entity["box"]
                number_box = [q[0] + l, q[1] + top, q[2] + l, q[3] + top]
                owner = number_owner(frame, number_box)
                if owner is None or owner["track_id"] != person["track_id"]:
                    continue
                x, y, x2, y2 = map(int, number_box)
                if x2 - x < 7 or y2 - y < 12:
                    continue
                crop = image[
                    max(0, y - 2) : min(1080, y2 + 2), max(0, x - 2) : min(1920, x2 + 2)
                ]
                if not crop.size:
                    continue
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                white = float(np.mean((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 155)))
                dark = float(np.mean(hsv[:, :, 2] < 125))
                team = (
                    "CAN"
                    if white > 0.48 and white > dark * 1.4
                    else "FRA" if dark > 0.48 and dark > white * 1.4 else None
                )
                if team is None:
                    continue
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                scale = max(2, 96 / gray.shape[0])
                gray = cv2.resize(
                    gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
                )
                variants = [gray, cv2.createCLAHE(2, (4, 4)).apply(gray)]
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
                    reads += 1
                    if len(result) != 1:
                        continue
                    _, digits, confidence = result[0]
                    all_reads.append(
                        dict(
                            t=frame["t"],
                            track_id=person["track_id"],
                            team=team,
                            digits=digits,
                            confidence=float(confidence),
                        )
                    )
                    if (team, digits) in roster and confidence >= 0.8:
                        if len(digits) == 1 and (x2 - x) / (y2 - y) > 0.68:
                            continue
                        votes.append((digits, float(confidence)))
                if not votes or len({v[0] for v in votes}) != 1:
                    continue
                digits, confidence = max(votes, key=lambda v: v[1])
                extra.append(
                    dict(
                        video_time_s=frame["t"],
                        track_id=person["track_id"],
                        player_id=roster[team, digits],
                        jersey=digits,
                        ocr_confidence=confidence,
                        number_box=number_box,
                        number_detector_confidence=entity["confidence"],
                        source="automatic_high_resolution_neural_jersey_OCR",
                        status="automatic_hypothesis",
                    )
                )
        if crops % 25 < len(people):
            print(
                f"Target jersey inference: {crops} crops, {reads} OCR reads, {len(extra)} roster readings",
                flush=True,
            )
    cap.release()
    merged = {}
    for row in data["identity_observations"] + extra:
        key = (row["track_id"], round(row["video_time_s"], 3), row["player_id"])
        if key not in merged or row["ocr_confidence"] > merged[key]["ocr_confidence"]:
            merged[key] = row
    data["identity_observations"] = list(merged.values())
    data["targeted_jersey_refinement"] = dict(
        crops=crops,
        ocr_reads=reads,
        raw_readings=all_reads,
        new_roster_readings=len(extra),
        reads_official_statistics=False,
        reads_reviewed_identities=False,
        new_readings_by_player=dict(Counter(r["player_id"] for r in extra)),
        input_sha256={
            k: sha256(getattr(a, k))
            for k in ["video", "tracks", "shots", "roster", "weights"]
        },
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as stream:
        json.dump(data, stream)
    print(
        json.dumps(
            {
                k: v
                for k, v in data["targeted_jersey_refinement"].items()
                if k != "raw_readings"
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()

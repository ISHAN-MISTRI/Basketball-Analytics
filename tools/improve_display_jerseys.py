"""Read extra number crops; do not modify tracks, shooting events or court data."""

import argparse, bisect, hashlib, json
from pathlib import Path
import cv2, easyocr, numpy as np, torch
from basketball_ai.jersey_labels import label_intervals


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "detections", "tracks", "roster", "models", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--extra-seeds", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    reader = easyocr.Reader(
        ["en"], gpu=True, model_storage_directory=str(a.models), download_enabled=False
    )
    frames = json.loads(a.tracks.read_text())["frames"]
    times = [f["t"] for f in frames]
    roster = {
        (r["team"], str(r["jersey"])): r for r in json.loads(a.roster.read_text())
    }
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    obs = []
    seed_windows = []
    if a.extra_seeds:
        seed = json.loads(a.extra_seeds.read_text())
        obs = seed["observations"][:]
        for r in obs:
            if r["confidence"] < 0.9:
                continue
            matching = [
                q
                for q in obs
                if q["track_id"] == r["track_id"]
                and q["player_id"] == r["player_id"]
                and q["confidence"] >= 0.9
                and 0 < abs(q["t"] - r["t"]) <= 0.75
            ]
            supported = any(
                d["track_id"] == r["track_id"] and d["start_s"] <= r["t"] < d["end_s"]
                for d in seed["decisions"]
            )
            if matching and not supported:
                seed_windows.append((r["t"] - 0.5, r["t"] + 0.5, r["track_id"]))
        print(f"Adaptive high-cadence windows: {len(seed_windows)}", flush=True)
    read_count = 0
    rows = [json.loads(l) for l in a.detections.open()]
    for i, row in enumerate(rows):
        t = row["video_time_s"]
        if a.extra_seeds:
            targets = {tid for start, end, tid in seed_windows if start <= t <= end}
            if row["index"] % 5 == 0 or not targets:
                continue
        elif row["index"] % 5:
            continue
        f = frames[max(0, bisect.bisect_right(times, t) - 1)]
        if f["mode"] != "wide":
            continue
        candidates = [
            e for e in row["entities"] if e["class_id"] == 2 and e["confidence"] >= 0.45
        ]
        if not candidates:
            continue
        target = round(t * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, image = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(t)
        for e in candidates:
            x, y, x2, y2 = map(int, e["box"])
            cx = (x + x2) / 2
            cy = (y + y2) / 2
            if x2 - x < 8 or y2 - y < 13:
                continue
            owners = []
            for person in f["players"]:
                b = person["box"]
                h = b[3] - b[1]
                if (
                    person["source"] == "detected"
                    and b[0] < cx < b[2]
                    and b[1] + 0.18 * h < cy < b[1] + 0.62 * h
                ):
                    owners.append(person)
            if len(owners) != 1:
                continue
            person = owners[0]
            if a.extra_seeds and person["track_id"] not in targets:
                continue
            crop = image[
                max(0, y - 3) : min(image.shape[0], y2 + 3),
                max(0, x - 3) : min(image.shape[1], x2 + 3),
            ]
            if not crop.size:
                continue
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            white = float(np.mean((hsv[:, :, 1] < 85) & (hsv[:, :, 2] > 155)))
            dark = float(np.mean(hsv[:, :, 2] < 125))
            # Number ROI background is local jersey fabric, unlike a loose player box.
            team = (
                "FRA"
                if dark > 0.48 and dark > white * 1.4
                else "CAN" if white > 0.48 and white > dark * 1.4 else None
            )
            if team is None:
                continue
            scale = max(2, 64 / crop.shape[0])
            crop = cv2.resize(
                crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
            )
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            result = reader.recognize(
                gray,
                horizontal_list=[[0, gray.shape[1], 0, gray.shape[0]]],
                free_list=[],
                allowlist="0123456789",
                detail=1,
                paragraph=False,
            )
            read_count += 1
            if len(result) != 1:
                continue
            _, digits, confidence = result[0]
            entry = roster.get((team, digits))
            if not entry:
                continue
            obs.append(
                {
                    "t": t,
                    "track_id": person["track_id"],
                    "scene": f["scene"],
                    "player_id": entry["player_id"],
                    "confidence": float(confidence),
                    "number_box": e["box"],
                    "jersey": digits,
                    "team": team,
                }
            )
        if i % 450 == 0:
            print(
                f"Jersey OCR {i}/{len(rows)} reads={read_count} roster_readings={len(obs)}",
                flush=True,
            )
    cap.release()
    decisions = label_intervals(obs)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    out = {
        "observations": obs,
        "decisions": decisions,
        "ocr_reads": read_count,
        "display_only": True,
        "used_official_statistics": False,
        "manual_new_identities": False,
        "input_sha256": {
            k: sha(getattr(a, k)) for k in ["video", "detections", "tracks", "roster"]
        },
    }
    if a.extra_seeds:
        out["adaptive_seed_sha256"] = sha(a.extra_seeds)
    (a.output / "jersey_labels.json").write_text(json.dumps(out, indent=2))
    print(
        json.dumps(
            {
                "reads": read_count,
                "observations": len(obs),
                "intervals": len(decisions),
                "players": sorted(set(d["player_id"] for d in decisions)),
            }
        )
    )


if __name__ == "__main__":
    main()

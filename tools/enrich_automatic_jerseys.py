"""Additional OCR on jersey torsos around video-generated shot candidates only."""

import argparse, json, bisect
from pathlib import Path
import cv2, torch, easyocr, numpy as np
from refine_sample import appearance, team


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "tracks", "proposals", "roster", "models", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--pose-torso", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    d = json.loads(a.tracks.read_text())
    frames = d["frames"]
    times = [f["t"] for f in frames]
    episodes = json.loads(a.proposals.read_text())["episodes"]
    lookup = {
        (r["team"], r["jersey"]): r["player_id"]
        for r in json.loads(a.roster.read_text())
    }
    reader = easyocr.Reader(
        ["en"],
        gpu=torch.cuda.is_available(),
        model_storage_directory=str(a.models),
        download_enabled=False,
    )
    indices = sorted(
        {
            i
            for e in episodes
            for i in range(
                max(0, bisect.bisect_left(times, e["start_s"] - 3)),
                min(len(frames), bisect.bisect_right(times, e["end_s"] + 0.5)),
            )
            if i % 3 == 0 and frames[i]["mode"] == "wide"
        }
    )
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    extra = []
    crops = 0
    for j, i in enumerate(indices):
        f = frames[i]
        target = round(f["t"] * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, img = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(f["t"])
        for person in f["players"]:
            if person["source"] != "detected":
                continue
            b = person["box"]
            x, y, x2, y2 = map(int, b)
            w = x2 - x
            h = y2 - y
            t = team(appearance(img, b)) or person["team"]
            if h < 95 or w < 30:
                continue
            l = max(0, x + int(w * 0.12))
            r = min(img.shape[1], x2 - int(w * 0.12))
            top = max(0, y + int(h * 0.2))
            bot = min(img.shape[0], y + int(h * 0.63))
            if a.pose_torso:
                kp = np.array(person.get("keypoints", []))
                if kp.shape != (17, 3) or min(kp[j, 2] for j in [5, 6, 11, 12]) < 0.3:
                    continue
                torso = kp[[5, 6, 11, 12], :2]
                tw = max(12, np.ptp(torso[:, 0]))
                th = max(15, np.mean(kp[[11, 12], 1]) - np.mean(kp[[5, 6], 1]))
                l = max(0, int(min(torso[:, 0]) - tw * 0.12))
                r = min(img.shape[1], int(max(torso[:, 0]) + tw * 0.12))
                top = max(0, int(np.mean(kp[[5, 6], 1]) + th * 0.12))
                bot = min(img.shape[0], int(np.mean(kp[[11, 12], 1]) - th * 0.02))
            crop = img[top:bot, l:r]
            if not crop.size:
                continue
            if a.pose_torso:
                hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                ft = np.array(
                    [
                        np.mean((hsv[:, :, 1] < 80) & (hsv[:, :, 2] > 150)),
                        np.mean(hsv[:, :, 2] < 115),
                    ]
                )
                t = team(ft) or t
            if not t:
                continue
            scale = min(3, max(1.3, 150 / max(1, crop.shape[0])))
            crop = cv2.resize(crop, None, fx=scale, fy=scale)
            texts = reader.readtext(
                crop,
                allowlist="0123456789",
                detail=1,
                paragraph=False,
                canvas_size=512,
                mag_ratio=1,
            )
            crops += 1
            valid = [
                (box, text, conf)
                for box, text, conf in texts
                if (t, text) in lookup and conf >= 0.8
            ]
            # Several different numbers in one torso crop imply overlap or noise.
            if len({v[1] for v in valid}) != 1:
                continue
            box, digits, conf = max(valid, key=lambda v: v[2])
            extra.append(
                {
                    "video_time_s": f["t"],
                    "track_id": person["track_id"],
                    "player_id": lookup[t, digits],
                    "jersey": digits,
                    "ocr_confidence": float(conf),
                    "source": (
                        "automatic_pose_torso_OCR"
                        if a.pose_torso
                        else "automatic_torso_crop_OCR"
                    ),
                    "status": "automatic_hypothesis",
                }
            )
        if j % 20 == 0:
            print(
                f"Automatic jersey OCR {j}/{len(indices)} frames, {crops} crops, {len(extra)} readings",
                flush=True,
            )
    cap.release()
    # Keep one independent vote per track/time/number, even if both OCR paths agree.
    merged = {}
    for r in d["identity_observations"] + extra:
        key = (r["track_id"], r["video_time_s"], r["player_id"])
        if key not in merged or r["ocr_confidence"] > merged[key]["ocr_confidence"]:
            merged[key] = r
    d["identity_observations"] = list(merged.values())
    d["identity_evidence"] = "raw-ocr"
    d["extra_jersey_ocr"] = {
        "frames": len(indices),
        "crops": crops,
        "new_readings": len(extra),
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(d))
    print(json.dumps(d["extra_jersey_ocr"]))


if __name__ == "__main__":
    main()

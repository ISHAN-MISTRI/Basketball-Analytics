"""Additional neural observations in floor-level crops around AI bounce proposals."""

import argparse, bisect, hashlib, json
from pathlib import Path
import cv2, torch
from basketball_ai.ball_control import sample_players, box_iou
from basketball_ai.model import Detector


def main():
    p = argparse.ArgumentParser()
    for k in [
        "video",
        "detections",
        "tracks",
        "control",
        "previous-roi",
        "weights",
        "output",
    ]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--gap-ball", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    tracks = json.loads(a.tracks.read_text())
    assert tracks["identity_evidence"] == "raw-ocr"
    frames = tracks["frames"]
    times = [f["t"] for f in frames]
    control = json.loads(a.control.read_text())
    assert control["automatic"] and not control["reads_reviewed_events"]
    events = [e for e in control["events"] if e["status"] != "excluded"]
    raw = [json.loads(l) for l in a.detections.open()]
    old = [json.loads(l) for l in a.previous_roi.open()]
    gap_ball = json.loads(a.gap_ball.read_text())["frames"] if a.gap_ball else None
    assert len(raw) == len(old)
    model = Detector(a.weights, 0.28, "cuda")
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    count = 0
    balls = 0
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    with a.output.open("w") as stream:
        for i, r in enumerate(raw):
            t = r["video_time_s"]
            f = sample_players(frames, times, t)
            tids = {
                e["track_id"]
                for e in events
                if e["scene"] == f["scene"] and abs(t - e["video_time_s"]) <= 0.60
            }
            if gap_ball is not None:
                tids = set()
                if gap_ball[i]["point"] is None and f["mode"] == "wide":
                    handlers = [
                        e
                        for e in r["entities"]
                        if e["class_id"] == 4 and e["confidence"] >= 0.45
                    ]
                    matches = []
                    for person in f["players"]:
                        score = max(
                            (box_iou(person["box"], e["box"]) for e in handlers),
                            default=0,
                        )
                        if score >= 0.5:
                            matches.append((score, person["track_id"]))
                    matches.sort(reverse=True)
                    if matches and (
                        len(matches) == 1 or matches[0][0] - matches[1][0] >= 0.15
                    ):
                        tids = {matches[0][1]}
            entities = list(old[i]["entities"])
            crops = []
            if tids and f["mode"] == "wide":
                target = round(t * fps)
                while cursor < target:
                    cap.grab()
                    cursor += 1
                ok, img = cap.read()
                cursor += 1
                if not ok:
                    raise RuntimeError(t)
                for person in f["players"]:
                    if person["track_id"] not in tids:
                        continue
                    b = person["box"]
                    h = b[3] - b[1]
                    x = (b[0] + b[2]) / 2
                    if not 75 < h < 510:
                        continue
                    l = max(0, int(x - 0.65 * h))
                    rr = min(1920, int(x + 0.65 * h))
                    top = max(0, int(b[1] + 0.34 * h))
                    bot = min(1080, int(b[3] + 0.20 * h))
                    if rr - l < 70 or bot - top < 70:
                        continue
                    crops.append([l, top, rr, bot])
                    count += 1
                    for e in model.predict(img[top:bot, l:rr]):
                        if e["class_id"] != 0:
                            continue
                        q = e["box"]
                        e["box"] = [q[0] + l, q[1] + top, q[2] + l, q[3] + top]
                        e["source"] = "RFDETR_floor_ROI_15fps"
                        entities.append(e)
                        balls += 1
            stream.write(
                json.dumps(
                    {
                        "index": i,
                        "video_time_s": t,
                        "entities": entities,
                        "floor_crops": crops,
                    }
                )
                + "\n"
            )
            if i % 450 == 0:
                print(
                    f"Floor ROI {i}/{len(raw)} crops={count} proposals={balls}",
                    flush=True,
                )
    cap.release()
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    meta = {
        "inferred_crops": count,
        "new_raw_ball_proposals": balls,
        "selection": "Frozen automatic bounce proposals only",
        "reads_reviewed_events": False,
        "reads_official_statistics": False,
        "input_sha256": {
            k: sha(getattr(a, k))
            for k in ["video", "tracks", "control", "previous_roi", "weights"]
        },
    }
    if a.gap_ball:
        meta["selection"] = (
            "Neural handler-box overlap during missing-ball wide views only"
        )
        meta["gap_ball_sha256"] = sha(a.gap_ball)
    a.output.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()

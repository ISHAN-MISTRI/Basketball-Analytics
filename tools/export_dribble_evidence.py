"""Export source-frame grids for auditing frozen dribble predictions."""

import argparse, bisect, json
from pathlib import Path
import cv2, numpy as np
from basketball_ai.ball_control import sample_players


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "tracks", "ball", "predictions", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--status", choices=["detected", "possible"], default="detected")
    a = p.parse_args()
    frames = json.loads(a.tracks.read_text())["frames"]
    times = [f["t"] for f in frames]
    balls = json.loads(a.ball.read_text())["frames"]
    bt = [b["t"] for b in balls]
    events = json.loads(a.predictions.read_text())["events"]
    cap = cv2.VideoCapture(str(a.video))
    a.output.mkdir(parents=True, exist_ok=True)
    for e in [e for e in events if e["status"] == a.status][: a.limit]:
        grid = np.full((780, 1020, 3), 18, np.uint8)
        for j, delta in enumerate(np.arange(-0.4, 0.401, 0.1)):
            t = e["video_time_s"] + delta
            cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, img = cap.read()
            if not ok:
                continue
            f = sample_players(frames, times, t)
            person = next(
                (p for p in f["players"] if p["track_id"] == e["track_id"]), None
            )
            ball = balls[max(0, bisect.bisect_right(bt, t) - 1)]
            point = ball["point"]
            if person:
                x, y, x2, y2 = map(int, person["box"])
                cv2.rectangle(img, (x, y), (x2, y2), (255, 220, 80), 2)
                l = max(0, x - 85)
                r = min(img.shape[1], x2 + 85)
                top = max(0, y - 30)
                bot = min(img.shape[0], y2 + 40)
            else:
                l, r, top, bot = 0, img.shape[1], 0, img.shape[0]
            if point is not None:
                cv2.circle(img, tuple(np.rint(point).astype(int)), 10, (0, 240, 255), 2)
            crop = img[top:bot, l:r]
            s = min(330 / crop.shape[1], 225 / crop.shape[0])
            crop = cv2.resize(crop, None, fx=s, fy=s)
            panel = np.full((260, 340, 3), 18, np.uint8)
            panel[30 : 30 + crop.shape[0], : crop.shape[1]] = crop
            cv2.putText(
                panel,
                f'{t:.2f}s {ball["status"]}',
                (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (230, 235, 240),
                1,
            )
            grid[
                (j // 3) * 260 : (j // 3 + 1) * 260, (j % 3) * 340 : (j % 3 + 1) * 340
            ] = panel
        cv2.imwrite(str(a.output / (e["id"] + ".jpg")), grid)
        print(e["id"], e["video_time_s"], flush=True)
    cap.release()


if __name__ == "__main__":
    main()

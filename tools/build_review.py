"""Build local tracks, unconfirmed action proposals and a review video from frozen detections.

This is deliberately independent of rosters and official scoring. Track IDs are
local trajectories, not player identities. Action classes are not counted shots.
"""

import argparse
from collections import Counter, defaultdict
import csv, json, subprocess
from pathlib import Path
import cv2
import numpy as np
import supervision as sv
from trackers import ByteTrackTracker


def team_colour(frame, box):
    x1, y1, x2, y2 = map(int, box)
    w = x2 - x1
    h = y2 - y1
    crop = frame[
        max(0, y1 + int(0.20 * h)) : max(0, y1 + int(0.48 * h)),
        max(0, x1 + int(0.25 * w)) : max(0, x2 - int(0.25 * w)),
    ]
    if not crop.size:
        return "unknown", 0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    light = float(np.mean((v > 160) & (s < 65)))
    dark = float(np.mean(v < 100))
    if light > 0.30 and light > dark:
        return "CAN", light
    if dark > 0.30 and dark > light:
        return "FRA", dark
    return "unknown", max(light, dark)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-offset", type=float, default=648)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((a.run / "detections.meta.json").read_text())
    fps = meta["sample_fps"]
    tracker = ByteTrackTracker(
        frame_rate=fps,
        lost_track_buffer=30,
        minimum_consecutive_frames=2,
        track_activation_threshold=0.35,
        high_conf_det_threshold=0.35,
    )
    cap = cv2.VideoCapture(str(a.video))
    srcfps = cap.get(cv2.CAP_PROP_FPS)
    votes = defaultdict(Counter)
    tracks = []
    actions = []
    counts = []
    last_action = {}
    previous = None
    previous_hist = None
    cut_count = 0
    current = 0
    temporary = a.output / "review_silent.mp4"
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1600, 900)
    )
    for line in (a.run / "detections.jsonl").open():
        record = json.loads(line)
        t = record["video_time_s"]
        target = round(t * srcfps)
        if current == 0 and target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
            current = target
        while current < target:
            if not cap.grab():
                raise RuntimeError("Unexpected end of source video")
            current += 1
        ok, frame = cap.read()
        current += 1
        if not ok:
            raise RuntimeError(f"Cannot decode {t}")
        # Reset trajectories across camera cuts; never carry identities through a cut.
        thumb = cv2.cvtColor(cv2.resize(frame, (96, 54)), cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(
            cv2.resize(frame[: int(frame.shape[0] * 0.85)], (192, 96)),
            cv2.COLOR_BGR2HSV,
        )
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        # Camera pans alter pixel differences heavily but largely preserve the colour histogram.
        cut = (
            previous is not None
            and float(np.mean(cv2.absdiff(thumb, previous))) > 20
            and cv2.compareHist(hist, previous_hist, cv2.HISTCMP_BHATTACHARYYA) > 0.43
        )
        if cut:
            tracker.reset()
            votes.clear()
            cut_count += 1
        previous = thumb
        previous_hist = hist
        entities = record["entities"]
        players = [e for e in entities if 3 <= e["class_id"] <= 7]
        # Mask scoreboard and crowd: require player floor point inside broadcast play region.
        players = [
            e
            for e in players
            if e["box"][3] < frame.shape[0] * 0.88
            and e["box"][3] > frame.shape[0] * 0.32
            and e["box"][3] - e["box"][1] > 65
        ]
        detections = sv.Detections(
            xyxy=np.array([e["box"] for e in players], dtype=np.float32).reshape(-1, 4),
            confidence=np.array([e["confidence"] for e in players]),
            class_id=np.array([e["class_id"] for e in players], dtype=int),
        )
        tracked = tracker.update(detections)
        frame_tracks = []
        for box, tid in zip(tracked.xyxy, tracked.tracker_id):
            if int(tid) < 0:
                continue  # Unconfirmed tracker outputs are not identities.
            team, quality = team_colour(frame, box)
            if team != "unknown":
                votes[int(tid)][team] += quality
            total = sum(votes[int(tid)].values())
            winner = votes[int(tid)].most_common(1)
            team = winner[0][0] if winner and winner[0][1] / total > 0.7 else "unknown"
            identity = f"C{cut_count}-T{int(tid)}"
            b = list(map(float, box))
            colour = (
                (230, 185, 80)
                if team == "CAN"
                else (210, 100, 230) if team == "FRA" else (170, 170, 170)
            )
            frame_tracks.append(
                {
                    "track_id": identity,
                    "team_proposal": team,
                    "box": b,
                    "identity_status": "unresolved",
                }
            )
            x1, y1, x2, y2 = map(int, b)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(
                frame,
                f"{team} {identity}",
                (x1, max(25, y1 - 7)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                colour,
                2,
            )
        for entity in entities:
            if entity["class_id"] in (0, 1):
                x1, y1, x2, y2 = map(int, entity["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 210, 255), 2)
            if entity["class_id"] in (5, 6) and entity["confidence"] >= 0.45:
                box = np.array(entity["box"])
                center = (box[:2] + box[2:]) / 2
                nearest = min(
                    frame_tracks,
                    key=lambda tr: np.linalg.norm(
                        (np.array(tr["box"][:2]) + np.array(tr["box"][2:])) / 2 - center
                    ),
                    default=None,
                )
                track = nearest["track_id"] if nearest else None
                key = (track, entity["class_id"])
                if t - last_action.get(key, -100) > 2:
                    last_action[key] = t
                    eid = f"candidate-{len(actions)+1:04d}"
                    actions.append(
                        {
                            "id": eid,
                            "video_time_s": t,
                            "youtube_time_s": t + a.source_offset,
                            "track_id": track,
                            "action_class": entity["class_name"],
                            "confidence": entity["confidence"],
                            "status": "pending",
                            "player_id": None,
                            "made": None,
                            "shot_value": None,
                        }
                    )
                    cv2.imwrite(str(a.output / f"{eid}.jpg"), frame)
        tracks.append({"video_time_s": t, "tracks": frame_tracks})
        counts.append(
            {
                "video_time_s": t,
                "player_tracks": len(frame_tracks),
                "ball_detected": any(e["class_id"] in (0, 1) for e in entities),
            }
        )
        display = cv2.resize(frame, (1600, 900))
        cv2.rectangle(display, (0, 0), (1600, 74), (24, 22, 20), -1)
        cv2.putText(
            display,
            "FRANCE v CANADA | VIDEO-ONLY DEVELOPMENT BASELINE",
            (24, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            display,
            f"Clip {t:06.1f}s | Track IDs are NOT player names | Shots/outcomes: pending review",
            (24, 59),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (180, 210, 245),
            1,
        )
        writer.write(display)
    writer.release()
    cap.release()
    (a.output / "tracks.jsonl").write_text(
        "\n".join(json.dumps(r) for r in tracks) + "\n"
    )
    (a.output / "action_candidates.json").write_text(json.dumps(actions, indent=2))
    with (a.output / "action_review.csv").open("w", newline="") as f:
        fields = [
            "id",
            "video_time_s",
            "youtube_time_s",
            "track_id",
            "action_class",
            "confidence",
            "status",
            "player_id",
            "made",
            "shot_value",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(actions)
    summary = {
        "sampled_frames": len(counts),
        "ball_detection_frame_fraction": sum(r["ball_detected"] for r in counts)
        / len(counts),
        "mean_local_tracks_per_frame": float(
            np.mean([r["player_tracks"] for r in counts])
        ),
        "cut_resets": cut_count,
        "action_proposals": len(actions),
        "confirmed_shots": None,
        "named_players": 0,
        "warning": "Detection coverage is not accuracy; action proposals are not scored shot attempts. Team colours are heuristic and unvalidated.",
    }
    (a.output / "tracking_summary.json").write_text(json.dumps(summary, indent=2))
    cards = "".join(
        f'<article><h3>{r["id"]} · clip {r["video_time_s"]:.1f}s</h3><img src="{r["id"]}.jpg"><p>{r["action_class"]}, confidence {r["confidence"]:.2f}; {r["track_id"]}. Outcome and identity pending.</p><a href="https://www.youtube.com/watch?v=LW87yF2KZ-U&t={int(r["youtube_time_s"])}s">Source video</a></article>'
        for r in actions
    )
    (a.output / "review.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>France–Canada evidence review</title><style>body{font:16px system-ui;background:#eef1f5;margin:32px;color:#18202d}article{background:white;border:1px solid #ccd3dd;padding:20px;margin:20px 0}img{max-width:100%;width:960px}pre{white-space:pre-wrap}</style><h1>France–Canada evidence review</h1><p>Raw model proposals for human review. No official box-score values are used. This is an excerpt, not a full-game statistical report.</p><pre>'
        + json.dumps(summary, indent=2)
        + "</pre>"
        + cards,
        encoding="utf-8",
    )
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(temporary),
            "-c:v",
            "libx264",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(a.output / "France Canada - AI baseline review.mp4"),
        ],
        check=True,
    )
    temporary.unlink()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

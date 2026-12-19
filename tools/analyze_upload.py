"""Real, bounded upload worker. No official statistics or saved-game outputs are inputs."""

import argparse
from collections import Counter, defaultdict
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
from basketball_ai.model import Detector, sha256
from basketball_ai.workspace import read_json, save_json, write_rows
from basketball_ai.stats import METRICS
from basketball_ai.jersey_ownership import number_owner
from basketball_ai.automatic_shooting import identity_at
from basketball_ai.scoreboard import validate_scoreboard
from basketball_ai.media_runtime import ffmpeg_executable


def progress(stage, percent):
    print(
        "WORKSPACE_PROGRESS " + json.dumps(dict(stage=stage, progress=percent)),
        flush=True,
    )


def run(command):
    if command[0] == "ffmpeg":
        command = [ffmpeg_executable(), *command[1:]]
    subprocess.run(list(map(str, command)), check=True)


def normalized_clip(source, destination, start, duration):
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-ss",
            start,
            "-i",
            source,
            "-t",
            duration,
            "-vf",
            "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2",
            "-r",
            "24",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "22",
            destination,
        ]
    )


def infer(video, root, repo, record, roster):
    import torch
    import easyocr
    import supervision as sv
    from trackers import ByteTrackTracker
    from ultralytics import YOLO
    from refine_sample import appearance, iou

    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector(repo / "models/checkpoint_best_ema.pth", 0.3, device)
    pose = YOLO(str(repo / "models/yolo11n-pose.pt"))
    reader = easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory=str(repo / "models/easyocr"),
        download_enabled=False,
    )
    tracker = ByteTrackTracker(
        frame_rate=12,
        lost_track_buffer=12,
        minimum_consecutive_frames=2,
        track_activation_threshold=0.35,
        high_conf_det_threshold=0.35,
    )
    lookup = {(p["team"], p["jersey"]): p["player_id"] for p in roster}
    capture = cv2.VideoCapture(str(video))
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    duration = capture.get(cv2.CAP_PROP_FRAME_COUNT) / source_fps
    total = max(1, int(duration * 12))
    frames, balls, observations, clocks, wrist_cues = [], [], [], [], []
    votes = defaultdict(Counter)
    scene = cursor = 0
    last_gray = None
    last_hist = None
    last_ball = None
    last_native = -100
    last_scoreboard = -100
    with (root / "detections.jsonl").open("w", encoding="utf-8") as stream:
        for index in range(total):
            t = round(index / 12, 5)
            target = round(t * source_fps)
            while cursor < target:
                if not capture.grab():
                    raise RuntimeError("Unexpected end of video")
                cursor += 1
            ok, image = capture.read()
            cursor += 1
            if not ok:
                raise RuntimeError(f"Cannot decode video at {t}")
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist(
                [cv2.resize(image, (192, 108))],
                [0, 1],
                None,
                [16, 16],
                [0, 256, 0, 256],
            )
            cv2.normalize(hist, hist)
            cut = (
                last_hist is not None
                and cv2.compareHist(hist, last_hist, cv2.HISTCMP_BHATTACHARYYA) > 0.5
            )
            if cut:
                scene += 1
                tracker.reset()
                votes.clear()
                last_ball = None
            last_hist = hist
            entities = detector.predict(image)
            stream.write(
                json.dumps(dict(index=index, video_time_s=t, entities=entities)) + "\n"
            )
            stream.flush()
            players = [
                e
                for e in entities
                if 3 <= e["class_id"] <= 7
                and 270 < e["box"][3] < 1040
                and 65 < e["box"][3] - e["box"][1] < 850
            ]
            tracked = tracker.update(
                sv.Detections(
                    xyxy=np.array([e["box"] for e in players], np.float32).reshape(
                        -1, 4
                    ),
                    confidence=np.array([e["confidence"] for e in players]),
                    class_id=np.zeros(len(players), dtype=int),
                )
            )
            people = []
            for box, track_id in zip(tracked.xyxy, tracked.tracker_id):
                if int(track_id) < 0:
                    continue
                key = f"S{scene}-T{int(track_id)}"
                light, dark = appearance(image, box)
                team = (
                    record["light_team"]
                    if light > 0.4 and light > dark * 1.6
                    else (
                        record["dark_team"]
                        if dark > 0.4 and dark > light * 1.6
                        else None
                    )
                )
                if team:
                    votes[key][team] += 1
                best = votes[key].most_common(1)
                if (
                    best
                    and best[0][1] >= 3
                    and best[0][1] / sum(votes[key].values()) > 0.85
                ):
                    team = best[0][0]
                people.append(
                    dict(
                        track_id=key,
                        team=team,
                        box=list(map(float, box)),
                        source="detected",
                        team_from_current_torso_image=True,
                    )
                )
            mode = (
                "closeup"
                if len(people) < 3
                and any(p["box"][3] - p["box"][1] > 550 for p in people)
                else "wide"
            )
            f = dict(
                t=t,
                scene=scene,
                mode=mode,
                players=people,
                rims=[e["box"] for e in entities if e["class_id"] == 9],
            )
            detected = [e for e in entities if e["class_id"] in (0, 1)]
            point = None
            status = "unknown"
            confidence = None
            if detected and mode == "wide":

                def rank(entity):
                    center = (np.array(entity["box"][:2]) + entity["box"][2:]) / 2
                    penalty = (
                        min(np.linalg.norm(center - last_ball) / 500, 0.4)
                        if last_ball is not None
                        else 0
                    )
                    return entity["confidence"] - penalty

                pick = max(detected, key=rank)
                point = ((np.array(pick["box"][:2]) + pick["box"][2:]) / 2).tolist()
                status = "detected"
                confidence = pick["confidence"]
                last_native = t
            elif (
                last_ball is not None
                and last_gray is not None
                and t - last_native <= 0.25
                and not cut
                and mode == "wide"
            ):
                seed = np.array([[last_ball]], dtype=np.float32)
                forward, good, _ = cv2.calcOpticalFlowPyrLK(
                    last_gray, gray, seed, None, winSize=(21, 21), maxLevel=2
                )
                if good is not None and good[0, 0]:
                    back, back_good, _ = cv2.calcOpticalFlowPyrLK(
                        gray, last_gray, forward, None, winSize=(21, 21), maxLevel=2
                    )
                    q = forward[0, 0]
                    if (
                        back_good[0, 0]
                        and np.linalg.norm(back[0, 0] - seed[0, 0]) < 1.5
                        and np.linalg.norm(q - last_ball) < 120
                    ):
                        point = q.astype(float).tolist()
                        status = "image_tracked"
            last_ball = np.array(point) if point is not None else None
            last_gray = gray
            ball = dict(
                t=t,
                scene=scene,
                mode=mode,
                point=point,
                status=status,
                confidence=confidence,
                handler_boxes=[e["box"] for e in entities if e["class_id"] == 4],
                source=(
                    "neural_detection"
                    if status == "detected"
                    else "bounded_forward_backward_flow" if point else "unobserved"
                ),
            )
            if mode == "wide":
                results = pose.predict(
                    image,
                    imgsz=1280,
                    device=0 if device == "cuda" else "cpu",
                    half=device == "cuda",
                    conf=0.3,
                    verbose=False,
                )[0]
                for box, kps in zip(
                    results.boxes.xyxy.cpu().numpy(),
                    results.keypoints.data.cpu().numpy(),
                ):
                    matches = sorted(
                        [
                            (iou(box, np.array(p["box"])), j)
                            for j, p in enumerate(people)
                        ],
                        reverse=True,
                    )
                    if (
                        not matches
                        or matches[0][0] < 0.45
                        or len(matches) > 1
                        and matches[0][0] - matches[1][0] < 0.12
                    ):
                        continue
                    person = people[matches[0][1]]
                    person["keypoints"] = kps.tolist()
                    h = person["box"][3] - person["box"][1]
                    if point is not None:
                        shoulders = [kps[j, 1] for j in [5, 6] if kps[j, 2] > 0.35]
                        for wrist, elbow in [(9, 7), (10, 8)]:
                            if (
                                shoulders
                                and kps[wrist, 2] > 0.4
                                and kps[elbow, 2] > 0.3
                                and np.linalg.norm(kps[wrist, :2] - point) < h * 0.25
                                and kps[wrist, 1] < np.mean(shoulders) + h * 0.08
                                and kps[wrist, 1] < kps[elbow, 1] + h * 0.05
                            ):
                                wrist_cues.append(
                                    dict(
                                        t=t,
                                        type="wrist_ball_release",
                                        confidence=float(kps[wrist, 2]),
                                        track_id=person["track_id"],
                                        player_id=None,
                                        point=point,
                                    )
                                )
                                break
            if index % 6 == 0 and lookup:
                for entity in entities:
                    if entity["class_id"] != 2 or entity["confidence"] < 0.4:
                        continue
                    owner = number_owner(f, entity["box"])
                    if owner is None or owner["team"] is None:
                        continue
                    x, y, r, b = map(int, entity["box"])
                    if r - x < 6 or b - y < 10:
                        continue
                    crop = image[
                        max(0, y - 2) : min(1080, b + 2),
                        max(0, x - 2) : min(1920, r + 2),
                    ]
                    if not crop.size:
                        continue
                    crop = cv2.resize(
                        crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC
                    )
                    readings = reader.readtext(
                        crop, allowlist="0123456789", detail=1, paragraph=False
                    )
                    if len(readings) != 1:
                        continue
                    _, number, score = readings[0]
                    pid = lookup.get((owner["team"], number))
                    if pid and score >= 0.85:
                        observations.append(
                            dict(
                                video_time_s=t,
                                track_id=owner["track_id"],
                                player_id=pid,
                                jersey=number,
                                ocr_confidence=float(score),
                                source="automatic_number_crop_OCR",
                            )
                        )
            if record["profile"] == "france-canada" and t - last_scoreboard >= 5:
                import re

                row = dict(
                    video_time_s=t,
                    source="video_scoreboard_ocr",
                    status="unvalidated",
                    raw={},
                )
                for name, (x, y, r, b) in {
                    "CAN": (0.451, 0.866, 0.490, 0.918),
                    "FRA": (0.510, 0.866, 0.548, 0.918),
                    "period": (0.655, 0.866, 0.697, 0.918),
                    "clock": (0.713, 0.866, 0.760, 0.918),
                }.items():
                    crop = cv2.resize(
                        image[
                            int(y * 1080) : int(b * 1080), int(x * 1920) : int(r * 1920)
                        ],
                        None,
                        fx=2,
                        fy=2,
                    )
                    allowed = (
                        "0123456789:stndrdthOT"
                        if name == "period"
                        else "0123456789:" if name == "clock" else "0123456789"
                    )
                    raw = "".join(
                        r[1]
                        for r in reader.readtext(
                            crop, allowlist=allowed, detail=1, paragraph=False
                        )
                    )
                    row["raw"][name] = raw
                    row[name] = (
                        int(raw)
                        if name in ("CAN", "FRA") and re.fullmatch(r"\d{1,3}", raw)
                        else (raw or None) if name in ("period", "clock") else None
                    )
                clocks.append(row)
                last_scoreboard = t
            frames.append(f)
            balls.append(ball)
            if index % 24 == 0:
                progress(
                    f"Detecting players, ball and jerseys · {index+1}/{total} frames",
                    round(5 + 65 * (index + 1) / total, 1),
                )
    capture.release()
    save_json(
        root / "tracks.json",
        dict(
            frames=frames,
            identity_observations=observations,
            identity_evidence="raw-ocr",
        ),
    )
    save_json(
        root / "ball.json",
        dict(frames=balls, sample_fps=12, reads_official_statistics=False),
    )
    save_json(root / "scoreboard.json", clocks)
    save_json(
        root / "court.json",
        {
            "frames": [dict(t=f["t"], scene=f["scene"], H=None) for f in frames],
            "source": "uncalibrated_new_upload",
            "reads_official_statistics": False,
        },
    )
    del detector, pose, reader
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return frames, balls, observations, wrist_cues


def render(video, root, record, frames, balls, observations, shots, control, roster):
    from PIL import Image, ImageDraw
    from render_client_sample import (
        BG,
        PANEL,
        FG,
        MUTED,
        GREEN,
        GOLD,
        label,
        base_court,
        annotate_film,
    )

    names = {p["player_id"]: p for p in roster}
    by_track = defaultdict(list)
    for row in observations:
        by_track[row["track_id"]].append(row)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    temp = root / "annotated_silent.mp4"
    writer = cv2.VideoWriter(
        str(temp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1920, 1080)
    )
    if not writer.isOpened():
        raise RuntimeError("Video encoder could not start")
    try:
        for i in range(count):
            ok, image = capture.read()
            if not ok:
                break
            t = i / fps
            j = min(len(frames) - 1, int(t * 12))
            f = frames[j]
            identity = {}
            for person in f["players"]:
                item = identity_at(by_track, person["track_id"], t, person["team"])
                if item:
                    identity[person["track_id"]] = {
                        **item,
                        **names[item["player_id"]],
                        "start_s": t,
                        "end_s": t + 0.1,
                    }
            film, _ = annotate_film(
                image, f["players"], identity, t, balls[j], f["mode"] == "closeup"
            )
            canvas = Image.new("RGB", (1920, 1080), BG)
            d = ImageDraw.Draw(canvas)
            label(d, "FILM ROOM", (32, 27), 20, GREEN, True)
            label(d, record["name"][:65], (32, 65), 32, FG, True)
            label(
                d,
                f"VIDEO ANALYSIS   /   {t//60:02.0f}:{t%60:04.1f}",
                (32, 115),
                18,
                MUTED,
            )
            canvas.paste(
                Image.fromarray(cv2.cvtColor(film, cv2.COLOR_BGR2RGB)), (32, 170)
            )
            base_court(canvas, (1352, 170, 512, 285))
            label(d, "COURT CALIBRATION NEEDED", (1380, 475), 19, GOLD, True)
            label(d, "No inferred player positions shown", (1380, 510), 17, MUTED)
            done = [e for e in shots["events"] if e["confirmed_after_s"] <= t]
            for y, title, value in [
                (590, "SHOT PROPOSALS", len(done)),
                (
                    710,
                    "DRIBBLE DETECTIONS",
                    control["frames"][j]["cumulative"]["detected_dribbles"],
                ),
            ]:
                d.rounded_rectangle((1352, y, 1864, y + 100), radius=12, fill=PANEL)
                label(d, title, (1375, y + 15), 16, MUTED, True)
                label(d, str(value), (1375, y + 38), 34, FG, True)
            label(d, "VIDEO-DERIVED COUNTS · PARTIAL", (32, 945), 19, GREEN, True)
            label(
                d,
                "Player names require repeated jersey evidence. Unresolved shots remain in the event CSV.",
                (32, 987),
                21,
                MUTED,
            )
            writer.write(cv2.cvtColor(np.array(canvas), cv2.COLOR_RGB2BGR))
            if i % 120 == 0:
                progress(
                    f"Rendering annotated video · {i+1}/{count} frames",
                    round(83 + 15 * (i + 1) / count, 1),
                )
    finally:
        capture.release()
        writer.release()
    run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-i",
            temp,
            "-i",
            video,
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "21",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            root / "Annotated video.mp4",
        ]
    )


def main():
    parser = argparse.ArgumentParser()
    for key in ["video", "project", "repo"]:
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    root = args.project
    repo = args.repo
    record = read_json(root / "project.json")
    roster = read_json(root / "roster.json")
    video = root / "clip.mp4"
    normalized_clip(args.video, video, record["start_s"], record["duration_s"])
    progress("Loading local detector, pose and OCR models", 4)
    frames, balls, observations, wrists = infer(video, root, repo, record, roster)
    progress("Grouping shot releases and measuring ball control", 72)
    run(
        [
            sys.executable,
            repo / "tools/propose_sample_shots.py",
            "--detections",
            root / "detections.jsonl",
            "--tracks",
            root / "tracks.json",
            "--scoreboard",
            root / "scoreboard.json",
            "--output",
            root / "proposals.json",
        ]
    )
    proposals = read_json(root / "proposals.json")
    for cue in wrists:
        overlapping = [
            e
            for e in proposals["episodes"]
            if e["start_s"] - 2 <= cue["t"] <= e["end_s"] + 0.5
        ]
        if overlapping:
            min(overlapping, key=lambda e: abs(e["start_s"] - cue["t"]))["cues"].append(
                cue
            )
        else:
            proposals["episodes"].append(
                dict(
                    id=f"wrist-extra-{len(proposals['episodes'])+1}",
                    start_s=cue["t"],
                    end_s=cue["t"] + 0.3,
                    cues=[cue],
                    status="pending_model_decision",
                    player_id=None,
                    made=None,
                    shot_value=None,
                )
            )
    save_json(root / "proposals.json", proposals)
    run(
        [
            sys.executable,
            repo / "tools/predict_ball_control.py",
            "--tracks",
            root / "tracks.json",
            "--ball",
            root / "ball.json",
            "--scoreboard",
            root / "scoreboard.json",
            "--roster",
            root / "roster.json",
            "--output",
            root / "control",
            "--temporal-control",
            "--track-consensus",
        ]
    )
    run(
        [
            sys.executable,
            repo / "tools/predict_video_shooting.py",
            "--detections",
            root / "detections.jsonl",
            "--tracks",
            root / "tracks.json",
            "--ball",
            root / "ball.json",
            "--scoreboard",
            root / "scoreboard.json",
            "--court",
            root / "court.json",
            "--proposals",
            root / "proposals.json",
            "--roster",
            root / "roster.json",
            "--control",
            root / "control/possession_dribbles.json",
            "--output",
            root / "shots",
            "--causal-release",
            "--temporal-evidence",
            "--track-consensus",
            "--event-ownership",
            "--split-releases",
        ]
    )
    shots = read_json(root / "shots/predictions.json")
    control = read_json(root / "control/possession_dribbles.json")
    from build_meeting_packet import ai_box_rows

    rows = ai_box_rows(roster, shots["player_counts"], control["player_dribbles"])
    for row in rows:
        row.update(
            scope=f"Video [{record['start_s']},{record['start_s']+record['duration_s']}) seconds",
            source="automatic_video_detections",
            DRIBBLES=row.get("AI_detected_dribbles"),
            SUBSTITUTIONS=None,
        )
    write_rows(root / "AI player box score.csv", rows)
    event_rows = []
    for event in shots["events"] + control["events"]:
        who = next((p for p in roster if p["player_id"] == event.get("player_id")), {})
        event_rows.append(
            {
                "event_id": event["id"],
                "type": event["type"],
                "video_time_s": event["video_time_s"],
                "source_video_time_s": round(
                    event["video_time_s"] + record["start_s"], 5
                ),
                "name": who.get("name"),
                "team": event.get("team"),
                "jersey": who.get("jersey"),
                "made": event.get("made"),
                "shot_value": event.get("shot_value"),
                "status": event["status"],
                "source": "automatic_video_detections",
            }
        )
    write_rows(root / "AI timestamped events.csv", event_rows)
    write_rows(root / "AI player dribbles.csv", control["player_dribbles"])
    if not event_rows:
        (root / "AI timestamped events.csv").write_text(
            "event_id,type,video_time_s,name,team,jersey,made,shot_value,status,source\n"
        )
    if not rows:
        (root / "AI player box score.csv").write_text(
            ",".join(
                [
                    "player_id",
                    "name",
                    "team",
                    "jersey",
                    *METRICS,
                    "DRIBBLES",
                    "SUBSTITUTIONS",
                ]
            )
            + "\n"
        )
    progress("Rendering the annotated video", 82)
    render(video, root, record, frames, balls, observations, shots, control, roster)
    result = dict(
        roster=roster,
        datasets={"ai": rows},
        events={"ai": shots["events"]},
        reports=[],
        video="Annotated video.mp4",
        video_source="Automatic video-derived overlays; new footage requires its own court calibration",
        control=control["summary"],
        summary=dict(
            shots=len(shots["events"]),
            named_shots=sum(bool(e.get("player_id")) for e in shots["events"]),
            dribbles=control["summary"]["detected_dribbles"],
            named_dribbles=sum(
                e["status"] == "detected" and bool(e.get("player_id"))
                for e in control["events"]
            ),
            control_coverage=control["summary"]["live_view_control_coverage_pct"],
        ),
        limitations=[
            "This new upload was processed by the local models; saved France–Canada statistics were not reused.",
            "Without per-clip court calibration, 2D positions and geometric shot values remain unavailable.",
            "The scoreboard profile supports the tested France–Canada Q1 graphic only. Generic footage has unconfirmed game-clock/score fields.",
            "Player naming requires a roster and repeated visible jersey evidence. All-stat completeness is not established.",
        ],
    )
    save_json(root / "results.json", result)
    save_json(
        root / "Analysis manifest.json",
        dict(
            source_sha256=record["source_sha256"],
            decoded_clip_sha256=sha256(video),
            detector_sha256=sha256(repo / "models/checkpoint_best_ema.pth"),
            pose_sha256=sha256(repo / "models/yolo11n-pose.pt"),
            reads_official_statistics=False,
            reads_saved_game_predictions=False,
            source_start_s=record["start_s"],
            duration_s=record["duration_s"],
            sample_fps=12,
            analysis_device=(
                "cuda" if __import__("torch").cuda.is_available() else "cpu"
            ),
            ocr_device="cpu",
            sampled_frames=len(frames),
            neural_ball_frames=sum(b["status"] == "detected" for b in balls),
            image_tracked_ball_frames=sum(
                b["status"] == "image_tracked" for b in balls
            ),
            raw_number_readings=len(observations),
            new_model_training=False,
            external_AI_API_used=False,
            all_stats_complete=False,
        ),
    )
    with zipfile.ZipFile(
        root / "Data and reports.zip", "w", zipfile.ZIP_DEFLATED
    ) as archive:
        for path in root.iterdir():
            if path.suffix == ".csv" or path.name == "Analysis manifest.json":
                archive.write(path, path.name)
    progress("Analysis ready", 100)


if __name__ == "__main__":
    main()

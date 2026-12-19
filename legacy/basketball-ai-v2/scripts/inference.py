# -*- coding: utf-8 -*-
"""
scripts/inference.py
====================
Upgraded Full End-to-End Basketball AI Tactical Analytics & Broadcast Radar Pipeline.

Features:
- RF-DETR Multi-Class Detection (Players, Referees, Ball, Jersey Numbers, Rim, Possession)
- Multi-Object Tracking with ID Stability and Foot Position History
- Dedicated Ball Trajectory & Velocity Smoothing
- Automatic Team Jersey Color Clustering (Warriors vs Lakers)
- Jersey Number OCR & Multi-Frame Consensus Locking
- Real-Time Homography Perspective Projection to 2D Tactical Basketball Court Radar
- 🔥 BALL HANDLER Luminous Silhouette Masking & Spotlight HUD
- Top Match Scoreboard HUD (Game Clock, Shot Clock, Scores, Possession)
- Bottom Executive Dashboard: 2D Court Radar + Live Game Telemetry & Analytics Panel
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from pathlib import Path
from typing import Optional, Dict, List, Tuple

# Block TensorFlow to prevent NumPy 2.x C-API crashes on Windows
os.environ["USE_TF"] = "0"
os.environ["USE_TORCH"] = "1"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
sys.modules["tensorflow"] = None

import cv2
import numpy as np
import torch
import supervision as sv

# Path setup
_SCRIPT_DIR = Path(__file__).resolve().parent
_BA_DIR     = _SCRIPT_DIR.parent
_SRC_DIR    = _BA_DIR / "src"
for _p in (_SRC_DIR, _BA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from detection.detector import (
    BasketballDetector,
    match_jerseys_to_players,
    compute_ios,
)
from tracking.tracker import BasketballTracker, BallTracker
from clustering.team_classifier import TeamClassifier
from homography.transformer import CourtTransformer
from visualization.draw import (
    draw_perspective_pedestal,
    draw_player_badge,
    draw_ball_handler_spotlight,
    draw_ball_visual,
    draw_referee_visual,
    draw_radar_entity,
    draw_radar_ball,
    build_tactical_dashboard,
    TEAM_COLORS_BGR,
)


try:
    from ocr.jersey_reader import JerseyOCRReader
except Exception:
    JerseyOCRReader = None

warnings.filterwarnings("ignore")


class BasketballTacticalPipeline:
    """
    Broadcast-Grade Basketball AI Tactical Pipeline.
    """

    def __init__(
        self,
        weights_path: str | Path,
        team_a_name: str = "GSW",
        team_b_name: str = "LAL",
        confidence_threshold: float = 0.32,
        max_frames: int = 300,
        device: str = "auto",
        enable_ocr: bool = True,
    ):
        self.max_frames = max_frames
        self.team_a_name = team_a_name
        self.team_b_name = team_b_name

        if sys.platform.startswith("win"):
            try:
                sys.stdout.reconfigure(encoding="utf-8")
            except Exception:
                pass

        print("\n" + "=" * 65)
        print("  [+] BASKETBALL AI TACTICAL ANALYTICS & 2D COURT RADAR PIPELINE")
        print("=" * 65 + "\n")



        # 1. Detector
        self.detector = BasketballDetector(
            weights_path=weights_path,
            confidence_threshold=confidence_threshold,
            device=device,
        )

        # 2. Trackers
        self.player_tracker = BasketballTracker(iou_threshold=0.3, lost_track_buffer=30)
        self.ref_tracker = BasketballTracker(iou_threshold=0.3, lost_track_buffer=30)
        self.ball_tracker = BallTracker(max_missed_frames=15)

        # 3. Team Classifier
        self.team_classifier = TeamClassifier(
            team_names={0: team_a_name, 1: team_b_name}
        )
        self.team_fit_crops: List[np.ndarray] = []
        self.team_fit_done = False

        # 4. 2D Court Radar Homography Transformer
        self.transformer = CourtTransformer(radar_w=560, radar_h=595, theme="broadcast_dark")

        # 5. OCR
        self.enable_ocr = enable_ocr
        self.ocr_reader = None
        if self.enable_ocr and JerseyOCRReader is not None:
            try:
                self.ocr_reader = JerseyOCRReader(gpu=torch.cuda.is_available())
                print("[OCR] Jersey OCR Reader initialized.")
            except Exception as e:
                print(f"[OCR] EasyOCR initialization skipped: {e}")

        # Live Game Telemetry State
        self.possession_frames: Dict[int, int] = {0: 1, 1: 1}  # team 0 vs 1
        self.current_possession_team: int = 0
        self.current_ball_handler_id: Optional[int] = None
        self.shot_clock: float = 24.0
        self.ball_speed_mph: float = 0.0
        self._last_court_ball_pos: Optional[Tuple[float, float]] = None


    def run(self, source_path: str | Path, output_path: str | Path) -> Dict[str, Any]:
        """
        Process input basketball video and render full broadcast tactical video.
        """
        source = Path(source_path)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        if not source.exists():
            raise FileNotFoundError(f"Input video not found: {source}")

        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or np.isnan(fps):
            fps = 30.0
        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        limit = self.max_frames if self.max_frames > 0 else total_frames

        # Layout dimensions: Main video on top (vid_w x vid_h), Tactical Dashboard on bottom (vid_w x 320)
        dash_h = 320
        out_w = vid_w
        out_h = vid_h + dash_h

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output), fourcc, fps, (out_w, out_h))

        print(f"[Pipeline] Input Video : {source.name} ({vid_w}x{vid_h} @ {fps:.1f} FPS)")
        print(f"[Pipeline] Output Video: {output.name} ({out_w}x{out_h})")
        print(f"[Pipeline] Processing  : {min(limit, total_frames)} frames...\n")

        frame_idx = 0
        t_start = time.perf_counter()
        frame_times = []

        try:
            while cap.isOpened() and frame_idx < limit:
                ret, frame = cap.read()
                if not ret:
                    break

                t0 = time.perf_counter()

                # ── A. RF-DETR Detection Pass ─────────────────────────────
                entities = self.detector.predict_all_entities(frame)
                player_dets = entities["players"]
                ref_dets = entities["referees"]
                ball_dets = entities["ball"]
                jersey_dets = entities["jersey_numbers"]

                # ── B. Multi-Object Tracking ──────────────────────────────
                tracked_players = self.player_tracker.update(player_dets, frame)
                tracked_refs = self.ref_tracker.update(ref_dets, frame)

                # ── C. Team Classifier Fitting (first ~35 frames) ─────────
                if not self.team_fit_done and len(tracked_players) > 0:
                    for box in tracked_players.xyxy:
                        x1, y1, x2, y2 = map(int, box)
                        crop = frame[max(0, y1):min(vid_h, y2), max(0, x1):min(vid_w, x2)]
                        if crop.size > 0:
                            self.team_fit_crops.append(crop)
                    if frame_idx >= 30 and len(self.team_fit_crops) >= 20:
                        self.team_classifier.fit(self.team_fit_crops)
                        self.team_fit_done = True
                        self.team_fit_crops.clear()

                # Predict team for each player using White (Warriors) vs Yellow (Lakers) colorimetry
                for i in range(len(tracked_players)):
                    tid = int(tracked_players.tracker_id[i])
                    t_ent = self.player_tracker.get_entity(tid)
                    if t_ent is not None:
                        box = tracked_players.xyxy[i]
                        x1, y1, x2, y2 = map(int, box)
                        crop = frame[max(0, y1):min(vid_h, y2), max(0, x1):min(vid_w, x2)]
                        if crop.size > 0:
                            pred_team = self.team_classifier.predict(crop)
                            t_ent.vote_team(pred_team)

                # ── D. Jersey Number OCR & Matching ───────────────────────
                jersey_matches = match_jerseys_to_players(
                    jersey_detections=jersey_dets,
                    player_detections=tracked_players,
                    ios_threshold=0.45,
                )

                if self.ocr_reader is not None and len(jersey_matches) > 0:
                    for tid, jbox in jersey_matches.items():
                        t_ent = self.player_tracker.get_entity(tid)
                        if t_ent is not None and t_ent.locked_jersey is None:
                            jx1, jy1, jx2, jy2 = map(int, jbox)
                            jcrop = frame[max(0, jy1):min(vid_h, jy2), max(0, jx1):min(vid_w, jx2)]
                            if jcrop.size > 0:
                                read_num = self.ocr_reader.read(bgr_crop=jcrop, tracker_id=tid)
                                if read_num:
                                    t_ent.vote_jersey(read_num, min_votes_to_lock=2)


                # ── E. Ball Tracking & Possession Determination ───────────
                ball_pos = self.ball_tracker.update(ball_dets, frame_idx)

                # Determine Ball Handler (player in possession)
                ball_handler_id = None
                # Method 1: Check RF-DETR class 4 (player-in-possession)
                for i in range(len(tracked_players)):
                    if tracked_players.class_id[i] == 4:
                        ball_handler_id = int(tracked_players.tracker_id[i])
                        break

                # Method 2: Ball proximity to player bounding boxes
                if ball_handler_id is None and ball_pos is not None:
                    bx, by = ball_pos
                    min_dist = float("inf")
                    for i in range(len(tracked_players)):
                        pbox = tracked_players.xyxy[i]
                        # Check distance from ball to player center/torso
                        pcx = (pbox[0] + pbox[2]) / 2.0
                        pcy = (pbox[1] + pbox[3]) / 2.0
                        dist = np.hypot(bx - pcx, by - pcy)
                        # Within bounding box or nearby
                        if pbox[0] - 25 <= bx <= pbox[2] + 25 and pbox[1] - 25 <= by <= pbox[3] + 25:
                            if dist < min_dist:
                                min_dist = dist
                                ball_handler_id = int(tracked_players.tracker_id[i])

                if ball_handler_id is not None:
                    self.current_ball_handler_id = ball_handler_id
                    bh_ent = self.player_tracker.get_entity(ball_handler_id)
                    if bh_ent and bh_ent.assigned_team in (0, 1):
                        self.current_possession_team = bh_ent.assigned_team
                        self.possession_frames[bh_ent.assigned_team] += 1
                elif self.current_ball_handler_id is not None:
                    # Retain possession for brief dribble gaps
                    pass

                # Update shot clock
                self.shot_clock = max(1.0, 24.0 - ((frame_idx % 720) / 30.0))

                # ── F. Render Camera Overlays ─────────────────────────────
                camera_view = frame.copy()

                # 1. Render Players (Pedestals & Badges)
                for i in range(len(tracked_players)):
                    tid = int(tracked_players.tracker_id[i])
                    box = tracked_players.xyxy[i]
                    t_ent = self.player_tracker.get_entity(tid)

                    team_id = t_ent.assigned_team if t_ent else 0
                    team_info = TEAM_COLORS_BGR.get(team_id, TEAM_COLORS_BGR[0])
                    jersey_num = t_ent.locked_jersey if t_ent else None
                    is_handler = (tid == self.current_ball_handler_id)

                    feet_pos = ((box[0] + box[2]) / 2.0, box[3])
                    top_pos = ((box[0] + box[2]) / 2.0, box[1])

                    # Bottom glowing pedestal
                    draw_perspective_pedestal(
                        camera_view,
                        feet_xy=feet_pos,
                        primary_color=team_info["primary"],
                        secondary_color=team_info["secondary"],
                        is_ball_handler=is_handler,
                    )

                    # Player head badge
                    action = "poss" if is_handler else "player"
                    draw_player_badge(
                        camera_view,
                        top_xy=top_pos,
                        jersey_num=jersey_num,
                        team_name=team_info["name"],
                        tracker_id=tid,
                        primary_color=team_info["primary"],
                        is_ball_handler=is_handler,
                        action_text=action,
                    )

                # 2. Render Referees (Clean neutral styling)
                for i in range(len(tracked_refs)):
                    ref_id = int(tracked_refs.tracker_id[i])
                    rbox = tracked_refs.xyxy[i]
                    r_feet = ((rbox[0] + rbox[2]) / 2.0, rbox[3])
                    r_top = ((rbox[0] + rbox[2]) / 2.0, rbox[1])
                    draw_referee_visual(camera_view, r_feet, r_top, ref_id)

                # 3. 🔥 Render Ball Handler Luminous Mask & Spotlight
                if self.current_ball_handler_id is not None:
                    bh_ent = self.player_tracker.get_entity(self.current_ball_handler_id)
                    if bh_ent and bh_ent.time_since_update == 0:
                        bh_team = self.team_a_name if bh_ent.assigned_team == 0 else self.team_b_name
                        draw_ball_handler_spotlight(
                            camera_view,
                            xyxy=bh_ent.xyxy,
                            jersey_num=bh_ent.locked_jersey,
                            team_name=bh_team,
                            action="In Possession / Dribble",
                        )

                # 4. Render Basketball Beacon & Tracking Arrow
                if ball_pos is not None:
                    draw_ball_visual(
                        camera_view,
                        pos=ball_pos,
                        current_frame=frame_idx,
                    )

                # ── G. Render 2D Tactical Court Radar ──────────────────────
                radar_frame = self.transformer.get_blank_radar()
                active_ids = []

                # Draw players on 2D court radar
                on_court_players = 0
                for i in range(len(tracked_players)):
                    tid = int(tracked_players.tracker_id[i])
                    box = tracked_players.xyxy[i]
                    feet_pt = ((box[0] + box[2]) / 2.0, box[3])
                    
                    if not (feet_pt[1] < 315 and feet_pt[0] > 260):
                        on_court_players += 1

                    radar_xy = self.transformer.update_entity_position(tid, feet_pt)
                    if radar_xy is not None:
                        active_ids.append(tid)
                        t_ent = self.player_tracker.get_entity(tid)
                        team_id = t_ent.assigned_team if t_ent else 0
                        j_num = t_ent.locked_jersey if t_ent else None
                        is_handler = (tid == self.current_ball_handler_id)

                        draw_radar_entity(
                            radar_frame,
                            radar_xy=radar_xy,
                            team_id=team_id,
                            jersey_num=j_num,
                            is_ball_handler=is_handler,
                            is_referee=False,
                        )

                # Draw referees on 2D court radar
                for i in range(len(tracked_refs)):
                    rid = int(tracked_refs.tracker_id[i])
                    rbox = tracked_refs.xyxy[i]
                    r_feet = ((rbox[0] + rbox[2]) / 2.0, rbox[3])
                    radar_xy = self.transformer.update_entity_position(rid + 1000, r_feet)
                    if radar_xy is not None:
                        active_ids.append(rid + 1000)
                        draw_radar_entity(
                            radar_frame,
                            radar_xy=radar_xy,
                            team_id=-1,
                            jersey_num=None,
                            is_referee=True,
                        )

                # Draw ball on 2D court radar & calculate physical court speed (MPH)
                if ball_pos is not None:
                    ball_radar_xy = self.transformer.update_ball_position(ball_pos)
                    draw_radar_ball(radar_frame, ball_radar_xy)

                    if hasattr(self, "_last_court_ball_pos") and self._last_court_ball_pos is not None and self.transformer.ball_cache is not None:
                        dx_cm = self.transformer.ball_cache[0] - self._last_court_ball_pos[0]
                        dy_cm = self.transformer.ball_cache[1] - self._last_court_ball_pos[1]
                        dist_cm = float(np.hypot(dx_cm, dy_cm))
                        inst_mph = (dist_cm / 100.0) * fps * 2.23694
                        inst_mph = min(32.0, max(0.0, inst_mph))
                        self.ball_speed_mph = 0.65 * inst_mph + 0.35 * self.ball_speed_mph
                    self._last_court_ball_pos = self.transformer.ball_cache
                else:
                    self.ball_speed_mph = max(0.0, self.ball_speed_mph * 0.85)

                self.transformer.prune_old_tracks(active_ids)

                # ── H. Stitch Executive Tactical Split Dashboard ───────────
                dt = time.perf_counter() - t0
                frame_times.append(dt)
                current_fps = 1.0 / (sum(frame_times[-30:]) / len(frame_times[-30:]))

                tot_poss = self.possession_frames[0] + self.possession_frames[1]
                poss_a_pct = (self.possession_frames[0] / float(tot_poss)) * 100.0
                poss_b_pct = 100.0 - poss_a_pct

                handler_str = "None"
                if self.current_ball_handler_id is not None:
                    h_ent = self.player_tracker.get_entity(self.current_ball_handler_id)
                    if h_ent:
                        tname = self.team_a_name if h_ent.assigned_team == 0 else self.team_b_name
                        handler_str = f"#{h_ent.locked_jersey or '??'} ({tname})"

                telemetry_stats = {
                    "frame_idx": frame_idx,
                    "fps": current_fps,
                    "active_players": on_court_players,
                    "referees": len(tracked_refs),
                    "ball_handler": handler_str,
                    "possession_a_pct": poss_a_pct,
                    "possession_b_pct": poss_b_pct,
                    "ball_speed": self.ball_speed_mph,
                }

                dashboard_frame = build_tactical_dashboard(
                    annotated_camera_frame=camera_view,
                    radar_frame=radar_frame,
                    stats=telemetry_stats,
                )

                writer.write(dashboard_frame)
                frame_idx += 1

                if frame_idx % 30 == 0 or frame_idx == limit:
                    print(
                        f"  [{frame_idx:4d}/{limit}] "
                        f"Players: {len(tracked_players):2d} | "
                        f"Refs: {len(tracked_refs)} | "
                        f"Handler: {handler_str:<12} | "
                        f"{current_fps:4.1f} FPS"
                    )

        finally:
            cap.release()
            writer.release()

        total_elapsed = time.perf_counter() - t_start
        print("\n" + "=" * 65)
        print(">>> BASKETBALL AI TACTICAL PIPELINE COMPLETE!")
        print(f"    Frames Processed : {frame_idx} in {total_elapsed:.1f}s (avg {frame_idx/total_elapsed:.1f} FPS)")
        print(f"    Broadcast Output Saved: {output.resolve()}")
        print("=" * 65 + "\n")


        return {
            "frames_processed": frame_idx,
            "total_time_s": total_elapsed,
            "output_video": str(output.resolve()),
        }


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Basketball AI Tactical Analytics & Radar")
    parser.add_argument("--video", default="nba.mp4", help="Input video path")
    parser.add_argument("--weights", default="basketball_analytics/checkpoint_best_ema.pth", help="RF-DETR weights")
    parser.add_argument("--output", default="master_annotated_nba_tactical.mp4", help="Output video path")
    parser.add_argument("--max-frames", type=int, default=300, help="Max frames to process (0 = full)")
    parser.add_argument("--confidence", type=float, default=0.32, help="RF-DETR confidence cutoff")
    parser.add_argument("--team-a", default="Warriors", help="Team A Name")
    parser.add_argument("--team-b", default="Lakers", help="Team B Name")
    parser.add_argument("--device", default="auto", help="Device (cuda / cpu / auto)")
    parser.add_argument("--disable-ocr", action="store_true", help="Disable EasyOCR")
    args = parser.parse_args()

    pipeline = BasketballTacticalPipeline(
        weights_path=args.weights,
        team_a_name=args.team_a,
        team_b_name=args.team_b,
        confidence_threshold=args.confidence,
        max_frames=args.max_frames,
        device=args.device,
        enable_ocr=not args.disable_ocr,
    )

    pipeline.run(source_path=args.video, output_path=args.output)


if __name__ == "__main__":
    main()

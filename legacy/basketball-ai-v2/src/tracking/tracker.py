# -*- coding: utf-8 -*-
"""
src/tracking/tracker.py
=======================
High-performance Multi-Object Tracker (IoU + Hungarian Assignment + Kalman/EMA State)
for Basketball Players, Referees, and Ball.

Features:
- Stable tracker IDs with lost-track buffering (coasts up to lost_buffer frames).
- Multi-frame history: velocity, trajectory, foot positions.
- Per-player consensus storage for team cluster ID and OCR jersey numbers.
- Independent ball trajectory smoothing and interpolation.
"""

from __future__ import annotations

import numpy as np
from typing import List, Dict, Optional, Tuple
from scipy.optimize import linear_sum_assignment
import supervision as sv


def bbox_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """Compute Intersection-over-Union (IoU) between two bounding boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    if union <= 0:
        return 0.0
    return float(intersection / union)


def bbox_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Compute IoU cost matrix between N boxes and M boxes."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)

    iou_matrix = np.zeros((len(boxes1), len(boxes2)), dtype=np.float32)
    for i in range(len(boxes1)):
        for j in range(len(boxes2)):
            iou_matrix[i, j] = bbox_iou(boxes1[i], boxes2[j])
    return iou_matrix


class TrackedEntity:
    """Represents a tracked player or referee over time."""

    def __init__(self, tracker_id: int, xyxy: np.ndarray, class_id: int, confidence: float):
        self.tracker_id = tracker_id
        self.xyxy = np.array(xyxy, dtype=np.float32)
        self.class_id = class_id
        self.confidence = confidence

        self.age = 1
        self.time_since_update = 0
        self.hits = 1

        # History
        self.history: List[np.ndarray] = [self.xyxy.copy()]
        self.foot_history: List[Tuple[float, float]] = [self.get_feet_position()]

        # Consensus metadata
        self.team_votes: Dict[int, int] = {0: 0, 1: 0}
        self.assigned_team: int = -1
        self.jersey_votes: Dict[str, int] = {}
        self.locked_jersey: Optional[str] = None
        self.has_ball: bool = False
        self.last_action: str = "player"

    def get_feet_position(self) -> Tuple[float, float]:
        """Return (cx, bottom_y) for court perspective projection."""
        cx = (self.xyxy[0] + self.xyxy[2]) / 2.0
        by = float(self.xyxy[3])
        return (cx, by)

    def update(self, xyxy: np.ndarray, confidence: float, class_id: Optional[int] = None):
        ALPHA = 0.65  # EMA smoothing
        self.xyxy = ALPHA * np.array(xyxy, dtype=np.float32) + (1.0 - ALPHA) * self.xyxy
        self.confidence = confidence
        if class_id is not None:
            self.class_id = class_id
        self.time_since_update = 0
        self.hits += 1
        self.age += 1

        self.history.append(self.xyxy.copy())
        if len(self.history) > 60:
            self.history.pop(0)

        self.foot_history.append(self.get_feet_position())
        if len(self.foot_history) > 60:
            self.foot_history.pop(0)

    def predict(self):
        """Coast state forward if no detection matched."""
        self.time_since_update += 1
        self.age += 1

    def vote_team(self, team_id: int):
        """Vote for team assignment (0 or 1) and update majority consensus."""
        if team_id in (0, 1):
            self.team_votes[team_id] = self.team_votes.get(team_id, 0) + 1
            if self.team_votes[0] > self.team_votes[1]:
                self.assigned_team = 0
            elif self.team_votes[1] > self.team_votes[0]:
                self.assigned_team = 1

    def vote_jersey(self, jersey_num: str, min_votes_to_lock: int = 3):
        """Vote for jersey number and lock if consensus reaches threshold."""
        if not jersey_num or not jersey_num.strip():
            return
        num = jersey_num.strip().lstrip("#")
        if not num.isdigit():
            return

        self.jersey_votes[num] = self.jersey_votes.get(num, 0) + 1
        best_num, best_votes = max(self.jersey_votes.items(), key=lambda x: x[1])
        if best_votes >= min_votes_to_lock:
            self.locked_jersey = best_num


class BasketballTracker:
    """
    Hungarian-matching tracker for basketball players and referees.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        lost_track_buffer: int = 25,
        min_hits: int = 2,
    ):
        self.iou_threshold = iou_threshold
        self.lost_track_buffer = lost_track_buffer
        self.min_hits = min_hits
        self.tracks: Dict[int, TrackedEntity] = {}
        self._next_id = 1

    def update(
        self, detections: sv.Detections, frame: Optional[np.ndarray] = None
    ) -> sv.Detections:
        """
        Update tracks with new detections and return sv.Detections with tracker_id.
        """
        if len(detections) == 0:
            for track in self.tracks.values():
                track.predict()
            self._prune_tracks()
            return sv.Detections.empty()

        det_boxes = detections.xyxy
        det_confs = detections.confidence if detections.confidence is not None else np.ones(len(det_boxes))
        det_cls = detections.class_id if detections.class_id is not None else np.zeros(len(det_boxes), dtype=int)

        track_ids = list(self.tracks.keys())
        track_boxes = np.array([self.tracks[tid].xyxy for tid in track_ids]) if track_ids else np.empty((0, 4))

        matched_tracks = set()
        matched_dets = set()

        if len(track_boxes) > 0 and len(det_boxes) > 0:
            iou_mat = bbox_iou_matrix(track_boxes, det_boxes)
            row_inds, col_inds = linear_sum_assignment(-iou_mat)

            for r, c in zip(row_inds, col_inds):
                if iou_mat[r, c] >= self.iou_threshold:
                    tid = track_ids[r]
                    self.tracks[tid].update(det_boxes[c], det_confs[c], det_cls[c])
                    matched_tracks.add(tid)
                    matched_dets.add(c)

        # Update unmatched tracks (coast)
        for tid in track_ids:
            if tid not in matched_tracks:
                self.tracks[tid].predict()

        # Create new tracks for unmatched detections
        for d in range(len(det_boxes)):
            if d not in matched_dets and det_confs[d] >= 0.3:
                new_track = TrackedEntity(
                    tracker_id=self._next_id,
                    xyxy=det_boxes[d],
                    class_id=det_cls[d],
                    confidence=det_confs[d],
                )
                self.tracks[self._next_id] = new_track
                self._next_id += 1

        self._prune_tracks()

        # Build output supervision Detections
        active_tracks = [
            t for t in self.tracks.values()
            if t.time_since_update == 0 and (t.hits >= self.min_hits or t.age <= 2)
        ]

        if not active_tracks:
            return sv.Detections.empty()

        out_xyxy = np.array([t.xyxy for t in active_tracks], dtype=np.float32)
        out_conf = np.array([t.confidence for t in active_tracks], dtype=np.float32)
        out_cls = np.array([t.class_id for t in active_tracks], dtype=int)
        out_ids = np.array([t.tracker_id for t in active_tracks], dtype=int)

        return sv.Detections(
            xyxy=out_xyxy,
            confidence=out_conf,
            class_id=out_cls,
            tracker_id=out_ids,
        )

    def _prune_tracks(self):
        """Remove dead tracks that have been lost for too long."""
        dead_ids = [
            tid for tid, track in self.tracks.items()
            if track.time_since_update > self.lost_track_buffer
        ]
        for tid in dead_ids:
            del self.tracks[tid]

    def get_entity(self, tracker_id: int) -> Optional[TrackedEntity]:
        return self.tracks.get(tracker_id, None)


class BallTracker:
    """Specialized trajectory tracker & interpolator for the basketball."""

    def __init__(self, max_missed_frames: int = 12):
        self.max_missed_frames = max_missed_frames
        self.trajectory: List[Tuple[float, float, int]] = []  # (cx, cy, frame_idx)
        self.last_known_pos: Optional[Tuple[float, float]] = None
        self.missed_count: int = 0
        self.current_speed: float = 0.0

    def update(self, ball_detections: sv.Detections, frame_idx: int) -> Optional[Tuple[float, float]]:
        """Update with frame ball detections; returns smoothed (cx, cy) or None."""
        if len(ball_detections) > 0:
            # Pick highest confidence ball detection
            best_idx = int(np.argmax(ball_detections.confidence))
            box = ball_detections.xyxy[best_idx]
            cx = float((box[0] + box[2]) / 2.0)
            cy = float((box[1] + box[3]) / 2.0)

            if self.last_known_pos is not None:
                # Calculate speed / distance
                dist = np.hypot(cx - self.last_known_pos[0], cy - self.last_known_pos[1])
                self.current_speed = float(dist)
                # EMA smoothing
                cx = 0.7 * cx + 0.3 * self.last_known_pos[0]
                cy = 0.7 * cy + 0.3 * self.last_known_pos[1]

            self.last_known_pos = (cx, cy)
            self.missed_count = 0
            self.trajectory.append((cx, cy, frame_idx))
            if len(self.trajectory) > 45:
                self.trajectory.pop(0)
            return (cx, cy)
        else:
            self.missed_count += 1
            if self.missed_count <= self.max_missed_frames and len(self.trajectory) >= 2:
                # Inertia projection
                p1 = self.trajectory[-2]
                p2 = self.trajectory[-1]
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                proj_x = p2[0] + dx * 0.5
                proj_y = p2[1] + dy * 0.5 + 0.5  # slight gravity
                self.last_known_pos = (proj_x, proj_y)
                return (proj_x, proj_y)
            return None

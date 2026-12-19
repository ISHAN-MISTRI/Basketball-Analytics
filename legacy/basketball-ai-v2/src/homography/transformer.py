# -*- coding: utf-8 -*-
"""
src/homography/transformer.py
=============================
CourtTransformer — Maps broadcast camera image coordinates (feet / ball positions)
onto canonical 2D Basketball Court coordinates and renders them smoothly on
the 2D Tactical Radar.

Orientation Alignment:
- Left (X = 0 cm): Baseline with Hoop & Rim.
- Right (X = 1433 cm): Half-court line.
- Top (Y = 0 cm): Far sideline (Bench side in broadcast camera).
- Bottom (Y = 1524 cm): Near sideline (Camera / VIP side in broadcast camera).
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, Optional, Tuple, List
from .court_geometry import COURT_LENGTH_CM, COURT_WIDTH_CM, draw_2d_court


class CourtTransformer:
    """
    Transforms camera pixels to court centimeter coordinates via Homography.
    """

    def __init__(
        self,
        radar_w: int = 560,
        radar_h: int = 595,
        theme: str = "broadcast_dark",
    ):
        self.radar_w = radar_w
        self.radar_h = radar_h
        self.theme = theme

        # Base 2D tactical court canvas
        self.radar_base = draw_2d_court(self.radar_w, self.radar_h, theme=self.theme)

        # Calibrated NBA Broadcast Half-Court Homography
        # Exact image-to-court landmark pairs (X=length from baseline, Y=width from bench sideline):
        # 1. Baseline key corner near bench (top-left of key in image): (262, 353) -> (0, 518)
        # 2. Free throw key corner near bench (top-right of key in image): (801, 385) -> (579, 518)
        # 3. Free throw key corner near camera (bottom-right of key in image): (691, 516) -> (579, 1006)
        # 4. Baseline key corner near camera (bottom-left of key in image): (88, 478) -> (0, 1006)
        src_pts = np.array([
            [262.0, 353.0],   # baseline key bench corner
            [801.0, 385.0],   # free throw bench corner
            [691.0, 516.0],   # free throw camera corner
            [88.0, 478.0],    # baseline key camera corner
        ], dtype=np.float32)

        dst_pts = np.array([
            [0.0, 518.0],     # court baseline key bench (cm)
            [579.0, 518.0],   # court free throw bench (cm)
            [579.0, 1006.0],  # court free throw camera (cm)
            [0.0, 1006.0],    # court baseline key camera (cm)
        ], dtype=np.float32)

        self.H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.H_inv = np.linalg.inv(self.H)

        # Temporal position smoothing cache: {tracker_id: (smoothed_x_cm, smoothed_y_cm)}
        self.smooth_cache: Dict[int, Tuple[float, float]] = {}
        self.ball_cache: Optional[Tuple[float, float]] = None
        self.ALPHA = 0.40  # Smoothing factor (0 = full momentum, 1 = no smoothing)

    def set_homography(self, H: np.ndarray):
        """Update homography matrix dynamically."""
        self.H = H
        self.H_inv = np.linalg.inv(H)

    def court_to_radar(self, cm_x: float, cm_y: float) -> Tuple[int, int]:
        """Convert court centimeters to radar pixel coordinates (rx, ry)."""
        rx = int((cm_x / float(COURT_LENGTH_CM)) * self.radar_w)
        ry = int((cm_y / float(COURT_WIDTH_CM)) * self.radar_h)
        # Clamp strictly inside court lines
        rx = int(np.clip(rx, 10, self.radar_w - 10))
        ry = int(np.clip(ry, 10, self.radar_h - 10))
        return (rx, ry)

    def update_entity_position(
        self, tracker_id: int, image_foot_pt: Tuple[float, float]
    ) -> Optional[Tuple[int, int]]:
        """
        Calculate smoothed radar coordinates (rx, ry) for a tracked entity.
        Filters out players sitting on the background bench.
        """
        # Filter out bench players sitting along background chairs (y < 310 in image)
        if image_foot_pt[1] < 315 and image_foot_pt[0] > 260:
            return None

        pt = np.array([[[image_foot_pt[0], image_foot_pt[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H).reshape(2)
        raw_x = float(np.clip(mapped[0], 0, COURT_LENGTH_CM))
        raw_y = float(np.clip(mapped[1], 0, COURT_WIDTH_CM))

        if tracker_id in self.smooth_cache:
            prev_x, prev_y = self.smooth_cache[tracker_id]
            smooth_x = self.ALPHA * raw_x + (1.0 - self.ALPHA) * prev_x
            smooth_y = self.ALPHA * raw_y + (1.0 - self.ALPHA) * prev_y
        else:
            smooth_x, smooth_y = raw_x, raw_y

        self.smooth_cache[tracker_id] = (smooth_x, smooth_y)
        return self.court_to_radar(smooth_x, smooth_y)

    def update_ball_position(self, image_pt: Tuple[float, float]) -> Tuple[int, int]:
        """Calculate smoothed radar coordinates for the basketball."""
        pt = np.array([[[image_pt[0], image_pt[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(pt, self.H).reshape(2)
        raw_x = float(np.clip(mapped[0], 0, COURT_LENGTH_CM))
        raw_y = float(np.clip(mapped[1], 0, COURT_WIDTH_CM))

        if self.ball_cache is not None:
            prev_x, prev_y = self.ball_cache
            smooth_x = 0.6 * raw_x + 0.4 * prev_x
            smooth_y = 0.6 * raw_y + 0.4 * prev_y
        else:
            smooth_x, smooth_y = raw_x, raw_y

        self.ball_cache = (smooth_x, smooth_y)
        return self.court_to_radar(smooth_x, smooth_y)

    def prune_old_tracks(self, active_tracker_ids: List[int]):
        """Remove inactive tracker IDs from smoothing cache."""
        active_set = set(active_tracker_ids)
        dead = [tid for tid in self.smooth_cache if tid not in active_set]
        for tid in dead:
            del self.smooth_cache[tid]

    def get_blank_radar(self) -> np.ndarray:
        """Return a fresh copy of the 2D court radar base."""
        return self.radar_base.copy()

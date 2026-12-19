# -*- coding: utf-8 -*-
"""
src/homography/court_geometry.py
================================
Canonical NBA Basketball Court configuration & high-resolution 2D Tactical Court Generator.

Dimensions (Standard NBA in Centimeters):
- Half-Court Length: 47 ft = 1432.5 cm (~1433 cm)
- Court Width:       50 ft = 1524 cm
- Key (Paint) Width: 16 ft = 488 cm
- Free Throw Line:   19 ft from baseline = 579 cm
- Free Throw Circle: 6 ft radius = 183 cm
- Rim Position:      4 ft from baseline = 122 cm, centered along width (762 cm)
- 3-Point Arc:       23.75 ft radius = 724 cm from rim; corners 22 ft = 671 cm from rim
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Tuple, Dict

# Dimensions in centimeters
COURT_LENGTH_CM = 1433  # Half court length (baseline to half-court line)
COURT_WIDTH_CM  = 1524  # Court width (sideline to sideline)

# Key Landmark Coordinates in Court CM space: [X (length from baseline), Y (width from sideline)]
# Basket rim is at X = 122, Y = 762
CANONICAL_COURT_LANDMARKS_CM: Dict[str, Tuple[float, float]] = {
    "baseline_left": (0.0, 0.0),
    "baseline_right": (0.0, COURT_WIDTH_CM),
    "halfcourt_left": (COURT_LENGTH_CM, 0.0),
    "halfcourt_right": (COURT_LENGTH_CM, COURT_WIDTH_CM),
    "rim": (122.0, COURT_WIDTH_CM / 2.0),
    "free_throw_top": (579.0, COURT_WIDTH_CM / 2.0),
    "free_throw_left": (579.0, (COURT_WIDTH_CM - 488.0) / 2.0),
    "free_throw_right": (579.0, (COURT_WIDTH_CM + 488.0) / 2.0),
    "paint_base_left": (0.0, (COURT_WIDTH_CM - 488.0) / 2.0),
    "paint_base_right": (0.0, (COURT_WIDTH_CM + 488.0) / 2.0),
    "corner_3pt_left": (0.0, 91.5),  # 3ft from sideline
    "corner_3pt_right": (0.0, COURT_WIDTH_CM - 91.5),
}


def draw_2d_court(
    width_px: int = 560,
    height_px: int = 595,
    theme: str = "broadcast_dark",
) -> np.ndarray:
    """
    Draw a top-down tactical 2D basketball court.

    Parameters
    ----------
    width_px : int
        Width of tactical court canvas (along court length).
    height_px : int
        Height of canvas (along court width).
    theme : str
        "broadcast_dark" (sleek dark aesthetic) or "hardwood" (classic court).

    Returns
    -------
    np.ndarray
        RGB/BGR 2D tactical court image.
    """
    court = np.zeros((height_px, width_px, 3), dtype=np.uint8)

    if theme == "broadcast_dark":
        # Ultra-premium deep slate/navy court with subtle grid
        bg_color = (22, 24, 28)
        paint_color = (48, 22, 54)      # Dark regal purple tint for the key
        line_color = (220, 225, 230)     # Clean crisp off-white lines
        accent_color = (255, 180, 0)     # Golden yellow accents
        rim_color = (0, 120, 255)        # Vivid neon orange rim
        court[:] = bg_color
    else:
        # Classic warm hardwood court
        bg_color = (180, 205, 230)
        paint_color = (130, 40, 100)
        line_color = (255, 255, 255)
        accent_color = (0, 180, 255)
        rim_color = (0, 100, 255)
        court[:] = bg_color

    def pt(cm_x: float, cm_y: float) -> Tuple[int, int]:
        """Convert court centimeters (x=length, y=width) to canvas pixels (px, py)."""
        px = int((cm_x / float(COURT_LENGTH_CM)) * width_px)
        py = int((cm_y / float(COURT_WIDTH_CM)) * height_px)
        return (np.clip(px, 0, width_px - 1), np.clip(py, 0, height_px - 1))

    # Outer perimeter boundary
    cv2.rectangle(court, pt(0, 0), pt(COURT_LENGTH_CM, COURT_WIDTH_CM), line_color, 2, cv2.LINE_AA)

    # Half-court line
    cv2.line(court, pt(COURT_LENGTH_CM, 0), pt(COURT_LENGTH_CM, COURT_WIDTH_CM), line_color, 2, cv2.LINE_AA)

    # Half-court center circle arc (facing inbound)
    hc_center = pt(COURT_LENGTH_CM, COURT_WIDTH_CM / 2.0)
    hc_radius = int((183.0 / COURT_LENGTH_CM) * width_px)
    cv2.ellipse(court, hc_center, (hc_radius, hc_radius), 0, 90, 270, line_color, 2, cv2.LINE_AA)

    # Key / Paint area (16ft wide x 19ft deep)
    paint_w_cm = 488.0
    paint_l_cm = 579.0
    p_top_y = (COURT_WIDTH_CM - paint_w_cm) / 2.0
    p_bot_y = (COURT_WIDTH_CM + paint_w_cm) / 2.0

    # Fill Key paint
    p1 = pt(0, p_top_y)
    p2 = pt(paint_l_cm, p_bot_y)
    cv2.rectangle(court, p1, p2, paint_color, -1)
    cv2.rectangle(court, p1, p2, line_color, 2, cv2.LINE_AA)

    # Free throw circle at top of key (radius 6ft = 183cm)
    ft_center = pt(paint_l_cm, COURT_WIDTH_CM / 2.0)
    ft_radius = int((183.0 / COURT_LENGTH_CM) * width_px)
    # Solid half facing halfcourt, dashed half facing basket
    cv2.ellipse(court, ft_center, (ft_radius, ft_radius), 0, -90, 90, line_color, 2, cv2.LINE_AA)
    cv2.ellipse(court, ft_center, (ft_radius, ft_radius), 0, 90, 270, line_color, 1, cv2.LINE_AA)

    # Backboard & Hoop Rim
    rim_cm_x = 122.0
    rim_cm_y = COURT_WIDTH_CM / 2.0
    rim_pt = pt(rim_cm_x, rim_cm_y)
    rim_radius = int((23.0 / COURT_LENGTH_CM) * width_px)  # 18-inch rim
    # Backboard line (6ft = 183cm wide)
    bb_half = 91.5
    bb_x = int((122.0 / COURT_LENGTH_CM) * width_px)
    bb_y1 = int(((rim_cm_y - bb_half) / COURT_WIDTH_CM) * height_px)
    bb_y2 = int(((rim_cm_y + bb_half) / COURT_WIDTH_CM) * height_px)
    cv2.line(court, (bb_x, bb_y1), (bb_x, bb_y2), (255, 255, 255), 3, cv2.LINE_AA)
    # Rim circle & net mount
    cv2.circle(court, rim_pt, max(4, rim_radius), rim_color, 2, cv2.LINE_AA)
    cv2.circle(court, rim_pt, 2, rim_color, -1)

    # Restricted Area Arc (4ft = 122cm radius around rim)
    ra_radius = int((122.0 / COURT_LENGTH_CM) * width_px)
    cv2.ellipse(court, rim_pt, (ra_radius, ra_radius), 0, -90, 90, line_color, 1, cv2.LINE_AA)

    # 3-Point Line:
    # Corner straight lines (14ft = 427cm from baseline, 3ft from sideline)
    corner_len_cm = 427.0
    c_y1 = 91.5
    c_y2 = COURT_WIDTH_CM - 91.5
    cv2.line(court, pt(0, c_y1), pt(corner_len_cm, c_y1), line_color, 2, cv2.LINE_AA)
    cv2.line(court, pt(0, c_y2), pt(corner_len_cm, c_y2), line_color, 2, cv2.LINE_AA)

    # 3-Point Arc (radius 23.75ft = 724cm from rim center)
    arc_radius = int((724.0 / COURT_LENGTH_CM) * width_px)
    # Calculate angle span matching the corner intersections
    cv2.ellipse(court, rim_pt, (arc_radius, arc_radius), 0, -68, 68, line_color, 2, cv2.LINE_AA)

    # Key hash marks (rebounding free throw lane marks)
    hash_distances = [213.0, 274.0, 335.0, 396.0]
    for d in hash_distances:
        hp1 = pt(d, p_top_y)
        hp2 = (hp1[0], hp1[1] - 5)
        cv2.line(court, hp1, hp2, line_color, 1, cv2.LINE_AA)
        hp3 = pt(d, p_bot_y)
        hp4 = (hp3[0], hp3[1] + 5)
        cv2.line(court, hp3, hp4, line_color, 1, cv2.LINE_AA)

    return court

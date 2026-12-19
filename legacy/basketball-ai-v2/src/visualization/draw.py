# -*- coding: utf-8 -*-
"""
src/visualization/draw.py
=========================
Broadcast-Grade Visualizer for Basketball AI Analytics:
- Perspective Foot Pedestals (Team-colored glowing ellipses)
- Referee Badges (Clean neutral silver/grey indicators)
- Basketball Beacon with Glowing Motion Ribbon Trail
- Smooth Broadcast Ball Handler Spotlight (Radiant ground spotlight + HUD card)
- 2D Tactical Basketball Court Radar
- Bottom Executive Tactical Dashboard (2D Court Radar + Live Game Telemetry)
"""

from __future__ import annotations

import cv2
import numpy as np
from typing import Dict, List, Optional, Tuple, Any


# Team color palettes (BGR format for OpenCV)
# Team 0: Golden State Warriors (Vibrant Royal Blue & Gold accent)
# Team 1: Los Angeles Lakers (Forum Purple & Gold accent)
TEAM_COLORS_BGR = {
    -1: {"primary": (160, 160, 160), "secondary": (220, 220, 220), "name": "Neutral"},
     0: {"primary": (230, 130, 25),   "secondary": (0, 215, 255),   "name": "Warriors"},  # Royal Blue & Gold
     1: {"primary": (150, 25, 120),   "secondary": (0, 215, 255),   "name": "Lakers"},    # Purple & Gold
}

REF_COLOR_BGR = (195, 200, 205)
BALL_COLOR_BGR = (0, 140, 255)
BALL_GLOW_BGR = (0, 215, 255)


def draw_perspective_pedestal(
    image: np.ndarray,
    feet_xy: Tuple[float, float],
    primary_color: Tuple[int, int, int],
    secondary_color: Tuple[int, int, int],
    radius_x: int = 24,
    radius_y: int = 10,
    is_ball_handler: bool = False,
):
    """Draw a smooth 3D-perspective glowing ellipse under the player's feet."""
    cx, cy = int(feet_xy[0]), int(feet_xy[1])
    overlay = image.copy()

    if is_ball_handler:
        # Extra large glowing aura for the ball handler
        cv2.ellipse(overlay, (cx, cy), (radius_x + 14, radius_y + 7), 0, 0, 360, (0, 215, 255), -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.40, image, 0.60, 0, image)
        overlay = image.copy()

    # Outer glow ring
    cv2.ellipse(overlay, (cx, cy), (radius_x + 4, radius_y + 2), 0, 0, 360, primary_color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)

    # Main solid pedestal ring
    cv2.ellipse(image, (cx, cy), (radius_x, radius_y), 0, 0, 360, primary_color, 2, cv2.LINE_AA)
    # Inner accent ring
    cv2.ellipse(image, (cx, cy), (max(2, radius_x - 6), max(2, radius_y - 3)), 0, 0, 360, secondary_color, 1, cv2.LINE_AA)


def draw_player_badge(
    image: np.ndarray,
    top_xy: Tuple[float, float],
    jersey_num: Optional[str],
    team_name: str,
    tracker_id: int,
    primary_color: Tuple[int, int, int],
    is_ball_handler: bool = False,
    action_text: Optional[str] = None,
):
    """Draw a floating broadcast glassmorphic pill badge above the player's head."""
    x, y = int(top_xy[0]), int(top_xy[1])

    # Show verified jersey number if detected, otherwise clean team name
    if jersey_num and jersey_num.strip():
        label = f"#{jersey_num.strip()} {team_name[:3].upper()}"
    else:
        label = f"{team_name[:3].upper()} #{tracker_id}"

    font = cv2.FONT_HERSHEY_DUPLEX
    font_scale = 0.42
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    padding_x = 8
    padding_y = 5
    box_w = tw + padding_x * 2
    box_h = th + padding_y * 2

    bx1 = x - box_w // 2
    by1 = y - box_h - 10
    bx2 = bx1 + box_w
    by2 = by1 + box_h

    # Ensure within frame bounds
    bx1 = max(4, bx1)
    by1 = max(4, by1)
    bx2 = min(image.shape[1] - 4, bx2)
    by2 = min(image.shape[0] - 4, by2)

    # Semi-transparent dark pill background
    overlay = image.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)

    # Accent left border or header
    accent_bar_w = 4
    cv2.rectangle(image, (bx1, by1), (bx1 + accent_bar_w, by2), primary_color, -1)
    cv2.rectangle(image, (bx1, by1), (bx2, by2), (60, 65, 75), 1, cv2.LINE_AA)

    # Text
    text_x = bx1 + accent_bar_w + padding_x - 2
    text_y = by1 + padding_y + th
    text_color = (0, 240, 255) if is_ball_handler else (245, 245, 245)
    cv2.putText(image, label, (text_x, text_y), font, font_scale, text_color, thickness, cv2.LINE_AA)


def draw_ball_handler_spotlight(
    image: np.ndarray,
    xyxy: np.ndarray,
    jersey_num: Optional[str],
    team_name: str,
    action: str = "In Possession",
):
    """
    Smooth broadcast spotlight for the ball handler:
    - Multi-layer glowing ground spotlight at feet (NO dark background box!).
    - Sleek, anti-aliased corner targeting brackets (NO jagged scribbles!).
    - Compact floating 'BALL HANDLER' broadcast HUD card.
    """
    x1, y1, x2, y2 = map(int, xyxy)
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(image.shape[1], x2)
    y2 = min(image.shape[0], y2)

    if x2 <= x1 or y2 <= y1:
        return

    # 1. Radiant Ground Spotlight at Feet
    cx = (x1 + x2) // 2
    feet_y = y2
    overlay = image.copy()
    # Expanding concentric glowing gold rings
    cv2.ellipse(overlay, (cx, feet_y), (42, 18), 0, 0, 360, (0, 200, 255), -1, cv2.LINE_AA)
    cv2.ellipse(overlay, (cx, feet_y), (32, 13), 0, 0, 360, (0, 230, 255), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)
    cv2.ellipse(image, (cx, feet_y), (36, 15), 0, 0, 360, (0, 235, 255), 2, cv2.LINE_AA)
    cv2.ellipse(image, (cx, feet_y), (22, 9), 0, 0, 360, (255, 255, 255), 1, cv2.LINE_AA)

    # 2. Sleek Corner Targeting Brackets (Clean without background darkening)
    bracket_len = min(20, (x2 - x1) // 4)
    bracket_color = (0, 220, 255)  # Bright Gold
    t = 2
    # Top-left
    cv2.line(image, (x1, y1), (x1 + bracket_len, y1), bracket_color, t, cv2.LINE_AA)
    cv2.line(image, (x1, y1), (x1, y1 + bracket_len), bracket_color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(image, (x2, y1), (x2 - bracket_len, y1), bracket_color, t, cv2.LINE_AA)
    cv2.line(image, (x2, y1), (x2, y1 + bracket_len), bracket_color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(image, (x1, y2), (x1 + bracket_len, y2), bracket_color, t, cv2.LINE_AA)
    cv2.line(image, (x1, y2), (x1, y2 - bracket_len), bracket_color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(image, (x2, y2), (x2 - bracket_len, y2), bracket_color, t, cv2.LINE_AA)
    cv2.line(image, (x2, y2), (x2, y2 - bracket_len), bracket_color, t, cv2.LINE_AA)

    # 3. Compact Floating Possession Banner Above Head
    num_txt = f"#{jersey_num} " if jersey_num else ""
    hud_text = f"BALL HANDLER | {num_txt}{team_name.upper()}"
    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale = 0.44
    (tw, th), _ = cv2.getTextSize(hud_text, font, f_scale, 1)

    hx1 = max(10, cx - tw // 2 - 12)
    hy1 = max(10, y1 - 32)
    hx2 = min(image.shape[1] - 10, hx1 + tw + 24)
    hy2 = hy1 + th + 12

    # Clean glassmorphic banner
    overlay = image.copy()
    cv2.rectangle(overlay, (hx1, hy1), (hx2, hy2), (15, 18, 22), -1)
    cv2.addWeighted(overlay, 0.85, image, 0.15, 0, image)

    # Gold accent border
    cv2.rectangle(image, (hx1, hy1), (hx2, hy2), (0, 215, 255), 1, cv2.LINE_AA)
    cv2.putText(image, hud_text, (hx1 + 12, hy1 + th + 5), font, f_scale, (0, 235, 255), 1, cv2.LINE_AA)


def draw_ball_visual(
    image: np.ndarray,
    pos: Tuple[float, float],
    trajectory: Optional[List[Tuple[float, float, int]]] = None,
    current_frame: int = 0,
):
    """
    Draw broadcast ball tracker:
    - Downward tracking arrow hovering directly above the basketball.
    - Clean glowing beacon & core on the ball.
    - Trailing ribbon completely removed to avoid screen clutter.
    """
    bx, by = int(pos[0]), int(pos[1])
    h, w = image.shape[:2]

    # 1. Floating Downward Arrow Indicator above ball
    arrow_tip_y = by - 12
    arrow_base_y = by - 26
    arrow_half_w = 8

    if 0 <= bx < w and 0 <= by < h and arrow_base_y >= 2:
        pts = np.array([
            [bx, arrow_tip_y],                   # Downward tip pointing at ball
            [bx - arrow_half_w, arrow_base_y],   # Top-left corner
            [bx + arrow_half_w, arrow_base_y],   # Top-right corner
        ], dtype=np.int32)

        # Outer dark drop shadow / border for crisp contrast
        cv2.polylines(image, [pts], True, (15, 15, 20), 3, cv2.LINE_AA)
        # Vibrant sports neon gold fill
        cv2.fillPoly(image, [pts], (0, 180, 255), cv2.LINE_AA)
        # Inner white chevron highlight
        inner_pts = np.array([
            [bx, arrow_tip_y - 3],
            [bx - arrow_half_w + 3, arrow_base_y + 2],
            [bx + arrow_half_w - 3, arrow_base_y + 2],
        ], dtype=np.int32)
        cv2.fillPoly(image, [inner_pts], (255, 255, 255), cv2.LINE_AA)

    # 2. Outer Glow Halo
    overlay = image.copy()
    cv2.circle(overlay, (bx, by), 10, BALL_GLOW_BGR, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.35, image, 0.65, 0, image)

    # 3. Main Basketball Dot & Core
    cv2.circle(image, (bx, by), 6, BALL_COLOR_BGR, -1, cv2.LINE_AA)
    cv2.circle(image, (bx, by), 7, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(image, (bx, by), 2, (255, 255, 255), -1, cv2.LINE_AA)


def draw_referee_visual(
    image: np.ndarray,
    feet_xy: Tuple[float, float],
    top_xy: Tuple[float, float],
    tracker_id: int,
):
    """Draw sleek neutral referee indicator."""
    fx, fy = int(feet_xy[0]), int(feet_xy[1])
    tx, ty = int(top_xy[0]), int(top_xy[1])

    # Sleek bottom pedestal
    cv2.ellipse(image, (fx, fy), (16, 7), 0, 0, 360, REF_COLOR_BGR, 2, cv2.LINE_AA)

    # Top Badge: "REF"
    label = f"REF #{tracker_id}"
    font = cv2.FONT_HERSHEY_DUPLEX
    f_scale = 0.38
    (tw, th), _ = cv2.getTextSize(label, font, f_scale, 1)

    bx1 = max(4, tx - tw // 2 - 6)
    by1 = max(4, ty - th - 12)
    bx2 = bx1 + tw + 12
    by2 = by1 + th + 8

    overlay = image.copy()
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), (30, 32, 36), -1)
    cv2.addWeighted(overlay, 0.75, image, 0.25, 0, image)

    cv2.rectangle(image, (bx1, by1), (bx2, by2), REF_COLOR_BGR, 1, cv2.LINE_AA)
    cv2.putText(image, label, (bx1 + 6, by1 + th + 3), font, f_scale, (220, 220, 220), 1, cv2.LINE_AA)


def draw_radar_entity(
    radar: np.ndarray,
    radar_xy: Tuple[int, int],
    team_id: int,
    jersey_num: Optional[str],
    is_ball_handler: bool = False,
    is_referee: bool = False,
):
    """Draw player or referee dot onto the 2D Tactical Court Radar."""
    rx, ry = radar_xy

    if is_referee:
        # Referees: Silver disc with 'R'
        cv2.circle(radar, (rx, ry), 7, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(radar, (rx, ry), 5, (90, 95, 100), -1, cv2.LINE_AA)
        cv2.putText(radar, "R", (rx - 3, ry + 3), cv2.FONT_HERSHEY_PLAIN, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
        return

    # Team colors
    team_info = TEAM_COLORS_BGR.get(team_id, TEAM_COLORS_BGR[0])
    p_col = team_info["primary"]

    if is_ball_handler:
        # Pulsing gold halo around the ball handler dot on the radar
        cv2.circle(radar, (rx, ry), 15, (0, 215, 255), 2, cv2.LINE_AA)
        cv2.circle(radar, (rx, ry), 12, (255, 255, 255), 1, cv2.LINE_AA)

    # Main radar dot
    dot_radius = 9 if is_ball_handler else 8
    cv2.circle(radar, (rx, ry), dot_radius + 1, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(radar, (rx, ry), dot_radius, p_col, -1, cv2.LINE_AA)

    # Print Jersey Number inside dot if available
    num_txt = str(jersey_num) if jersey_num else ""
    if num_txt:
        f_scale = 0.55 if len(num_txt) == 1 else 0.45
        tx_offset = 3 if len(num_txt) == 1 else 6
        cv2.putText(radar, num_txt, (rx - tx_offset, ry + 4), cv2.FONT_HERSHEY_PLAIN, f_scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_radar_ball(radar: np.ndarray, radar_xy: Tuple[int, int]):
    """Draw the basketball beacon on the 2D Tactical Court Radar."""
    rx, ry = radar_xy
    cv2.circle(radar, (rx, ry), 9, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(radar, (rx, ry), 7, BALL_COLOR_BGR, -1, cv2.LINE_AA)
    cv2.circle(radar, (rx, ry), 2, (255, 255, 255), -1, cv2.LINE_AA)


def build_tactical_dashboard(
    annotated_camera_frame: np.ndarray,
    radar_frame: np.ndarray,
    stats: Dict[str, Any],
) -> np.ndarray:
    """
    Assemble the Executive Broadcast Video Layout:
    [Top: Broadcast Camera View with Clean Entity Tracking & Smooth Spotlight]
    [Bottom: Tactical 2D Court Radar (Left) + Live Game Analytics Panel (Right)]
    """
    cam_h, cam_w = annotated_camera_frame.shape[:2]

    # Dashboard height: 320px
    dash_h = 320
    dashboard = np.zeros((dash_h, cam_w, 3), dtype=np.uint8)
    dashboard[:] = (16, 18, 22)  # Dark slate studio background

    # 1. Place 2D Court Radar on Left
    rh, rw = radar_frame.shape[:2]
    target_radar_h = dash_h - 40
    target_radar_w = int((target_radar_h / float(rh)) * rw)
    radar_resized = cv2.resize(radar_frame, (target_radar_w, target_radar_h), interpolation=cv2.INTER_AREA)

    rx_off = 25
    ry_off = 25
    dashboard[ry_off:ry_off + target_radar_h, rx_off:rx_off + target_radar_w] = radar_resized
    cv2.rectangle(dashboard, (rx_off, ry_off), (rx_off + target_radar_w, ry_off + target_radar_h), (50, 55, 65), 1)

    # Radar Title Header
    cv2.putText(dashboard, "2D TACTICAL BASKETBALL COURT RADAR", (rx_off, ry_off - 8),
                cv2.FONT_HERSHEY_DUPLEX, 0.45, (0, 215, 255), 1, cv2.LINE_AA)

    # 2. Live Game Analytics Panel on Right
    px_off = rx_off + target_radar_w + 35
    pw = cam_w - px_off - 25
    ph = target_radar_h

    # Card background
    cv2.rectangle(dashboard, (px_off, ry_off), (px_off + pw, ry_off + ph), (24, 27, 34), -1)
    cv2.rectangle(dashboard, (px_off, ry_off), (px_off + pw, ry_off + ph), (50, 55, 65), 1)

    # Header
    cv2.putText(dashboard, "LIVE TACTICAL TELEMETRY & MATCH ANALYTICS", (px_off + 15, ry_off + 25),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(dashboard, (px_off + 15, ry_off + 35), (px_off + pw - 15, ry_off + 35), (45, 50, 60), 1)

    # Stats Rows
    frame_idx = stats.get("frame_idx", 0)
    fps = stats.get("fps", 30.0)
    active_players = stats.get("active_players", 0)
    referees = stats.get("referees", 0)
    ball_handler_str = stats.get("ball_handler", "Searching...")
    possession_a = stats.get("possession_a_pct", 50.0)
    possession_b = stats.get("possession_b_pct", 50.0)
    
    rows = [
        ("Pipeline Speed", f"{fps:.1f} FPS (GPU Real-time)"),
        ("Active On-Court", f"{active_players} Players | {referees} Referees"),
        ("Ball Handler", f"{ball_handler_str}"),
        ("Possession Share", f"Warriors {possession_a:.0f}%  |  Lakers {possession_b:.0f}%"),
    ]

    for i, (key, val) in enumerate(rows):
        y = ry_off + 68 + i * 32
        cv2.putText(dashboard, key, (px_off + 18, y), cv2.FONT_HERSHEY_PLAIN, 0.95, (160, 165, 175), 1, cv2.LINE_AA)
        col = (0, 215, 255) if "Handler" in key else (240, 240, 240)
        cv2.putText(dashboard, val, (px_off + 160, y), cv2.FONT_HERSHEY_DUPLEX, 0.44, col, 1, cv2.LINE_AA)

    # Possession Progress Bar (Team A Warriors Blue vs Team B Lakers Purple)
    bar_x = px_off + 18
    bar_y = ry_off + 205
    bar_w = pw - 36
    bar_h = 10
    fill_a = int(bar_w * (possession_a / 100.0))
    cv2.rectangle(dashboard, (bar_x, bar_y), (bar_x + fill_a, bar_y + bar_h), TEAM_COLORS_BGR[0]["primary"], -1)
    cv2.rectangle(dashboard, (bar_x + fill_a, bar_y), (bar_x + bar_w, bar_y + bar_h), TEAM_COLORS_BGR[1]["primary"], -1)
    cv2.rectangle(dashboard, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 85, 95), 1)

    # Live Tracking Status
    cv2.circle(dashboard, (px_off + 24, ry_off + ph - 18), 4, (0, 220, 0), -1, cv2.LINE_AA)
    cv2.putText(dashboard, f"LIVE TRACKING ACTIVE - FRAME {frame_idx:04d}", (px_off + 35, ry_off + ph - 14),
                cv2.FONT_HERSHEY_PLAIN, 0.85, (0, 220, 0), 1, cv2.LINE_AA)

    # Stack top camera view and bottom tactical dashboard
    final_output = cv2.vconcat([annotated_camera_frame, dashboard])
    return final_output

"""Accepted film-room design with uncorrected video-only AI predictions.

Reference data is read solely for the two end-of-video comparison slates.
"""

import argparse, bisect, hashlib, json, subprocess
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw
from basketball_ai.automatic_shooting import aggregate_predictions
from basketball_ai.court import project
from render_client_sample import (
    BG,
    PANEL,
    LINE,
    FG,
    MUTED,
    GREEN,
    BLUE,
    GOLD,
    CORAL,
    TEAM,
    label,
    pill,
    base_court,
    annotate_film,
    draw_map,
)


def audit_slates(comparison):
    summary = comparison["summary"]
    slates = []
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    label(d, "FILM ROOM", (64, 35), 20, GREEN, True)
    label(d, "France vs Canada · automatic AI audit", (64, 85), 40, FG, True)
    label(
        d,
        "Predictions were frozen before the official-reference comparison.",
        (64, 148),
        25,
        MUTED,
    )
    items = [
        (
            "Temporally matched attempts",
            f"{summary['temporally_matched']} / {summary['reference_attempts']}",
            BLUE,
        ),
        ("Unmatched AI predictions", str(summary["unmatched_predictions"]), CORAL),
        ("Missed reference attempts", str(summary["missed_reference_attempts"]), CORAL),
        (
            "Correct player + result + shot value",
            f"{summary['fully_correct_events']} / {summary['reference_attempts']}",
            GOLD,
        ),
    ]
    for i, (title, value, col) in enumerate(items):
        x = 64 + (i % 2) * 900
        y = 240 + (i // 2) * 235
        d.rounded_rectangle(
            (x, y, x + 860, y + 205), radius=16, fill=PANEL, outline=LINE
        )
        label(d, title, (x + 26, y + 24), 25, MUTED, True)
        label(d, value, (x + 26, y + 72), 65, col, True)
    y = 760
    for key, title in [
        ("player_id", "Shooter"),
        ("made", "Make / miss"),
        ("shot_value", "Shot value"),
    ]:
        s = summary[key]
        label(
            d,
            f"{title}: {s['correct']} correct · {s['wrong']} wrong · {s['unknown']} unresolved among temporal matches",
            (64, y),
            26,
            FG,
        )
        y += 48
    label(
        d,
        "Temporal matching uses a 3-second tolerance; it is not full event accuracy.",
        (64, 940),
        23,
        GOLD,
    )
    label(
        d,
        "Development sample only. Automatic player totals are incomplete and can be wrong.",
        (64, 983),
        23,
        CORAL,
    )
    slates.append(im)
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    label(d, "FILM ROOM", (64, 35), 20, GREEN, True)
    label(
        d, "Player shooting · AI detected counts vs reference", (64, 84), 37, FG, True
    )
    label(
        d,
        "Same opening Q1 excerpt only. Each pair is AI / reference. Unknown and missed events are not repaired.",
        (64, 146),
        23,
        MUTED,
    )
    for x, text in [
        (64, "TEAM / #"),
        (240, "PLAYER"),
        (800, "PTS"),
        (1000, "FGM"),
        (1180, "FGA"),
        (1360, "FTA"),
        (1540, "UNRESOLVED"),
    ]:
        label(d, text, (x, 220), 21, MUTED, True)
    rows = [
        r
        for r in comparison["player_comparison"]
        if r["AI_detected_attempts"]
        or r["official_excerpt_FGA"]
        or r["official_excerpt_FTA"]
    ]
    for i, r in enumerate(rows[:12]):
        y = 262 + i * 51
        if i % 2 == 0:
            d.rounded_rectangle((48, y - 2, 1872, y + 47), radius=8, fill=PANEL)
        col = TEAM[r["team"]]
        label(d, f"{r['team']} #{r['jersey']}", (64, y + 6), 21, col, True)
        label(d, r["name"], (240, y + 6), 23, FG, True)
        for x, key in [(800, "PTS"), (1000, "FGM"), (1180, "FGA"), (1360, "FTA")]:
            ai, ref = r["AI_detected_" + key], r["official_excerpt_" + key]
            label(
                d, f"{ai} / {ref}", (x, y + 6), 23, GOLD if ai == ref else CORAL, True
            )
        label(
            d,
            str(r["AI_unknown_outcomes"] + r["AI_unknown_shot_types"]),
            (1590, y + 6),
            23,
            GOLD,
            True,
        )
    label(
        d,
        "AI counts describe detected, attributed events only; zero does not mean a verified zero.",
        (64, 930),
        23,
        GOLD,
    )
    label(
        d,
        "Unresolved column sums missing outcome and type fields. Full event errors and all 24 players are in the CSVs.",
        (64, 974),
        22,
        MUTED,
    )
    label(
        d,
        "Rebounds, assists, steals, fouls, substitutions and plus/minus remain pending.",
        (64, 1014),
        22,
        MUTED,
    )
    slates.append(im)
    return slates


def chart(im, events, t):
    ox, oy, s = base_court(im, (1352, 610, 512, 268))
    d = ImageDraw.Draw(im)
    done = [e for e in events if e["confirmed_after_s"] <= t]
    for e in done:
        loc = e.get("shot_location")
        if not loc:
            continue
        a, b = loc["court_m_approx"]
        x, y = ox + a * s, oy + b * s
        r = loc["tolerance_radius_m"] * s
        col = GREEN if e["made"] is True else CORAL if e["made"] is False else GOLD
        d.ellipse((x - r, y - r, x + r, y + r), outline=col, width=1)
        if e["made"] is True:
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=col)
        elif e["made"] is False:
            d.line((x - 4, y - 4, x + 4, y + 4), fill=col, width=2)
            d.line((x - 4, y + 4, x + 4, y - 4), fill=col, width=2)
        else:
            label(d, "?", (x - 5, y - 12), 19, GOLD, True)
    for i, e in enumerate(done[-3:]):
        who = (
            f"{e['team'] or '?'} #{e['jersey']}"
            if e["player_id"]
            else f"{e['team'] or '?'} · shooter ?"
        )
        value = {1: "FT", 2: "2PT", 3: "3PT", None: "type ?"}[e["shot_value"]]
        result = (
            "made"
            if e["made"] is True
            else "missed" if e["made"] is False else "result ?"
        )
        col = GREEN if e["made"] is True else CORAL if e["made"] is False else GOLD
        label(d, f"{who} · {value} · {result}", (1352, 897 + i * 30), 17, col)
    return len(done)


def control_cards(im, state, names):
    d = ImageDraw.Draw(im)
    c = state["cumulative"]
    for x in (32, 460):
        d.rounded_rectangle(
            (x, 938, x + 410, 1028), radius=12, fill=PANEL, outline=LINE
        )
    team = state["team"]
    colour = TEAM.get(team, GOLD)
    d.rounded_rectangle((32, 952, 36, 1013), radius=2, fill=colour)
    label(d, "ESTIMATED POSSESSION", (50, 947), 14, colour, True)
    live = state["clock_state"] == "running_clock"
    certain = state["status"] in ("supported", "trajectory_supported") and live
    pill(
        d,
        "SUPPORTED" if certain else "UNCERTAIN",
        305,
        949,
        colour if certain else GOLD,
        "#1c2b3c",
        11,
    )
    pid = state["player_id"]
    who = (
        names[pid]["name"]
        if pid in names
        else f"{team} control · player ?" if team else "Ball control unresolved"
    )
    if state["clock_state"] == "clock_stopped":
        who = "Clock stopped · not timed"
    label(d, who, (50, 970), 20, FG, True)
    shares = c["share_of_resolved_control_pct"]
    coverage = c["live_view_control_coverage_pct"]
    cov = f"{coverage:.0f}%" if coverage is not None else "--"
    if coverage is not None and coverage >= 50:
        can = f"{shares['CAN']:.0f}%" if shares["CAN"] is not None else "--"
        fra = f"{shares['FRA']:.0f}%" if shares["FRA"] is not None else "--"
        text = f"Resolved CAN {can} / FRA {fra} · coverage {cov}"
    else:
        text = f"Observed CAN {c['control_time_s']['CAN']:.0f}s / FRA {c['control_time_s']['FRA']:.0f}s · coverage {cov}"
    label(d, text, (50, 998), 14, MUTED, True)
    d.rounded_rectangle((460, 952, 464, 1013), radius=2, fill=GOLD)
    label(d, "VISIBLE AI DRIBBLES", (478, 947), 14, GOLD, True)
    pill(d, "PARTIAL", 761, 949, GOLD, "#1c2b3c", 11)
    label(
        d,
        f"{c['detected_dribbles']} detected · {c['possible_dribbles']} possible",
        (478, 970),
        21,
        FG,
        True,
    )
    tc = c["team_dribbles"]
    text = f"Detected · CAN {tc['CAN']['detected']} / FRA {tc['FRA']['detected']}"
    if tc["unknown"]["detected"]:
        text += f" / team ? {tc['unknown']['detected']}"
    label(d, text, (478, 998), 16, MUTED, True)


def control_slate(control):
    s = control["summary"]
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    label(d, "FILM ROOM", (64, 35), 20, GREEN, True)
    label(
        d, "France vs Canada · possession and dribble estimates", (64, 85), 37, FG, True
    )
    label(
        d,
        "Calculated from neural ball/player/wrist observations and temporal motion checks.",
        (64, 148),
        25,
        MUTED,
    )
    panels = [
        (
            "Visible dribbles",
            f"{s['detected_dribbles']} detected / {s['possible_dribbles']} possible",
            GOLD,
        ),
        (
            "Resolved control coverage",
            f"{s['live_view_control_coverage_pct'] or 0:.1f}% of eligible live wide views",
            BLUE,
        ),
    ]
    for i, (title, value, col) in enumerate(panels):
        x = 64 + i * 900
        d.rounded_rectangle((x, 240, x + 860, 460), radius=16, fill=PANEL, outline=LINE)
        label(d, title, (x + 26, 269), 28, MUTED, True)
        label(d, value, (x + 26, 330), 37, col, True)
    shares = s["share_of_resolved_control_pct"]
    tc = s["team_dribbles"]
    for i, team in enumerate(["CAN", "FRA"]):
        y = 520 + i * 95
        share = f"{shares[team]:.1f}%" if shares[team] is not None else "unresolved"
        label(
            d,
            f"{team}: {tc[team]['detected']} detected + {tc[team]['possible']} possible dribbles",
            (64, y),
            29,
            TEAM[team],
            True,
        )
        text = (
            f"{share} of resolved control · {s['control_time_s'][team]:.1f}s supported"
            if (s["live_view_control_coverage_pct"] or 0) >= 50
            else f"{s['control_time_s'][team]:.1f}s observed control · full possession share unknown"
        )
        label(d, text, (980, y), 23, FG)
    label(
        d,
        f"Unresolved eligible live-view time: {s['unresolved_live_view_s']:.1f}s. Unknown time is excluded from the team shares.",
        (64, 750),
        25,
        GOLD,
    )
    label(
        d,
        "Control time describes visible ball control, not official team-possession counts.",
        (64, 805),
        25,
        MUTED,
    )
    label(
        d,
        "Possible bounces are separate; stopped-clock bounces and camera-cut joins are excluded.",
        (64, 858),
        25,
        MUTED,
    )
    label(
        d,
        "Counts are incomplete AI estimates. No official dribble reference or full-game accuracy claim.",
        (64, 940),
        25,
        CORAL,
    )
    label(
        d,
        "The following shooting audit remains unchanged; these additions do not fix shooter attribution.",
        (64, 995),
        23,
        MUTED,
    )
    return im


def main():
    p = argparse.ArgumentParser()
    for k in [
        "video",
        "tracks",
        "predictions",
        "ball",
        "court",
        "roster",
        "comparison",
        "output",
    ]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--preview-time", type=float)
    p.add_argument("--control", type=Path)
    a = p.parse_args()
    cv2.setNumThreads(2)
    pred = json.loads(a.predictions.read_text())
    events = pred["events"]
    assert (
        pred["reads_official_statistics"] is False
        and pred["reads_reviewed_identities"] is False
    )
    frames = json.loads(a.tracks.read_text())["frames"]
    times = [f["t"] for f in frames]
    balls = json.loads(a.ball.read_text())["frames"]
    bt = [b["t"] for b in balls]
    control = json.loads(a.control.read_text()) if a.control else None
    control_frames = control["frames"] if control else []
    control_times = [s["t"] for s in control_frames]
    court = json.loads(a.court.read_text())["frames"]
    ct = [f["t"] for f in court]
    roster = json.loads(a.roster.read_text())
    names = {r["player_id"]: r for r in roster}
    idframes = {}
    for ident in pred["identity_intervals"]:
        i = max(0, bisect.bisect_right(times, ident["start_s"]) - 1)
        idframes.setdefault(i, {})[ident["track_id"]] = {
            **ident,
            "name": names[ident["player_id"]]["name"],
        }
    background = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(background)
    label(d, "FILM ROOM", (32, 19), 15, GREEN, True)
    label(d, "France vs Canada", (32, 43), 35, FG, True)
    label(d, "Q1  /  opening sample", (456, 57), 20, MUTED)
    pill(d, "VIDEO-ONLY AI", 1480, 40, GOLD, "#2b2a25")
    pill(d, "25 FPS", 1747, 40, MUTED, "#1b293b")
    d.line((32, 103, 1888, 103), fill=LINE)
    label(d, "GAME FILM", (32, 120), 17, MUTED, True)
    d.rounded_rectangle((1318, 119, 1888, 505), radius=16, fill=PANEL, outline=LINE)
    label(d, "Live court positions", (1352, 130), 25, FG, True)
    for x, col, text in [
        (1360, GREEN, "France"),
        (1500, BLUE, "Canada"),
        (1635, MUTED, "Identity unknown"),
    ]:
        d.ellipse((x, 477, x + 8, 485), fill=col)
        label(d, text, (x + 18, 466), 16, MUTED)
    d.rounded_rectangle((1318, 525, 1888, 1030), radius=16, fill=PANEL, outline=LINE)
    label(d, "AI shot estimates", (1352, 544), 25, FG, True)
    label(d, "Green made · red miss · gold unresolved", (1352, 576), 17, MUTED)
    label(d, "Only located predictions appear on the map.", (1352, 997), 16, MUTED)
    label(d, "#  Automatic jersey hypothesis", (32, 874), 18, FG, True)
    label(
        d, "Solid ball ring: observed · dashed: short estimate", (385, 876), 17, MUTED
    )
    label(
        d,
        (
            "LIVE POSSESSION  /  AI DRIBBLES  /  LATEST SHOT"
            if control
            else "RECENT AI PREDICTIONS  /  PARTIAL DETECTED COUNTS"
        ),
        (32, 911),
        15,
        MUTED,
        True,
    )
    label(
        d,
        (
            "AI estimates only. Possible bounces stay separate. Control shares exclude unknown time; positions use manual floor calibration."
            if control
            else "Names and counts are uncorrected AI predictions. Positions use manually calibrated floor geometry."
        ),
        (32, 1043),
        16,
        MUTED,
    )
    cap = cv2.VideoCapture(str(a.video))
    sfps = cap.get(5)
    cursor = 0
    encoder = None
    count = 0
    last_map = []
    last_map_t = 0
    named = set()
    start = a.preview_time or 0
    end = start + 1 / 25 if a.preview_time is not None else 362
    if a.preview_time is not None:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * sfps))
        cursor = round(start * sfps)
    else:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                "25",
                "-i",
                "pipe:0",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "2",
                "-crf",
                "19",
                "-pix_fmt",
                "yuv420p",
                "-an",
                "-movflags",
                "+faststart",
                str(a.output),
            ],
            stdin=subprocess.PIPE,
        )
    try:
        for i in range(round((end - start) * 25)):
            t = start + i / 25
            target = round(t * sfps)
            while cursor < target:
                cap.grab()
                cursor += 1
            ok, image = cap.read()
            cursor += 1
            if not ok:
                raise RuntimeError(f"Source decode failed at {t}")
            fi = max(0, bisect.bisect_right(times, t) - 1)
            f = frames[fi]
            following = frames[min(fi + 1, len(frames) - 1)]
            future = (
                {p["track_id"]: p for p in following["players"]}
                if following["scene"] == f["scene"]
                else {}
            )
            people = []
            for person in f["players"]:
                q = dict(person)
                b = np.array(q["box"])
                n = future.get(q["track_id"])
                if n and following["t"] > f["t"]:
                    u = (t - f["t"]) / (following["t"] - f["t"])
                    b = (1 - u) * b + u * np.array(n["box"])
                q["box"] = b.tolist()
                people.append(q)
            bi = max(0, bisect.bisect_right(bt, t) - 1)
            ball = dict(balls[bi])
            nb = balls[min(bi + 1, len(balls) - 1)]
            if control:
                uniform = {
                    u["track_id"]: u["team"]
                    for u in ball.get("uniform_observations", [])
                }
                for person in people:
                    if uniform.get(person["track_id"]):
                        person["team"] = uniform[person["track_id"]]
                        person["team_from_current_torso_image"] = True
            if (
                ball["point"] is not None
                and nb["point"] is not None
                and ball["scene"] == f["scene"]
                and nb["scene"] == ball["scene"]
                and np.linalg.norm(np.array(nb["point"]) - ball["point"]) < 250
            ):
                u = (
                    (t - ball["t"]) / (nb["t"] - ball["t"])
                    if nb["t"] > ball["t"]
                    else 0
                )
                ball["point"] = (
                    (1 - u) * np.array(ball["point"]) + u * np.array(nb["point"])
                ).tolist()
            film, visible = annotate_film(
                image,
                people,
                idframes.get(fi, {}),
                t,
                ball,
                closeup=f["mode"] == "closeup",
            )
            cs = (
                control_frames[max(0, bisect.bisect_right(control_times, t) - 1)]
                if control
                else None
            )
            if (
                cs
                and cs["track_id"]
                and f["mode"] == "wide"
                and cs["clock_state"] == "running_clock"
            ):
                person = next(
                    (p for p in people if p["track_id"] == cs["track_id"]), None
                )
                if person:
                    b = person["box"]
                    x, y = int((b[0] + b[2]) / 3), int(b[3] * 2 / 3)
                    cv2.ellipse(
                        film, (x, y), (24, 9), 0, 0, 360, (90, 205, 245), 2, cv2.LINE_AA
                    )
                    cv2.putText(
                        film,
                        (
                            "CONTROL"
                            if cs["status"] in ("supported", "trajectory_supported")
                            else "CONTROL?"
                        ),
                        (max(0, x - 38), max(18, y - 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.42,
                        (90, 205, 245),
                        1,
                        cv2.LINE_AA,
                    )
            named.update(p["player_id"] for p in visible if p["player_id"])
            im = background.copy()
            im.paste(Image.fromarray(cv2.cvtColor(film, cv2.COLOR_BGR2RGB)), (32, 152))
            d = ImageDraw.Draw(im)
            pill(
                d,
                (
                    "Ball observed"
                    if ball["status"] in ("detected", "image_tracked")
                    else (
                        "Ball estimated"
                        if ball["point"] is not None
                        else "Ball unresolved"
                    )
                ),
                785,
                115,
                GOLD,
                "#2b2a25",
                14,
            )
            label(
                d, f"{int(t)//60:02d}:{int(t)%60:02d} / 06:02", (1090, 121), 17, MUTED
            )
            ci = max(0, bisect.bisect_right(ct, t) - 1)
            cal = court[ci]
            H = (
                np.array(cal["H"])
                if cal["H"] is not None
                and cal["scene"] == f["scene"]
                and t - cal["t"] < 0.5
                else None
            )
            if H is not None and ci + 1 < len(court):
                nxt = court[ci + 1]
                if nxt["H"] is not None and nxt["scene"] == cal["scene"]:
                    pixels = np.array(
                        [[600, 500], [1300, 500], [1300, 850], [600, 850]], float
                    )
                    u = np.clip((t - cal["t"]) / (nxt["t"] - cal["t"]), 0, 1)
                    world = (1 - u) * project(pixels, H) + u * project(pixels, nxt["H"])
                    H, _ = cv2.findHomography(pixels, world, 0)
            paused = H is None or f["mode"] == "closeup"
            mapped = draw_map(im, visible, H, paused, last_map, t - last_map_t)
            if not paused:
                last_map = mapped
                last_map_t = t
            d = ImageDraw.Draw(im)
            pill(
                d,
                "PAUSED" if paused else "LIVE",
                1770,
                132,
                GOLD if paused else GREEN,
                "#2b2a25" if paused else "#1b352e",
                13,
            )
            n = chart(im, events, t)
            done = [e for e in events if e["confirmed_after_s"] <= t]
            totals = aggregate_predictions(done, roster)
            recent = [done[-1]] if control and done else list(reversed(done[-3:]))
            if not recent and not control:
                label(
                    d,
                    "Waiting for video evidence — no official events are inserted.",
                    (48, 965),
                    23,
                    MUTED,
                )
            for j, e in enumerate(recent, start=2 if control else 0):
                x = 32 + j * 428
                colour = TEAM.get(e["team"], MUTED)
                d.rounded_rectangle(
                    (x, 938, x + 410, 1028), radius=12, fill=PANEL, outline=LINE
                )
                d.rounded_rectangle((x, 952, x + 4, 1013), radius=2, fill=colour)
                et = e["video_time_s"]
                label(
                    d,
                    f"AI · {int(et)//60:02d}:{int(et)%60:02d} · {e['team'] or '?'} #{e['jersey'] or '?'}",
                    (x + 18, 947),
                    14,
                    colour,
                    True,
                )
                label(d, e["name"], (x + 18, 970), 21, FG, True)
                if e["player_id"]:
                    st = totals[e["player_id"]]
                    text = f"{st['FGM']}/{st['FGA']} FG*  {st['FTM']}/{st['FTA']} FT*  {st['PTS']} PTS*"
                else:
                    text = "Player attribution unresolved"
                label(d, text, (x + 18, 997), 17, MUTED, True)
                status = (
                    "MADE?"
                    if e["made"] is True
                    else "MISS?" if e["made"] is False else "UNKNOWN"
                )
                pill(
                    d,
                    status,
                    x + 280,
                    949,
                    (
                        GREEN
                        if e["made"] is True
                        else CORAL if e["made"] is False else GOLD
                    ),
                    "#1c2b3c",
                    12,
                )
            if control:
                control_cards(im, cs, names)
                if not recent:
                    d.rounded_rectangle(
                        (888, 938, 1298, 1028), radius=12, fill=PANEL, outline=LINE
                    )
                    label(d, "LATEST AI SHOT", (906, 947), 14, MUTED, True)
                    label(d, "Waiting for evidence", (906, 975), 22, MUTED)
                latest = [
                    e
                    for e in control["events"]
                    if e["status"] != "excluded"
                    and 0 <= t - e["decision_time_s"] < 0.65
                ]
                if latest:
                    e = latest[-1]
                    pill(
                        d,
                        (
                            "AI DRIBBLE +1"
                            if e["status"] == "detected"
                            else "POSSIBLE BOUNCE"
                        ),
                        1045,
                        162,
                        BLUE if e["status"] == "detected" else GOLD,
                        "#172331",
                        13,
                    )
            label(d, f"{n} AI attempts · counts incomplete*", (1510, 1043), 16, GOLD)
            if a.preview_time is not None:
                im.save(a.output, quality=94)
            else:
                encoder.stdin.write(im.tobytes())
                count += 1
                if i % 750 == 0:
                    print(f"Automatic client presentation {i}/9050", flush=True)
        if encoder:
            comparison = json.loads(a.comparison.read_text())
            slates = ([control_slate(control)] if control else []) + audit_slates(
                comparison
            )
            for j, slate in enumerate(slates):
                slate.save(
                    a.output.parent / f"automatic_audit_slate_{j}.jpg", quality=95
                )
                for _ in range(250):
                    encoder.stdin.write(slate.tobytes())
                    count += 1
    finally:
        cap.release()
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Presentation encoder failed")
    if encoder:
        manifest = {
            "video": a.output.name,
            "fps": 25,
            "resolution": [1920, 1080],
            "frame_count": count,
            "film_duration_s": 362,
            "comparison_slates_duration_s": 30 if control else 20,
            "total_duration_s": 392 if control else 382,
            "prediction_sha256": hashlib.sha256(a.predictions.read_bytes()).hexdigest(),
            "automatic_predictions": True,
            "official_data_in_prediction_counters": False,
            "reference_usage": "End comparison slates only",
            "named_player_ids": sorted(named),
            "court_calibration": "Manual floor anchors plus automatic registration",
            "limitations": "Uncorrected predictions; player counts incomplete and can be wrong",
            "control_sha256": (
                hashlib.sha256(a.control.read_bytes()).hexdigest() if control else None
            ),
            "possession_and_dribbles": (
                "Video-only estimates; possible counts separate" if control else None
            ),
        }
        (a.output.parent / "automatic_presentation_manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )


if __name__ == "__main__":
    main()

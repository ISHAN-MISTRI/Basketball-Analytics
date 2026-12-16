"""Render the accepted Serbia–Slovenia film-room design for France–Canada."""

import argparse, bisect, json, subprocess, hashlib
from collections import deque
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont
from basketball_ai.court import court_lines, project
from basketball_ai.stats import aggregate_events
from refine_sample import appearance, team

BG = "#0b1320"
PANEL = "#121f30"
LINE = "#26374a"
FG = "#ecf2f8"
MUTED = "#a4b5c8"
GREEN = "#8be5ac"
BLUE = "#80bcff"
GOLD = "#f0cd83"
CORAL = "#f5a49b"
TEAM = {"FRA": GREEN, "CAN": BLUE}
fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in fonts:
        fonts[key] = ImageFont.truetype(
            "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
            size,
        )
    return fonts[key]


def label(draw, text, xy, size=20, color=FG, bold=False):
    draw.text(xy, str(text), font=font(size, bold), fill=color)


def pill(draw, text, x, y, color=GREEN, bg="#1b352e", size=16):
    w = draw.textbbox((0, 0), text, font=font(size, True))[2] + 28
    draw.rounded_rectangle((x, y, x + w, y + 32), radius=16, fill=bg)
    label(draw, text, (x + 14, y + 4), size, color, True)
    return w


def base_court(im, rect):
    x, y, w, h = rect
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((x, y, x + w, y + h), radius=10, fill="#0d1927")
    scale = min((w - 28) / 28, (h - 24) / 15)
    ox = x + (w - 28 * scale) / 2
    oy = y + (h - 15 * scale) / 2
    for line in court_lines():
        d.line(
            [(ox + a * scale, oy + b * scale) for a, b in line],
            fill="#45596c",
            width=2,
            joint="curve",
        )
    return ox, oy, scale


def empty_stats():
    return {
        "PTS": 0,
        "FGM": 0,
        "FGA": 0,
        "FTM": 0,
        "FTA": 0,
        "2PM": 0,
        "2PA": 0,
        "3PM": 0,
        "3PA": 0,
    }


def annotate_film(frame, people, identities, t, ball, closeup=False):
    shown = []
    used = set()
    label_boxes = []
    film = cv2.resize(frame, (1280, 720))
    for p in sorted(
        people,
        key=lambda p: identities.get(p["track_id"], {}).get(
            "supporting_observations", 0
        ),
        reverse=True,
    ):
        b = p["box"]
        identity = identities.get(p["track_id"])
        pid = None
        observed = (
            p["team"]
            if p.get("team_from_current_torso_image")
            else team(appearance(frame, b))
        )
        if (
            identity
            and identity["start_s"] <= t < identity["end_s"]
            and identity["player_id"] not in used
        ):
            proposed_team = identity["player_id"].split(":")[0]
            if observed is None or observed == proposed_team:
                pid = identity["player_id"]
                used.add(pid)
        if closeup and pid is None:
            continue
        display_team = pid.split(":")[0] if pid else observed or p["team"]
        colour = TEAM.get(display_team, MUTED)
        rgb = tuple(int(colour[i : i + 2], 16) for i in (1, 3, 5))
        bgr = rgb[::-1]
        x1, y1, x2, y2 = (np.array(b) * 2 / 3).astype(int)
        if y2 < 270 or y2 > 675:
            continue
        cv2.ellipse(film, ((x1 + x2) // 2, y2), (17, 6), 0, 0, 360, bgr, 2, cv2.LINE_AA)
        for x, y, sx, sy in [
            (x1, y1, 1, 1),
            (x2, y1, -1, 1),
            (x1, y2, 1, -1),
            (x2, y2, -1, -1),
        ]:
            cv2.line(film, (x, y), (x + sx * 11, y), bgr, 1, cv2.LINE_AA)
            cv2.line(film, (x, y), (x, y + sy * 11), bgr, 1, cv2.LINE_AA)
        text = (
            f'#{pid.split(":")[1]} {identities[p["track_id"]]["name"]}'
            if pid
            else display_team or "PLAYER"
        )
        size = 0.45 if pid else 0.39
        tw, th = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0]
        lx = max(5, min(1270 - tw, x1))
        ly = max(24, y1 - 8)
        for _ in range(4):
            rect = (lx - 3, ly - th - 5, lx + tw + 5, ly + 4)
            if not any(
                rect[0] < r[2] and rect[2] > r[0] and rect[1] < r[3] and rect[3] > r[1]
                for r in label_boxes
            ):
                break
            ly = max(th + 8, ly - th - 11)
        label_boxes.append(rect)
        cv2.rectangle(film, (rect[0], rect[1]), (rect[2], rect[3]), (28, 24, 18), -1)
        cv2.putText(
            film, text, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, size, bgr, 1, cv2.LINE_AA
        )
        shown.append({**p, "player_id": pid, "team": display_team})
    if ball["point"] is not None:
        x, y = (np.array(ball["point"]) * 2 / 3).astype(int)
        if ball["status"] in ["detected", "image_tracked"]:
            cv2.circle(film, (x, y), 12, (90, 220, 255), 2, cv2.LINE_AA)
        else:
            for start in range(0, 360, 60):
                cv2.ellipse(
                    film,
                    (x, y),
                    (12, 12),
                    0,
                    start,
                    start + 35,
                    (90, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
    return film, shown


def draw_map(im, players, H, paused, last_players, age):
    ox, oy, s = base_court(im, (1352, 170, 512, 285))
    d = ImageDraw.Draw(im)
    mapped = []
    used = []
    if not paused:
        for p in players:
            b = p["box"]
            point = project([[(b[0] + b[2]) / 2, b[3]]], H)[0]
            if np.isfinite(point).all() and 0 <= point[0] <= 28 and 0 <= point[1] <= 15:
                mapped.append({**p, "court_m_approx": point.tolist()})
    for p in last_players if paused else mapped:
        a, b = p["court_m_approx"]
        x, y = ox + a * s, oy + b * s
        colour = "#718092" if paused else TEAM.get(p["team"], MUTED)
        named = p["player_id"] is not None
        d.ellipse(
            (x - 6, y - 6, x + 6, y + 6),
            fill=colour if named and not paused else "#0d1927",
            outline=colour,
            width=2,
        )
        if named and not paused:
            text = "#" + p["player_id"].split(":")[1]
            tw = d.textbbox((0, 0), text, font=font(14, True))[2]
            for dx, dy in [
                (10, -20),
                (10, 8),
                (-tw - 10, -20),
                (-tw - 10, 8),
                (10, -37),
            ]:
                lx = max(1358, min(1858 - tw, x + dx))
                ly = max(174, min(432, y + dy))
                r = (lx - 3, ly, lx + tw + 3, ly + 17)
                if not any(
                    r[0] < q[2] and r[2] > q[0] and r[1] < q[3] and r[3] > q[1]
                    for q in used
                ):
                    break
            used.append(r)
            d.line((x, y, lx, ly + 8), fill=colour)
            d.rounded_rectangle(r, radius=3, fill="#142335")
            label(d, text, (lx, ly - 2), 14, colour, True)
    if paused:
        d.rounded_rectangle((1392, 360, 1824, 438), radius=9, fill="#1d2938")
        label(d, "PAUSED · LAST CALIBRATED VIEW", (1410, 373), 17, GOLD, True)
        label(d, f"{age:.1f}s ago · markers are not live", (1410, 402), 17, MUTED)
    return mapped


def shot_chart(im, events, t):
    ox, oy, s = base_court(im, (1352, 610, 512, 268))
    d = ImageDraw.Draw(im)
    done = [e for e in events if e["confirmed_after_s"] <= t]
    for e in done:
        a, b = e["shot_location"]["court_m_approx"]
        x, y = ox + a * s, oy + b * s
        r = e["shot_location"]["tolerance_radius_m"] * s
        colour = GREEN if e["made"] else CORAL
        d.ellipse((x - r, y - r, x + r, y + r), outline=colour, width=1)
        if e["made"]:
            d.ellipse((x - 4, y - 4, x + 4, y + 4), fill=colour)
        else:
            d.line((x - 4, y - 4, x + 4, y + 4), fill=colour, width=2)
            d.line((x - 4, y + 4, x + 4, y - 4), fill=colour, width=2)
    for i, e in enumerate(done[-3:]):
        kind = "FT" if e["shot_value"] == 1 else f'{e["shot_value"]}PT'
        text = f'{e["team"]} #{e["jersey"]} {e["name"].split()[-1]} · {kind} ' + (
            "made" if e["made"] else "missed"
        )
        label(d, text, (1352, 895 + i * 30), 18, GREEN if e["made"] else CORAL)


def stats_slate(roster, events):
    im = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(im)
    label(d, "FILM ROOM", (64, 35), 18, GREEN, True)
    label(d, "France vs Canada · reviewed sample stats", (64, 75), 40, FG, True)
    label(
        d,
        "Opening Q1 excerpt · 18 reviewed attempts · Canada 6 / France 13",
        (64, 136),
        25,
        MUTED,
    )
    pill(d, "MATCHED TO OFFICIAL SAME-INTERVAL EVENTS", 1120, 130, GREEN, size=15)
    totals = aggregate_events(events)["players"]
    columns = [64, 145, 265, 750, 900, 1085, 1270, 1450, 1635]
    headers = ["TEAM", "#", "PLAYER", "PTS", "FG", "2PT", "3PT", "FT", "CHECK"]
    for x, text in zip(columns, headers):
        label(d, text, (x, 218), 20, MUTED, True)
    order = sorted(
        totals, key=lambda pid: (pid.split(":")[0], -totals[pid]["PTS"], pid)
    )
    for i, pid in enumerate(order):
        y = 263 + i * 68
        r = roster[pid]
        st = totals[pid]
        d.rounded_rectangle(
            (48, y - 5, 1872, y + 55), radius=8, fill=PANEL if i % 2 == 0 else BG
        )
        values = [
            r["team"],
            r["jersey"],
            r["name"],
            str(st["PTS"]),
            f'{st["FGM"]}/{st["FGA"]}',
            f'{st["2PM"]}/{st["2PA"]}',
            f'{st["3PM"]}/{st["3PA"]}',
            f'{st["FTM"]}/{st["FTA"]}',
            "MATCH",
        ]
        for j, (x, value) in enumerate(zip(columns, values)):
            label(
                d,
                value,
                (x, y + 7),
                24,
                TEAM[r["team"]] if j < 2 else GREEN if j == 8 else FG,
                j in [2, 3, 8],
            )
    label(
        d,
        "Reviewed/reference-assisted results, not autonomous model accuracy.",
        (64, 940),
        23,
        GOLD,
    )
    label(
        d,
        "Includes every reviewed FG and FT attempt in the excerpt. Rebounds, assists and other event types remain pending.",
        (64, 985),
        20,
        MUTED,
    )
    return im


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--preview-time", type=float)
    a = p.parse_args()
    cv2.setNumThreads(2)
    tracks = json.loads((a.data / "presentation_v3/refined_tracks.json").read_text())
    frames = tracks["frames"]
    times = [f["t"] for f in frames]
    identities = tracks["identities"]
    roster = {r["player_id"]: r for r in json.loads(a.roster.read_text())}
    reviewed_intervals = json.loads(
        (a.data / "verified/identity_intervals.json").read_text()
    )["decisions"]
    for identity in identities.values():
        identity["name"] = roster[identity["player_id"]]["name"]
    court = json.loads(
        (a.data / "presentation_v3/court_stable/court_map.json").read_text()
    )["frames"]
    ct = [r["t"] for r in court]
    events = json.loads((a.data / "verified/reviewed_shots.json").read_text())["events"]
    ballfile = a.data / "presentation_v3/ball/ball_path.json"
    balls = (
        json.loads(ballfile.read_text())["frames"]
        if ballfile.exists()
        else [f["ball"] for f in frames]
    )
    background = Image.new("RGB", (1920, 1080), BG)
    d = ImageDraw.Draw(background)
    label(d, "FILM ROOM", (32, 19), 15, GREEN, True)
    label(d, "France vs Canada", (32, 43), 35, FG, True)
    label(d, "Q1  /  opening sample", (456, 57), 20, MUTED)
    pill(d, "REVIEW-ASSISTED SAMPLE", 1451, 40, GREEN)
    pill(d, "25 FPS", 1747, 40, MUTED, "#1b293b")
    d.line((32, 103, 1888, 103), fill=LINE)
    label(d, "GAME FILM", (32, 120), 17, MUTED, True)
    d.rounded_rectangle((1318, 119, 1888, 505), radius=16, fill=PANEL, outline=LINE)
    label(d, "Live court positions", (1352, 130), 25, FG, True)
    for x, col, text in [
        (1360, GREEN, "France"),
        (1500, BLUE, "Canada"),
        (1635, MUTED, "Identity pending"),
    ]:
        d.ellipse((x, 477, x + 8, 485), fill=col)
        label(d, text, (x + 18, 466), 16, MUTED)
    d.rounded_rectangle((1318, 525, 1888, 1030), radius=16, fill=PANEL, outline=LINE)
    label(d, "Reviewed shot locations", (1352, 544), 25, FG, True)
    label(d, "Approximate film-reviewed zones", (1352, 576), 17, MUTED)
    label(d, "Rings show location uncertainty.", (1352, 997), 16, MUTED)
    label(d, "#  Reviewed jersey number", (32, 874), 18, FG, True)
    label(
        d, "Solid ball ring: observed · dashed: short estimate", (385, 876), 17, MUTED
    )
    label(
        d,
        "RECENT REVIEWED PLAYS  /  CUMULATIVE SAMPLE COUNTS",
        (32, 911),
        15,
        MUTED,
        True,
    )
    label(
        d,
        "Names use jersey review + roster help. Positions and shot zones are estimates.",
        (32, 1043),
        16,
        MUTED,
    )
    label(d, "16 FG attempts + 2 FT attempts reviewed", (1460, 1043), 16, MUTED)
    cap = cv2.VideoCapture(str(a.video))
    sourcefps = cap.get(5)
    cursor = 0
    encoder = None
    last_mapped = []
    last_map_t = 0
    named = set()
    rendered_frames = 0
    fps = 25
    duration = 362
    start = 0
    if a.preview_time is not None:
        start = a.preview_time
        end = start + 1 / fps
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(start * sourcefps))
        cursor = round(start * sourcefps)
    else:
        end = duration
        a.output.parent.mkdir(parents=True, exist_ok=True)
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "1920x1080",
                "-r",
                str(fps),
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
        for i in range(round((end - start) * fps)):
            t = start + i / fps
            target = round(t * sourcefps)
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
                    b = (1 - (t - f["t"]) / (following["t"] - f["t"])) * b + (
                        t - f["t"]
                    ) / (following["t"] - f["t"]) * np.array(n["box"])
                q["box"] = b.tolist()
                people.append(q)
            ball = dict(balls[fi])
            nb = balls[min(fi + 1, len(balls) - 1)]
            if (
                ball["point"] is not None
                and nb["point"] is not None
                and following["scene"] == f["scene"]
                and following["t"] > f["t"]
                and np.linalg.norm(np.array(nb["point"]) - ball["point"]) < 250
            ):
                alpha = (t - f["t"]) / (following["t"] - f["t"])
                ball["point"] = (
                    (1 - alpha) * np.array(ball["point"])
                    + alpha * np.array(nb["point"])
                ).tolist()
            active_identities = {
                v["track_id"]: {**v, "name": roster[v["player_id"]]["name"]}
                for v in reviewed_intervals
                if v["start_s"] <= t < v["end_s"]
            }
            film, visible = annotate_film(
                image,
                people,
                active_identities,
                t,
                ball,
                closeup=f["mode"] == "closeup",
            )
            named.update(p["player_id"] for p in visible if p["player_id"])
            im = background.copy()
            im.paste(Image.fromarray(cv2.cvtColor(film, cv2.COLOR_BGR2RGB)), (32, 152))
            d = ImageDraw.Draw(im)
            pill(
                d,
                (
                    "Ball observed"
                    if ball["status"] in ["detected", "image_tracked"]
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
            mapped = draw_map(im, visible, H, paused, last_mapped, t - last_map_t)
            if not paused:
                last_mapped = mapped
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
            shot_chart(im, events, t)
            done = [e for e in events if e["confirmed_after_s"] <= t]
            totals = aggregate_events(done)["players"]
            recent = []
            for e in reversed(done):
                if e["player_id"] not in [q["player_id"] for q in recent]:
                    recent.append(e)
                if len(recent) == 3:
                    break
            for e in events:
                if len(recent) == 3:
                    break
                if e["player_id"] not in [q["player_id"] for q in recent]:
                    recent.append(e)
            for j, e in enumerate(recent):
                x = 32 + j * 428
                pid = e["player_id"]
                st = totals.get(pid, empty_stats())
                colour = TEAM[e["team"]]
                d.rounded_rectangle(
                    (x, 938, x + 410, 1028), radius=12, fill=PANEL, outline=LINE
                )
                d.rounded_rectangle((x, 952, x + 4, 1013), radius=2, fill=colour)
                label(
                    d,
                    f'{e["team"]}  #{e["jersey"]}  ·  Q1 {e["game_clock_official"]}',
                    (x + 18, 947),
                    14,
                    colour,
                    True,
                )
                label(d, e["name"], (x + 18, 970), 21, FG, True)
                label(
                    d,
                    f'{st["FGM"]}/{st["FGA"]} FG   {st["FTM"]}/{st["FTA"]} FT   {st["PTS"]} PTS',
                    (x + 18, 997),
                    18,
                    MUTED,
                    True,
                )
                complete = e["confirmed_after_s"] <= t
                status = ("MADE" if e["made"] else "MISSED") if complete else "UP NEXT"
                pill(
                    d,
                    status,
                    x + 290,
                    949,
                    GREEN if complete and e["made"] else CORAL if complete else MUTED,
                    "#1c2b3c",
                    12,
                )
            if a.preview_time is not None:
                im.save(a.output, quality=94)
            else:
                encoder.stdin.write(im.tobytes())
                rendered_frames += 1
                if i in [1000, 2000, 4000, 7000, 9000]:
                    im.save(a.output.parent / f"presentation_frame_{i}.jpg", quality=94)
                if i % 750 == 0:
                    print(f"Client presentation {i}/{round(duration*fps)}", flush=True)
        if encoder:
            slate = stats_slate(roster, events)
            slate.save(a.output.parent / "reviewed_stats_slate.jpg", quality=95)
            for _ in range(10 * fps):
                encoder.stdin.write(slate.tobytes())
                rendered_frames += 1
    finally:
        cap.release()
        if encoder:
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("Presentation encoder failed")
    if encoder:
        (a.output.parent / "presentation_manifest.json").write_text(
            json.dumps(
                {
                    "video": a.output.name,
                    "fps": fps,
                    "resolution": [1920, 1080],
                    "film_duration_s": duration,
                    "stats_slate_duration_s": 10,
                    "frame_count": rendered_frames,
                    "named_player_ids": sorted(named),
                    "reviewed_shots": len(events),
                    "automatic_player_statistics": False,
                    "design_source": "Accepted Serbia-Slovenia presentation_v6 layout",
                    "shot_locations": "Approximate reviewed zones, not exact takeoff coordinates",
                    "reviewed_events_sha256": hashlib.sha256(
                        (a.data / "verified/reviewed_shots.json").read_bytes()
                    ).hexdigest(),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()

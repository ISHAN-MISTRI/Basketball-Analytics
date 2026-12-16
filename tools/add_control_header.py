"""Add video-inferred control metrics in unused header space of a frozen demo.

The film, player labels, court maps and existing statistics are not recalculated.
"""

import argparse, hashlib, json, subprocess
from pathlib import Path
from overlay_jersey_labels import ass_time


def header_lines(state, names=None):
    c = state["cumulative"]
    valid = (
        state["status"] in ("supported", "trajectory_supported")
        and state["clock_state"] == "running_clock"
    )
    if state["clock_state"] == "clock_stopped":
        who = "Clock stopped - not timed"
    elif valid and state["team"]:
        identity = (names or {}).get(state.get("player_id"))
        who = (
            f"{state['team']} #{identity['jersey']} {identity['name']}"
            if identity
            else f"{state['team']} control - player ?"
        )
    elif state["team"] and state["clock_state"] == "running_clock":
        who = f"{state['team']} control ? - estimated"
    else:
        who = "Control unresolved"
    coverage = c["live_view_control_coverage_pct"]
    cov = "--" if coverage is None else f"{coverage:.0f}%"
    return [
        (
            "AI POSSESSION - partial",
            who,
            f"Observed CAN {c['control_time_s']['CAN']:.0f}s / FRA {c['control_time_s']['FRA']:.0f}s | coverage {cov}",
        ),
        (
            "AI DRIBBLES - incomplete",
            f"{c['detected_dribbles']} detected / {c['possible_dribbles']} possible",
            f"Detected: CAN {c['team_dribbles']['CAN']['detected']} / FRA {c['team_dribbles']['FRA']['detected']} / team ? {c['team_dribbles']['unknown']['detected']}",
        ),
    ]


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "control", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--extra-ass", type=Path)
    p.add_argument("--roster", type=Path)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    control = json.loads(a.control.read_text())
    names = (
        {r["player_id"]: r for r in json.loads(a.roster.read_text())}
        if a.roster
        else None
    )
    frames = control["frames"]
    assert control.get("sample_fps") == 15 and frames[-1]["t"] < 362
    ass = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,17,&H00F8F2EC,&H00F8F2EC,&H00182024,&H00182024,-1,0,0,0,100,100,0,0,3,3,0,7,0,0,0,1
Style: Header,Segoe UI,14,&H00F8F2EC,&H00F8F2EC,&H00301F12,&H00301F12,-1,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    for x, width in [(727, 342), (1081, 342)]:
        drawing = "{" + f"\\an7\\pos({x},14)\\p1\\c&H301F12&\\bord1\\3c&H4A3726&" + "}"
        shape = f"m 9 0 l {width-9} 0 b {width} 0 {width} 0 {width} 9 l {width} 69 b {width} 78 {width} 78 {width-9} 78 l 9 78 b 0 78 0 78 0 69 l 0 9 b 0 0 0 0 9 0"
        ass += f"Dialogue: 1,0:00:00.00,0:06:02.00,Header,,0,0,0,,{drawing}{shape}\n"
    # Quantize only displayed text changes, never infer or smooth new counts.
    previous = None
    start = None
    intervals = []
    for f in frames:
        text = header_lines(f, names)
        if text != previous:
            if previous is not None:
                intervals.append((start, f["t"], previous))
            previous = text
            start = f["t"]
    intervals.append((start, 362, previous))
    for start, end, text in intervals:
        for col, lines in enumerate(text):
            x = 739 + col * 354
            for j, line in enumerate(lines):
                color = (
                    "&H83CDF0&" if j == 0 else "&HF8F2EC&" if j == 1 else "&HC8B5A4&"
                )
                size = 13 if j in (0, 2) else 17
                tag = (
                    "{"
                    + f"\\an7\\pos({x},{19+j*24})\\fs{size}\\c{color}\\clip(727,14,1424,93)"
                    + "}"
                )
                ass += f"Dialogue: 2,{ass_time(start)},{ass_time(end)},Header,,0,0,0,,{tag}{line}\n"
    if a.extra_ass:
        ass += "".join(
            line + "\n"
            for line in a.extra_ass.read_text(encoding="utf-8-sig").splitlines()
            if line.startswith("Dialogue:")
        )
    subtitle = a.output.with_suffix(".ass")
    subtitle.write_text(ass, encoding="utf-8-sig")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "base_video": a.video.name,
        "base_sha256": sha(a.video),
        "control_sha256": sha(a.control),
        "control_summary": control["summary"],
        "header_bounds": [726, 12, 1426, 95],
        "keeps_existing_film_names_maps_shots_and_stats": True,
        "possession_denominator": "Observed resolved controller time only; no overall possession shares",
        "counts": "Detected cycles separate from possible bounces, incomplete",
        "new_player_dribble_attribution": False,
        "official_statistics_read": False,
        "extra_labels_ass": sha(a.extra_ass) if a.extra_ass else None,
        "display_change_intervals": len(intervals),
        "lossless": True,
    }
    if a.roster:
        manifest["controller_name_roster_sha256"] = sha(a.roster)
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)
    if a.prepare_only:
        return
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "8",
            "-i",
            str(a.video.resolve()),
            "-vf",
            "ass=" + subtitle.name,
            "-c:v",
            "libx264",
            "-crf",
            "0",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-pix_fmt",
            "yuv420p",
            "-an",
            "-movflags",
            "+faststart",
            str(a.output.resolve()),
        ],
        cwd=subtitle.parent,
        check=True,
    )


if __name__ == "__main__":
    main()

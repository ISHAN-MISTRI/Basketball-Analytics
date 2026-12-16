"""Add display-only OCR hypotheses to a frozen accepted video.

No court, shot, ball or statistical calculation is run by this tool. Lossless
encoding preserves every decoded source pixel outside the subtitle rectangles.
"""

import argparse, hashlib, json, subprocess
from collections import Counter
from pathlib import Path


def ass_time(t):
    cs = round(t * 100)
    return f"{cs//360000}:{cs//6000%60:02}:{cs//100%60:02}.{cs%100:02}"


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "labels", "tracks", "reviewed", "roster", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--prepare-only", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    frames = json.loads(a.tracks.read_text())["frames"]
    hyp = json.loads(a.labels.read_text())["decisions"]
    reviewed = json.loads(a.reviewed.read_text())["decisions"]
    roster = {r["player_id"]: r for r in json.loads(a.roster.read_text())}
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
ScaledBorderAndShadow: yes
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Segoe UI,17,&H00ACE58B,&H00ACE58B,&H00182024,&H00182024,-1,0,0,0,100,100,0,0,3,3,0,7,0,0,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    boxes = []
    named = set()
    for i, f in enumerate(frames):
        t = f["t"]
        end = min(frames[i + 1]["t"] if i + 1 < len(frames) else 362, 362)
        if f["mode"] != "wide":
            continue
        active = {d["track_id"]: d for d in hyp if d["start_s"] <= t < d["end_s"]}
        competing = Counter(d["player_id"] for d in active.values())
        existing = [d for d in reviewed if d["start_s"] <= t < d["end_s"]]
        protected = {d["track_id"] for d in existing}
        used = {d["player_id"] for d in existing}
        local = []
        for person in f["players"]:
            tid = person["track_id"]
            d = active.get(tid)
            if (
                not d
                or tid in protected
                or d["player_id"] in used
                or competing[d["player_id"]] > 1
            ):
                continue
            b = person["box"]
            y2 = b[3] * 2 / 3
            if y2 < 270 or y2 > 675 or person["source"] != "detected":
                continue
            r = roster[d["player_id"]]
            text = f"#{r['jersey']} {r['name']} ?"
            x = max(40, min(1050, round(32 + b[0] * 2 / 3)))
            y = max(180, min(820, round(152 + b[1] * 2 / 3 - 30)))
            # All subtitles are clipped inside film; no label reaches either map.
            rect = [x - 4, y - 4, min(1309, x + len(text) * 10 + 8), y + 27]
            if any(
                rect[0] < q[2] and rect[2] > q[0] and rect[1] < q[3] and rect[3] > q[1]
                for q in local
            ):
                continue
            local.append(rect)
            used.add(d["player_id"])
            named.add(d["player_id"])
            colour = "&HACE58B&" if r["team"] == "FRA" else "&HFFBC80&"
            tag = "{" + f"\\an7\\pos({x},{y})\\clip(33,153,1311,871)\\c{colour}" + "}"
            lines.append(
                f"Dialogue: 0,{ass_time(t)},{ass_time(end)},Default,,0,0,0,,{tag}{text}\n"
            )
            boxes.append(
                {
                    "start_s": t,
                    "end_s": end,
                    "box": rect,
                    "player_id": d["player_id"],
                    "track_id": tid,
                }
            )
    subtitle = a.output.with_suffix(".ass")
    subtitle.write_text(header + "".join(lines), encoding="utf-8-sig")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {
        "base_video": a.video.name,
        "base_sha256": sha(a.video),
        "overlay_predictions_sha256": sha(a.labels),
        "mode": "Display-only neural OCR hypotheses marked ? on frozen review-assisted video",
        "court_and_shooting_logic_changed": False,
        "statistics_reattributed": False,
        "court_panels_pixel_preserved_by_lossless_encoding": True,
        "named_hypotheses": sorted(named),
        "subtitle_events": len(lines),
        "overlay_boxes": boxes,
        "input_sha256": {
            k: sha(getattr(a, k)) for k in ["tracks", "reviewed", "roster"]
        },
    }
    a.output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        json.dumps({"subtitle_events": len(lines), "players": sorted(named)}),
        flush=True,
    )
    if a.prepare_only:
        return
    # Relative subtitle filename avoids Windows drive-colon filter escaping.
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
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

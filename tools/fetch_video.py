"""Fetch an explicitly requested public game excerpt without browser cookies."""

import argparse
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start", type=float, required=True)
    p.add_argument("--duration", type=float, required=True)
    p.add_argument("--height", type=int, default=1080)
    p.add_argument(
        "--yt-dlp-path", type=Path, help="Optional existing yt-dlp package directory"
    )
    a = p.parse_args()
    if a.yt_dlp_path:
        sys.path.insert(0, str(a.yt_dlp_path.resolve()))
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import download_range_func

    a.output.parent.mkdir(parents=True, exist_ok=True)
    options = {
        "format": f"bestvideo[height<={a.height}][ext=mp4][vcodec^=avc1]+bestaudio[ext=m4a]/best[height<={a.height}]/best",
        "outtmpl": str(a.output.with_suffix(".%(ext)s")),
        "merge_output_format": "mp4",
        "download_ranges": download_range_func(None, [(a.start, a.start + a.duration)]),
        "noplaylist": True,
        "socket_timeout": 25,
        "retries": 2,
        "quiet": True,
    }
    with YoutubeDL(options) as y:
        i = y.extract_info(a.url, download=True)
    manifest = {
        k: i.get(k) for k in ["id", "title", "duration", "availability", "chapters"]
    }
    manifest.update(
        {
            "source_url": a.url,
            "requested_start_s": a.start,
            "requested_duration_s": a.duration,
            "local_file": a.output.name,
            "alignment": "Requested stream timestamps; verify against game clock before comparing events.",
        }
    )
    a.output.with_suffix(".source.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()

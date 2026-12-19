"""Resolve a system or packaged FFmpeg; support metadata without ffprobe."""

import json
import math
from pathlib import Path
import shutil
import subprocess


def ffmpeg_executable():
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError) as error:
        raise RuntimeError(
            "FFmpeg unavailable. Run tools/setup_full_analysis.py or install imageio-ffmpeg."
        ) from error


def probe_metadata(path):
    probe = shutil.which("ffprobe")
    if probe:
        result = subprocess.run(
            [
                probe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:format=duration",
                "-of",
                "json",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode:
            raise ValueError(
                "This file could not be decoded as a video. Use MP4, MOV, MKV or WebM."
            )
        data = json.loads(result.stdout)
        if not data.get("streams"):
            raise ValueError("No video stream found")
        values = {"duration_s": float(data["format"]["duration"]), **data["streams"][0]}
    else:
        try:
            import cv2
        except ImportError as error:
            raise ValueError(
                "Video metadata needs ffprobe or OpenCV. Run full-analysis setup."
            ) from error
        capture = cv2.VideoCapture(str(Path(path)))
        try:
            if not capture.isOpened():
                raise ValueError("Video could not be opened")
            fps, frames = capture.get(cv2.CAP_PROP_FPS), capture.get(
                cv2.CAP_PROP_FRAME_COUNT
            )
            if (
                not math.isfinite(fps)
                or not math.isfinite(frames)
                or fps <= 0
                or frames <= 0
            ):
                raise ValueError(
                    "Video duration could not be established; install ffprobe for this file"
                )
            values = {
                "duration_s": frames / fps,
                "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            }
        finally:
            capture.release()
    if (
        not math.isfinite(values["duration_s"])
        or not 0 < values["duration_s"] < 24 * 3600
        or min(values["width"], values["height"]) <= 0
    ):
        raise ValueError("Invalid video dimensions or duration")
    return values

"""Command line operations; inference never reads official box-score totals."""

import argparse
from pathlib import Path
import json
import os
import time


def doctor(args):
    import importlib.metadata as md
    import torch
    import cv2
    from .model import sha256

    result = {
        "python": __import__("sys").version.split()[0],
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "packages": {
            name: md.version(name)
            for name in [
                "torch",
                "numpy",
                "rfdetr",
                "supervision",
                "trackers",
                "easyocr",
                "opencv-python",
            ]
        },
        "ffmpeg": __import__("shutil").which("ffmpeg"),
        "weights_exists": args.weights.is_file(),
    }
    if args.weights.is_file():
        result["weights_sha256"] = sha256(args.weights)
    print(json.dumps(result, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2))


def detect(args):
    os.environ["USE_TF"] = "0"
    os.environ["USE_TORCH"] = "1"
    if args.cache_dir:
        os.environ["HF_HOME"] = str(args.cache_dir.resolve())
    import cv2
    import torch
    from .model import Detector, sha256

    if not args.weights.is_file():
        raise SystemExit("Model checkpoint missing. See models/manifest.json.")
    if (
        not 0 < args.fps <= 60
        or args.duration <= 0
        or args.start < 0
        or not 0 < args.threshold < 1
    ):
        raise SystemExit("Invalid analysis interval/cadence/threshold")
    args.output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit("Cannot decode input video")
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / source_fps
    if args.fps > source_fps:
        raise SystemExit("Analysis cadence cannot exceed decoded source cadence")
    if args.start + args.duration > duration + 1 / source_fps:
        raise SystemExit(f"Interval exceeds video duration {duration:.3f}s")
    meta = {
        "video_file": args.video.name,
        "video_sha256": sha256(args.video),
        "weights_sha256": sha256(args.weights),
        "start_s": args.start,
        "duration_s": args.duration,
        "sample_fps": args.fps,
        "threshold": args.threshold,
        "width": int(cap.get(3)),
        "height": int(cap.get(4)),
        "source_fps": source_fps,
        "kind": "raw_video_only_model_predictions",
        "reads_official_statistics": False,
        "schema_version": 1,
    }
    mp = args.output / "detections.meta.json"
    cache = args.output / "detections.jsonl"
    done = 0
    if cache.exists():
        if not mp.exists() or json.loads(mp.read_text()) != meta:
            raise SystemExit(
                "Existing run has different inputs; use a new output folder."
            )
        cached = cache.read_text().splitlines()
        try:
            for i, line in enumerate(cached):
                record = json.loads(line)
                if record["index"] != i:
                    raise ValueError("Unexpected cached frame index")
        except (ValueError, KeyError) as error:
            raise SystemExit(
                "Incomplete or corrupt detection cache; preserve it and use a new output folder."
            ) from error
        done = len(cached)
    mp.write_text(json.dumps(meta, indent=2))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    detector = Detector(args.weights, args.threshold, device)
    samples = round(args.duration * args.fps)
    start = time.perf_counter()
    cap.set(cv2.CAP_PROP_POS_FRAMES, round((args.start + done / args.fps) * source_fps))
    current = round((args.start + done / args.fps) * source_fps)
    with cache.open("a", encoding="utf-8") as stream:
        for i in range(done, samples):
            t = args.start + i / args.fps
            target = round(t * source_fps)
            while current < target:
                if not cap.grab():
                    raise RuntimeError("Video ended before requested frame")
                current += 1
            ok, frame = cap.read()
            current += 1
            if not ok:
                raise RuntimeError(f"Cannot decode {t:.3f}s")
            entities = detector.predict(frame)
            stream.write(
                json.dumps(
                    {"index": i, "video_time_s": round(t, 5), "entities": entities}
                )
                + "\n"
            )
            stream.flush()
            if i % max(1, int(args.fps * 5)) == 0:
                cv2.imwrite(str(args.output / f"evidence_{i:05d}.jpg"), frame)
            if (i + 1) % 30 == 0:
                print(
                    f"Detector {i+1}/{samples}, {(i+1-done)/(time.perf_counter()-start):.2f} fps",
                    flush=True,
                )
    cap.release()
    (args.output / "inference_summary.json").write_text(
        json.dumps(
            {
                "frames": samples,
                "device": device,
                "runtime_s": time.perf_counter() - start,
                "official_stats_used": False,
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("doctor")
    d.add_argument("--weights", type=Path, required=True)
    d.add_argument("--output", type=Path)
    d.set_defaults(run=doctor)
    d = sub.add_parser("detect")
    d.add_argument("--video", type=Path, required=True)
    d.add_argument("--weights", type=Path, required=True)
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--start", type=float, default=0)
    d.add_argument("--duration", type=float, required=True)
    d.add_argument("--fps", type=float, default=6)
    d.add_argument("--threshold", type=float, default=0.3)
    d.add_argument("--cache-dir", type=Path)
    d.set_defaults(run=detect)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

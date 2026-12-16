"""Resume raw full-game inference after acquisition; no completeness claims."""

import argparse, json, math, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    for k in ["video", "source-manifest", "weights", "output"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--fetch-pid", type=int, required=True)
    p.add_argument("--max-wait-seconds", type=int, default=7200)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)

    def status(stage, **kw):
        (a.output / "job_status.json").write_text(
            json.dumps(
                {
                    "stage": stage,
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                    "full_player_stats_complete": False,
                    "human_billable_hours_added": None,
                    **kw,
                },
                indent=2,
            )
        )

    start = time.monotonic()
    status("waiting_for_full_video")
    while not a.source_manifest.exists():
        alive = subprocess.run(
            ["tasklist", "/FI", f"PID eq {a.fetch_pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
        )
        if alive.returncode == 0 and f'"{a.fetch_pid}"' not in alive.stdout:
            status(
                "acquisition_failed",
                reason="Download process ended without a complete source manifest",
            )
            return
        if time.monotonic() - start > a.max_wait_seconds:
            status("acquisition_timeout")
            return
        time.sleep(5)
    probe = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "json",
                str(a.video),
            ],
            text=True,
        )
    )
    duration = float(probe["format"]["duration"])
    if duration < 6000:
        status(
            "source_validation_failed",
            reason="Not a complete expected game recording",
            duration_s=duration,
        )
        return
    status(
        "raw_detector_running",
        duration_s=duration,
        scope="Full source recording including intro/breaks; raw objects only",
    )
    with (a.output / "detector.log").open("w") as log:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "basketball_ai.cli",
                "detect",
                "--video",
                str(a.video.resolve()),
                "--start",
                "0",
                "--duration",
                str(math.floor(duration * 6) / 6),
                "--fps",
                "6",
                "--threshold",
                ".3",
                "--weights",
                str(a.weights.resolve()),
                "--output",
                str((a.output / "baseline").resolve()),
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    status(
        "raw_detector_complete" if result.returncode == 0 else "raw_detector_failed",
        exit_code=result.returncode,
        duration_s=duration,
        next_step="Quarter/clock alignment, identity and event validation; full player stats are not yet produced",
    )


if __name__ == "__main__":
    main()

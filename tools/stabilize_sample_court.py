"""Reject physically implausible registrations and smooth only bounded same-scene runs."""

import argparse, json
from pathlib import Path
import cv2, numpy as np
from scipy.signal import savgol_filter
from basketball_ai.court import project


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--court", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    data = json.loads(a.court.read_text())
    rows = data["frames"]
    trackrows = json.loads(a.tracks.read_text())["frames"]
    rejected = 0
    smoothed = 0
    for row in rows:
        if row["H"] is None:
            continue
        f = min(trackrows, key=lambda f: abs(f["t"] - row["t"]))
        feet = np.array(
            [
                [(p["box"][0] + p["box"][2]) / 2, p["box"][3]]
                for p in f["players"]
                if p["source"] == "detected"
            ]
        )
        H = np.array(row["H"])
        if not len(feet):
            row["H"] = None
            continue
        world = project(feet, H)
        inside = np.mean(
            (world[:, 0] >= -2)
            & (world[:, 0] <= 30)
            & (world[:, 1] >= -2)
            & (world[:, 1] <= 17)
        )
        delta = project(feet + [1, 1], H) - world
        scale = np.linalg.norm(delta, axis=1)
        if (
            not np.isfinite(world).all()
            or inside < 0.85
            or np.max(np.abs(world)) > 50
            or np.max(scale) > 0.2
        ):
            row.update(H=None, status="rejected_physical_bounds")
            rejected += 1
    pixels = np.array([[600, 500], [1300, 500], [1300, 850], [600, 850]], float)
    # Only short bracketed gaps with the same camera scene can be filled.
    valid = [i for i, r in enumerate(rows) if r["H"] is not None]
    for left, right in zip(valid, valid[1:]):
        if (
            right - left <= 1
            or rows[right]["t"] - rows[left]["t"] > 0.75
            or rows[left]["scene"] != rows[right]["scene"]
        ):
            continue
        w0 = project(pixels, rows[left]["H"])
        w1 = project(pixels, rows[right]["H"])
        if np.max(np.linalg.norm(w1 - w0, axis=1)) > 3:
            continue
        for i in range(left + 1, right):
            u = (i - left) / (right - left)
            H, _ = cv2.findHomography(pixels, (1 - u) * w0 + u * w1, 0)
            rows[i].update(H=H.tolist(), status="short_same_camera_interpolation")
    runs = []
    run = []
    for i, row in enumerate(rows):
        if row["H"] is None or run and row["scene"] != rows[run[-1]]["scene"]:
            if run:
                runs.append(run)
                run = []
        if row["H"] is not None:
            run.append(i)
    if run:
        runs.append(run)
    for run in runs:
        if len(run) < 5:
            continue
        values = np.array([project(pixels, rows[i]["H"]) for i in run])
        smooth = savgol_filter(values, 5, 2, axis=0)
        for index, i in enumerate(run):
            correction = smooth[index] - values[index]
            maximum = np.max(np.linalg.norm(correction, axis=1))
            if maximum > 0.2:
                correction *= 0.2 / maximum
            H, _ = cv2.findHomography(pixels, values[index] + correction, 0)
            rows[i]["H"] = H.tolist()
            rows[i]["smoothing_limit_m"] = 0.2
            smoothed += 1
    # Recheck after interpolation/smoothing; those operations can introduce a pole.
    for row in rows:
        if row["H"] is None:
            continue
        frame = min(trackrows, key=lambda f: abs(f["t"] - row["t"]))
        feet = np.array(
            [
                [(p["box"][0] + p["box"][2]) / 2, p["box"][3]]
                for p in frame["players"]
                if p["source"] == "detected"
            ]
        )
        if not len(feet):
            row["H"] = None
            continue
        world = project(feet, row["H"])
        inside = np.mean(
            (world[:, 0] >= -2)
            & (world[:, 0] <= 30)
            & (world[:, 1] >= -2)
            & (world[:, 1] <= 17)
        )
        delta = project(feet + [1, 1], row["H"]) - world
        if (
            not np.isfinite(world).all()
            or inside < 0.85
            or np.max(np.abs(world)) > 50
            or np.max(np.linalg.norm(delta, axis=1)) > 0.2
        ):
            row.update(H=None, status="rejected_after_smoothing")
            rejected += 1
    data.update(
        frames=rows,
        valid_frames=sum(r["H"] is not None for r in rows),
        physical_bounds_rejections=rejected,
        smoothed_frames=smoothed,
        calibration_accuracy="Approximate review-assisted registration; rejected views must pause the map.",
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(data))
    print(
        json.dumps(
            {
                k: data[k]
                for k in [
                    "valid_frames",
                    "physical_bounds_rejections",
                    "smoothed_frames",
                ]
            }
        )
    )


if __name__ == "__main__":
    main()

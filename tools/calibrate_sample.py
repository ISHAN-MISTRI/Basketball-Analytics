"""Register manually reviewed floor anchors to this broadcast, with abstention."""

import argparse, json
from pathlib import Path
import cv2, numpy as np
from basketball_ai.court import project, court_lines


def features(image, people, sift):
    small = cv2.resize(image, (1280, 720))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([5, 8, 100]), np.array([40, 190, 255]))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 31), np.uint8))
    mask[:230] = 0
    mask[610:] = 0
    for p in people:
        x1, y1, x2, y2 = (np.array(p["box"]) / 1.5).astype(int)
        cv2.rectangle(
            mask,
            (max(0, x1 - 10), max(0, y1 - 10)),
            (min(1279, x2 + 10), min(719, y2 + 10)),
            0,
            -1,
        )
    return sift.detectAndCompute(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), mask)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    cv2.setNumThreads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    frames = json.loads(a.tracks.read_text())["frames"]
    reviews = json.loads(a.anchors.read_text())
    sift = cv2.SIFT_create(nfeatures=2800, contrastThreshold=0.015)
    matcher = cv2.BFMatcher()
    cap = cv2.VideoCapture(str(a.video))
    anchors = []
    for r in reviews["anchors"]:
        cap.set(cv2.CAP_PROP_POS_MSEC, r["t"] * 1000)
        ok, image = cap.read()
        assert ok
        f = min(frames, key=lambda f: abs(f["t"] - r["t"]))
        kp, desc = features(image, f["players"], sift)
        H, _ = cv2.findHomography(
            np.array([p["image"] for p in r["points"]], float),
            np.array([p["court"] for p in r["points"]], float),
            0,
        )
        anchors.append({**r, "H": H, "kp": kp, "desc": desc})
        preview = image.copy()
        for line in court_lines():
            pts = project(line, np.linalg.inv(H))
            cv2.polylines(
                preview, [pts.astype(np.int32)], False, (255, 190, 70), 2, cv2.LINE_AA
            )
        cv2.imwrite(str(a.output / f'anchor_{r["t"]}.jpg'), preview)
    cap.release()
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(5)
    cursor = 0
    result = []
    last_side = None
    last_scene = None
    for index, f in enumerate(frames):
        if index % 2:
            continue
        target = round(f["t"] * fps)
        while cursor < target:
            cap.grab()
            cursor += 1
        ok, image = cap.read()
        cursor += 1
        if not ok:
            raise RuntimeError(f["t"])
        if f["scene"] != last_scene:
            last_side = None
        if f["rims"]:
            last_side = (
                "left"
                if np.mean([(r[0] + r[2]) / 2 for r in f["rims"]]) < 960
                else "right"
            )
        row = {
            "t": f["t"],
            "scene": f["scene"],
            "H": None,
            "status": "unresolved",
            "quality": None,
        }
        options = []
        if f["mode"] != "closeup":
            kp, desc = features(image, f["players"], sift)
            for anchor in anchors:
                if last_side and anchor["side"] != last_side:
                    continue
                if desc is None or anchor["desc"] is None:
                    continue
                pairs = matcher.knnMatch(anchor["desc"], desc, k=2)
                good = [
                    p[0]
                    for p in pairs
                    if len(p) == 2 and p[0].distance < 0.70 * p[1].distance
                ]
                if len(good) < 8:
                    continue
                src = np.float32([anchor["kp"][m.queryIdx].pt for m in good]) * 1.5
                dst = np.float32([kp[m.trainIdx].pt for m in good]) * 1.5
                transform, keep = cv2.findHomography(src, dst, cv2.RANSAC, 3)
                if transform is None:
                    continue
                keep = keep.ravel().astype(bool)
                n = int(keep.sum())
                ratio = n / len(good)
                if (
                    n < 8
                    or ratio < 0.4
                    or cv2.contourArea(cv2.convexHull(dst[keep])) < 10000
                ):
                    continue
                error = float(
                    np.median(
                        np.linalg.norm(
                            project(src[keep], transform) - dst[keep], axis=1
                        )
                    )
                )
                if error > 3:
                    continue
                H = anchor["H"] @ np.linalg.inv(transform)
                H /= H[2, 2]
                if not np.isfinite(H).all():
                    continue
                feet = [
                    [(q["box"][0] + q["box"][2]) / 2, q["box"][3]]
                    for q in f["players"]
                    if q["source"] == "detected"
                ]
                mapped = project(feet, H) if feet else np.zeros((0, 2))
                inside = (
                    np.mean(
                        (mapped[:, 0] >= -1)
                        & (mapped[:, 0] <= 29)
                        & (mapped[:, 1] >= -1)
                        & (mapped[:, 1] <= 16)
                    )
                    if feet
                    else 0
                )
                if inside < 0.6:
                    continue
                options.append(
                    (
                        n * ratio / (1 + error),
                        H,
                        anchor["t"],
                        {
                            "inliers": n,
                            "inlier_ratio": ratio,
                            "median_registration_error_px": error,
                            "court_bounds_fraction": float(inside),
                        },
                    )
                )
        if options:
            _, H, at, q = max(options, key=lambda x: x[0])
            row.update(
                H=H.tolist(),
                status="reviewed_anchor_floor_registration",
                anchor_t=at,
                quality=q,
            )
        result.append(row)
        last_scene = f["scene"]
        if index % 240 == 0:
            print(f"Court registration {index}/{len(frames)}", flush=True)
        if index % 120 == 0 and row["H"] is not None:
            for line in court_lines():
                pts = project(line, np.linalg.inv(np.array(row["H"])))
                if np.max(np.abs(pts)) < 10000:
                    cv2.polylines(
                        image,
                        [pts.astype(np.int32)],
                        False,
                        (255, 190, 70),
                        2,
                        cv2.LINE_AA,
                    )
            cv2.imwrite(str(a.output / f"registration_{index:04}.jpg"), image)
    cap.release()
    (a.output / "court_map.json").write_text(
        json.dumps(
            {
                "frames": result,
                "calibration_source": "Reviewed court-line intersections plus SIFT/RANSAC floor registration",
                "valid_frames": sum(r["H"] is not None for r in result),
                "sampled_frames": len(result),
                "exact_metric_accuracy_validated": False,
            }
        )
    )
    print(
        json.dumps(
            {"valid": sum(r["H"] is not None for r in result), "total": len(result)}
        )
    )


if __name__ == "__main__":
    main()

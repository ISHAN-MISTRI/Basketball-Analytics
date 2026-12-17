"""Temporal gates select measured neural coordinates, never invented ball points."""

from bisect import bisect_left
from copy import deepcopy
import numpy as np
from .jersey_ownership import clear_torso_separation


def recover_neural_gaps(records, balls, maximum_gap=0.6):
    if len(records) != len(balls):
        raise ValueError("Ball/detection cadence mismatch")
    original = balls
    result = deepcopy(balls)
    anchors = [
        i
        for i, b in enumerate(original)
        if b.get("point") is not None and b["status"] == "detected"
    ]
    for i, (record, ball) in enumerate(zip(records, original)):
        if abs(record["video_time_s"] - ball["t"]) > 0.001:
            raise ValueError("Ball/detection time mismatch")
        if ball.get("point") is not None or ball.get("mode") != "wide":
            continue
        k = bisect_left(anchors, i)
        if k == 0 or k == len(anchors):
            continue
        lo, hi = anchors[k - 1], anchors[k]
        a, b = original[lo], original[hi]
        dt = b["t"] - a["t"]
        if not 0 < dt <= maximum_gap or any(
            q["scene"] != ball["scene"] for q in original[lo : hi + 1]
        ):
            continue
        pa, pb = np.array(a["point"]), np.array(b["point"])
        if np.linalg.norm(pb - pa) / dt > 1200:
            continue
        u = (ball["t"] - a["t"]) / dt
        expected = (1 - u) * pa + u * pb
        candidates = []
        for entity in record["entities"]:
            if entity["class_id"] != 0 or entity["confidence"] < 0.55:
                continue
            box = np.array(entity["box"])
            w, h = box[2:] - box[:2]
            if not (4 < w < 85 and 4 < h < 85 and 0.45 < w / h < 2.2):
                continue
            point = (box[:2] + box[2:]) / 2
            distance = float(np.linalg.norm(point - expected))
            if distance > 35 + 40 * dt:
                continue
            if any(np.linalg.norm(point - c[1]) < 12 for c in candidates):
                continue
            candidates.append((distance, point, entity))
        candidates.sort(key=lambda c: c[0])
        if (
            not candidates
            or len(candidates) > 1
            and candidates[1][0] - candidates[0][0] < 15
        ):
            continue
        _, point, entity = candidates[0]
        result[i].update(
            point=point.tolist(),
            status="detected",
            confidence=entity["confidence"],
            detector_box=entity["box"],
            source="temporally_gated_neural_detection",
            temporal_anchor_times_s=[a["t"], b["t"]],
            coordinate_interpolated=False,
        )
    return result


def independent_identity(observations, track_id, t, team=None, window=3):
    """One vote per image; conflicts prevent extended local identification."""
    rows = {}
    for row in observations.get(track_id, []):
        if abs(row["video_time_s"] - t) > window or row["ocr_confidence"] < 0.85:
            continue
        if team and not row["player_id"].startswith(team + ":"):
            continue
        key = (round(row["video_time_s"], 3), row["player_id"])
        if key not in rows or row["ocr_confidence"] > rows[key]["ocr_confidence"]:
            rows[key] = row
    ids = {r["player_id"] for r in rows.values()}
    if len(ids) != 1 or len(rows) < 3:
        return None
    times = sorted({r["video_time_s"] for r in rows.values()})
    if times[-1] - times[0] < 0.4 or min(abs(v - t) for v in times) > 1.5:
        return None
    return {
        "player_id": ids.pop(),
        "supporting_observations": len(rows),
        "vote_agreement": 1.0,
        "source": "independent_keyframe_OCR_consensus",
    }


def tracked_identity(
    observations,
    frames,
    track_id,
    t,
    team=None,
    minimum=4,
    minimum_confidence=0.9,
    allow_truncated=False,
):
    """Propagate repeated OCR only through a short, continuously visible track."""
    from collections import Counter

    rows = [
        r
        for r in observations.get(track_id, [])
        if abs(r["video_time_s"] - t) <= 6
        and r["ocr_confidence"] >= minimum_confidence
        and (team is None or r["player_id"].startswith(team + ":"))
    ]
    unique = {(round(r["video_time_s"], 3), r["player_id"]): r for r in rows}
    rows = list(unique.values())
    votes = Counter(r["player_id"] for r in rows)
    if not votes:
        return None
    winner, n = votes.most_common(1)[0]
    # Repeated long numbers can disambiguate an isolated truncated digit;
    # unrelated competing numbers always prevent propagation.
    others = [r for r in rows if r["player_id"] != winner]
    if (
        n < minimum
        or any(
            r["player_id"].split(":")[0] != winner.split(":")[0]
            or r["player_id"].split(":")[-1] not in winner.split(":")[-1]
            for r in others
        )
        or (len(others) > 1 and not (allow_truncated and n >= len(others) * 2))
    ):
        return None
    support = [r for r in rows if r["player_id"] == winner]
    times = sorted({r["video_time_s"] for r in support})
    anchor = min(times, key=lambda value: abs(value - t))
    if times[-1] - times[0] < 0.5 or abs(anchor - t) > 4:
        return None
    sequence = [
        f for f in frames if min(anchor, t) - 0.01 <= f["t"] <= max(anchor, t) + 0.01
    ]
    if not sequence or any(f["scene"] != sequence[0]["scene"] for f in sequence):
        return None
    previous = None
    for frame in sequence:
        person = next((p for p in frame["players"] if p["track_id"] == track_id), None)
        if person is None:
            return None
        if person["source"] != "detected":
            pose = np.array(person.get("keypoints", []))
            if pose.shape != (17, 3) or min(pose[j, 2] for j in [5, 6, 11, 12]) < 0.5:
                return None
        box = np.array(person["box"])
        h = box[3] - box[1]
        center = (box[:2] + box[2:]) / 2
        if previous is not None:
            oldtime, oldcenter, oldheight = previous
            if (
                frame["t"] - oldtime > 0.34
                or not 0.55 < h / oldheight < 1.8
                or np.linalg.norm(center - oldcenter) > max(h, oldheight) * 0.75
            ):
                return None
        for other in frame["players"]:
            if other["track_id"] == track_id or other.get("team") != person.get("team"):
                continue
            ob = np.array(other["box"])
            intersection = np.prod(
                np.maximum(0, np.minimum(box[2:], ob[2:]) - np.maximum(box[:2], ob[:2]))
            )
            union = np.prod(box[2:] - box[:2]) + np.prod(ob[2:] - ob[:2]) - intersection
            if (
                union > 0
                and intersection / union > 0.45
                and not clear_torso_separation(person, other)
            ):
                return None
        previous = (frame["t"], center, h)
    return {
        "player_id": winner,
        "supporting_observations": n,
        "vote_agreement": n / len(rows),
        "source": "OCR_consensus_through_visible_track",
        "nearest_OCR_time_s": anchor,
        "maximum_propagation_s": 4,
        "minimum_full_number_readings": minimum,
    }


def recover_airborne_tracklets(records, balls, frames):
    """Recover blurred high arcs from repeated neural boxes and smooth motion.

    The older court-height/colour filters reject balls high above the court.
    Here four actual boxes, camera-relative motion and face exclusion replace
    those appearance gates. Each recovered coordinate remains a neural box.
    """
    if len(records) != len(balls) or not frames:
        raise ValueError("Ball/detection cadence mismatch")
    if any(abs(r["video_time_s"] - b["t"]) > 0.001 for r, b in zip(records, balls)):
        raise ValueError("Ball/detection time mismatch")
    from bisect import bisect_right

    times = [f["t"] for f in frames]
    chains = []
    for index, (record, ball) in enumerate(zip(records, balls)):
        t = ball["t"]
        frame = frames[max(0, bisect_right(times, t) - 1)]
        if frame["mode"] != "wide" or not frame.get("rims"):
            continue
        rim = np.array(frame["rims"][0])
        rp = (rim[:2] + rim[2:]) / 2
        points = []
        for entity in record["entities"]:
            if (
                entity["class_id"] != 0
                or entity["confidence"] < 0.4
                or entity.get("source") != "high_resolution_shot_neural_ROI"
            ):
                continue
            box = np.array(entity["box"])
            point = (box[:2] + box[2:]) / 2
            w, h = box[2:] - box[:2]
            if not (4 < w < 85 and 4 < h < 85 and 0.45 < w / h < 2.2):
                continue
            face = False
            for person in frame["players"]:
                kp = np.array(person.get("keypoints", []))
                if kp.shape != (17, 3) or kp[0, 2] < 0.4:
                    continue
                ph = person["box"][3] - person["box"][1]
                wrists = [kp[j, :2] for j in [9, 10] if kp[j, 2] > 0.4]
                if (
                    np.linalg.norm(point - kp[0, :2]) < ph * 0.12
                    and min([np.linalg.norm(point - v) for v in wrists], default=999)
                    > ph * 0.2
                ):
                    face = True
                    break
            if face or any(np.linalg.norm(point - q[0]) < 12 for q in points):
                continue
            points.append((point, entity))
        used = set()
        for point, entity in points:
            rel = point - rp
            candidates = []
            for j, chain in enumerate(chains):
                last = chain[-1]
                dt = t - last[1]
                if j in used or last[2] != frame["scene"] or not 0 < dt <= 0.14:
                    continue
                predicted = last[4]
                if len(chain) > 1:
                    prev = chain[-2]
                    predicted = last[4] + (last[4] - prev[4]) * dt / (last[1] - prev[1])
                distance = np.linalg.norm(rel - predicted)
                if distance < 45 and np.linalg.norm(rel - last[4]) / dt < 2000:
                    candidates.append((distance, j))
            item = (index, t, frame["scene"], point, rel, entity)
            if candidates:
                _, j = min(candidates)
                chains[j].append(item)
                used.add(j)
            else:
                chains.append([item])
                used.add(len(chains) - 1)
    result = deepcopy(balls)
    for chain in chains:
        if len(chain) < 4:
            continue
        # Test local windows; a true ball may collide or leave view afterward.
        for start in range(len(chain) - 3):
            window = chain[start : start + 6]
            ts = np.array([q[1] - window[0][1] for q in window])
            xy = np.array([q[4] for q in window])
            if (
                ts[-1] < 0.18
                or ts[-1] > 0.8
                or np.ptp(xy[:, 1]) < 25
                or np.linalg.norm(xy[-1] - xy[0]) < 35
            ):
                continue
            xfit = np.polyval(np.polyfit(ts, xy[:, 0], 1), ts)
            yfit = np.polyval(np.polyfit(ts, xy[:, 1], 2), ts)
            if (
                np.sqrt(np.mean((xfit - xy[:, 0]) ** 2)) > 12
                or np.sqrt(np.mean((yfit - xy[:, 1]) ** 2)) > 10
            ):
                continue
            for index, t, scene, point, rel, entity in window:
                if (
                    balls[index].get("point") is not None
                    and np.linalg.norm(np.array(balls[index]["point"]) - point) > 25
                ):
                    continue
                result[index].update(
                    point=point.tolist(),
                    status="detected",
                    confidence=entity["confidence"],
                    detector_box=entity["box"],
                    source="coherent_neural_airborne_tracklet",
                    temporal_support_frames=len(window),
                    coordinate_interpolated=False,
                )
    return result

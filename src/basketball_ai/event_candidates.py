"""Conservative missing-stat review candidates, never silently credited totals."""

import bisect
from collections import Counter
from math import hypot
from .ball_control import box_iou


def block_candidates(shots, frames, records, balls):
    out = []
    for f, record, ball in zip(frames, records, balls):
        if (
            f["mode"] != "wide"
            or ball.get("point") is None
            or ball["status"] not in ("detected", "image_tracked")
        ):
            continue
        for cue in record["entities"]:
            if cue["class_id"] != 7 or cue["confidence"] < 0.65:
                continue
            ranked = sorted(
                [
                    (box_iou(cue["box"], p["box"]), p)
                    for p in f["players"]
                    if p["source"] == "detected"
                ],
                key=lambda x: -x[0],
            )
            if (
                not ranked
                or ranked[0][0] < 0.5
                or len(ranked) > 1
                and ranked[0][0] - ranked[1][0] < 0.15
            ):
                continue
            person = ranked[0][1]
            kp = person.get("keypoints", [])
            h = person["box"][3] - person["box"][1]
            if len(kp) != 17:
                continue
            contact = any(
                kp[j][2] >= 0.4
                and hypot(kp[j][0] - ball["point"][0], kp[j][1] - ball["point"][1])
                <= 0.22 * h
                for j in [9, 10]
            )
            if not contact:
                continue
            nearby = [
                s
                for s in shots
                if s.get("team")
                and person.get("team")
                and s["team"] != person["team"]
                and -0.2 <= f["t"] - s["video_time_s"] <= 1.5
                and s["made"] is not True
            ]
            if not nearby:
                continue
            shot = min(nearby, key=lambda s: abs(f["t"] - s["video_time_s"]))
            if any(
                e["track_id"] == person["track_id"] and e["shot_id"] == shot["id"]
                for e in out
            ):
                continue
            out.append(
                {
                    "id": f"block-candidate-{len(out)+1:03}",
                    "type": "BLK",
                    "video_time_s": f["t"],
                    "player_id": None,
                    "team": person["team"],
                    "track_id": person["track_id"],
                    "status": "review_required",
                    "automatic_candidate": True,
                    "counted_in_box_score": False,
                    "evidence": "Neural block-action box plus opponent shot and wrist-ball proximity; deflection legality and identity require review",
                    "shot_id": shot["id"],
                    "related_track_id": shot.get("track_id"),
                }
            )
    return out


def control_runs(states):
    runs = []
    current = None
    for i, s in enumerate(states):
        end = states[i + 1]["t"] if i + 1 < len(states) else s["t"] + 1 / 15
        good = (
            s["status"] in ("supported", "trajectory_supported")
            and s["clock_state"] == "running_clock"
            and s["mode"] == "wide"
            and s["team"] in ("CAN", "FRA")
        )
        key = (s["scene"], s["team"], s["track_id"]) if good else None
        if current and key != current["key"]:
            if current["end"] - current["start"] >= 0.19:
                runs.append(current)
            current = None
        if key:
            if current is None:
                current = {
                    "key": key,
                    "scene": s["scene"],
                    "team": s["team"],
                    "track_id": s["track_id"],
                    "start": s["t"],
                    "end": end,
                    "identities": [],
                }
            current["end"] = end
            if s["player_id"]:
                current["identities"].append(s["player_id"])
    if current and current["end"] - current["start"] >= 0.19:
        runs.append(current)
    for r in runs:
        counts = Counter(r.pop("identities"))
        r["player_id"] = (
            next(iter(counts))
            if len(counts) == 1 and sum(counts.values()) >= 2
            else None
        )
        r.pop("key")
    return runs


def missing_stat_candidates(shots, states, balls):
    runs = control_runs(states)
    times = [s["t"] for s in states]
    out = []

    def scene(t):
        return states[max(0, bisect.bisect_right(times, t) - 1)]["scene"]

    def add(kind, t, run, reason, shot=None, related=None):
        out.append(
            {
                "id": f"candidate-{len(out)+1:03}",
                "type": kind,
                "video_time_s": round(t, 5),
                "player_id": run.get("player_id"),
                "team": run["team"],
                "track_id": run["track_id"],
                "status": "review_required",
                "automatic_candidate": True,
                "counted_in_box_score": False,
                "evidence": reason,
                "shot_id": shot["id"] if shot else None,
                "related_track_id": related["track_id"] if related else None,
            }
        )

    for shot in shots:
        t = shot["video_time_s"]
        sc = scene(t)
        if shot["made"] is False and shot.get("team"):
            trace = [a["t"] for a in shot.get("rim_trace", []) if t <= a["t"] <= t + 3]
            if not trace:
                continue
            rim = max(trace)
            eligible = [
                r
                for r in runs
                if r["scene"] == sc and rim + 0.1 <= r["start"] <= rim + 3
            ]
            if eligible:
                first = min(eligible, key=lambda r: r["start"])
                kind = "OREB" if first["team"] == shot["team"] else "DREB"
                add(
                    kind,
                    first["start"],
                    first,
                    "Model miss plus first stable post-rim controller; rebound/loose-ball and identity require review",
                    shot,
                )
        if (
            shot["made"] is True
            and shot.get("shot_value") in (2, 3)
            and shot.get("team")
        ):
            prior = [
                r
                for r in runs
                if r["scene"] == sc
                and r["team"] == shot["team"]
                and 0 <= t - r["end"] <= 2
                and r["track_id"] != shot.get("track_id")
            ]
            if prior:
                passer = max(prior, key=lambda r: r["end"])
                opponents = [
                    r
                    for r in runs
                    if r["scene"] == sc
                    and r["team"] != shot["team"]
                    and passer["end"] < r["start"] < t
                ]
                if not opponents:
                    add(
                        "AST",
                        passer["end"],
                        passer,
                        "Teammate control before model-made field goal; direct pass and scoring judgment require review",
                        shot,
                    )
    bt = [b["t"] for b in balls]
    for a, b in zip(runs, runs[1:]):
        if (
            a["team"] == b["team"]
            or a["scene"] != b["scene"]
            or not 0 <= b["start"] - a["end"] <= 0.7
        ):
            continue
        if any(abs(s["video_time_s"] - b["start"]) <= 4 for s in shots):
            continue
        lo = bisect.bisect_left(bt, a["end"] - 0.1)
        hi = bisect.bisect_right(bt, b["start"] + 0.1)
        span = balls[lo:hi]
        if len(span) < 3 or any(
            q.get("point") is None or q["status"] not in ("detected", "image_tracked")
            for q in span
        ):
            continue
        add(
            "TO",
            b["start"],
            a,
            "Opposing-team control transition with observed ball; turnover versus loose-ball/dead-ball requires review",
            related=b,
        )
        add(
            "STL",
            b["start"],
            b,
            "Possible defensive recovery in opposing-team control transition; defensive agency requires review",
            related=a,
        )
    return out

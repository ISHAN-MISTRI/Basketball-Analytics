"""Video-only ball-control and dribble inference, with explicit abstention.

Neural ball/player/pose outputs supply observations. Geometry and temporal state
machines turn those observations into fallible estimates, never official stats.
"""

import bisect
from collections import Counter, defaultdict
import numpy as np
from .automatic_shooting import identity_at, seconds

SUPPORTED_BALL = ("detected", "image_tracked")


def sample_players(frames, times, t):
    i = max(0, bisect.bisect_right(times, t) - 1)
    f = frames[i]
    following = frames[min(i + 1, len(frames) - 1)]
    future = (
        {p["track_id"]: p for p in following["players"]}
        if following["scene"] == f["scene"]
        else {}
    )
    u = (
        np.clip((t - f["t"]) / (following["t"] - f["t"]), 0, 1)
        if following["t"] > f["t"]
        else 0
    )
    people = []
    for person in f["players"]:
        p = dict(person)
        n = future.get(p["track_id"])
        if n:
            p["box"] = ((1 - u) * np.array(p["box"]) + u * np.array(n["box"])).tolist()
            if p.get("keypoints") and n.get("keypoints"):
                a, b = np.array(p["keypoints"]), np.array(n["keypoints"])
                good = (a[:, 2] > 0.25) & (b[:, 2] > 0.25)
                a[good, :2] = (1 - u) * a[good, :2] + u * b[good, :2]
                a[good, 2] = np.minimum(a[good, 2], b[good, 2])
                p["keypoints"] = a.tolist()
        people.append(p)
    return {"t": t, "scene": f["scene"], "mode": f["mode"], "players": people}


def box_iou(a, b):
    lo = np.maximum(a[:2], b[:2])
    hi = np.minimum(a[2:], b[2:])
    area = np.prod(np.maximum(0, hi - lo))
    return float(
        area
        / (
            np.prod(np.array(a[2:]) - a[:2])
            + np.prod(np.array(b[2:]) - b[:2])
            - area
            + 1e-6
        )
    )


def control_candidates(frame, ball, handler_boxes=()):
    if (
        ball.get("point") is None
        or ball.get("status") not in SUPPORTED_BALL
        or frame["mode"] != "wide"
    ):
        return []
    point = np.array(ball["point"])
    result = []
    for p in frame["players"]:
        if p["source"] != "detected":
            continue
        b = np.array(p["box"])
        h = b[3] - b[1]
        if h < 75 or not (
            b[0] - h * 0.45 < point[0] < b[2] + h * 0.45
            and b[1] - 0.2 * h < point[1] < b[3] + 0.15 * h
        ):
            continue
        wrists = []
        if p.get("keypoints"):
            k = np.array(p["keypoints"])
            wrists = [k[j, :2] for j in (9, 10) if k[j, 2] >= 0.4]
        wd = min((float(np.linalg.norm(point - w) / h) for w in wrists), default=None)
        overlap = max((box_iou(b, np.array(q)) for q in handler_boxes), default=0.0)
        handler = (
            overlap >= 0.55
            and b[0] < point[0] < b[2]
            and b[1] + h * 0.2 < point[1] < b[1] + h * 0.76
        )
        wrist = wd is not None and wd <= 0.22
        if not (wrist or handler):
            continue
        score = max(0.0, 1 - wd / 0.35) if wd is not None else 0.25
        score += 0.25 * handler
        result.append(
            {
                "track_id": p["track_id"],
                "team": p.get("team"),
                "score": score,
                "wrist_distance_h": wd,
                "wrist_contact": wrist,
                "handler_model_support": handler,
                "box": b.tolist(),
                "source": (
                    "neural_wrist_ball_contact" if wrist else "neural_ball_handler_box"
                ),
            }
        )
    return sorted(result, key=lambda x: -x["score"])


def clock_activity(observations, t):
    rows = [r for r in observations if r["status"] == "temporally_supported"]
    ts = [r["video_time_s"] for r in rows]
    ix = bisect.bisect_right(ts, t)
    if ix == 0 or ix == len(rows):
        return "clock_unknown"
    a, b = rows[ix - 1], rows[ix]
    dt = b["video_time_s"] - a["video_time_s"]
    if dt <= 0 or dt > 11:
        return "clock_unknown"
    delta = seconds(a["clock"]) - seconds(b["clock"])
    if delta == 0:
        return "clock_stopped"
    if 0.65 <= delta / dt <= 1.25 and delta <= dt + 2:
        return "running_clock"
    return "clock_mixed_or_unknown"


def infer_possession(samples, scoreboard, observations):
    states = []
    holding = None
    last_direct = -100
    pending = None
    hits = 0
    last_scene = None
    last_pending_t = -100
    obs = defaultdict(list)
    for r in observations:
        obs[r["track_id"]].append(r)
    for s in samples:
        t = s["t"]
        ball = s["ball"]
        candidates = s["contacts"]
        if s["scene"] != last_scene or s["mode"] != "wide":
            holding = None
            pending = None
            hits = 0
            last_direct = -100
        chosen = (
            candidates[0]
            if candidates
            and (
                len(candidates) == 1
                or candidates[0]["score"] - candidates[1]["score"] >= 0.12
            )
            else None
        )
        status = "unknown"
        reason = "ball_or_controller_unresolved"
        person = None
        if chosen:
            if chosen["track_id"] == pending and t - last_pending_t < 0.15:
                hits += 1
            else:
                pending = chosen["track_id"]
                hits = 1
            last_pending_t = t
            if hits >= 3 or (holding and chosen["track_id"] == holding["track_id"]):
                holding = dict(chosen)
                last_direct = t
                status = "supported"
                reason = chosen["source"]
                person = holding
        else:
            pending = None
            hits = 0
        if (
            person is None
            and holding
            and t - last_direct <= 0.27
            and ball.get("point") is not None
        ):
            p = next(
                (p for p in s["players"] if p["track_id"] == holding["track_id"]), None
            )
            if p:
                b = p["box"]
                h = b[3] - b[1]
                x, y = ball["point"]
                if (
                    abs(x - (b[0] + b[2]) / 2) < h * 0.65
                    and b[1] - 0.1 * h < y < b[3] + 0.15 * h
                ):
                    person = holding
                    status = "estimated"
                    reason = "brief_same_player_gap_not_added_to_control_time"
        if t - last_direct > 0.27 and status != "supported":
            holding = None
        ident = (
            identity_at(obs, person["track_id"], t, person["team"])
            if person and person["team"]
            else None
        )
        team = (
            ident["player_id"].split(":")[0]
            if ident
            else person.get("team") if person else None
        )
        if not team:
            status = "unknown"
            reason = "team_unresolved"
        states.append(
            {
                "t": t,
                "scene": s["scene"],
                "mode": s["mode"],
                "status": status,
                "reason": reason,
                "team": team if status != "unknown" else None,
                "track_id": (
                    person["track_id"] if person and status != "unknown" else None
                ),
                "player_id": (
                    ident["player_id"] if ident and status != "unknown" else None
                ),
                "clock_state": clock_activity(scoreboard, t),
            }
        )
        last_scene = s["scene"]
    return states


def relative_ball(sample, track_id):
    if (
        sample["ball"].get("point") is None
        or sample["ball"]["status"] not in SUPPORTED_BALL
    ):
        return None
    p = next((p for p in sample["players"] if p["track_id"] == track_id), None)
    if not p:
        return None
    b = p["box"]
    h = b[3] - b[1]
    x, y = sample["ball"]["point"]
    if h < 75 or abs(x - (b[0] + b[2]) / 2) / h > 0.65:
        return None
    return (y - b[1]) / h


def bridge_observed_control(samples, states):
    """Resolve short hand-contact gaps only with continuous observed ball evidence.

    This is an offline temporal inference between supported endpoints, not an
    invented ball path or an assignment across a pass, camera cut or occlusion.
    """
    supported = [i for i, s in enumerate(states) if s["status"] == "supported"]
    for left, right in zip(supported, supported[1:]):
        a, b = states[left], states[right]
        if (
            right - left < 2
            or b["t"] - a["t"] > 0.8
            or a["track_id"] != b["track_id"]
            or a["team"] != b["team"]
            or a["scene"] != b["scene"]
        ):
            continue
        segment = samples[left : right + 1]
        tid = a["track_id"]
        if any(
            s["mode"] != "wide"
            or s["scene"] != a["scene"]
            or states[left + j]["clock_state"] != "running_clock"
            for j, s in enumerate(segment)
        ):
            continue
        relative = [relative_ball(s, tid) for s in segment]
        if any(v is None or not 0.2 <= v <= 1.15 for v in relative):
            continue
        if any(abs(x - y) > 0.4 for x, y in zip(relative, relative[1:])):
            continue
        if sum(s["ball"]["status"] == "detected" for s in segment) < max(
            3, len(segment) * 0.7
        ):
            continue
        if any(
            s["contacts"]
            and (
                s["contacts"][0]["track_id"] != tid
                or len(s["contacts"]) > 1
                and s["contacts"][0]["score"] - s["contacts"][1]["score"] < 0.12
            )
            for s in segment
        ):
            continue
        for st in states[left + 1 : right]:
            st.update(
                status="trajectory_supported",
                reason="continuous_observed_ball_between_same_controller_contacts",
                team=a["team"],
                track_id=tid,
                player_id=a["player_id"] if a["player_id"] == b["player_id"] else None,
            )
    return states


def stabilize_uniform_teams(samples, radius=0.4):
    """Fill unclear torso colours only from strong same-scene local consensus."""
    votes = defaultdict(list)
    for s in samples:
        for p in s["players"]:
            if p.get("team"):
                votes[(s["scene"], p["track_id"])].append((s["t"], p["team"]))
    for s in samples:
        for p in s["players"]:
            if p.get("team") is not None:
                continue
            rows = [
                team
                for t, team in votes[(s["scene"], p["track_id"])]
                if abs(t - s["t"]) <= radius
            ]
            if len(rows) < 5:
                continue
            team, n = Counter(rows).most_common(1)[0]
            if n / len(rows) >= 0.9:
                p["team"] = team
                p["team_evidence"] = "same_scene_torso_colour_consensus"
    return samples


def detect_dribbles(samples, scoreboard, observations):
    """Count bounded down/floor/up cycles, requiring control on both sides.

    Possible events are kept separate. Motion estimates alone cannot supply a
    detected bounce; stopped-clock bounces are excluded from live-play counts.
    """
    times = [s["t"] for s in samples]
    obs = defaultdict(list)
    for r in observations:
        obs[r["track_id"]].append(r)
    proposals = []
    for i, s in enumerate(samples):
        if (
            s["mode"] != "wide"
            or s["ball"].get("point") is None
            or s["ball"]["status"] not in SUPPORTED_BALL
        ):
            continue
        lo = max(0, bisect.bisect_left(times, s["t"] - 0.8))
        hi = min(len(samples), bisect.bisect_right(times, s["t"] + 0.8))
        local = [
            j
            for j in range(lo, hi)
            if samples[j]["scene"] == s["scene"] and samples[j]["mode"] == "wide"
        ]
        tids = {c["track_id"] for j in local for c in samples[j]["contacts"][:1]}
        for tid in sorted(tids):
            peak = relative_ball(s, tid)
            if peak is None or not 0.80 <= peak <= 1.15:
                continue
            nearby = [
                relative_ball(samples[j], tid)
                for j in local
                if 0.01 < abs(times[j] - s["t"]) <= 0.14
            ]
            nearby = [p for p in nearby if p is not None]
            if (
                not nearby
                or any(p > peak + 0.005 for p in nearby)
                or peak - min(nearby) < 0.025
            ):
                continue
            before = [j for j in local if 0.10 <= s["t"] - times[j] <= 0.72]
            after = [j for j in local if 0.10 <= times[j] - s["t"] <= 0.72]
            before_points = [(j, relative_ball(samples[j], tid)) for j in before]
            before_points = [(j, y) for j, y in before_points if y is not None]
            after_points = [(j, relative_ball(samples[j], tid)) for j in after]
            after_points = [(j, y) for j, y in after_points if y is not None]
            if not before_points or not after_points:
                continue
            down = peak - min(y for j, y in before_points)
            up = peak - min(y for j, y in after_points)
            if min(down, up) < 0.16:
                continue

            def contact(j):
                c = samples[j]["contacts"]
                return (
                    c
                    and c[0]["track_id"] == tid
                    and (len(c) == 1 or c[0]["score"] - c[1]["score"] >= 0.12)
                )

            pre = [j for j in before if contact(j)]
            post = [j for j in after if contact(j)]
            if not pre and not post:
                continue
            begin = pre[-1] if pre else before_points[-1][0]
            finish = post[0] if post else after_points[0][0]
            span = [
                j
                for j in range(begin, finish + 1)
                if relative_ball(samples[j], tid) is not None
            ]
            max_gap = max(
                [times[b] - times[a] for a, b in zip(span, span[1:])], default=999
            )
            native = sum(samples[j]["ball"]["status"] == "detected" for j in span)
            clock = clock_activity(scoreboard, s["t"])
            reasons = []
            if not pre:
                reasons.append("hand_or_handler_contact_before_missing")
            if not post:
                reasons.append("hand_or_handler_return_missing")
            if max_gap > 0.101:
                reasons.append("trajectory_observation_gap")
            if s["ball"]["status"] != "detected":
                reasons.append("bottom_supported_by_flow_only")
            if native < 3:
                reasons.append("fewer_than_three_neural_ball_observations")
            peak_person = next((p for p in s["players"] if p["track_id"] == tid), None)
            if peak_person is None or peak_person["source"] != "detected":
                reasons.append("player_geometry_gap_at_floor")
            if any(
                samples[j]["contacts"]
                and samples[j]["contacts"][0]["track_id"] != tid
                and (
                    len(samples[j]["contacts"]) == 1
                    or samples[j]["contacts"][0]["score"]
                    - samples[j]["contacts"][1]["score"]
                    >= 0.12
                )
                for j in span
            ):
                reasons.append("intervening_competing_controller")
            if clock != "running_clock":
                reasons.append("live_clock_not_established")
            status = (
                "excluded"
                if clock == "clock_stopped"
                else "possible" if reasons else "detected"
            )
            votes = Counter(
                samples[j]["contacts"][0]["team"]
                for j in pre + post
                if samples[j]["contacts"][0].get("team")
            )
            team = None
            if votes:
                proposed, n = votes.most_common(1)[0]
                if n >= 2 and n / sum(votes.values()) >= 0.8:
                    team = proposed
            ident = identity_at(obs, tid, s["t"], team) if team else None
            if ident:
                team = ident["player_id"].split(":")[0]
            proposals.append(
                {
                    "id": "",
                    "type": "dribble",
                    "video_time_s": s["t"],
                    "decision_time_s": times[finish],
                    "scene": s["scene"],
                    "track_id": tid,
                    "team": team,
                    "player_id": ident["player_id"] if ident else None,
                    "identity_status": (
                        "automatic_jersey_hypothesis" if ident else "unresolved"
                    ),
                    "method": "neural_ball_and_pose_observations_with_normalized_floor_cycle",
                    "status": status,
                    "uncertainty_reasons": reasons,
                    "cycle_start_s": times[begin],
                    "cycle_end_s": times[finish],
                    "downward_amplitude_body_heights": round(down, 4),
                    "upward_amplitude_body_heights": round(up, 4),
                    "floor_relative_y": round(peak, 4),
                    "neural_ball_observations": native,
                    "max_observation_gap_s": round(max_gap, 5),
                    "quality_score": len(pre)
                    + len(post)
                    + min(down, up) * 4
                    - 2 * len(reasons),
                }
            )
    # One physical ball cannot supply two players' counts for the same bounce.
    selected = []
    for p in sorted(
        proposals,
        key=lambda p: (p["status"] == "detected", p["quality_score"]),
        reverse=True,
    ):
        if any(
            q["scene"] == p["scene"]
            and abs(q["video_time_s"] - p["video_time_s"]) < 0.27
            for q in selected
        ):
            continue
        selected.append(p)
    selected.sort(key=lambda p: p["video_time_s"])
    for i, p in enumerate(selected):
        p["id"] = f"dribble-{i+1:03d}"
    return selected


def finalize_control(samples, states, events, roster):
    teams = list(dict.fromkeys(r["team"] for r in roster))
    if not teams:
        teams = list(
            dict.fromkeys(
                p["team"] for s in samples for p in s["players"] if p.get("team")
            )
        )
    if not teams:
        teams = ["CAN", "FRA"]
    # A completed observed bounce can support control during its short hand gap.
    # It never backfills missing ball coordinates or a missing jersey identity.
    for e in events:
        if e["status"] != "detected" or e["team"] not in teams:
            continue
        for s, st in zip(samples, states):
            if (
                e["cycle_start_s"] <= s["t"] <= e["cycle_end_s"]
                and s["scene"] == e["scene"]
                and relative_ball(s, e["track_id"]) is not None
                and st["status"] != "supported"
            ):
                st.update(
                    team=e["team"],
                    track_id=e["track_id"],
                    player_id=e["player_id"],
                    status="trajectory_supported",
                    reason="completed_observed_dribble_cycle",
                )
    counts = {team: 0.0 for team in teams}
    live = 0.0
    unknown = 0.0
    detected = 0
    possible = 0
    excluded = 0
    team_counts = {t: {"detected": 0, "possible": 0} for t in teams + ["unknown"]}
    players = {
        r["player_id"]: {
            **r,
            "detected_dribbles": 0,
            "possible_dribbles": 0,
            "scope": "visible detected events only; not complete player totals",
        }
        for r in roster
    }
    ordered = sorted(events, key=lambda e: e["decision_time_s"])
    ei = 0
    for i, st in enumerate(states):
        dt = (
            (states[i + 1]["t"] - st["t"])
            if i + 1 < len(states)
            else (states[i]["t"] - states[i - 1]["t"]) if i else 0.0
        )
        if st["mode"] == "wide" and st["clock_state"] == "running_clock":
            live += dt
            if (
                st["status"] in ("supported", "trajectory_supported")
                and st["team"] in counts
            ):
                counts[st["team"]] += dt
            else:
                unknown += dt
        while ei < len(ordered) and ordered[ei]["decision_time_s"] <= st["t"] + 1e-5:
            e = ordered[ei]
            ei += 1
            if e["status"] == "excluded":
                excluded += 1
                continue
            detected += e["status"] == "detected"
            possible += e["status"] == "possible"
            team_counts[e["team"] if e["team"] in teams else "unknown"][
                e["status"]
            ] += 1
            if e["player_id"] in players:
                players[e["player_id"]][e["status"] + "_dribbles"] += 1
        resolved = sum(counts.values())
        st["cumulative"] = {
            "live_wide_view_s": round(live, 3),
            "resolved_control_s": round(resolved, 3),
            "unresolved_live_view_s": round(unknown, 3),
            "control_time_s": {k: round(v, 3) for k, v in counts.items()},
            "share_of_resolved_control_pct": {
                k: round(v / resolved * 100, 1) if resolved else None
                for k, v in counts.items()
            },
            "live_view_control_coverage_pct": (
                round(resolved / live * 100, 1) if live else None
            ),
            "detected_dribbles": detected,
            "possible_dribbles": possible,
            "stopped_clock_excluded_bounces": excluded,
            "team_dribbles": {k: dict(v) for k, v in team_counts.items()},
        }
    assert abs(sum(counts.values()) + unknown - live) < 1e-5
    for p in players.values():
        p["complete_player_total"] = None
        if not p["detected_dribbles"] and not p["possible_dribbles"]:
            p["detected_dribbles"] = None
            p["possible_dribbles"] = None
            p["status"] = "no_attributed_events_total_unknown"
        else:
            p["status"] = "partial_attributed_AI_estimates"
    return {
        "frames": states,
        "events": events,
        "summary": states[-1]["cumulative"] if states else {},
        "player_dribbles": list(players.values()),
        "automatic": True,
        "reads_official_statistics": False,
        "reads_reviewed_identities": False,
        "reads_reviewed_events": False,
        "interpretation": {
            "possession": "Estimated visible ball control, not formal team-possession count",
            "percentages": "Share of resolved control time during wide views with a plausibly running video clock; unknown time excluded and coverage reported",
            "dribbles": "Neural ball/player/wrist evidence plus normalized down-floor-up cycles and control contact on both sides",
            "possible": "Kept separate from detected counts; never silently promoted",
            "accuracy": "No full-game dribble/possession accuracy claim; identity and camera-cut errors remain possible",
        },
    }

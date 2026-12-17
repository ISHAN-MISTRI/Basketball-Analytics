"""Video-derived shot decisions. No official scores or reviewed identities are inputs.

These are fallible model/geometry predictions, not a complete statistical record.
Unknown identity, outcome and shot value are retained rather than repaired.
"""

from collections import Counter, defaultdict
import bisect
import numpy as np
from .temporal_evidence import independent_identity, tracked_identity
from .shot_outcomes import recovery_miss


def identity_at(observations, track_id, t, team=None, window=1.5):
    """Local OCR consensus; never propagate a number across a long track."""
    local = [
        r
        for r in observations.get(track_id, [])
        if abs(r["video_time_s"] - t) <= window and r["ocr_confidence"] >= 0.8
    ]
    if team:
        local = [r for r in local if r["player_id"].startswith(team + ":")]
    votes = Counter(r["player_id"] for r in local)
    if not votes:
        return None
    pid, n = votes.most_common(1)[0]
    supporting = [r for r in local if r["player_id"] == pid]
    if (
        n < 2
        or n / len(local) < 0.9
        or len({r["video_time_s"] for r in supporting}) < 2
        or min(abs(r["video_time_s"] - t) for r in supporting) > 1
    ):
        return None
    return {
        "player_id": pid,
        "supporting_observations": n,
        "vote_agreement": n / len(local),
        "source": "automatic_local_jersey_OCR",
    }


def seconds(clock):
    try:
        m, s = map(int, clock.split(":"))
        return m * 60 + s
    except (ValueError, AttributeError):
        return None


def projected(point, H):
    p = np.asarray(H) @ np.r_[point, 1.0]
    return p[:2] / p[2] if abs(p[2]) > 1e-8 else None


def geometry_value(location, rim_world, stopped_clock):
    """Abstain near the arc and when floor calibration is unavailable."""
    if location is None or rim_world is None:
        return None, None
    x, y = location
    if not (0 <= x <= 28 and 0 <= y <= 15):
        return None, None
    left = rim_world[0] < 14
    ft = np.array([5.8 if left else 22.2, 7.5])
    if stopped_clock and np.linalg.norm(location - ft) < 1.2:
        return 1, "stationary_clock_and_free_throw_floor_position"
    basket = np.array([1.575 if left else 26.425, 7.5])
    distance = np.linalg.norm(location - basket)
    if distance < 5.9:
        return 2, "calibrated_floor_position_inside_arc_with_margin"
    if distance > 7.6:
        return 3, "calibrated_floor_position_outside_arc_with_margin"
    return None, "near_arc_or_geometry_uncertain"


def aggregate_predictions(events, roster):
    """Detected counts only; unresolved outcomes cannot silently become misses."""
    rows = {}
    for p in roster:
        rows[p["player_id"]] = {
            **p,
            "PTS": 0,
            "FGM": 0,
            "FGA": 0,
            "2PM": 0,
            "2PA": 0,
            "3PM": 0,
            "3PA": 0,
            "FTM": 0,
            "FTA": 0,
            "unknown_outcomes": 0,
            "unknown_shot_types": 0,
            "detected_attempts": 0,
            "fully_resolved_attempts": 0,
            "coverage": "detected events only; missing events not repaired",
        }
    seen = set()
    for e in events:
        if e.get("id") in seen:
            raise ValueError("Duplicate automatic event ID")
        seen.add(e.get("id"))
        pid = e.get("player_id")
        if pid not in rows:
            continue
        r = rows[pid]
        r["detected_attempts"] += 1
        v, made = e.get("shot_value"), e.get("made")
        if made is None:
            r["unknown_outcomes"] += 1
        if v not in (1, 2, 3):
            r["unknown_shot_types"] += 1
            continue
        if v == 1:
            r["FTA"] += 1
            r["FTM"] += int(made is True)
        else:
            r["FGA"] += 1
            r[f"{v}PA"] += 1
            r["FGM"] += int(made is True)
            r[f"{v}PM"] += int(made is True)
        if isinstance(made, bool):
            r["fully_resolved_attempts"] += 1
            r["PTS"] += v * int(made)
    for r in rows.values():
        for label, m, a in [
            ("FG%", "FGM", "FGA"),
            ("2P%", "2PM", "2PA"),
            ("3P%", "3PM", "3PA"),
            ("FT%", "FTM", "FTA"),
        ]:
            r[label] = 100 * r[m] / r[a] if r[a] and not r["unknown_outcomes"] else None
        r["other_statistics"] = "pending"
    return rows


def scoreboard_options(events, change, assigned, conservative=False):
    options = [
        e
        for e in events
        if (e["team"] == change["team"] or conservative and e["team"] is None)
        and change["start"] - 8 <= e["end_s"] <= change["end"]
        and 0 <= change["end"] - e["end_s"] <= 12
        and e["id"] not in assigned
    ]
    options.sort(key=lambda e: -e["end_s"])
    if len(options) > 1 and options[0]["end_s"] - options[1]["end_s"] >= 2:
        options = options[:1]
    if conservative and len(options) == 1:
        chosen = options[0]
        # A later unresolved-team attempt is a genuine competing explanation
        # for the displayed score, rather than permission to credit an earlier
        # named shooter. Value conflicts remain unresolved as well.
        if chosen["shot_value"] is not None and chosen["shot_value"] != change["value"]:
            return []
    return options


def predict_shooting(
    records,
    tracks,
    observations,
    balls,
    scoreboard,
    court,
    proposals,
    roster,
    causal_release=False,
    temporal_evidence=False,
    track_consensus=False,
    event_ownership=False,
    prefer_later_release=False,
    control=None,
):
    frames = tracks["frames"]
    times = [f["t"] for f in frames]
    ct = [f["t"] for f in court]
    clip_end = times[-1] + (times[-1] - times[-2] if len(times) > 1 else 1 / 6)
    obs = defaultdict(list)
    for r in observations:
        obs[r["track_id"]].append(r)
    identity_intervals = []
    for f in frames:
        if f["mode"] == "closeup":
            continue
        named = set()
        for p in f["players"]:
            ident = identity_at(obs, p["track_id"], f["t"], p["team"])
            if ident is None and temporal_evidence:
                ident = independent_identity(obs, p["track_id"], f["t"], p["team"])
            if ident and ident["player_id"] not in named:
                identity_intervals.append(
                    {
                        **ident,
                        "track_id": p["track_id"],
                        "start_s": f["t"],
                        "end_s": f["t"] + 1 / 6 + 0.00001,
                    }
                )
                named.add(ident["player_id"])

    supported = [s for s in scoreboard if s["status"] == "temporally_supported"]
    changes = []
    for before, after in zip(supported, supported[1:]):
        for team in ["CAN", "FRA"]:
            delta = after[team] - before[team]
            if (
                delta in (1, 2, 3)
                and after["video_time_s"] - before["video_time_s"] <= 21
            ):
                changes.append(
                    {
                        "team": team,
                        "value": delta,
                        "start": before["video_time_s"],
                        "end": after["video_time_s"],
                    }
                )

    events, rejected = [], []
    for episode in proposals["episodes"]:
        start, end = episode["start_s"], episode["end_s"]
        later_release = prefer_later_release or episode.get(
            "continuation_after_rim", False
        )
        actions = [
            c
            for c in episode["cues"]
            if c["type"] in ("shooting_action_pose", "wrist_ball_release")
        ]
        first = max(0, bisect.bisect_left(times, start - 3))
        last = min(len(frames), bisect.bisect_right(times, end + 1))
        approach, basket_hits, contacts, flight_trace = [], [], [], []
        for i in range(first, last):
            f, ball = frames[i], balls[i]
            if f["mode"] == "closeup":
                continue
            rims = f["rims"]
            point = ball.get("point")
            if point is not None and ball["status"] in ("detected", "image_tracked"):
                bp = np.array(point)
                for rim in rims:
                    rp = (np.array(rim[:2]) + rim[2:]) / 2
                    rw = max(20, rim[2] - rim[0])
                    rel = (bp - rp) / rw
                    if (ball.get("temporal_support_frames") or 0) >= 4:
                        flight_trace.append((f["t"], float(np.linalg.norm(rel))))
                    if abs(rel[0]) < 1.25 and -0.95 < rel[1] < 0.8:
                        approach.append(
                            {
                                "t": f["t"],
                                "rel": rel.tolist(),
                                "rim": rim,
                                "ball_source": ball["status"],
                            }
                        )
                if f["t"] <= start + 0.5:
                    for person in f["players"]:
                        b = np.array(person["box"])
                        w, h = b[2:] - b[:2]
                        if person["source"] != "detected" or h < 70:
                            continue
                        # Upper-body contact, excluding feet/dribbles below the waist.
                        nx = (bp[0] - (b[0] + b[2]) / 2) / max(w, 20)
                        ny = (bp[1] - b[1]) / h
                        if abs(nx) < 0.9 and -0.25 < ny < 0.55:
                            distance = abs(nx) * 0.5 + abs(ny - 0.12)
                            wrist_score = 0.0
                            if person.get("keypoints"):
                                kps = np.array(person["keypoints"])
                                wrists = [
                                    kps[j, :2] for j in [9, 10] if kps[j, 2] >= 0.35
                                ]
                                if wrists:
                                    wd = min(np.linalg.norm(bp - w) for w in wrists) / h
                                    if wd > 0.5:
                                        continue
                                    wrist_score = max(0.0, 1 - wd / 0.3) * 1.8
                            pose = max(
                                [
                                    c["confidence"]
                                    for c in actions
                                    if c.get("track_id") == person["track_id"]
                                    and abs(c["t"] - f["t"]) <= 1.5
                                ],
                                default=0,
                            )
                            # A release should be followed by upward motion toward
                            # this rim, rather than a rebound falling into a body.
                            launch = 0.0
                            for ni in range(i + 1, min(last, i + 5)):
                                nxt = balls[ni]
                                if (
                                    nxt.get("point") is None
                                    or frames[ni]["scene"] != f["scene"]
                                    or nxt["status"]
                                    not in ("detected", "image_tracked")
                                ):
                                    continue
                                delta = np.array(nxt["point"]) - bp
                                if (
                                    delta[1] < -0.12 * h
                                    and np.linalg.norm(delta) < h * 2
                                ):
                                    if rims:
                                        r = rims[0]
                                        target = (np.array(r[:2]) + r[2:]) / 2
                                        if (
                                            np.linalg.norm(
                                                np.array(nxt["point"]) - target
                                            )
                                            < np.linalg.norm(bp - target) - h * 0.12
                                        ):
                                            launch = 1.0
                            contacts.append(
                                {
                                    "score": 1
                                    - distance
                                    + pose
                                    + launch * 1.2
                                    + wrist_score,
                                    "t": f["t"],
                                    "person": person,
                                    "scene": f["scene"],
                                    "pose": pose,
                                    "launch": launch,
                                    "ball": point,
                                }
                            )
            for entity in records[i]["entities"]:
                if entity["class_id"] != 1 or entity["confidence"] < 0.5:
                    continue
                p = (np.array(entity["box"][:2]) + entity["box"][2:]) / 2
                for rim in rims:
                    rp = (np.array(rim[:2]) + rim[2:]) / 2
                    rw = max(20, rim[2] - rim[0])
                    if abs(p[0] - rp[0]) < rw * 0.8 and -0.5 * rw < p[1] - rp[1] < rw:
                        basket_hits.append(f["t"])
        # Raw rim cues supplement the appearance-gated path but cannot identify a shooter.
        raw_rim_times = {
            c["t"] for c in episode["cues"] if c["type"] == "ball_rim_approach"
        }
        raw_trace = []
        for cue in episode["cues"]:
            if cue["type"] != "ball_rim_approach":
                continue
            ix = min(len(frames) - 1, bisect.bisect_left(times, cue["t"]))
            for r in frames[ix]["rims"][:1]:
                rp = (np.array(r[:2]) + r[2:]) / 2
                rw = max(20, r[2] - r[0])
                raw_trace.append((cue["t"], (np.array(cue["point"]) - rp) / rw))
        raw_motion = len({t for t, p in raw_trace}) >= 3 and (
            np.ptp([p[1] for t, p in raw_trace]) > 0.35
            or np.ptp([p[0] for t, p in raw_trace]) > 0.5
        )
        if event_ownership:
            # The three-second release search can include the preceding miss.
            # Its rim contact must not become this putback's arrival/outcome.
            rim_start = episode.get("minimum_rim_time_s", start - 0.35)
            approach = [a for a in approach if a["t"] >= rim_start]
            basket_hits = [t for t in basket_hits if t >= rim_start]
            raw_rim_times = {t for t in raw_rim_times if t >= rim_start}
            if episode.get("continuation_after_rim"):
                contacts = [c for c in contacts if c["t"] >= start - 0.2]
            raw_trace = [(t, p) for t, p in raw_trace if t >= rim_start]
            raw_motion = len({t for t, p in raw_trace}) >= 3 and (
                np.ptp([p[1] for t, p in raw_trace]) > 0.35
                or np.ptp([p[0] for t, p in raw_trace]) > 0.5
            )
        flight_supported = (
            temporal_evidence
            and any(
                0.1 <= tb - ta <= 1 and da - db > 0.5 and db < 2
                for ta, da in flight_trace
                for tb, db in flight_trace
            )
            and bool(actions)
        )
        enough_rim = (
            len({a["t"] for a in approach}) >= 2 or raw_motion or flight_supported
        )
        pose_conf = max([c["confidence"] for c in actions], default=0)
        strong_pose = pose_conf >= 0.6
        arrival = None
        if causal_release:
            if enough_rim:
                arrival = min(
                    [a["t"] for a in approach] or list(raw_rim_times) or [end]
                )
            if arrival is not None:
                contacts = [c for c in contacts if c["t"] <= arrival + 0.10]
                actions = [c for c in actions if c["t"] <= arrival + 0.10]
            action_model = any(
                c["type"] == "shooting_action_pose" and c["confidence"] >= 0.6
                for c in actions
            )
            strong_pose = action_model
            # Raised wrists on a pass/rebound cannot alone establish an attempt.
        # Do not convert every possible rim interaction into an FGA.
        if not (enough_rim or (strong_pose and (contacts or len(raw_rim_times) >= 2))):
            rejected.append(
                {
                    "id": episode["id"],
                    "start_s": start,
                    "end_s": end,
                    "reason": "insufficient_temporal_shot_evidence",
                    "pose_confidence": pose_conf,
                    "supported_rim_frames": len({a["t"] for a in approach}),
                }
            )
            continue
        free_throw_contact = None
        if event_ownership:
            context = [
                s for s in supported if start - 5 <= s["video_time_s"] <= end + 3
            ]
            paused = (
                len(context) >= 2
                and context[-1]["video_time_s"] - context[0]["video_time_s"] >= 3
                and len({s["clock"] for s in context}) == 1
            )
            ft_options = []
            if paused:
                for c in contacts:
                    cal = court[max(0, bisect.bisect_right(ct, c["t"]) - 1)]
                    if (
                        cal["H"] is None
                        or cal["scene"] != c["scene"]
                        or abs(cal["t"] - c["t"]) > 0.5
                    ):
                        continue
                    box = c["person"]["box"]
                    foot = projected([(box[0] + box[2]) / 2, box[3]], cal["H"])
                    if foot is None:
                        continue
                    distance = min(
                        np.linalg.norm(foot - [5.8, 7.5]),
                        np.linalg.norm(foot - [22.2, 7.5]),
                    )
                    if distance < 1.1:
                        ft_options.append((c["score"] - distance, c))
            if ft_options:
                ft_options.sort(key=lambda item: -item[0])
                if len(ft_options) == 1 or all(
                    c["person"]["track_id"] == ft_options[0][1]["person"]["track_id"]
                    or ft_options[0][0] - score > 0.3
                    for score, c in ft_options[1:]
                ):
                    free_throw_contact = ft_options[0][1]
        if any(c["launch"] for c in contacts):
            launching = [c for c in contacts if c["launch"]]
            if not event_ownership:
                contacts = launching
        if event_ownership and arrival is not None:
            action_tracks = {
                c.get("track_id")
                for c in actions
                if c["type"] == "shooting_action_pose"
                and c["confidence"] >= 0.6
                and arrival - 2.5 <= c["t"] <= arrival + 0.1
            }
            action_contacts = [
                c
                for c in contacts
                if c["person"]["track_id"] in action_tracks
                and arrival - 2.5 <= c["t"] <= arrival + 0.1
            ]
            if action_contacts:
                contacts = action_contacts
            elif any(c["launch"] for c in contacts):
                contacts = [c for c in contacts if c["launch"]]
        contacts.sort(key=lambda c: -c["score"])
        selected = contacts[0] if contacts else None
        # Ambiguous overlapping upper bodies must not acquire an arbitrary scorer.
        if selected and any(
            c["person"]["track_id"] != selected["person"]["track_id"]
            and abs(c["t"] - selected["t"]) < 0.35
            and selected["score"] - c["score"] < 0.12
            for c in contacts[1:]
        ):
            selected = None
        wrist_cues = [
            c
            for c in actions
            if c["type"] == "wrist_ball_release"
            and c["confidence"] >= 0.5
            and 0.15 <= end - c["t"] <= 3
            and (not causal_release or arrival is None or c["t"] <= arrival + 0.10)
        ]
        wrist_person = None
        if wrist_cues:
            wc = max(
                wrist_cues, key=lambda c: c["confidence"] - abs(end - c["t"] - 1) * 0.15
            )
            wi = min(len(frames) - 1, bisect.bisect_left(times, wc["t"]))
            wrist_person = next(
                (p for p in frames[wi]["players"] if p["track_id"] == wc["track_id"]),
                None,
            )
        # A pose cue must not override an observed launch by another player.
        if (
            temporal_evidence
            and selected
            and selected["launch"]
            and wrist_person
            and wrist_person["track_id"] != selected["person"]["track_id"]
            and (not later_release or selected["t"] >= wc["t"] - 0.10)
        ):
            wrist_person = None
        if event_ownership and wrist_person and selected:
            action_actors = {
                c.get("track_id")
                for c in actions
                if c["type"] == "shooting_action_pose" and c["confidence"] >= 0.6
            }
            if (
                selected["person"]["track_id"] in action_actors
                and wrist_person["track_id"] not in action_actors
            ):
                wrist_person = None
        if free_throw_contact:
            person = free_throw_contact["person"]
            release = free_throw_contact["t"]
            shooter_method = "stationary_clock_free_throw_line_and_ball_contact"
        elif wrist_person:
            person = wrist_person
            release = wc["t"]
            shooter_method = "neural_wrist_ball_release"
        elif selected:
            person = selected["person"]
            release = selected["t"]
            shooter_method = "pre_rim_ball_upper_body_contact_and_action_evidence"
        elif strong_pose:
            cue = max(actions, key=lambda c: c["confidence"])
            release = cue["t"]
            fi = min(len(frames) - 1, bisect.bisect_left(times, release))
            person = next(
                (p for p in frames[fi]["players"] if p["track_id"] == cue["track_id"]),
                None,
            )
            shooter_method = "shooting_action_pose_only"
        else:
            person = None
            release = start
            shooter_method = "unresolved"
        team = person["team"] if person else None
        if person:
            nearby_teams = Counter(
                p["team"]
                for f in frames[
                    max(
                        0, bisect.bisect_left(times, release - 0.75)
                    ) : bisect.bisect_right(times, release + 0.75)
                ]
                for p in f["players"]
                if p["track_id"] == person["track_id"] and p["team"]
            )
            if nearby_teams:
                proposed, n = nearby_teams.most_common(1)[0]
                if n >= 3 and n / sum(nearby_teams.values()) >= 0.8:
                    team = proposed
        ident = identity_at(obs, person["track_id"], release, team) if person else None
        if ident is None and person and temporal_evidence:
            ident = independent_identity(obs, person["track_id"], release, team)
            if ident is None:
                # Repeated number-crop fabric/OCR evidence may resolve an
                # incorrect loose-box colour label; no roster number is forced.
                ident = independent_identity(obs, person["track_id"], release)
        if person and track_consensus:
            linked = tracked_identity(obs, frames, person["track_id"], release)
            if linked is None and free_throw_contact:
                linked = tracked_identity(
                    obs,
                    frames,
                    person["track_id"],
                    release,
                    minimum=2,
                    minimum_confidence=0.85,
                    allow_truncated=True,
                )
            if linked:
                if ident is None or ident["player_id"] == linked["player_id"]:
                    ident = linked
                elif (
                    ident["player_id"].split(":")[0]
                    == linked["player_id"].split(":")[0]
                    and ident["player_id"].split(":")[1]
                    in linked["player_id"].split(":")[1]
                ):
                    ident = linked
                else:
                    ident = None
        pid = ident["player_id"] if ident else None
        if pid:
            team = pid.split(":")[0]
        fi = max(0, min(len(frames) - 1, bisect.bisect_right(times, release) - 1))
        cal = court[max(0, bisect.bisect_right(ct, release) - 1)]
        location, rim_world = None, None
        if (
            person
            and cal["H"] is not None
            and cal["scene"] == frames[fi]["scene"]
            and abs(cal["t"] - release) < 0.5
        ):
            b = person["box"]
            pos = projected([(b[0] + b[2]) / 2, b[3]], cal["H"])
            if pos is not None and 0 <= pos[0] <= 28 and 0 <= pos[1] <= 15:
                location = pos
            if frames[fi]["rims"]:
                r = frames[fi]["rims"][0]
                rim_world = projected([(r[0] + r[2]) / 2, (r[1] + r[3]) / 2], cal["H"])
        near_clock = [
            s for s in supported if release - 4 <= s["video_time_s"] <= end + 4
        ]
        stopped = len(near_clock) >= 2 and len({s["clock"] for s in near_clock}) == 1
        value, value_source = geometry_value(location, rim_world, stopped)
        recent_clocks = [s for s in supported if abs(s["video_time_s"] - release) <= 4]
        clock = (
            min(recent_clocks, key=lambda s: abs(s["video_time_s"] - release))["clock"]
            if recent_clocks
            else None
        )
        evidence = {
            "pose_confidence": pose_conf,
            "rim_supported_frames": len({a["t"] for a in approach}),
            "ball_in_basket_frames": len(set(basket_hits)),
            "shooter_method": shooter_method,
            "identity": ident,
            "value_source": value_source,
            "outcome_source": None,
            "coherent_airborne_shot_support": bool(flight_supported),
        }
        events.append(
            {
                "id": episode["id"],
                "type": "shot",
                "status": "predicted",
                "automatic": True,
                "video_time_s": round(release, 5),
                "start_s": start,
                "end_s": end,
                "confirmed_after_s": min(clip_end - 0.01, end + 10),
                "track_id": person["track_id"] if person else None,
                "scene": frames[fi]["scene"],
                "player_id": pid,
                "team": team,
                "made": None,
                "shot_value": value,
                "game_clock_video": clock,
                "evidence": evidence,
                "shot_location": (
                    {
                        "court_m_approx": location.tolist(),
                        "tolerance_radius_m": 1.5,
                        "source": "automatic_player_foot_projection_manual_floor_calibration",
                    }
                    if location is not None
                    else None
                ),
                "confidence": round(
                    min(
                        0.95,
                        0.35
                        + 0.2 * enough_rim
                        + 0.25 * strong_pose
                        + 0.15 * bool(ident),
                    ),
                    3,
                ),
                "rim_trace": approach,
            }
        )

    # One scoreboard delta can support at most one compatible shot. An ambiguous
    # delta never supplies a scorer, and cannot turn an unknown team into a name.
    assigned = set()
    for change in changes:
        options = scoreboard_options(
            events, change, assigned, conservative=event_ownership
        )
        if len(options) == 1:
            e = options[0]
            if e["team"] is None and event_ownership:
                e["team"] = change["team"]
                e["evidence"][
                    "team_source"
                ] = "unique_video_scoreboard_change_no_player_inferred"
            e["made"] = True
            e["shot_value"] = change["value"]
            e["confirmed_after_s"] = change["end"]
            e["evidence"][
                "outcome_source"
            ] = "video_scoreboard_delta_and_nearest_prior_team_attempt"
            e["evidence"][
                "value_source"
            ] = "video_scoreboard_delta_and_nearest_prior_team_attempt"
            e["evidence"]["scoreboard_delta"] = change
            assigned.add(e["id"])
    for e in events:
        if e["made"] is not None:
            continue
        trace = e["rim_trace"]
        traverses = any(
            a["t"] < b["t"]
            and -0.8 < a["rel"][1] < 0.05
            and b["rel"][1] > 0.12
            and abs(a["rel"][0]) < 0.35
            and abs(b["rel"][0]) < 0.45
            and b["t"] - a["t"] <= 0.65
            for a in trace
            for b in trace
        )
        crossing_support = len({p["t"] for p in trace if abs(p["rel"][0]) < 0.45}) >= 3
        if traverses and (
            e["evidence"]["ball_in_basket_frames"] >= 2
            or temporal_evidence
            and crossing_support
            and e["evidence"]["ball_in_basket_frames"] >= 1
        ):
            e["made"] = True
            e["evidence"]["outcome_source"] = "basket_class_and_downward_rim_crossing"
            continue
        # Miss prediction needs a rim interaction, visible deflection, and a
        # supported unchanged score after the normal scoreboard-update delay.
        bounce = any(
            a["t"] < b["t"]
            and b["t"] - a["t"] <= 0.7
            and abs(a["rel"][0]) < 0.8
            and abs(a["rel"][1]) < 0.65
            and (
                abs(b["rel"][0] - a["rel"][0]) > 0.4 or b["rel"][1] < a["rel"][1] - 0.35
            )
            for a in trace
            for b in trace
        )
        pre = [
            s
            for s in supported
            if e["start_s"] - 6 <= s["video_time_s"] <= e["start_s"]
        ]
        post = [
            s
            for s in supported
            if e["end_s"] + 5 <= s["video_time_s"] <= e["end_s"] + 12
        ]
        unchanged = (
            pre and post and e["team"] and pre[-1][e["team"]] == post[0][e["team"]]
        )
        if bounce and unchanged:
            e["made"] = False
            e["evidence"][
                "outcome_source"
            ] = "rim_deflection_and_unchanged_video_scoreboard"
            e["confirmed_after_s"] = post[0]["video_time_s"]
    if control:
        for e in events:
            recovered = recovery_miss(e, events, control["frames"], supported)
            if recovered:
                e["made"] = False
                e["evidence"]["outcome_source"] = recovered["source"]
                e["evidence"]["recovery_confirmation"] = recovered
                e["confirmed_after_s"] = recovered["scoreboard_confirmation_s"]
    for e in events:
        if e["player_id"]:
            r = next(r for r in roster if r["player_id"] == e["player_id"])
            e.update({"name": r["name"], "jersey": r["jersey"]})
        else:
            e.update({"name": "Shooter unresolved", "jersey": None})
    return {
        "kind": "automatic_video_shooting_predictions",
        "reads_official_statistics": False,
        "reads_reviewed_events": False,
        "reads_reviewed_identities": False,
        "events": events,
        "rejected": rejected,
        "identity_intervals": identity_intervals,
        "player_counts": aggregate_predictions(events, roster),
        "scope": {"clip_start_s": 0, "clip_end_s": round(clip_end, 4), "quarter": 1},
        "limitations": [
            "Development excerpt, not a held-out accuracy benchmark",
            "Court geometry uses manually selected floor anchors; shot decisions do not use official data",
            "Unidentified and unresolved events are not filled from reference",
            "Counts cover detected events only, not certified full totals",
        ],
        **({"causal_release_gate": True} if causal_release else {}),
        **({"temporal_evidence_gate": True} if temporal_evidence else {}),
        **({"visible_track_identity_gate": True} if track_consensus else {}),
        **({"event_ownership_gate": True} if event_ownership else {}),
        **({"post_rim_control_outcomes": True} if control else {}),
        **({"prefer_later_release": True} if prefer_later_release else {}),
    }

"""Conservative miss evidence from measured recovery and video scoreboard OCR."""


def recovery_miss(event, events, control, scoreboard):
    if event.get("made") is not None or not event.get("team"):
        return None
    trace = event.get("rim_trace", [])
    if len({p["t"] for p in trace}) < 2:
        return None
    pre = [
        s
        for s in scoreboard
        if event["video_time_s"] - 6 <= s["video_time_s"] <= event["video_time_s"]
    ]
    post = [
        s
        for s in scoreboard
        if event["end_s"] + 5 <= s["video_time_s"] <= event["end_s"] + 12
    ]
    if not pre or not post or pre[-1][event["team"]] != post[0][event["team"]]:
        return None
    begin = max(event["video_time_s"] + 0.35, min(p["t"] for p in trace) + 0.05)
    rows = [
        s
        for s in control
        if begin <= s["t"] <= event["end_s"] + 4
        and s.get("scene") == event.get("scene")
        and s.get("mode") == "wide"
        and s.get("status") == "supported"
        and s.get("clock_state") == "running_clock"
        and s.get("track_id")
        and s["track_id"] != event.get("track_id")
    ]
    chain = []
    for row in rows:
        if chain and (
            row["track_id"] != chain[-1]["track_id"]
            or row["team"] != chain[-1]["team"]
            or row["t"] - chain[-1]["t"] > 0.14
        ):
            chain = []
        chain.append(row)
        if len(chain) >= 6 and chain[-1]["t"] - chain[0]["t"] >= 0.3:
            if any(
                other["id"] != event["id"]
                and event["video_time_s"] < other["video_time_s"] <= chain[-1]["t"]
                for other in events
            ):
                return None
            return dict(
                source="observed_post_rim_recovery_and_unchanged_video_scoreboard",
                recovery_track_id=row["track_id"],
                recovery_team=row["team"],
                recovery_start_s=chain[0]["t"],
                recovery_end_s=chain[-1]["t"],
                scoreboard_confirmation_s=post[0]["video_time_s"],
            )
    return None

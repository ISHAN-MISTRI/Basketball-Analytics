"""Conservative temporal checks for a fixed-quarter scoreboard OCR stream."""


def validate_scoreboard(observations, max_gap_s=11):
    """Require adjacent score agreement and a plausible clock, otherwise abstain.

    Does not repair digits, interpolate scores, identify scorers or count shots.
    Caller must split quarter transitions; this baseline supports Q1 only.
    """
    result = []
    last_score = None
    last_clock = None
    for i, original in enumerate(observations):
        row = dict(original)
        row["status"] = "rejected"
        row["reason"] = "missing_or_unconfirmed_score"
        score = (row.get("CAN"), row.get("FRA"))
        clock = row.get("clock")
        raw_clock = row.get("raw", {}).get("clock", "")
        if (
            clock is None
            and len(raw_clock) == 3
            and raw_clock.isdigit()
            and int(raw_clock[1:]) < 60
        ):
            clock = raw_clock[0] + ":" + raw_clock[1:]
            row["clock"] = clock
            row["clock_normalization"] = (
                "inserted missing separator in three-digit game-clock crop"
            )
        valid = all(isinstance(v, int) and 0 <= v <= 200 for v in score)
        neighbors = [
            observations[j]
            for j in (i - 1, i + 1)
            if 0 <= j < len(observations)
            and abs(observations[j]["video_time_s"] - row["video_time_s"]) <= max_gap_s
        ]
        supported = any((r.get("CAN"), r.get("FRA")) == score for r in neighbors)
        seconds = None
        if clock:
            try:
                m, s = map(int, clock.split(":"))
                seconds = 60 * m + s if 0 <= s < 60 and 0 <= m <= 10 else None
            except (ValueError, AttributeError):
                pass
        if valid and supported and seconds is not None and row.get("period") == "1st":
            monotonic = (
                last_score is None
                or all(v >= prior for v, prior in zip(score, last_score))
            ) and (last_clock is None or seconds <= last_clock)
            if monotonic:
                row["status"] = "temporally_supported"
                row["reason"] = None
                last_score = score
                last_clock = seconds
            else:
                row["reason"] = "score_or_clock_reversal"
        result.append(row)
    return result

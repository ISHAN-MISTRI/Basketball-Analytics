"""One player row, with official box-score and partial clip-dribble scopes explicit."""

BOX_SCORE_METRICS = (
    "PTS",
    "FGM",
    "FGA",
    "FG%",
    "2PM",
    "2PA",
    "2P%",
    "3PM",
    "3PA",
    "3P%",
    "FTM",
    "FTA",
    "FT%",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "TO",
    "STL",
    "BLK",
    "PF",
    "+/-",
    "EFF",
)
COMBINED_METRICS = BOX_SCORE_METRICS + ("DRIBBLES", "POSSIBLE_DRIBBLES")


def combined_boxscore_rows(official, roster, control):
    if (
        official.get("kind") != "official_reference_transcription"
        or official.get("scope") != "full_game"
    ):
        raise ValueError("An explicit official full-game box score is required")
    if control.get("automatic") is not True or any(
        control.get(key) is not False
        for key in [
            "reads_official_statistics",
            "reads_reviewed_identities",
            "reads_reviewed_events",
        ]
    ):
        raise ValueError("Dribbles must be independent video-derived estimates")
    ids = {p["player_id"] for p in roster}
    dribbles = {p["player_id"]: p for p in control["player_dribbles"]}
    if (
        len(ids) != len(roster)
        or set(official["players"]) != ids
        or set(dribbles) != ids
        or len(dribbles) != len(control["player_dribbles"])
    ):
        raise ValueError(
            "Roster, official reference and dribble player IDs must match exactly"
        )
    start, end = (control["scope"].get(key) for key in ["clip_start_s", "clip_end_s"])
    if (
        not isinstance(start, (float, int))
        or not isinstance(end, (float, int))
        or not 0 <= start < end
    ):
        raise ValueError("Explicit dribble clip interval required")
    clip_scope = f"Video [{start:g},{end:g}) seconds"
    result = []
    for person in roster:
        pid = person["player_id"]
        values = official["players"][pid]
        if any(key not in values for key in BOX_SCORE_METRICS):
            raise ValueError(f"Incomplete official box score for {pid}")
        estimate = dribbles[pid]
        if any(
            str(estimate.get(key)) != str(person.get(key))
            for key in ["name", "team", "jersey"]
        ):
            raise ValueError(
                "Dribble identity metadata disagrees with the preserved roster"
            )
        for key in ["detected_dribbles", "possible_dribbles"]:
            value = estimate.get(key)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError("Invalid dribble count")
        result.append(
            {
                **person,
                **{key: values[key] for key in BOX_SCORE_METRICS},
                "DRIBBLES": estimate.get("detected_dribbles"),
                "POSSIBLE_DRIBBLES": estimate.get("possible_dribbles"),
                "source_scope": f"Official full game; AI dribbles {clip_scope} (partial)",
                "box_score_source": "official_reference_transcription",
                "box_score_scope": "full_game",
                "dribbles_source": "automatic_video_estimate",
                "dribbles_scope": clip_scope,
                "dribbles_status": estimate.get("status"),
                "dribbles_complete": False,
                "notes": "Possible bounces are not detected dribbles. Unattributed cycles are excluded from player rows. Blank means unknown/undefined.",
            }
        )
    attributed = sum(row["DRIBBLES"] or 0 for row in result)
    total = control["summary"]["detected_dribbles"]
    if attributed > total:
        raise ValueError("Player dribbles exceed the clip total")
    return result, dict(
        box_score_scope="full_game",
        box_score_source="official_reference_transcription",
        dribbles_scope=clip_scope,
        dribbles_source="automatic_video_estimate",
        dribbles_complete=False,
        detected_clip_dribbles=total,
        attributed_clip_dribbles=attributed,
        unattributed_clip_dribbles=total - attributed,
        warning="The same row includes two time scopes. Do not calculate a full-game dribble rate or shooting/dribble ratios from it.",
    )

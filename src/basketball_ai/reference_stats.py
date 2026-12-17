"""Sourced non-shooting reference totals, without inventing clip events."""

from collections import defaultdict

ADDITIONAL_METRICS = ("OREB", "DREB", "REB", "AST", "TO", "STL", "BLK", "PF")


def additional_reference_rows(official, roster, provenance):
    if (
        official.get("scope") != "full_game"
        or official.get("kind") != "official_reference_transcription"
    ):
        raise ValueError("An explicit full-game official reference is required")
    people = {person["player_id"]: person for person in roster}
    if len(people) != len(roster) or set(people) != set(official["players"]):
        raise ValueError("Official reference and identity roster must match exactly")
    source_url = provenance.get("source_url")
    if not isinstance(source_url, str) or not source_url.startswith("https://"):
        raise ValueError("Reference source URL required")
    common = dict(
        scope="full_game",
        source="official_reference_transcription",
        source_url=source_url,
        automatic=False,
        clip_counts_verified=False,
    )
    rows, comparison = [], []
    sums = defaultdict(lambda: dict.fromkeys(ADDITIONAL_METRICS, 0))
    for person in roster:
        stats = official["players"][person["player_id"]]
        values = {}
        for metric in ADDITIONAL_METRICS:
            value = stats.get(metric)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"Missing/invalid {metric} for {person['player_id']}")
            values[metric] = value
        if values["REB"] != values["OREB"] + values["DREB"]:
            raise ValueError(f"Rebound totals disagree for {person['player_id']}")
        rows.append({**person, **values, **common})
        comparison.append(
            {
                **person,
                **{f"AI_clip_{key}": None for key in ADDITIONAL_METRICS},
                **{f"reviewed_clip_{key}": None for key in ADDITIONAL_METRICS},
                **{f"official_full_game_{key}": value for key, value in values.items()},
                "clip_scope": "Video [0,300) seconds; non-shooting counts unverified",
                "reference_scope": "full_game",
                "source": common["source"],
                "source_url": source_url,
                "comparison_status": "Different scopes; do not subtract full-game totals from clip counts",
            }
        )
        for key, value in values.items():
            sums[person["team"]][key] += value
    teams = []
    for team, values in sums.items():
        teams.append(
            dict(team=team, row_kind="sum_of_player_totals", **values, **common)
        )
        extra = provenance.get("team_rows", {}).get(team)
        if extra is not None:
            for key, value in extra.items():
                if key in ADDITIONAL_METRICS and (
                    isinstance(value, bool) or not isinstance(value, int) or value < 0
                ):
                    raise ValueError("Invalid unassigned team reference row")
            teams.append(
                dict(
                    team=team,
                    row_kind="unassigned_team_or_bench_row",
                    **{key: extra.get(key) for key in ADDITIONAL_METRICS},
                    **common,
                )
            )
    return rows, teams, comparison

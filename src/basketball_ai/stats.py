"""Aggregate attributed events; unknown values never become invented zeroes."""

from collections import defaultdict

COUNT_KEYS = (
    "PTS",
    "FGM",
    "FGA",
    "2PM",
    "2PA",
    "3PM",
    "3PA",
    "FTM",
    "FTA",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "TO",
    "STL",
    "BLK",
    "PF",
)
METRICS = COUNT_KEYS + ("FG%", "2P%", "3P%", "FT%", "EFF", "+/-")


def aggregate_events(events, start_s=None, end_s=None):
    """Only accepted, player-attributed, fully resolved events enter totals.

    Counts are totals over the supplied accepted-event set, not certification
    that every event in a game has been found. Coverage is reported separately.
    Intervals are half-open, preventing duplicates at adjacent boundaries.
    """
    counts = defaultdict(lambda: dict.fromkeys(COUNT_KEYS, 0))
    seen = set()
    unresolved = []
    accepted = 0
    for event in events:
        if event["id"] in seen:
            raise ValueError(f'Duplicate event ID: {event["id"]}')
        seen.add(event["id"])
        t = event.get("video_time_s")
        if t is None:
            unresolved.append(event["id"])
            continue
        if (start_s is not None and t < start_s) or (end_s is not None and t >= end_s):
            continue
        pid = event.get("player_id")
        if event.get("status") != "accepted" or not pid:
            unresolved.append(event["id"])
            continue
        kind = event["type"]
        if kind == "shot":
            value = event.get("shot_value")
            made = event.get("made")
            if value not in (1, 2, 3) or not isinstance(made, bool):
                unresolved.append(event["id"])
                continue
            row = counts[pid]
            if value == 1:
                row["FTA"] += 1
                row["FTM"] += int(made)
            else:
                row["FGA"] += 1
                row["FGM"] += int(made)
                row[f"{value}PA"] += 1
                row[f"{value}PM"] += int(made)
            row["PTS"] += value * int(made)
        elif kind in ["OREB", "DREB", "AST", "TO", "STL", "BLK", "PF"]:
            row = counts[pid]
            row[kind] += 1
        else:
            unresolved.append(event["id"])
            continue
        accepted += 1
    result = {}
    for pid, row in counts.items():
        row["REB"] = row["OREB"] + row["DREB"]
        for label, made, attempts in [
            ("FG%", "FGM", "FGA"),
            ("2P%", "2PM", "2PA"),
            ("3P%", "3PM", "3PA"),
            ("FT%", "FTM", "FTA"),
        ]:
            row[label] = 100 * row[made] / row[attempts] if row[attempts] else None
        row["EFF"] = (
            row["PTS"]
            + row["REB"]
            + row["AST"]
            + row["STL"]
            + row["BLK"]
            - (row["FGA"] - row["FGM"])
            - (row["FTA"] - row["FTM"])
            - row["TO"]
        )
        row["+/-"] = None  # Requires complete on-court intervals and scoring ledger.
        result[pid] = row
    return {
        "players": result,
        "accepted_event_count": accepted,
        "unresolved_event_ids": unresolved,
        "coverage": "accepted events only; completeness must be assessed independently",
    }


def compare_stats(predictions, reference, prediction_scope, reference_scope):
    if prediction_scope != reference_scope:
        raise ValueError("Cannot compare different game/period/time scopes")
    rows = []
    for pid in sorted(set(predictions) | set(reference)):
        for metric in METRICS:
            ai = predictions.get(pid, {}).get(metric)
            actual = reference.get(pid, {}).get(metric)
            rows.append(
                {
                    "player_id": pid,
                    "metric": metric,
                    "ai": ai,
                    "reference": actual,
                    "difference": (
                        ai - actual if ai is not None and actual is not None else None
                    ),
                    "status": (
                        "comparable"
                        if ai is not None and actual is not None
                        else "not_available"
                    ),
                }
            )
    return rows

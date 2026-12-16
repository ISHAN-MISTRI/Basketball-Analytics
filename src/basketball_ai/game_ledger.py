"""Full-stat arithmetic over validated event/lineup ledgers, with provenance.

This calculates supported events. It is not a claim that detectors found every
event, and it never merges official reference values into automatic counts.
"""

from .stats import aggregate_events, COUNT_KEYS


def aggregate_game(
    roster,
    events,
    source="automatic_prediction",
    complete_metrics=(),
    lineup_complete=False,
):
    people = {r["player_id"]: r for r in roster}
    teams = sorted({r["team"] for r in roster})
    selected = []
    unresolved = []
    seen = set()
    lineups = {t: set() for t in teams}
    pm = {pid: 0 for pid in people}
    dr = {}
    subs = []
    ordered = sorted(events, key=lambda e: (e["video_time_s"], e.get("sequence", 0)))
    for e in ordered:
        if e["id"] in seen:
            raise ValueError("Duplicate event ID")
        seen.add(e["id"])
        if e.get("source") != source:
            raise ValueError("Mixed or missing provenance: use separate ledgers")
        if e.get("status") != "accepted":
            unresolved.append(e["id"])
            continue
        kind = e["type"]
        team = e.get("team")
        pid = e.get("player_id")
        if kind in ("LINEUP", "SUB"):
            if team not in lineups:
                raise ValueError("Unknown lineup team")
            if kind == "LINEUP":
                ids = e["players"]
                active = set(ids)
                if (
                    len(ids) != 5
                    or len(active) != 5
                    or any(people.get(p, {}).get("team") != team for p in active)
                ):
                    raise ValueError(
                        "Lineup must contain five distinct same-team players"
                    )
                lineups[team] = active
            else:
                incoming, outgoing = e["player_in"], e["player_out"]
                if (
                    outgoing not in lineups[team]
                    or incoming in lineups[team]
                    or people.get(incoming, {}).get("team") != team
                ):
                    raise ValueError("Invalid substitution")
                lineups[team].remove(outgoing)
                lineups[team].add(incoming)
                subs.append(dict(e))
            continue
        if pid not in people or people[pid]["team"] != team:
            if lineup_complete and kind == "shot":
                raise ValueError(
                    "Unresolved scoring event prevents certified plus/minus"
                )
            unresolved.append(e["id"])
            continue
        if kind == "DRIBBLE":
            dr[pid] = dr.get(pid, 0) + 1
            continue
        if kind not in ("shot", "OREB", "DREB", "AST", "TO", "STL", "BLK", "PF"):
            unresolved.append(e["id"])
            continue
        if kind == "shot" and (
            e.get("shot_value") not in (1, 2, 3) or not isinstance(e.get("made"), bool)
        ):
            if lineup_complete:
                raise ValueError("Unknown shot outcome prevents certified plus/minus")
            unresolved.append(e["id"])
            continue
        selected.append(e)
        if kind == "shot" and e["made"] and lineup_complete:
            if any(len(v) != 5 for v in lineups.values()):
                raise ValueError("Scoring requires a complete lineup for both teams")
            for t, active in lineups.items():
                for player in active:
                    pm[player] += e["shot_value"] * (1 if t == team else -1)
    if lineup_complete and any(len(v) != 5 for v in lineups.values()):
        raise ValueError("Complete lineups are required")
    result = aggregate_events(selected)
    rows = []
    complete = set(complete_metrics)
    for pid, p in people.items():
        stat = result["players"].get(pid, {})
        row = {**p}
        for k in COUNT_KEYS:
            row[k] = (
                stat.get(k, 0)
                if k in complete
                else (
                    stat.get(k)
                    if any(
                        e["player_id"] == pid
                        and (
                            e["type"] == "shot"
                            if k
                            in [
                                "PTS",
                                "FGM",
                                "FGA",
                                "2PM",
                                "2PA",
                                "3PM",
                                "3PA",
                                "FTM",
                                "FTA",
                            ]
                            else (
                                e["type"] in ["OREB", "DREB"]
                                if k == "REB"
                                else e["type"] == k
                            )
                        )
                        for e in selected
                    )
                    else None
                )
            )
        for label, made, attempts in [
            ("FG%", "FGM", "FGA"),
            ("2P%", "2PM", "2PA"),
            ("3P%", "3PM", "3PA"),
            ("FT%", "FTM", "FTA"),
        ]:
            row[label] = (
                100 * row[made] / row[attempts]
                if row.get(attempts) and row.get(made) is not None
                else None
            )
        required = ["PTS", "REB", "AST", "STL", "BLK", "FGA", "FGM", "FTA", "FTM", "TO"]
        row["EFF"] = (
            (
                row["PTS"]
                + row["REB"]
                + row["AST"]
                + row["STL"]
                + row["BLK"]
                - (row["FGA"] - row["FGM"])
                - (row["FTA"] - row["FTM"])
                - row["TO"]
            )
            if all(k in complete and row[k] is not None for k in required)
            else None
        )
        row["+/-"] = pm[pid] if lineup_complete else None
        row["DRIBBLES"] = dr.get(pid, 0) if "DRIBBLES" in complete else dr.get(pid)
        row["source"] = source
        row["scope_status"] = "Only supplied accepted events; no completeness inferred"
        rows.append(row)
    return {
        "players": rows,
        "substitutions": subs,
        "unresolved_event_ids": unresolved,
        "accepted_stat_events": len(selected),
        "source": source,
        "complete_metrics_declared": sorted(complete),
        "lineup_complete_declared": lineup_complete,
    }

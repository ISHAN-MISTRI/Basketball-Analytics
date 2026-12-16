"""Validate human clip review separately from frozen model observations."""

from .game_ledger import aggregate_game
from .stats import COUNT_KEYS


def calculate_review(roster, payload, end_s=300):
    if not isinstance(payload, dict):
        raise ValueError("Request must be a JSON object")
    reviewer = str(payload.get("reviewer", "")).strip()
    if not reviewer:
        raise ValueError("Reviewer name required")
    people = {r["player_id"]: r for r in roster}
    events = []
    originals = payload.get("events", [])
    if not isinstance(originals, list):
        raise ValueError("Events must be a list")
    notes = payload.get("notes", {})
    if not isinstance(notes, dict) or any(
        pid not in people or not isinstance(note, dict) for pid, note in notes.items()
    ):
        raise ValueError("Notes must be keyed by roster player IDs")
    for original in originals:
        if not isinstance(original, dict):
            raise ValueError("Each event must be an object")
        e = {
            k: v
            for k, v in original.items()
            if k
            in [
                "id",
                "type",
                "video_time_s",
                "player_id",
                "team",
                "shot_value",
                "made",
                "players",
                "player_in",
                "player_out",
                "period",
                "game_clock",
                "sequence",
                "evidence_id",
            ]
        }
        if (
            not isinstance(e.get("video_time_s"), (int, float))
            or not 0 <= e["video_time_s"] < end_s
        ):
            raise ValueError("Event is outside this clip")
        if not e.get("id") or e.get("type") not in [
            "shot",
            "OREB",
            "DREB",
            "AST",
            "TO",
            "STL",
            "BLK",
            "PF",
            "DRIBBLE",
            "LINEUP",
            "SUB",
        ]:
            raise ValueError("Invalid event type/ID")
        if e["type"] not in ("LINEUP", "SUB"):
            if e.get("player_id") not in people:
                raise ValueError("Resolve the player before accepting this event")
            e["team"] = people[e["player_id"]]["team"]
        if e["type"] == "shot" and (
            e.get("shot_value") not in (1, 2, 3) or not isinstance(e.get("made"), bool)
        ):
            raise ValueError("A reviewed shot needs value and outcome")
        e.update(source="human_review", status="accepted", reviewer=reviewer)
        events.append(e)
    complete = (
        list(COUNT_KEYS) + ["DRIBBLES"]
        if payload.get("all_metrics_reviewed") is True
        else []
    )
    result = aggregate_game(
        roster,
        events,
        source="human_review",
        complete_metrics=complete,
        lineup_complete=payload.get("lineups_reviewed") is True,
    )
    result.update(
        events=events,
        notes=notes,
        scope={"start_s": 0, "end_s": end_s},
        reviewer=reviewer,
        automatic_model_outputs_modified=False,
    )
    if complete and result["unresolved_event_ids"]:
        raise ValueError("Unresolved events prevent complete statistics")
    return result

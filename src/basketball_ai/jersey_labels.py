"""Bounded repeated OCR evidence for display labels, never statistical attribution."""

from collections import Counter, defaultdict


def unique_number_owner(frame, box, team, uniforms):
    if frame["mode"] != "wide":
        return None
    cx = (box[0] + box[2]) / 2
    cy = (box[1] + box[3]) / 2
    owners = []
    for person in frame["players"]:
        b = person["box"]
        h = b[3] - b[1]
        if (
            person["source"] == "detected"
            and b[0] < cx < b[2]
            and b[1] + 0.18 * h < cy < b[1] + 0.62 * h
            and uniforms.get(person["track_id"]) in (None, team)
        ):
            owners.append(person)
    return owners[0] if len(owners) == 1 else None


def label_intervals(observations, window=2.0, minimum=3):
    by_track = defaultdict(list)
    for row in observations:
        box = row.get("number_box")
        digits = row.get("player_id", "").split(":")[-1]
        if (
            box
            and len(digits) == 1
            and (box[2] - box[0]) / max(1, box[3] - box[1]) > 0.68
            and not row.get("existing_reviewed_identity_context")
        ):
            # A wide number crop read as one digit can be a truncated 14/24/79.
            # Reject it rather than manufacture certainty from repeated errors.
            continue
        if row["confidence"] >= 0.75 and row.get("player_id"):
            by_track[row["track_id"]].append(row)
    intervals = []
    for track, rows in by_track.items():
        # Repeated OCR can confidently truncate "24" to "2". Do not credit a
        # single digit when this local track also supports a containing longer
        # number on separate frames. Abstain rather than transfer the long ID.
        long_votes = Counter(
            r["player_id"].split(":")[1]
            for r in rows
            if len(r["player_id"].split(":")[1]) > 1
        )
        ambiguous_digits = {
            digit for number, n in long_votes.items() if n >= 2 for digit in number
        }
        rows = [
            r
            for r in rows
            if not (
                len(r["player_id"].split(":")[1]) == 1
                and r["player_id"].split(":")[1] in ambiguous_digits
            )
        ]
        if not rows:
            continue
        rows.sort(key=lambda r: r["t"])
        for row in rows:
            nearby = [r for r in rows if abs(r["t"] - row["t"]) <= window]
            unique = {}
            for r in nearby:
                key = (round(r["t"], 3), r["player_id"])
                if key not in unique or r["confidence"] > unique[key]["confidence"]:
                    unique[key] = r
            votes = Counter(r["player_id"] for r in unique.values())
            winner, count = votes.most_common(1)[0]
            second = sum(v for k, v in votes.items() if k != winner)
            support = [r for r in unique.values() if r["player_id"] == winner]
            if (
                count < minimum
                or second > 0
                or max(r["t"] for r in support) - min(r["t"] for r in support) < 0.5
            ):
                continue
            # No propagation beyond the source evidence envelope or across local tracks.
            intervals.append(
                {
                    "track_id": track,
                    "player_id": winner,
                    "start_s": max(min(r["t"] for r in support), row["t"] - 0.4),
                    "end_s": min(max(r["t"] for r in support) + 0.01, row["t"] + 0.4),
                    "supporting_observations": count,
                    "source": "repeated_neural_ocr_hypothesis",
                    "automatic": True,
                }
            )
    merged = []
    for r in sorted(
        intervals, key=lambda r: (r["track_id"], r["player_id"], r["start_s"])
    ):
        if (
            merged
            and all(merged[-1][k] == r[k] for k in ["track_id", "player_id"])
            and r["start_s"] <= merged[-1]["end_s"]
        ):
            merged[-1]["end_s"] = max(merged[-1]["end_s"], r["end_s"])
            merged[-1]["supporting_observations"] = max(
                merged[-1]["supporting_observations"], r["supporting_observations"]
            )
        else:
            merged.append(dict(r))
    return merged

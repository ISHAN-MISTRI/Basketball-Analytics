"""Generate jersey/roster hypotheses from repeated local-track observations.

Roster numbers/names are lookup metadata, never imported scoring predictions.
Hypotheses remain pending until reviewed; track IDs can switch during occlusion.
"""

import argparse, json, csv
from collections import defaultdict, Counter
from pathlib import Path
import cv2, easyocr, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--roster", type=Path, required=True)
    p.add_argument("--models", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    a.output.mkdir(parents=True, exist_ok=True)
    reader = easyocr.Reader(
        ["en"], gpu=False, model_storage_directory=str(a.models), download_enabled=False
    )
    roster = json.loads(a.roster.read_text())
    lookup = {(r["team"], r["jersey"]): r for r in roster}
    tracks = {
        round(r["video_time_s"], 3): r["tracks"]
        for r in map(json.loads, a.tracks.open())
    }
    cap = cv2.VideoCapture(str(a.video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    current = 0
    observations = []
    votes = defaultdict(Counter)
    for record in map(json.loads, a.detections.open()):
        if record["index"] % 3:
            continue  # Two readings/second at the baseline's 6 fps.
        t = record["video_time_s"]
        numbers = [
            e
            for e in record["entities"]
            if e["class_id"] == 2 and e["confidence"] >= 0.4
        ]
        if not numbers:
            continue
        target = round(t * fps)
        while current < target:
            if not cap.grab():
                raise RuntimeError("Unexpected source end")
            current += 1
        ok, frame = cap.read()
        current += 1
        if not ok:
            break
        for number in numbers:
            x1, y1, x2, y2 = map(int, number["box"])
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            owners = [
                tr
                for tr in tracks.get(round(t, 3), [])
                if tr["box"][0] < cx < tr["box"][2]
                and tr["box"][1] + 0.15 * (tr["box"][3] - tr["box"][1])
                < cy
                < tr["box"][1] + 0.60 * (tr["box"][3] - tr["box"][1])
            ]
            if len(owners) != 1 or y2 - y1 < 8 or x2 - x1 < 5:
                continue
            tr = owners[0]
            crop = frame[max(0, y1 - 3) : y2 + 3, max(0, x1 - 3) : x2 + 3]
            if not crop.size:
                continue
            crop = cv2.resize(crop, None, fx=3, fy=3)
            result = reader.readtext(
                crop, allowlist="0123456789", detail=1, paragraph=False
            )
            if len(result) != 1:
                continue
            _, digits, confidence = result[0]
            entry = lookup.get((tr["team_proposal"], digits))
            if not entry or confidence < 0.65:
                continue
            row = {
                "video_time_s": t,
                "track_id": tr["track_id"],
                "player_id": entry["player_id"],
                "jersey": digits,
                "name": entry["name"],
                "ocr_confidence": float(confidence),
                "status": "pending_review",
            }
            observations.append(row)
            votes[tr["track_id"]][entry["player_id"]] += 1
    cap.release()
    proposals = []
    names = {r["player_id"]: r for r in roster}
    for tid, counts in votes.items():
        pid, n = counts.most_common(1)[0]
        agreement = n / sum(counts.values())
        if n >= 3 and agreement >= 0.85:
            proposals.append(
                {
                    "track_id": tid,
                    **names[pid],
                    "agreeing_readings": n,
                    "vote_agreement": agreement,
                    "status": "pending_review",
                }
            )
    (a.output / "jersey_observations.json").write_text(
        json.dumps(observations, indent=2)
    )
    (a.output / "identity_proposals.json").write_text(json.dumps(proposals, indent=2))
    summary = {
        "accepted_ocr_observations": len(observations),
        "repeated_track_hypotheses": len(proposals),
        "unique_player_hypotheses": len({r["player_id"] for r in proposals}),
        "verified_player_identities": 0,
        "warning": "Vote agreement is not identity accuracy. Review jersey crops and switches before using for statistical attribution.",
    }
    (a.output / "jersey_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

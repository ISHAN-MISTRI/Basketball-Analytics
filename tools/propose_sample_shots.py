"""Video-only shot cues: action poses, ball/rim approaches and scoreboard changes.

These are proposals, never accepted FGA or player attribution. Reviewed events
and official play-by-play are deliberately not inputs to this operation.
"""

import argparse, json
from pathlib import Path
import numpy as np
from basketball_ai.scoreboard import validate_scoreboard


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--detections", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--scoreboard", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--extra-ball", type=Path)
    a = p.parse_args()
    records = list(map(json.loads, a.detections.open()))
    tracks = json.loads(a.tracks.read_text())["frames"]
    cues = []
    last_rims = []
    last_rim_t = -100
    if a.extra_ball:
        for record, extra in zip(records, map(json.loads, a.extra_ball.open())):
            record["entities"].extend(extra["entities"])
    for record, frame in zip(records, tracks):
        t = record["video_time_s"]
        rims = [e for e in record["entities"] if e["class_id"] == 9]
        if rims:
            last_rims = rims
            last_rim_t = t
        if frame["mode"] == "closeup" or t - last_rim_t > 0.5:
            continue
        balls = [e for e in record["entities"] if e["class_id"] in (0, 1)]
        for ball in balls:
            b = np.array(ball["box"])
            point = (b[:2] + b[2:]) / 2
            for rim in last_rims:
                r = np.array(rim["box"])
                rp = (r[:2] + r[2:]) / 2
                if (
                    abs(point[0] - rp[0]) < 125
                    and abs(point[1] - rp[1]) < 100
                    and ball["confidence"] >= 0.35
                ):
                    cues.append(
                        {
                            "t": t,
                            "type": "ball_rim_approach",
                            "confidence": ball["confidence"],
                            "player_id": None,
                            "track_id": None,
                            "point": point.tolist(),
                        }
                    )
                    break
        for entity in record["entities"]:
            if entity["class_id"] not in (5, 6) or entity["confidence"] < 0.45:
                continue
            b = np.array(entity["box"])
            height = b[3] - b[1]
            if height > 510 or b[3] > 990 or b[3] < 400:
                continue
            center = (b[:2] + b[2:]) / 2
            person = min(
                frame["players"],
                key=lambda q: np.linalg.norm(
                    (np.array(q["box"][:2]) + np.array(q["box"][2:])) / 2 - center
                ),
                default=None,
            )
            cues.append(
                {
                    "t": t,
                    "type": "shooting_action_pose",
                    "confidence": entity["confidence"],
                    "player_id": None,
                    "track_id": person["track_id"] if person else None,
                    "point": center.tolist(),
                }
            )
    cues.sort(key=lambda r: r["t"])
    episodes = []
    for cue in cues:
        if (
            episodes
            and cue["t"] - episodes[-1]["end_s"] <= 1.2
            and cue["t"] - episodes[-1]["start_s"] <= 3.0
        ):
            episodes[-1]["end_s"] = cue["t"]
            episodes[-1]["cues"].append(cue)
        else:
            episodes.append(
                {
                    "id": f"shot-proposal-{len(episodes)+1:03d}",
                    "start_s": cue["t"],
                    "end_s": cue["t"],
                    "cues": [cue],
                    "status": "pending_review",
                    "player_id": None,
                    "made": None,
                    "shot_value": None,
                }
            )
    rejected = [
        e
        for e in episodes
        if len({c["t"] for c in e["cues"]}) < 2
        and not any(
            c["type"] == "shooting_action_pose" and c["confidence"] >= 0.65
            for c in e["cues"]
        )
    ]
    episodes = [e for e in episodes if e not in rejected]
    supported = [
        r
        for r in validate_scoreboard(json.loads(a.scoreboard.read_text()))
        if r["status"] == "temporally_supported"
    ]
    changes = []
    for before, after in zip(supported, supported[1:]):
        for team in ["CAN", "FRA"]:
            if after[team] > before[team]:
                changes.append(
                    {
                        "team": team,
                        "points_change": after[team] - before[team],
                        "possible_interval_s": [
                            before["video_time_s"],
                            after["video_time_s"],
                        ],
                        "source": "video_scoreboard_only",
                        "player_id": None,
                        "warning": "A score change does not identify the scorer or prove a single field goal.",
                    }
                )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(
        json.dumps(
            {
                "kind": "video_only_proposals",
                "reads_official_statistics": False,
                "reads_reviewed_events": False,
                "episodes": episodes,
                "single_frame_rejected_episodes": rejected,
                "score_changes": changes,
            },
            indent=2,
        )
    )
    print(
        json.dumps(
            {
                "candidate_episodes": len(episodes),
                "single_frame_rejections": len(rejected),
                "score_changes": len(changes),
            }
        )
    )


if __name__ == "__main__":
    main()

import unittest
from basketball_ai.event_candidates import (
    missing_stat_candidates,
    control_runs,
    block_candidates,
)


def states(team="CAN"):
    return [
        dict(
            t=i / 15,
            scene=1,
            team=team,
            track_id="A",
            player_id="CAN:1",
            status="supported",
            clock_state="running_clock",
            mode="wide",
        )
        for i in range(15)
    ]


class CandidateTests(unittest.TestCase):
    def test_block_action_requires_opponent_shot_and_wrist_contact(self):
        kp = [[0, 0, 0] for _ in range(17)]
        kp[9] = [50, 50, 0.9]
        f = {
            "t": 1,
            "mode": "wide",
            "players": [
                {
                    "track_id": "B",
                    "team": "FRA",
                    "source": "detected",
                    "box": [0, 0, 100, 200],
                    "keypoints": kp,
                }
            ],
        }
        cue = {
            "entities": [{"class_id": 7, "confidence": 0.9, "box": [0, 0, 100, 200]}]
        }
        ball = {"point": [50, 50], "status": "detected"}
        shots = [
            {
                "id": "s1",
                "team": "CAN",
                "made": None,
                "video_time_s": 0.5,
                "track_id": "A",
            }
        ]
        rows = block_candidates(shots, [f], [cue], [ball])
        self.assertEqual(rows[0]["type"], "BLK")
        self.assertFalse(rows[0]["counted_in_box_score"])
        shots[0]["team"] = "FRA"
        self.assertEqual(block_candidates(shots, [f], [cue], [ball]), [])

    def test_stopped_clock_is_not_control_run(self):
        s = states()
        for r in s:
            r["clock_state"] = "clock_stopped"
        self.assertEqual(control_runs(s), [])

    def test_miss_then_stable_opponent_control_proposes_rebound_only(self):
        s = states()
        shot = dict(
            id="s1", video_time_s=0, made=False, team="FRA", rim_trace=[{"t": 0.1}]
        )
        for r in s[:5]:
            r["status"] = "unknown"
        out = missing_stat_candidates([shot], s, [])
        self.assertEqual(out[0]["type"], "DREB")
        self.assertFalse(out[0]["counted_in_box_score"])

    def test_unknown_outcome_never_creates_rebound(self):
        s = states()
        shot = dict(
            id="s1", video_time_s=0, made=None, team="FRA", rim_trace=[{"t": 0.1}]
        )
        self.assertEqual(missing_stat_candidates([shot], s, []), [])

    def test_missing_ball_cannot_create_turnover_or_steal(self):
        s = states() + [
            {
                **r,
                "t": r["t"] + 1,
                "team": "FRA",
                "track_id": "B",
                "player_id": "FRA:14",
            }
            for r in states()
        ]
        self.assertEqual(missing_stat_candidates([], s, []), [])

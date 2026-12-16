import unittest

from basketball_ai.automatic_shooting import predict_shooting, scoreboard_options
from basketball_ai.temporal_evidence import tracked_identity


class EventOwnershipTests(unittest.TestCase):
    def test_later_unknown_shooter_blocks_credit_to_prior_named_shooter(self):
        earlier = dict(id="prior", end_s=10, team="CAN", shot_value=2)
        later = dict(id="later", end_s=14, team=None, shot_value=None)
        change = dict(team="CAN", start=10, end=18, value=2)
        got = scoreboard_options([earlier, later], change, set(), conservative=True)
        self.assertEqual([e["id"] for e in got], ["later"])
        self.assertIsNone(later["team"])
        later["shot_value"] = 3
        self.assertEqual(
            scoreboard_options([earlier, later], change, set(), conservative=True), []
        )

    def test_previous_miss_cannot_exclude_next_release(self):
        person = dict(
            track_id="new", team="CAN", source="detected", box=[80, 50, 130, 200]
        )
        frames = [
            dict(
                t=i / 6,
                scene=1,
                mode="wide",
                rims=[[100, 90, 120, 110]],
                players=[person] if i >= 10 else [],
            )
            for i in range(22)
        ]
        balls = [dict(point=None, status="unknown") for _ in frames]
        for i, p in [
            (1, [110, 95]),
            (2, [110, 105]),
            (12, [105, 50]),
            (15, [110, 95]),
            (16, [110, 108]),
        ]:
            balls[i] = dict(point=p, status="detected")
        props = {
            "episodes": [
                dict(
                    id="next",
                    start_s=2.3,
                    end_s=2.8,
                    cues=[
                        dict(
                            type="wrist_ball_release",
                            t=2.0,
                            confidence=0.99,
                            track_id="new",
                        )
                    ],
                )
            ]
        }
        observations = [
            dict(track_id="new", player_id="CAN:2", video_time_s=t, ocr_confidence=0.99)
            for t in [1.5, 2.0, 2.16]
        ]
        roster = [dict(player_id="CAN:2", team="CAN", jersey="2", name="Example")]
        result = predict_shooting(
            [dict(entities=[]) for _ in frames],
            {"frames": frames},
            observations,
            balls,
            [],
            [{"t": 0, "scene": 1, "H": None}],
            props,
            roster,
            causal_release=True,
            temporal_evidence=True,
            event_ownership=True,
        )
        self.assertEqual(result["events"][0]["track_id"], "new")
        self.assertEqual(result["events"][0]["video_time_s"], 2.0)

    def test_track_consensus_cannot_cross_a_cut_or_track_gap(self):
        person = dict(track_id="a", team="CAN", source="detected", box=[0, 0, 100, 200])
        frames = [
            dict(t=i / 6, scene=1, mode="wide", players=[person]) for i in range(31)
        ]
        obs = {
            "a": [
                dict(player_id="CAN:2", video_time_s=t, ocr_confidence=0.99)
                for t in [0, 0.5, 1, 1.5]
            ]
        }
        self.assertEqual(tracked_identity(obs, frames, "a", 4)["player_id"], "CAN:2")
        frames[15]["scene"] = 2
        self.assertIsNone(tracked_identity(obs, frames, "a", 4))
        frames[15]["scene"] = 1
        frames[15]["players"] = []
        self.assertIsNone(tracked_identity(obs, frames, "a", 4))

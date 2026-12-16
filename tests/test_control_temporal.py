import unittest
from basketball_ai.ball_control import (
    infer_possession,
    bridge_observed_control,
    stabilize_uniform_teams,
)
from test_ball_control import sequence, scoreboard


class TemporalControlTests(unittest.TestCase):
    def samples(self):
        return sequence([0.55] * 5 + [0.72, 0.9, 0.98, 0.9, 0.72] + [0.55] * 5)

    def test_observed_same_controller_gap_resolves(self):
        s = self.samples()
        st = infer_possession(s, scoreboard(), [])
        before = sum(x["status"] == "unknown" for x in st)
        bridge_observed_control(s, st)
        self.assertLess(sum(x["status"] == "unknown" for x in st), before)
        self.assertTrue(
            any(
                x["reason"]
                == "continuous_observed_ball_between_same_controller_contacts"
                for x in st
            )
        )

    def test_missing_ball_cannot_be_bridged(self):
        s = self.samples()
        s[7]["ball"]["point"] = None
        s[7]["ball"]["status"] = "unknown"
        s[7]["contacts"] = []
        st = infer_possession(s, scoreboard(), [])
        bridge_observed_control(s, st)
        self.assertFalse(
            any(
                x["reason"]
                == "continuous_observed_ball_between_same_controller_contacts"
                for x in st
            )
        )

    def test_competing_player_cannot_be_bridged(self):
        s = self.samples()
        s[7]["contacts"] = [
            dict(track_id="B", score=1, team="FRA", source="neural_wrist_ball_contact")
        ]
        st = infer_possession(s, scoreboard(), [])
        bridge_observed_control(s, st)
        self.assertFalse(
            any(
                x["reason"]
                == "continuous_observed_ball_between_same_controller_contacts"
                for x in st
            )
        )

    def test_stopped_clock_does_not_get_a_bridge(self):
        s = self.samples()
        st = infer_possession(s, scoreboard(True), [])
        bridge_observed_control(s, st)
        self.assertFalse(
            any(
                x["reason"]
                == "continuous_observed_ball_between_same_controller_contacts"
                for x in st
            )
        )

    def test_team_votes_do_not_cross_a_cut(self):
        s = self.samples()
        for f in s[5:]:
            f["scene"] = 2
            f["players"][0]["team"] = None
        stabilize_uniform_teams(s)
        self.assertTrue(all(f["players"][0]["team"] is None for f in s[5:]))

    def test_consistent_local_torso_votes_can_resolve_a_colour_gap(self):
        s = self.samples()
        s[7]["players"][0]["team"] = None
        stabilize_uniform_teams(s)
        self.assertEqual(s[7]["players"][0]["team"], "CAN")

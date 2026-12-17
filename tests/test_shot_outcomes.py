import unittest
from basketball_ai.shot_outcomes import recovery_miss


class RecoveryOutcomeTests(unittest.TestCase):
    def fixture(self):
        event = dict(
            id="shot",
            video_time_s=1,
            end_s=2,
            team="A",
            track_id="shooter",
            scene=1,
            made=None,
            rim_trace=[dict(t=1.7), dict(t=1.9)],
        )
        control = [
            dict(
                t=2.1 + i / 15,
                scene=1,
                mode="wide",
                status="supported",
                clock_state="running_clock",
                track_id="rebounder",
                team="B",
            )
            for i in range(8)
        ]
        board = [dict(video_time_s=0, A=0), dict(video_time_s=8, A=0)]
        return event, control, board

    def test_visible_recovery_plus_unchanged_score_supports_miss(self):
        e, c, b = self.fixture()
        self.assertEqual(recovery_miss(e, [e], c, b)["recovery_track_id"], "rebounder")

    def test_score_change_cut_or_later_attempt_prevents_credit(self):
        e, c, b = self.fixture()
        b[-1]["A"] = 2
        self.assertIsNone(recovery_miss(e, [e], c, b))
        e, c, b = self.fixture()
        for row in c:
            row["scene"] = 2
        self.assertIsNone(recovery_miss(e, [e], c, b))
        e, c, b = self.fixture()
        self.assertIsNone(
            recovery_miss(e, [e, dict(e, id="next", video_time_s=2.2)], c, b)
        )

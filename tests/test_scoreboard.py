import unittest
from basketball_ai.scoreboard import validate_scoreboard


def r(t, a, b, clock):
    return {"video_time_s": t, "CAN": a, "FRA": b, "clock": clock, "period": "1st"}


class ScoreboardTests(unittest.TestCase):
    def test_bad_opening_digit_does_not_poison_initial_score(self):
        out = validate_scoreboard(
            [r(5, 0, 6, "9:56"), r(10, 0, 0, "9:51"), r(15, 0, 0, "9:46")]
        )
        self.assertEqual(
            [v["status"] for v in out],
            ["rejected", "temporally_supported", "temporally_supported"],
        )

    def test_replay_score_and_clock_reversal_are_rejected(self):
        out = validate_scoreboard(
            [
                r(10, 2, 4, "8:50"),
                r(15, 2, 4, "8:45"),
                r(20, 2, 2, "9:00"),
                r(25, 2, 2, "8:55"),
            ]
        )
        self.assertEqual(out[-1]["status"], "rejected")

    def test_unreadable_clock_remains_unresolved(self):
        out = validate_scoreboard([r(10, 2, 4, None), r(15, 2, 4, "8:45")])
        self.assertEqual(out[0]["status"], "rejected")

    def test_missing_colon_can_be_normalized_but_shot_clock_is_rejected(self):
        a = r(10, 2, 4, None)
        a["raw"] = {"clock": "821"}
        b = r(15, 2, 4, None)
        b["raw"] = {"clock": "24"}
        out = validate_scoreboard([a, b])
        self.assertEqual(out[0]["clock"], "8:21")
        self.assertEqual(out[0]["status"], "temporally_supported")
        self.assertEqual(out[1]["status"], "rejected")


if __name__ == "__main__":
    unittest.main()

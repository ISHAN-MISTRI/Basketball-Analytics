import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from evaluate_automatic_shooting import evaluate


class AutomaticEvaluationTests(unittest.TestCase):
    def test_time_match_does_not_mean_correct_scorer(self):
        pred = [
            {
                "id": "p",
                "video_time_s": 10.0,
                "player_id": "CAN:2",
                "made": True,
                "shot_value": 2,
            }
        ]
        ref = [
            {
                "id": "r",
                "video_time_s": 10.0,
                "player_id": "CAN:12",
                "made": True,
                "shot_value": 2,
            }
        ]
        rows, summary = evaluate(pred, ref)
        self.assertEqual(summary["temporally_matched"], 1)
        self.assertEqual(summary["player_id"]["wrong"], 1)
        self.assertEqual(summary["fully_correct_events"], 0)

    def test_false_prediction_and_miss_are_both_counted(self):
        pred = [
            {
                "id": "p",
                "video_time_s": 30.0,
                "player_id": None,
                "made": None,
                "shot_value": None,
            }
        ]
        ref = [
            {
                "id": "r",
                "video_time_s": 10.0,
                "player_id": "CAN:12",
                "made": True,
                "shot_value": 2,
            }
        ]
        rows, summary = evaluate(pred, ref)
        self.assertEqual(summary["unmatched_predictions"], 1)
        self.assertEqual(summary["missed_reference_attempts"], 1)
        self.assertEqual(summary["fully_correct_events"], 0)


if __name__ == "__main__":
    unittest.main()

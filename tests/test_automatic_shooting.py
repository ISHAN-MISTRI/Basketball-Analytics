import unittest
from collections import defaultdict
from basketball_ai.automatic_shooting import (
    identity_at,
    aggregate_predictions,
    geometry_value,
)
import numpy as np


class AutomaticShootingTests(unittest.TestCase):
    def test_jersey_conflict_and_long_gap_abstain(self):
        readings = defaultdict(list)
        readings["t"] = [
            {"player_id": "CAN:2", "video_time_s": 1, "ocr_confidence": 0.99},
            {"player_id": "CAN:2", "video_time_s": 1.5, "ocr_confidence": 0.99},
        ]
        self.assertEqual(identity_at(readings, "t", 1.2)["player_id"], "CAN:2")
        self.assertIsNone(identity_at(readings, "t", 6))
        readings["t"].append(
            {"player_id": "CAN:12", "video_time_s": 1.3, "ocr_confidence": 0.99}
        )
        self.assertIsNone(identity_at(readings, "t", 1.2))

    def test_unknown_outcome_never_counts_as_known_miss(self):
        roster = [{"player_id": "CAN:2", "team": "CAN", "jersey": "2", "name": "Test"}]
        result = aggregate_predictions(
            [{"player_id": "CAN:2", "shot_value": 2, "made": None}], roster
        )["CAN:2"]
        self.assertEqual(result["FGA"], 1)
        self.assertEqual(result["unknown_outcomes"], 1)
        self.assertEqual(result["fully_resolved_attempts"], 0)
        self.assertIsNone(result["FG%"])

    def test_unknown_identity_cannot_acquire_a_scorer_from_score(self):
        roster = [{"player_id": "CAN:2", "team": "CAN", "jersey": "2", "name": "Test"}]
        result = aggregate_predictions(
            [{"player_id": None, "team": "CAN", "shot_value": 2, "made": True}], roster
        )["CAN:2"]
        self.assertEqual(result["PTS"], 0)
        self.assertEqual(result["detected_attempts"], 0)

    def test_duplicate_event_cannot_double_count_a_basket(self):
        roster = [{"player_id": "CAN:2", "team": "CAN", "jersey": "2", "name": "Test"}]
        event = {"id": "same", "player_id": "CAN:2", "shot_value": 2, "made": True}
        with self.assertRaises(ValueError):
            aggregate_predictions([event, event], roster)

    def test_near_arc_geometry_remains_unknown(self):
        self.assertIsNone(
            geometry_value(np.array([8.3, 7.5]), np.array([1.0, 0.0]), False)[0]
        )
        self.assertEqual(
            geometry_value(np.array([5.8, 7.5]), np.array([1.0, 0.0]), True)[0], 1
        )
        self.assertIsNone(geometry_value(None, None, False)[0])


if __name__ == "__main__":
    unittest.main()

import unittest
from basketball_ai.jersey_labels import unique_number_owner


class NumberOwnerTests(unittest.TestCase):
    def frame(self):
        return {
            "mode": "wide",
            "players": [
                {"track_id": "A", "source": "detected", "box": [0, 0, 100, 200]}
            ],
        }

    def test_unique_torso_contains_number(self):
        self.assertEqual(
            unique_number_owner(self.frame(), [40, 60, 60, 90], "CAN", {"A": "CAN"})[
                "track_id"
            ],
            "A",
        )

    def test_overlap_ambiguity_abstains(self):
        f = self.frame()
        f["players"].append({**f["players"][0], "track_id": "B"})
        self.assertIsNone(unique_number_owner(f, [40, 60, 60, 90], "CAN", {}))

    def test_opponent_uniform_rejects(self):
        self.assertIsNone(
            unique_number_owner(self.frame(), [40, 60, 60, 90], "CAN", {"A": "FRA"})
        )

    def test_head_and_closeups_do_not_create_identity(self):
        f = self.frame()
        self.assertIsNone(unique_number_owner(f, [40, 0, 60, 20], "CAN", {}))
        f["mode"] = "closeup"
        self.assertIsNone(unique_number_owner(f, [40, 60, 60, 90], "CAN", {}))

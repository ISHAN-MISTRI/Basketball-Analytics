import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from prepare_shot_observations import choose_ball


class AlignmentTests(unittest.TestCase):
    def old(self):
        return dict(t=1, scene=1, point=None, status="unknown")

    def new(self):
        return dict(
            t=1.03, scene=1, point=[100, 200], status="detected", confidence=0.9
        )

    def test_fills_unknown_with_real_nearby_observation(self):
        b = choose_ball(self.old(), self.new(), 1, 1, "wide")
        self.assertEqual(b["point"], [100, 200])
        self.assertEqual(b["observation_time_s"], 1.03)

    def test_never_crosses_scene_or_time_gap(self):
        b = self.new()
        b["scene"] = 2
        self.assertIsNone(choose_ball(self.old(), b, 1, 1, "wide")["point"])
        b["scene"] = 1
        b["t"] = 1.1
        self.assertIsNone(choose_ball(self.old(), b, 1, 1, "wide")["point"])

    def test_conflicting_path_cannot_replace_existing_observation(self):
        old = {
            **self.old(),
            "point": [900, 900],
            "status": "detected",
            "confidence": 0.6,
        }
        self.assertEqual(
            choose_ball(old, self.new(), 1, 1, "wide")["point"], [900, 900]
        )

    def test_closeup_never_supplies_shot_observation(self):
        self.assertIsNone(choose_ball(self.old(), self.new(), 1, 1, "closeup")["point"])

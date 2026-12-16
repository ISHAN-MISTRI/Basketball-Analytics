import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from track_control_ball import uniform_observation


class UniformObservationTests(unittest.TestCase):
    def person(self):
        kp = [[0.0, 0.0, 0.0] for _ in range(17)]
        for j, p in [
            (5, [30.0, 30.0, 0.9]),
            (6, [60.0, 30.0, 0.9]),
            (11, [30.0, 75.0, 0.9]),
            (12, [60.0, 75.0, 0.9]),
        ]:
            kp[j] = p
        return {"track_id": "A", "box": [0.0, 0.0, 90.0, 110.0], "keypoints": kp}

    def test_dark_torso_is_not_white_background_or_bare_arms(self):
        image = np.full((110, 90, 3), 245, np.uint8)
        image[30:76, 30:61] = [65, 35, 20]
        self.assertEqual(uniform_observation(image, self.person())["team"], "FRA")

    def test_white_torso_is_canada(self):
        image = np.full((110, 90, 3), 30, np.uint8)
        image[30:76, 30:61] = [240, 240, 240]
        self.assertEqual(uniform_observation(image, self.person())["team"], "CAN")


if __name__ == "__main__":
    unittest.main()

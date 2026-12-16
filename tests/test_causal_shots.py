import unittest
from basketball_ai.automatic_shooting import predict_shooting


class CausalShotTests(unittest.TestCase):
    def test_raised_wrist_without_rim_or_shooting_action_is_not_attempt(self):
        frames = [
            {
                "t": i / 6,
                "scene": 1,
                "mode": "wide",
                "rims": [],
                "players": [
                    {
                        "track_id": "A",
                        "team": "CAN",
                        "source": "detected",
                        "box": [0, 0, 100, 200],
                    }
                ],
            }
            for i in range(12)
        ]
        records = [{"entities": []} for f in frames]
        balls = [{"point": [50, 20], "status": "detected"} for f in frames]
        proposals = {
            "episodes": [
                {
                    "id": "p1",
                    "start_s": 0.5,
                    "end_s": 1,
                    "cues": [
                        {
                            "type": "wrist_ball_release",
                            "t": 0.33,
                            "confidence": 0.99,
                            "track_id": "A",
                        }
                    ],
                }
            ]
        }
        tracks = {"frames": frames}
        court = [{"t": 0, "scene": 1, "H": None}]
        result = predict_shooting(
            records, tracks, [], balls, [], court, proposals, [], causal_release=True
        )
        self.assertEqual(result["events"], [])
        self.assertEqual(len(result["rejected"]), 1)

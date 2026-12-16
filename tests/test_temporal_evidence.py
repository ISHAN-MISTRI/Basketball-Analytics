import unittest
from basketball_ai.temporal_evidence import (
    recover_neural_gaps,
    independent_identity,
    recover_airborne_tracklets,
)


class TemporalEvidenceTests(unittest.TestCase):
    def aerial(self, stationary=False, cut=False):
        frames = []
        balls = []
        records = []
        for i in range(6):
            scene = 2 if cut and i >= 3 else 1
            point = [130, 10] if stationary else [130 - 8 * i, 10 + 5 * i + 4 * i * i]
            frames.append(
                dict(
                    t=i / 15,
                    scene=scene,
                    mode="wide",
                    players=[],
                    rims=[[100, 100, 120, 120]],
                )
            )
            balls.append(
                dict(t=i / 15, scene=scene, mode="wide", point=None, status="unknown")
            )
            records.append(
                dict(
                    video_time_s=i / 15,
                    entities=[
                        dict(
                            class_id=0,
                            confidence=0.7,
                            source="high_resolution_shot_neural_ROI",
                            box=[
                                point[0] - 5,
                                point[1] - 5,
                                point[0] + 5,
                                point[1] + 5,
                            ],
                        )
                    ],
                )
            )
        return records, balls, frames

    def test_high_arc_uses_real_boxes_above_old_court_height_filter(self):
        records, balls, frames = self.aerial()
        got = recover_airborne_tracklets(records, balls, frames)
        self.assertEqual(got[0]["point"], [130, 10])
        self.assertFalse(got[0]["coordinate_interpolated"])
        self.assertIsNone(balls[0]["point"])

    def test_static_object_or_camera_cut_cannot_form_airborne_tracklet(self):
        for kwargs in [dict(stationary=True), dict(cut=True)]:
            records, balls, frames = self.aerial(**kwargs)
            self.assertTrue(
                all(
                    row["point"] is None
                    for row in recover_airborne_tracklets(records, balls, frames)
                )
            )

    def balls(self):
        return [
            dict(
                t=t,
                scene=1,
                mode="wide",
                point=p,
                status="detected" if p else "unknown",
            )
            for t, p in [(0, [100, 100]), (0.1, None), (0.2, [120, 100])]
        ]

    def records(self, points):
        return [
            dict(
                video_time_s=i / 10,
                entities=(
                    [
                        dict(
                            class_id=0, confidence=0.9, box=[x - 5, y - 5, x + 5, y + 5]
                        )
                        for x, y in points
                    ]
                    if i == 1
                    else []
                ),
            )
            for i in range(3)
        ]

    def test_recovers_observed_coordinate_and_preserves_input(self):
        balls = self.balls()
        got = recover_neural_gaps(self.records([(111, 103)]), balls)
        self.assertEqual(got[1]["point"], [111, 103])
        self.assertIsNone(balls[1]["point"])
        self.assertFalse(got[1]["coordinate_interpolated"])

    def test_no_measurement_scene_change_or_ambiguity_abstains(self):
        self.assertIsNone(
            recover_neural_gaps(self.records([]), self.balls())[1]["point"]
        )
        balls = self.balls()
        balls[-1]["scene"] = 2
        self.assertIsNone(
            recover_neural_gaps(self.records([(110, 100)]), balls)[1]["point"]
        )
        self.assertIsNone(
            recover_neural_gaps(self.records([(100, 100), (120, 100)]), self.balls())[
                1
            ]["point"]
        )

    def test_independent_images_required_and_conflicts_rejected(self):
        row = dict(video_time_s=1, ocr_confidence=0.99, player_id="CAN:2")
        self.assertIsNone(independent_identity({"t": [row] * 4}, "t", 1))
        rows = [dict(row, video_time_s=t) for t in [0.5, 1, 1.5]]
        self.assertEqual(
            independent_identity({"t": rows}, "t", 2)["player_id"], "CAN:2"
        )
        rows.append(dict(row, player_id="CAN:12"))
        self.assertIsNone(independent_identity({"t": rows}, "t", 2))

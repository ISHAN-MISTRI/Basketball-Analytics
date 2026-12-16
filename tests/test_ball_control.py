import unittest
from basketball_ai.ball_control import (
    control_candidates,
    infer_possession,
    detect_dribbles,
    finalize_control,
)


def scoreboard(stopped=False):
    return [
        {"video_time_s": 0, "clock": "10:00", "status": "temporally_supported"},
        {
            "video_time_s": 2,
            "clock": "10:00" if stopped else "9:58",
            "status": "temporally_supported",
        },
    ]


def sequence(values, duplicate=False, camera_motion=False):
    result = []
    for i, y in enumerate(values):
        dy = i * 17 if camera_motion else 0
        kp = [[0.0, 0.0, 0.0] for _ in range(17)]
        kp[9] = [45.0, 100.0 + dy, 0.95]
        kp[10] = [55.0, 100.0 + dy, 0.95]
        person = {
            "track_id": "A",
            "team": "CAN",
            "source": "detected",
            "box": [0.0, dy, 100.0, 200.0 + dy],
            "keypoints": kp,
        }
        f = {
            "t": i / 15,
            "scene": 1,
            "mode": "wide",
            "players": [person],
            "ball": {
                "point": [50.0, y * 200 + dy] if y is not None else None,
                "status": "detected" if y is not None else "unknown",
            },
        }
        if duplicate:
            f["players"].append({**person, "track_id": "B"})
        f["contacts"] = control_candidates(f, f["ball"])
        result.append(f)
    return result


class BallControlTests(unittest.TestCase):
    def test_observed_floor_cycle_with_return_counts_once(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, 0.99, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        events = detect_dribbles(samples, scoreboard(), [])
        self.assertEqual(sum(e["status"] == "detected" for e in events), 1)
        self.assertTrue(all(e["player_id"] is None for e in events))

    def test_camera_pan_does_not_create_a_bounce(self):
        samples = sequence([0.55] * 18, camera_motion=True)
        self.assertEqual(detect_dribbles(samples, scoreboard(), []), [])

    def test_bounce_pass_to_another_player_is_not_a_supported_dribble(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, 0.99, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        for i, s in enumerate(samples):
            other = {
                **s["players"][0],
                "track_id": "B",
                "team": "FRA",
                "box": [200.0, 0.0, 300.0, 200.0],
            }
            other["keypoints"] = [list(p) for p in s["players"][0]["keypoints"]]
            other["keypoints"][9][0] += 200
            other["keypoints"][10][0] += 200
            s["players"].append(other)
            s["ball"]["point"][0] = 50 + 200 * min(1.0, max(0.0, (i - 2) / 6))
            s["contacts"] = control_candidates(s, s["ball"])
        self.assertFalse(
            any(
                e["status"] == "detected"
                for e in detect_dribbles(samples, scoreboard(), [])
            )
        )

    def test_missing_floor_observation_is_not_a_detected_dribble(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, None, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        events = detect_dribbles(samples, scoreboard(), [])
        self.assertFalse(any(e["status"] == "detected" for e in events))

    def test_flow_only_floor_contact_stays_possible(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, 0.99, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        samples[5]["ball"]["status"] = "image_tracked"
        events = detect_dribbles(samples, scoreboard(), [])
        self.assertTrue(any(e["status"] == "possible" for e in events))
        self.assertFalse(any(e["status"] == "detected" for e in events))

    def test_cut_cannot_join_two_half_cycles(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, 0.99, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        for s in samples[5:]:
            s["scene"] = 2
        self.assertFalse(
            any(
                e["status"] == "detected"
                for e in detect_dribbles(samples, scoreboard(), [])
            )
        )

    def test_stopped_clock_bounce_is_excluded(self):
        samples = sequence(
            [0.55, 0.56, 0.58, 0.73, 0.90, 0.99, 0.88, 0.72, 0.58, 0.55, 0.55]
        )
        events = detect_dribbles(samples, scoreboard(True), [])
        self.assertTrue(events)
        self.assertTrue(all(e["status"] == "excluded" for e in events))

    def test_ambiguous_nearby_players_do_not_get_possession(self):
        samples = sequence([0.55] * 14, duplicate=True)
        states = infer_possession(samples, scoreboard(), [])
        self.assertTrue(all(s["status"] == "unknown" for s in states))

    def test_long_missing_ball_does_not_keep_possession(self):
        samples = sequence([0.55] * 8 + [None] * 12)
        states = infer_possession(samples, scoreboard(), [])
        self.assertEqual(states[-1]["status"], "unknown")
        self.assertIsNone(states[-1]["team"])

    def test_coverage_and_unknown_time_are_not_hidden(self):
        samples = sequence([0.55] * 8 + [None] * 12)
        states = infer_possession(samples, scoreboard(), [])
        out = finalize_control(samples, states, [], [])
        s = out["summary"]
        self.assertEqual(s["share_of_resolved_control_pct"]["CAN"], 100.0)
        self.assertLess(s["live_view_control_coverage_pct"], 100.0)
        self.assertGreater(s["unresolved_live_view_s"], 0)

    def test_no_official_clock_does_not_invent_control_share(self):
        samples = sequence([0.55] * 14)
        states = infer_possession(samples, [], [])
        out = finalize_control(samples, states, [], [])
        self.assertIsNone(out["summary"]["share_of_resolved_control_pct"]["CAN"])
        self.assertEqual(out["summary"]["resolved_control_s"], 0)

    def test_unidentified_events_do_not_become_player_zero_totals(self):
        samples = sequence([0.55] * 14)
        states = infer_possession(samples, scoreboard(), [])
        roster = [
            {"player_id": "CAN:12", "team": "CAN", "jersey": "12", "name": "Test"}
        ]
        out = finalize_control(samples, states, [], roster)
        self.assertIsNone(out["player_dribbles"][0]["detected_dribbles"])
        self.assertIsNone(out["player_dribbles"][0]["complete_player_total"])


if __name__ == "__main__":
    unittest.main()

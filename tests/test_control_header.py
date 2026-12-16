import copy, importlib.util, sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from add_control_header import header_lines
from supplement_display_jerseys import supplement


class ControlHeaderTests(unittest.TestCase):
    def test_supported_identity_uses_roster_name_without_changing_counts(self):
        s = self.state()
        s["player_id"] = "FRA:14"
        names = {"FRA:14": dict(jersey="14", name="Nathan Soliman")}
        self.assertEqual(header_lines(s, names)[0][1], "FRA #14 Nathan Soliman")
        self.assertEqual(header_lines(s, names)[1], header_lines(s)[1])

    def test_review_context_requires_same_local_track_identity_and_time(self):
        obs = [
            dict(t=5, track_id="S1-T1", player_id="CAN:2", confidence=0.99),
            dict(t=20, track_id="S1-T1", player_id="CAN:2", confidence=0.99),
            dict(t=5, track_id="S1-T2", player_id="CAN:2", confidence=0.99),
        ]
        review = [dict(start_s=6, end_s=8, track_id="S1-T1", player_id="CAN:2")]
        rows = supplement(obs, review)
        self.assertTrue(rows[0]["existing_reviewed_identity_context"])
        self.assertFalse(rows[1].get("existing_reviewed_identity_context"))
        self.assertFalse(rows[2].get("existing_reviewed_identity_context"))

    def test_conflicting_review_context_never_overrides_reading(self):
        rows = supplement(
            [
                dict(
                    t=5,
                    track_id="S1-T1",
                    player_id="CAN:2",
                    confidence=0.99,
                    existing_reviewed_identity_context=True,
                )
            ],
            [dict(start_s=4, end_s=6, track_id="S1-T1", player_id="CAN:12")],
        )
        self.assertFalse(rows[0].get("existing_reviewed_identity_context"))

    def state(self):
        return {
            "status": "supported",
            "clock_state": "running_clock",
            "team": "FRA",
            "cumulative": {
                "control_time_s": {"CAN": 21.733, "FRA": 18.4},
                "live_view_control_coverage_pct": 21.9,
                "detected_dribbles": 11,
                "possible_dribbles": 32,
                "team_dribbles": {
                    "CAN": {"detected": 3},
                    "FRA": {"detected": 6},
                    "unknown": {"detected": 2},
                },
            },
        }

    def test_separate_incomplete_counts_and_coverage(self):
        s = self.state()
        before = copy.deepcopy(s)
        lines = header_lines(s)
        self.assertIn("11 detected / 32 possible", lines[1])
        self.assertIn("coverage 22%", lines[0][2])
        self.assertEqual(s, before)
        self.assertNotIn("54%", str(lines))

    def test_stopped_clock_does_not_show_live_owner(self):
        s = self.state()
        s["clock_state"] = "clock_stopped"
        self.assertEqual(header_lines(s)[0][1], "Clock stopped - not timed")

    def test_unknown_remains_unknown(self):
        s = self.state()
        s["team"] = None
        s["status"] = "unknown"
        self.assertEqual(header_lines(s)[0][1], "Control unresolved")

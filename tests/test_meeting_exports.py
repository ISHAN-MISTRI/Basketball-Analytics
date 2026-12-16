import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_meeting_packet import (
    ai_box_rows,
    video_context_at,
    add_reference_columns,
    player_summary_rows,
)


class MeetingExportTests(unittest.TestCase):
    def test_reference_columns_do_not_overwrite_or_fill_ai_fields(self):
        ai = ai_box_rows([self.player()], {"CAN:1": {"detected_attempts": 0}}, [])
        out = add_reference_columns(
            ai,
            {"CAN:1": {"PTS": 20}},
            [{"team": "CAN", "jersey": "1", "official_excerpt_PTS": 4}],
        )[0]
        self.assertIsNone(out["PTS"])
        self.assertEqual(out["reference_full_game_PTS"], 20)
        self.assertEqual(out["reference_excerpt_PTS"], 4)
        self.assertNotIn("reference_full_game_PTS", ai[0])

    def test_plain_player_summary_keeps_baskets_and_points_distinct(self):
        ai = ai_box_rows(
            [self.player()],
            {"CAN:1": {"PTS": 3, "FGM": 1, "FGA": 1, "3PM": 1, "detected_attempts": 1}},
            [],
        )
        row = player_summary_rows(ai, [{"id": "s1", "player_id": "CAN:1"}], [])[0]
        self.assertEqual(row["Points"], 3)
        self.assertEqual(row["Baskets made (FGM)"], 1)
        self.assertEqual(row["Shot event IDs"], "s1")
        self.assertIsNone(row["Deflections"])

    def test_video_clock_estimate_does_not_interpolate_score(self):
        rows = [
            dict(
                video_time_s=0,
                clock="10:00",
                period="1st",
                CAN=0,
                FRA=0,
                status="temporally_supported",
            ),
            dict(
                video_time_s=5,
                clock="9:55",
                period="1st",
                CAN=2,
                FRA=0,
                status="temporally_supported",
            ),
        ]
        row = video_context_at(rows, 2)
        self.assertEqual(row["video_game_clock"], "9:58")
        self.assertIsNone(row["CAN_score"])

    def test_missing_clock_bracket_stays_unknown(self):
        self.assertIsNone(video_context_at([], 2)["video_game_clock"])

    def test_stopped_video_clock_is_held_only_inside_bracket(self):
        rows = [
            dict(
                video_time_s=t,
                clock="9:00",
                period="1st",
                CAN=2,
                FRA=4,
                status="temporally_supported",
            )
            for t in [0, 5]
        ]
        self.assertEqual(video_context_at(rows, 2)["video_game_clock"], "9:00")
        self.assertIsNone(video_context_at(rows, 6)["video_game_clock"])

    def player(self):
        return dict(player_id="CAN:1", team="CAN", jersey="1", name="Example")

    def test_no_attributed_attempts_are_unknown_not_zero(self):
        row = ai_box_rows(
            [self.player()], {"CAN:1": {"PTS": 0, "detected_attempts": 0}}, []
        )[0]
        self.assertIsNone(row["PTS"])
        self.assertIsNone(row["FG%"])
        self.assertIsNone(row["AI_detected_dribbles"])

    def test_partial_counts_do_not_invent_other_stats(self):
        row = ai_box_rows(
            [self.player()],
            {"CAN:1": {"PTS": 2, "FGA": 1, "FGM": 1, "detected_attempts": 1}},
            [{"player_id": "CAN:1", "detected_dribbles": 3, "possible_dribbles": 2}],
        )[0]
        self.assertEqual(row["PTS"], 2)
        self.assertEqual(row["AI_detected_dribbles"], 3)
        for k in ["OREB", "DREB", "AST", "PF", "+/-", "EFF"]:
            self.assertIsNone(row[k])

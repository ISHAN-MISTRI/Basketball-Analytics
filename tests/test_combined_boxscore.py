import unittest
from basketball_ai.combined_boxscore import BOX_SCORE_METRICS, combined_boxscore_rows


class CombinedBoxScoreTests(unittest.TestCase):
    def fixture(self):
        roster = [dict(player_id="CAN:2", name="Player", team="CAN", jersey="2")]
        official = dict(
            kind="official_reference_transcription",
            scope="full_game",
            players={"CAN:2": dict.fromkeys(BOX_SCORE_METRICS, 0)},
        )
        official["players"]["CAN:2"].update(PTS=23, AST=7)
        control = dict(
            automatic=True,
            reads_official_statistics=False,
            reads_reviewed_identities=False,
            reads_reviewed_events=False,
            scope=dict(clip_start_s=0, clip_end_s=300),
            summary=dict(detected_dribbles=5),
            player_dribbles=[
                {
                    **roster[0],
                    "detected_dribbles": 3,
                    "possible_dribbles": 2,
                    "status": "partial_attributed_AI_estimates",
                }
            ],
        )
        return official, roster, control

    def test_one_row_has_all_fields_without_rescoping_full_game_counts(self):
        rows, manifest = combined_boxscore_rows(*self.fixture())
        self.assertEqual(
            (rows[0]["PTS"], rows[0]["AST"], rows[0]["DRIBBLES"]), (23, 7, 3)
        )
        self.assertEqual(rows[0]["box_score_scope"], "full_game")
        self.assertEqual(rows[0]["dribbles_scope"], "Video [0,300) seconds")
        self.assertFalse(rows[0]["dribbles_complete"])
        self.assertEqual(manifest["unattributed_clip_dribbles"], 2)

    def test_unknown_dribbles_are_not_filled_from_any_reference(self):
        official, roster, control = self.fixture()
        control["player_dribbles"][0]["detected_dribbles"] = None
        rows, manifest = combined_boxscore_rows(official, roster, control)
        self.assertIsNone(rows[0]["DRIBBLES"])
        self.assertEqual(manifest["unattributed_clip_dribbles"], 5)

    def test_scope_and_identity_mismatches_are_rejected(self):
        official, roster, control = self.fixture()
        official["scope"] = "clip"
        with self.assertRaises(ValueError):
            combined_boxscore_rows(official, roster, control)
        official, roster, control = self.fixture()
        control["player_dribbles"][0]["name"] = "Other player"
        with self.assertRaises(ValueError):
            combined_boxscore_rows(official, roster, control)

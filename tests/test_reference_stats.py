from copy import deepcopy
import unittest
from basketball_ai.reference_stats import additional_reference_rows, ADDITIONAL_METRICS


class ReferenceStatsTests(unittest.TestCase):
    def fixture(self):
        roster = [dict(player_id="CAN:2", name="Player", team="CAN", jersey="2")]
        stats = dict.fromkeys(ADDITIONAL_METRICS, 0)
        stats.update(OREB=2, DREB=3, REB=5, AST=4, TO=2, STL=1, BLK=1, PF=3)
        official = dict(
            kind="official_reference_transcription",
            scope="full_game",
            players={"CAN:2": stats},
        )
        provenance = dict(
            source_url="https://www.fiba.basketball/game#boxscore",
            team_rows={"CAN": dict(OREB=1, DREB=0, REB=1)},
        )
        return official, roster, provenance

    def test_actual_values_stay_full_game_and_team_rebounds_are_not_credited_to_players(
        self,
    ):
        players, teams, comparison = additional_reference_rows(*self.fixture())
        self.assertEqual(players[0]["REB"], 5)
        self.assertEqual(teams[0]["REB"], 5)
        self.assertEqual(teams[1]["REB"], 1)
        self.assertIsNone(teams[1]["AST"])
        self.assertIsNone(comparison[0]["AI_clip_AST"])
        self.assertEqual(comparison[0]["official_full_game_AST"], 4)
        self.assertEqual(players[0]["scope"], "full_game")
        self.assertIs(players[0]["automatic"], False)

    def test_missing_count_and_wrong_scope_do_not_become_zeros(self):
        official, roster, provenance = self.fixture()
        del official["players"]["CAN:2"]["AST"]
        with self.assertRaises(ValueError):
            additional_reference_rows(official, roster, provenance)
        official, roster, provenance = self.fixture()
        official["scope"] = "clip"
        with self.assertRaises(ValueError):
            additional_reference_rows(official, roster, provenance)

    def test_roster_and_rebound_consistency_are_required(self):
        official, roster, provenance = self.fixture()
        official["players"]["CAN:2"]["REB"] = 99
        with self.assertRaises(ValueError):
            additional_reference_rows(official, roster, provenance)
        official, roster, provenance = self.fixture()
        with self.assertRaises(ValueError):
            additional_reference_rows(official, roster + deepcopy(roster), provenance)

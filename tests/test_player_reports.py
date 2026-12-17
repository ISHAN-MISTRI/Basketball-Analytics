import unittest
from basketball_ai.player_reports import build_player_report, SECTIONS


class PlayerReportTests(unittest.TestCase):
    def test_six_sections_have_four_to_six_sentences_and_scopes_stay_separate(self):
        person = dict(player_id="CAN:2", team="CAN", jersey="2", name="Player")
        official = dict(
            PTS=20,
            FGM=8,
            FGA=12,
            **{"2PM": 6, "2PA": 8, "3PM": 2, "3PA": 4},
            FTM=2,
            FTA=3,
            AST=7,
            TO=1,
            REB=4,
            OREB=1,
            DREB=3,
            STL=2,
            BLK=0,
            PF=2,
            EFF=25,
            **{"+/-": 5},
        )
        events = [
            dict(
                id="inside",
                reference_id="ref",
                player_id="CAN:2",
                video_time_s=20,
                shot_value=2,
                made=True,
                game_clock_official="9:32",
            ),
            dict(
                id="outside",
                player_id="CAN:2",
                video_time_s=301,
                shot_value=3,
                made=True,
            ),
        ]
        result = build_player_report(
            person, official, events, dict(detected_dribbles=3), {"ref": "dunk"}
        )
        self.assertEqual(tuple(result["sections"]), SECTIONS)
        self.assertTrue(all(4 <= len(s) <= 6 for s in result["sections"].values()))
        self.assertEqual(result["evidence_ids"], ["inside"])
        text = " ".join(result["sections"]["Shooting"])
        self.assertIn("Official full game: 20 points", text)
        self.assertIn("In the reviewed clip, had 2 points", text)
        self.assertIn("pending", " ".join(result["sections"]["Overall rating"]))

    def test_unobserved_player_is_not_called_inactive_or_assigned_an_athletic_grade(
        self,
    ):
        person = dict(player_id="CAN:2", team="CAN", jersey="2", name="Player")
        official = dict.fromkeys(
            [
                "PTS",
                "FGM",
                "FGA",
                "2PM",
                "2PA",
                "3PM",
                "3PA",
                "FTM",
                "FTA",
                "AST",
                "TO",
                "REB",
                "OREB",
                "DREB",
                "STL",
                "BLK",
                "PF",
                "EFF",
                "+/-",
            ],
            0,
        )
        result = build_player_report(
            person, official, [], dict(detected_dribbles=None), {}
        )
        text = " ".join(
            sentence for section in result["sections"].values() for sentence in section
        )
        self.assertNotIn("did not play", text.lower())
        self.assertNotIn("NBA", text)
        self.assertIn("not available", text)
        self.assertIn("unverified", text)

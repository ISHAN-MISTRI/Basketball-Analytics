import unittest
from basketball_ai.game_ledger import aggregate_game


def roster():
    return [
        dict(player_id=f"{t}:{i}", team=t, jersey=str(i), name=f"{t} {i}")
        for t in ["A", "B"]
        for i in range(6)
    ]


def event(id, type, t=1, **kw):
    return dict(
        id=id,
        type=type,
        video_time_s=t,
        source="automatic_prediction",
        status="accepted",
        team="A",
        player_id="A:0",
        **kw,
    )


class LedgerTests(unittest.TestCase):
    def test_eff_requires_all_components_and_uses_missed_shots(self):
        from basketball_ai.stats import COUNT_KEYS

        es = [
            event("s1", "shot", shot_value=2, made=True),
            event("s2", "shot", shot_value=3, made=False),
            event("ft", "shot", shot_value=1, made=True),
        ]
        es += [event(k, k) for k in ["OREB", "AST", "STL", "BLK", "TO"]]
        row = aggregate_game(roster(), es, complete_metrics=COUNT_KEYS)["players"][0]
        self.assertEqual(row["EFF"], 5)
        self.assertEqual(row["FG%"], 50)
        self.assertEqual(row["FT%"], 100)

    def test_unknown_scoring_cannot_certify_zero_plus_minus(self):
        e = event("s1", "shot", shot_value=2, made=None)
        with self.assertRaises(ValueError):
            aggregate_game(roster(), [e], lineup_complete=True)

    def test_arithmetic_and_unknowns(self):
        r = aggregate_game(
            roster(),
            [
                event("s", "shot", shot_value=3, made=True),
                event("r", "OREB"),
                event("d", "DRIBBLE"),
            ],
        )["players"][0]
        self.assertEqual(r["PTS"], 3)
        self.assertEqual(r["3PM"], 1)
        self.assertEqual(r["REB"], 1)
        self.assertEqual(r["DRIBBLES"], 1)
        self.assertIsNone(r["PF"])
        self.assertIsNone(r["EFF"])
        self.assertIsNone(r["+/-"])

    def test_substitution_and_plus_minus(self):
        es = [
            dict(
                id=t,
                type="LINEUP",
                video_time_s=0,
                source="automatic_prediction",
                status="accepted",
                team=t,
                players=[f"{t}:{i}" for i in range(5)],
            )
            for t in ["A", "B"]
        ]
        es += [
            event("s", "shot", shot_value=2, made=True),
            dict(
                id="sub",
                type="SUB",
                video_time_s=2,
                source="automatic_prediction",
                status="accepted",
                team="A",
                player_in="A:5",
                player_out="A:0",
            ),
            event("s2", "shot", t=3, shot_value=3, made=True),
        ]
        rows = {
            r["player_id"]: r
            for r in aggregate_game(roster(), es, lineup_complete=True)["players"]
        }
        self.assertEqual(rows["A:0"]["+/-"], 2)
        self.assertEqual(rows["A:5"]["+/-"], 3)
        self.assertEqual(rows["B:0"]["+/-"], -5)

    def test_imported_data_cannot_enter_ai_ledger(self):
        e = event("s", "shot", shot_value=2, made=True)
        e["source"] = "official_reference"
        with self.assertRaises(ValueError):
            aggregate_game(roster(), [e])

    def test_missing_lineups_cannot_produce_plus_minus(self):
        with self.assertRaises(ValueError):
            aggregate_game(
                roster(),
                [event("s", "shot", shot_value=2, made=True)],
                lineup_complete=True,
            )

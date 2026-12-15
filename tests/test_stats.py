import unittest
from basketball_ai.stats import aggregate_events, compare_stats


def shot(id, t, pid, value, made, status="accepted"):
    return dict(
        id=id,
        video_time_s=t,
        player_id=pid,
        type="shot",
        shot_value=value,
        made=made,
        status=status,
    )


class EvidenceTests(unittest.TestCase):
    def test_miss_putback_free_throws_and_percentage(self):
        out = aggregate_events(
            [
                shot("a", 1, "FRA:1", 2, False),
                shot("b", 2, "FRA:2", 2, True),
                shot("c", 3, "FRA:2", 1, True),
                shot("d", 4, "FRA:2", 3, True),
            ]
        )
        row = out["players"]["FRA:2"]
        self.assertEqual((row["PTS"], row["FGM"], row["FGA"], row["FTM"]), (6, 2, 2, 1))
        self.assertEqual(row["3P%"], 100)
        self.assertIsNone(out["players"]["FRA:1"]["3P%"])

    def test_unknowns_pending_and_adjacent_interval_boundary(self):
        out = aggregate_events(
            [
                shot("a", 1, None, 2, True),
                shot("b", 2, "CAN:1", 2, None),
                shot("c", 3, "CAN:1", 2, True, "pending"),
                shot("d", 4, "CAN:1", 2, True),
            ],
            0,
            4,
        )
        self.assertEqual(out["accepted_event_count"], 0)
        self.assertEqual(set(out["unresolved_event_ids"]), {"a", "b", "c"})
        self.assertEqual(out["players"], {})

    def test_duplicate_event_is_rejected(self):
        e = shot("same", 1, "FRA:1", 2, True)
        with self.assertRaises(ValueError):
            aggregate_events([e, e])

    def test_full_game_cannot_be_compared_with_excerpt(self):
        with self.assertRaises(ValueError):
            compare_stats({}, {}, "excerpt", "full_game")

    def test_missing_prediction_is_not_a_zero_or_match(self):
        rows = compare_stats({}, {"CAN:1": {"PTS": 10}}, "full_game", "full_game")
        row = next(r for r in rows if r["metric"] == "PTS")
        self.assertIsNone(row["ai"])
        self.assertIsNone(row["difference"])


if __name__ == "__main__":
    unittest.main()

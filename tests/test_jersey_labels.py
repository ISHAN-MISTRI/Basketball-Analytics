import unittest
from basketball_ai.jersey_labels import label_intervals


class JerseyLabelTests(unittest.TestCase):
    def test_repeated_wide_digit_with_existing_review_context_is_display_only(self):
        rows = [
            dict(
                t=t,
                track_id="S1-T1",
                player_id="CAN:2",
                confidence=0.99,
                number_box=[0, 0, 28, 30],
                existing_reviewed_identity_context=True,
            )
            for t in [1, 1.34, 1.67]
        ]
        self.assertTrue(label_intervals(rows))

    def test_wide_crop_read_as_one_digit_abstains(self):
        rows = [
            dict(
                t=t,
                track_id="S1-T1",
                player_id="FRA:2",
                confidence=0.99,
                number_box=[0, 0, 28, 30],
            )
            for t in [1, 1.34, 1.67]
        ]
        self.assertEqual(label_intervals(rows), [])

    def test_partial_digit_of_repeated_long_number_is_not_a_new_identity(self):
        rows = [
            dict(t=t, track_id="S1-T1", player_id="FRA:2", confidence=0.99)
            for t in [1, 1.34, 1.67]
        ]
        rows += [
            dict(t=t, track_id="S1-T1", player_id="FRA:24", confidence=0.95)
            for t in [5, 5.4]
        ]
        self.assertFalse(any(r["player_id"] == "FRA:2" for r in label_intervals(rows)))

    def rows(self):
        return [
            dict(t=t, track_id="S1-T1", player_id="FRA:14", confidence=0.95)
            for t in [1, 1.34, 1.67]
        ]

    def test_repeated_readings_bound_display_to_evidence(self):
        rows = label_intervals(self.rows())
        self.assertTrue(rows)
        self.assertGreaterEqual(rows[0]["start_s"], 1)
        self.assertLessEqual(rows[-1]["end_s"], 1.68)

    def test_same_frame_augmentations_are_not_independent(self):
        self.assertEqual(label_intervals([self.rows()[0]] * 5), [])

    def test_conflicting_number_abstains(self):
        rows = self.rows() + [
            dict(t=1.5, track_id="S1-T1", player_id="FRA:24", confidence=0.95)
        ]
        self.assertEqual(label_intervals(rows), [])

    def test_different_tracks_cannot_share_votes(self):
        rows = self.rows()
        for i, r in enumerate(rows):
            r["track_id"] = str(i)
        self.assertEqual(label_intervals(rows), [])

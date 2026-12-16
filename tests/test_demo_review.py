import unittest
from basketball_ai.demo_review import calculate_review


class ReviewTests(unittest.TestCase):
    def roster(self):
        return [dict(player_id="CAN:1", team="CAN", jersey="1", name="Example")]

    def test_review_is_not_written_as_ai_output(self):
        p = {
            "reviewer": "Tester",
            "events": [
                dict(
                    id="r1",
                    type="shot",
                    video_time_s=10,
                    team="CAN",
                    player_id="CAN:1",
                    made=True,
                    shot_value=3,
                    source="automatic_prediction",
                )
            ],
        }
        r = calculate_review(self.roster(), p)
        self.assertEqual(r["players"][0]["PTS"], 3)
        self.assertEqual(r["source"], "human_review")
        self.assertFalse(r["automatic_model_outputs_modified"])

    def test_out_of_clip_or_missing_reviewer_rejected(self):
        with self.assertRaises(ValueError):
            calculate_review(self.roster(), {"events": []})
        with self.assertRaises(ValueError):
            calculate_review(
                self.roster(),
                {
                    "reviewer": "T",
                    "events": [dict(id="x", type="PF", video_time_s=300)],
                },
            )

    def test_unresolved_player_or_shot_outcome_not_certified(self):
        event = dict(
            id="x",
            type="shot",
            video_time_s=20,
            shot_value=2,
            made=True,
            player_id=None,
        )
        for patch in [{}, {"player_id": "CAN:1", "made": None}]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                calculate_review(
                    self.roster(),
                    {
                        "reviewer": "T",
                        "events": [{**event, **patch}],
                        "all_metrics_reviewed": True,
                    },
                )

    def test_notes_retained_and_invalid_requests_rejected(self):
        notes = {"CAN:1": {"Shooting": "Evidence event r1."}}
        result = calculate_review(
            self.roster(), {"reviewer": "T", "events": [], "notes": notes}
        )
        self.assertEqual(result["notes"], notes)
        for request in [
            [],
            {"reviewer": "T", "notes": []},
            {"reviewer": "T", "events": [None]},
        ]:
            with self.subTest(request=request), self.assertRaises(ValueError):
                calculate_review(self.roster(), request)

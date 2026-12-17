import unittest
from basketball_ai.shot_episodes import split_releases


class EpisodeTests(unittest.TestCase):
    def example(self, rim=True):
        cues = [
            dict(type="wrist_ball_release", t=t, confidence=0.95)
            for t in [1, 1.16, 2.3, 2.46]
        ]
        if rim:
            cues += [dict(type="ball_rim_approach", t=1.7, confidence=0.8)]
        return {"episodes": [dict(id="attempt", start_s=1.1, end_s=3, cues=cues)]}

    def test_putback_keeps_two_distinct_release_groups(self):
        original = self.example()
        result = split_releases(original)
        self.assertEqual(len(result["episodes"]), 2)
        self.assertEqual(len(original["episodes"]), 1)
        self.assertGreater(result["episodes"][1]["minimum_rim_time_s"], 2.3)

    def test_multiple_raised_wrists_without_intervening_rim_not_split(self):
        self.assertEqual(len(split_releases(self.example(False))["episodes"]), 1)

    def test_brief_dead_ball_actions_are_not_putback_attempts(self):
        board = [
            dict(video_time_s=t, clock=clock, status="temporally_supported")
            for t, clock in [(1, "7:11"), (3, "7:10")]
        ]
        self.assertEqual(len(split_releases(self.example(), board)["episodes"]), 1)

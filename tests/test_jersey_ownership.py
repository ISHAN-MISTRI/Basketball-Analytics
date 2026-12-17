import unittest
from basketball_ai.jersey_ownership import number_owner, clear_torso_separation


class NumberOwnershipTests(unittest.TestCase):
    def person(self, tid, left, right):
        kp = [[0, 0, 0] for _ in range(17)]
        for j, p in [
            (5, [left, 40, 1]),
            (6, [right, 40, 1]),
            (11, [left, 120, 1]),
            (12, [right, 120, 1]),
        ]:
            kp[j] = p
        return dict(track_id=tid, box=[0, 0, 200, 200], source="detected", keypoints=kp)

    def test_pose_separates_overlapping_loose_player_boxes(self):
        frame = dict(
            mode="wide", players=[self.person("A", 10, 70), self.person("B", 90, 150)]
        )
        self.assertEqual(number_owner(frame, [20, 60, 50, 95])["track_id"], "A")

    def test_two_matching_pose_torsos_remain_ambiguous(self):
        frame = dict(
            mode="wide", players=[self.person("A", 10, 70), self.person("B", 20, 80)]
        )
        self.assertIsNone(number_owner(frame, [30, 60, 50, 95]))

    def test_separate_torsos_do_not_fail_for_crossed_loose_boxes(self):
        self.assertTrue(
            clear_torso_separation(self.person("A", 10, 70), self.person("B", 90, 150))
        )
        self.assertFalse(
            clear_torso_separation(self.person("A", 10, 70), self.person("B", 20, 80))
        )

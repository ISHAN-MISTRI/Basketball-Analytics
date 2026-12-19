import unittest
from jersey_identity import reviewed_identity,resolve_duplicate_identities,excluded_track

class JerseyIdentityTests(unittest.TestCase):
    def setUp(self):
        self.rows=[{'track':7,'player_id':'SLO:22','start_s':76,'end_s':80,'review_status':'approved'}, {'track':7,'player_id':'SLO:1','start_s':87,'end_s':100,'review_status':'approved'}]

    def test_reused_track_does_not_keep_previous_player(self):
        self.assertEqual(reviewed_identity(7,79,self.rows)['player_id'],'SLO:22')
        self.assertIsNone(reviewed_identity(7,83,self.rows))
        self.assertEqual(reviewed_identity(7,90,self.rows)['player_id'],'SLO:1')
        self.assertIsNone(reviewed_identity(7,101,self.rows))

    def test_conflicting_overlapping_reviews_withheld(self):
        conflict={'track':7,'player_id':'SLO:5','start_s':78,'end_s':79,'review_status':'approved'}
        self.assertIsNone(reviewed_identity(7,78.5,self.rows+[conflict]))

    def test_pending_review_is_not_a_name(self):
        self.assertIsNone(reviewed_identity(7,79,[{**self.rows[0],'review_status':'proposed'}]))

    def test_one_person_is_not_named_on_two_boxes(self):
        a={'player_id':'SLO:22'};b={'player_id':'SRB:22'}
        result=resolve_duplicate_identities({1:a,2:a,3:b})
        self.assertIsNone(result[1]);self.assertIsNone(result[2]);self.assertEqual(result[3],b)

    def test_staff_exclusion_does_not_remove_earlier_player_on_same_id(self):
        rows=[{'track':0,'start_s':80.85,'end_s':81}]
        self.assertFalse(excluded_track(0,76,rows));self.assertTrue(excluded_track(0,80.9,rows))

if __name__=='__main__':unittest.main()

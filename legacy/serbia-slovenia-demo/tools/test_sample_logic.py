import unittest
from sample_logic import count_shots,identity_at

class ReviewLogicTests(unittest.TestCase):
    def event(self,**changes):
        return dict({'id':'shot1','player_id':'SRB:7','time_s':83,'shot_value':2,'outcome':'made','review_status':'approved'},**changes)
    def test_replay_duplicate_does_not_inflate_score(self):
        event=self.event()
        result=count_shots([event,event])['SRB:7']
        self.assertEqual((result['fga'],result['fgm'],result['points']),(1,1,2))
    def test_pending_and_future_events_do_not_count(self):
        self.assertEqual(count_shots([self.event()],until=82),{})
        self.assertEqual(count_shots([self.event(review_status='pending')]),{})
    def test_miss_then_putback_are_two_attempts(self):
        miss=self.event(outcome='missed')
        make=self.event(id='shot2',time_s=86)
        self.assertEqual(count_shots([miss,make])['SRB:7']['fga'],2)
        self.assertEqual(count_shots([miss,make])['SRB:7']['fgm'],1)
    def test_three_point_totals_and_unknown_outcome(self):
        self.assertEqual(count_shots([self.event(shot_value=3)])['SRB:7']['three_pm'],1)
        with self.assertRaises(ValueError):count_shots([self.event(outcome=None)])
    def test_conflicting_track_identity_is_withheld(self):
        a={'track':1,'start_s':0,'end_s':10,'player_id':'SRB:7','review_status':'approved'}
        b=dict(a,player_id='SLO:7')
        self.assertIsNone(identity_at(1,5,[a,b]))
        self.assertIsNone(identity_at(1,11,[a]))

if __name__=='__main__':unittest.main()

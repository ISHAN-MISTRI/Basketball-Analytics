import unittest
import numpy as np
from court_geometry import project,court_position,LANDMARKS,interpolate_calibration

class CourtGeometryTests(unittest.TestCase):
    def test_projective_roundtrip(self):
        h=np.array([[.02,.003,-5],[-.001,.03,-8],[.0001,.0003,1.]])
        points=np.array([[100,200],[900,450],[1700,800]],float)
        np.testing.assert_allclose(project(project(points,h),np.linalg.inv(h)),points,atol=1e-8)

    def test_outside_positions_withheld_without_clamping(self):
        self.assertIsNone(court_position([-1,7],np.eye(3)))
        self.assertIsNone(court_position([14,16],np.eye(3)))
        self.assertEqual(court_position([28,15],np.eye(3)),[28.,15.])

    def test_halves_share_consistent_axes(self):
        self.assertEqual(LANDMARKS['left_lane_base_far'],[0,5.05])
        self.assertEqual(LANDMARKS['right_lane_base_far'],[28,5.05])
        self.assertEqual(LANDMARKS['mid_near'],[14,15])

    def test_interpolation_does_not_cross_cuts_or_fill_missing_calibration(self):
        a={'t':1,'scene':0,'homography':np.eye(3).tolist()}
        b={'t':2,'scene':1,'homography':(np.eye(3)*2).tolist()}
        self.assertIs(interpolate_calibration(a,b,1.5),a)
        missing={**a,'homography':None}
        self.assertIs(interpolate_calibration(missing,b,1.5),missing)

if __name__=='__main__':unittest.main()

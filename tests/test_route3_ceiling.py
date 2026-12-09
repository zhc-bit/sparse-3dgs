import unittest

import numpy as np

from experiments import route3_ceiling as c


class GeometricCeilingTest(unittest.TestCase):
    def test_analytic_lateral_projection_crop_and_invalid_pose(self):
        uv=np.array([[125.,125.],[5.,125.],[80.,100.]])
        b=dict(uv=uv,candidates_m=np.array([[1.,2.],[1.,2.],[1.,1.]]),
               primary=np.ones(3,bool),strict=np.ones(3,bool),no_conflict=np.ones(3,bool),photometric=np.ones(3,bool))
        k=np.array([[100.,0,125],[0,100.,125],[0,0,1.]])
        poses=np.tile(np.eye(4),(4,1,1));poses[:,0,3]=[-.1,-.2,0,0];poses[2]=np.nan
        full,crop,_=c.project_unit(b,k,poses)
        np.testing.assert_allclose(full[0],[5.,10.,np.nan,0.],equal_nan=True)
        self.assertTrue(np.isnan(crop[1,:2]).all())
        self.assertEqual(c.second_valid(crop)[0],5.)
        eps=np.array([2.,2.,np.nan,2.])
        # Matches the original 49 projections, including frame clipping.
        image=np.zeros((256,256,3),np.uint8)
        archived=c.v.predictions(b|{"original_input_state":np.ones((3,2,2),np.int8)},c.v.patch.gray(image),
                                 k,[image]*4,poses,np.array([0.,0.,np.nan,0.]))
        summary=c.summarize_pose(b,k,poses,eps,archived)
        self.assertEqual(summary["groups"]["strict"]["raw_4px_no_crop"],2)
        self.assertEqual(summary["groups"]["strict"]["official_two_resolved"],1)
        self.assertEqual(summary["audit"]["nonfinite_comparisons_passing"],0)
        self.assertEqual(summary["groups"]["strict_equal"]["second_gap_no_crop"]["p0_p50_p90_p99_max"][-1],0)


if __name__=="__main__":
    unittest.main()

import unittest

import numpy as np

from experiments import frontface_sweep as sweep, mesh_hit_layers as layers


class WholeImageWinding(unittest.TestCase):
    def test_single_camera_plane_filter_matches_each_oblique_ray(self):
        origin=np.array([20.,-5.,2.])
        a=np.array([[-4.,-3.,3.],[4.,-3.,5.],[0.,6.,7.]])+origin
        b=a[[0,2,1]]+[0.,0.,7.]
        vertices=np.concatenate([a,b,origin[None,:]+np.array([[1.,1.,0.],[0.,0.,0.],[-1.,-1.,0.]])])
        faces=np.arange(9).reshape(3,3)
        rays=np.array([[0.,0.,1.],[.08,.1,1.],[-.5,-.2,1.],[4.,5.,1.]])
        front=sweep.front_faces(vertices,faces,origin)
        self.assertEqual(front.tolist(),[False,True,False])
        rr,z,tid=layers.all_numpy_intersections(vertices,faces,origin,rays)
        triangles=vertices[faces[tid]]
        normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
        np.testing.assert_array_equal(front[tid],np.einsum("ij,ij->i",normals,rays[rr])<0)
        only,zo,_=layers.all_numpy_intersections(vertices,faces[front],origin,rays)
        np.testing.assert_array_equal(rr[front[tid]],only)
        np.testing.assert_allclose(z[front[tid]],zo)

    def test_metric_denominators_and_no_hit(self):
        gt=np.array([600.,600.,600.,600.,600.,600.,np.nan])
        raw=np.array([400.,590.,600.,405.,np.nan,605.,400.])
        front=np.array([601.,640.,600.,np.nan,np.nan,np.nan,601.])
        s=sweep.compare(gt,raw,front,np.ones(7,bool))
        self.assertEqual([s[k] for k in ("gt_valid","original_hit","front_hit","neither","paired","original_only_no_front")],
                         [6,5,3,1,3,2])
        self.assertEqual([s[k] for k in ("changed_better","changed_worse","original_bad_recovered_within20",
                          "original_good_worsened_beyond20","original_bad_lost","original_good_lost")],[1]*6)
        self.assertAlmostEqual(s["paired_delta_front_minus_original_mm"],(-199.+30.)/3)
        self.assertAlmostEqual(s["coverage_loss_fraction_of_valid"],2/6)

    def test_replay_requires_depth_and_identical_support(self):
        a=np.array([np.nan,550.,400.])
        self.assertTrue(sweep.differences(a,a)["passed"])
        self.assertFalse(sweep.differences(a,np.array([np.nan,550.015,400.]))["passed"])
        self.assertFalse(sweep.differences(a,np.array([220.,550.,400.]))["passed"])


if __name__=="__main__":
    unittest.main()

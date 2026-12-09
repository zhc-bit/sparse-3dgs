import unittest
import numpy as np
from experiments import camera_geometry_v2 as g


class TwoCameraTransfer(unittest.TestCase):
    def setUp(self):
        self.k=np.array([[100.,0.,127.5],[0.,100.,127.5],[0.,0.,1.]])
        self.pose=np.eye(4)
        self.chart=np.eye(4)
        a=.002
        self.chart[:3,:3]=[[np.cos(a),0.,np.sin(a)],[0.,1.,0.],[-np.sin(a),0.,np.cos(a)]]
        self.chart[:3,3]=[-.008, .002, .0002]
        uv=np.array([[[120.,115.,1.],[127.,124.,1.],[288.,190.,1.]]])
        world=uv@np.linalg.inv(self.k).T*.90
        self.pts=(world*13).astype(np.float32)
        self.z=(g.in_frame(world,self.chart)[...,2]*13).astype(np.float32)
        self.meta=dict(world_to_camera_m=self.pose,K_depth=self.k)
        self.proof=dict(mast3r_json_w2c_m=self.pose,p3d_w2c_m=self.chart,dataset_w2c_m=self.pose,
                        shape=[1,3],p3d_ndc_K=np.diag([3.,3.,1.,1.]))

    def test_distinct_poses_and_lookup_after_reprojection(self):
        field=np.full((256,256),.65,np.float32)
        field[:,120]=.63
        q,z,accepted,note=g.transfer(self.pts,self.z,13.,field,self.meta,self.pose,self.proof)
        self.assertEqual(accepted.tolist(),[[True,True,False]])
        np.testing.assert_array_equal(q[0,2],self.pts[0,2])
        new=g.in_frame(q/13.,self.pose)
        pixels=np.floor(g.project(new,self.k)+.5).astype(int)[accepted]
        np.testing.assert_allclose(new[...,2][accepted],field[pixels[:,1],pixels[:,0]],atol=2e-7)
        np.testing.assert_allclose(z/13.,g.in_frame(q/13.,self.chart)[...,2],atol=2e-7)
        self.assertGreater(note["max_calibrated_lookup_drift_px"],.03)
        self.assertLess(note["max_roundtrip_mm"],.002)
        self.assertLess(note["max_native_ray_drift_px"],.01)
        with self.assertRaisesRegex(ValueError,"Metric chart depth"):
            g.compare_depths(self.pts/13.,self.z/13.,self.pose)

    def test_wrong_dataset_and_changed_native_depth_fail(self):
        other=self.pose.copy()
        other[0,3]=.001
        field=np.ones((256,256))
        with self.assertRaisesRegex(ValueError,"Wrong chart"):
            g.transfer(self.pts,self.z,13.,field,self.meta,other,self.proof)
        with self.assertRaisesRegex(ValueError,"certified native camera"):
            g.transfer(self.pts,self.z+.01,13.,field,self.meta,self.pose,self.proof)


if __name__=="__main__":
    unittest.main()

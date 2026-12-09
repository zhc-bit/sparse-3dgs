import unittest
import numpy as np
from experiments.mesh_frame_probe import physical_camera,raw_rays,triangle_first_hits,projected_centres


class CalibratedIntersections(unittest.TestCase):
    def test_raw_projection_with_millimetre_center_and_nonidentity_rotation(self):
        k=np.array([[950.,0.,841.],[0.,978.,584.],[0.,0.,1.]])
        angle=.3
        r=np.array([[np.cos(angle),0,np.sin(angle)],[0.,1.,0.],[-np.sin(angle),0,np.cos(angle)]])
        c=np.array([32.,-51.,-685.])
        source=-7.3*k@np.column_stack([r,-r@c])
        p,cam=physical_camera(source)
        np.testing.assert_allclose(cam,c,atol=1e-10)
        uv=np.array([[0,0],[44,229],[127,127],[255,255]])
        rays=raw_rays(p,uv)
        np.testing.assert_allclose((rays@r.T)[:,2],1.,atol=1.e-12)
        world=(cam+rays*np.array([490.,548.,655.,732.])[:,None])/1000.
        self.assertLess(projected_centres(p,uv,world)["p0_1_50_95_99_999_100"][-1],1e-9)
        self.assertGreater(np.max(np.abs(raw_rays(p,uv,True)-rays)),1.e-5)

    def test_nearest_front_or_back_facing_triangle_and_miss(self):
        vertices=np.array([[-3,-2,4],[3,-2,4],[0,3,4],[-3,-2,7],[0,3,7],[3,-2,7]],float)
        faces=np.array([[3,4,5],[0,1,2]])
        rays=np.array([[0.,0.,1.],[.2,0,1],[4,0,1],[0,0,-1.]])
        got=triangle_first_hits(vertices,faces,np.zeros(3),rays)
        np.testing.assert_allclose(got[:2],[4.,4.])
        self.assertTrue(np.isnan(got[2:]).all())
        np.testing.assert_allclose(triangle_first_hits(vertices,faces[:,::-1],np.zeros(3),rays),got,equal_nan=True)


if __name__=="__main__":
    unittest.main()

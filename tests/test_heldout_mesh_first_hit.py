from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from experiments import heldout_mesh_first_hit as held
from experiments import real_anchor_surface as surface


class HeldoutMesh(unittest.TestCase):
    def test_camera_projection_and_near_plane(self):
        import torch
        x=torch.tensor([[0.,0.,1.],[1.,0.,-1.],[0.,1.,1.],[2.,0.,-1.]],dtype=torch.float64)
        faces=torch.tensor([[0,1,2],[0,1,3],[1,3,1]])
        clipped,keep=held.clip_camera_plane(x,faces,near=.125)
        self.assertEqual(keep.shape,(3,3))
        self.assertTrue(torch.all(clipped[keep][:,:,2]>=.125))
        k=torch.tensor([[128.,0.,127.5],[0.,128.,127.5],[0.,0.,1.]],dtype=x.dtype)
        v=held.raster_projection(torch.tensor([[0.,0.,1.],[.5,-.5,2.]],dtype=x.dtype),k)
        np.testing.assert_allclose(v.numpy(),[[0,0,1.],[-.25,.25,2.]])

    def test_tiny_region_and_pooled_coverage(self):
        x=np.ones((256,256),np.float32)
        gpu=x.copy();gpu[1,1]=np.nan
        foot=np.zeros_like(x,bool);foot[1,1]=True
        self.assertTrue(held.compare(x,gpu)["grid_pass"])
        self.assertFalse(held.compare(x,gpu,foot)["footprint_pass"])
        y=x.copy();y[1,1]=1.1
        gt=x.astype(float)*1000.;gt[1,1]=1100.
        rows=[]
        for c in held.HELD:
            xx=x.copy()
            if c==27: xx[1,1]=np.nan
            row=dict(all=held.scored(gt,xx,y,np.isfinite(gt)),footprint=held.scored(gt,xx,y,foot),
                     full_grid_lost=0,full_grid_gained=int(c==27),gpu_check=dict(accepted=False))
            rows.append(dict(view=c,arms={a:row for a in held.ARMS}))
        pool=held.aggregate(rows)["anchor_gaussian"]
        self.assertEqual((pool["footprint"]["rescued_20"],pool["footprint"]["gained"]),(3,1))
        self.assertAlmostEqual(pool["footprint"]["delta_paired_mae_mm"],-100.,places=3)

    def test_full_cast_cache_and_hash_rejection(self):
        import open3d as o3d
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            d=Path(tmp);p=d/"mesh.ply"
            vertices=np.array([[-1,-1,1],[1,-1,1],[0,1,1]],float)
            mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),
                                           o3d.utility.Vector3iVector([[0,1,2]]))
            self.assertTrue(o3d.io.write_triangle_mesh(str(p),mesh))
            k=np.array([[128.,0.,127.5],[0.,128.,127.5],[0.,0.,1.]])
            h=surface.sha(p);cam=dict(K=k,w2c=np.eye(4))
            with patch.object(held,"gpu_render",side_effect=RuntimeError("synthetic missing GPU")):
                maps,rec=held.first_layer(d,p,h,cam,{"mesh":h},2,False)
                again,note=held.first_layer(d,p,h,cam,{"mesh":h},2,False)
            self.assertAlmostEqual(float(maps["depth_m"][128,128]),1.,places=6)
            self.assertEqual(int(again["face_id"][128,128]),0)
            self.assertEqual(note["budget"],256**2)
            self.assertEqual(rec["gpu"]["status"],"failed")
            with (d/"depths"/(h+".npz")).open("ab") as f:
                f.write(b"changed")
            with self.assertRaises(ValueError):
                held.first_layer(d,p,h,cam,{"mesh":h},2,False)


if __name__=="__main__":
    unittest.main()

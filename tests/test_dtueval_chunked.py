import argparse
import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

from experiments.dtueval_chunked import block_neighbors, fingerprint


def fixture(out):
    """Tiny synthetic mesh in metres and a DTU-format reference in millimetres."""
    import open3d as o3d
    from scipy.io import savemat
    out.mkdir(parents=True,exist_ok=True)
    mesh=o3d.geometry.TriangleMesh()
    # The touching triangles share edges; the separate vertex is duplicated deliberately.
    v=np.array([[-3.,-3.,100.], [3.,-3.,100.2], [3.,3.,100.4], [-3.,3.,100.12], [3.,3.,100.4]])
    mesh.vertices=o3d.utility.Vector3dVector(v/1000.)
    mesh.triangles=o3d.utility.Vector3iVector([[0,1,2],[0,2,3],[2,4,2]])
    if not o3d.io.write_triangle_mesh(str(out/"mesh.ply"),mesh):
        raise ValueError("Failed to write mesh fixture")
    data=out/"dataset"; (data/"Points/stl").mkdir(parents=True,exist_ok=True)
    (data/"ObsMask").mkdir(parents=True,exist_ok=True)
    y,x=np.meshgrid(np.linspace(-3,3,23),np.linspace(-3,3,23))
    pts=np.c_[x.ravel(),y.ravel(),(100.1+.05*np.sin(x)+.02*y).ravel()]
    pts=np.vstack([pts,[0,0,135],[0,0,85]])
    pc=o3d.geometry.PointCloud()
    pc.points=o3d.utility.Vector3dVector(pts)
    if not o3d.io.write_point_cloud(str(data/"Points/stl/stl055_total.ply"),pc):
        raise ValueError("Failed to write reference point fixture")
    mat=np.ones((19,19,11),np.uint8);mat[:6]=0
    savemat(data/"ObsMask/ObsMask55_10.mat",dict(ObsMask=mat,BB=np.array([[-9,-9,95],[9,9,105.]]),Res=np.array([[1.]])))
    savemat(data/"ObsMask/Plane55.mat",dict(P=np.array([[0.,0.,1.,-90.]])))


@unittest.skipUnless(importlib.util.find_spec("sklearn"),"scikit-learn required")
class DTUNeighborTests(unittest.TestCase):
    def test_identical_global_mask_across_chunks_and_duplicates(self):
        from sklearn.neighbors import NearestNeighbors
        source=np.vstack([np.random.default_rng(5).normal(0,.17,(91,3)),
                          [[0,0,0],[.2,0,0],[.4,0,0],[.2,0,0],[.20000000001,0,0]]])
        def suppress(rows):
            mask=np.ones(len(source),bool)
            for i,near in enumerate(rows):
                if mask[i]:
                    mask[near]=False
                    mask[i]=True
            return mask
        for seed in (0,23,71):
            d=np.random.default_rng(seed).permutation(source)
            nn=NearestNeighbors(radius=.2,algorithm="kd_tree",n_jobs=1).fit(d)
            expected=suppress(nn.radius_neighbors(d,radius=.2,return_distance=False))
            for chunk in (1,3,7,32,127):
                for live in (False,True):
                    totals={}
                    it=block_neighbors(nn,d,NearestNeighbors.radius_neighbors,.2,chunk,live,totals)
                    got=suppress(it)
                    self.assertEqual(fingerprint(d[expected]),fingerprint(d[got]))
                    self.assertEqual(totals["total"],len(d))
                    if live and chunk==1:
                        self.assertEqual(totals["queried"],int(expected.sum()))


if __name__=="__main__":
    if "--fixture" in sys.argv:
        p=argparse.ArgumentParser()
        p.add_argument("--fixture",required=True,type=Path)
        fixture(p.parse_args().fixture)
    else:
        unittest.main()


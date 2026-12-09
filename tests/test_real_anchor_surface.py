import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import real_anchor_surface as repair


def fixture(root):
    import open3d as o3d
    d=root/"inputs/scan24"; d.mkdir(parents=True)
    vertices=np.array([[-.4,-.4,1.],[.4,-.4,1.],[0,.4,1.],[-5.,-5.,1.6],[0.,5.,1.6],[5.,-5.,1.6]])
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector([[0,1,2],[3,4,5]]))
    path=d/"source.ply";assert o3d.io.write_triangle_mesh(str(path),mesh)
    k=np.array([[128.,0.,127.5],[0.,128.,127.5],[0.,0.,1.]])
    xyz=np.array([[-.03,0.,1.6],[.03,0.,1.6]])
    dirs=np.indices((256,256))[::-1].reshape(2,-1).T
    centres={22:-.04,25:0.,28:.04}
    def pixel(cid):
        x=xyz-[centres[cid],0,0];p=x@k.T
        return p[:,:2]/p[:,2,None]
    views={};files={}
    for cid in repair.VIEWS:
        w2c=np.eye(4);w2c[0,3]=-centres[cid]
        others=[v for v in repair.VIEWS if v!=cid]
        data=dict(K=k,w2c=w2c,median_m=np.full((256,256),1.6),
            alpha=np.ones((256,256)),mapped_valid=np.ones((256,256),bool),
            anchor_z_m=xyz[:,2],anchor_xyz_world_m=xyz,anchor_uv=pixel(cid),
            anchor_sides=np.ones((2,2),bool),side_ids=np.array(others),
            anchor_side_uv=np.stack([pixel(v) for v in others],axis=1))
        data["raster_rays"]=repair.raw_rays(data,dirs).reshape(256,256,6)
        f=d/f"view{cid}.npz";np.savez_compressed(f,**data)
        views[cid]=data;files[str(cid)]=dict(file=f.name,sha256=repair.sha(f))
    repair.put(d/"inputs.json",dict(mesh=str(path),mesh_sha256=repair.sha(path),views=files))
    return path,views


class RealRayRepair(unittest.TestCase):
    def test_two_cameras_one_track_is_not_independent_and_veto_wins(self):
        two=np.array([3,3,3,3,1],np.uint8)
        zero=np.zeros(5,bool);a_protect=np.array([False,False,True,False,False])
        g_protect=np.array([False,False,False,True,False])
        m,_=repair.decisions(~zero,zero,two,g_protect,two,np.array([2,1,2,2,2]),a_protect)
        np.testing.assert_equal(m["anchor_gaussian"],[True,False,False,False,False])
        np.testing.assert_equal(m["gaussian"],[True,True,True,False,False])

    def test_lost_ray_stays_in_coverage_and_edge_harm(self):
        g=np.full(4,600.)
        r=repair.paired_rays(g,np.array([400.,600.,600.,np.nan]),np.array([600.,np.nan,650.,600.]),g>0)
        self.assertEqual((r["paired"],r["lost"],r["gained"],r["rescued_20"],r["new_severe_20"],r["lost_previously_within20"]),(2,1,1,1,1,1))

    def test_actual_triangles_sealed_without_truth_and_paired_anchor_endpoints(self):
        try:
            import open3d
        except ImportError:
            self.skipTest("Open3D required for actual PLY integration")
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root=Path(tmp);path,views=fixture(root)
            out=root/"metrics";rec=repair.freeze(root,out,24,2)
            self.assertEqual([rec["arms"][k]["removed"] for k in repair.ARMS],[0,1,1,1])
            frozen=out/"scan24";vox=repair.verify_seal(frozen)
            self.assertEqual(rec,vox)
            with np.load(frozen/"votes.npz") as evidence:
                self.assertEqual(evidence["distinct_track_count"].tolist(),[2,0])
            _,scene=repair.mesh_scene(frozen/"anchor_gaussian/mesh.ply",2)
            depth=repair.cast(scene,repair.raw_rays(views[25],views[25]["anchor_uv"]),2)[0]
            np.testing.assert_allclose(depth,1.6,atol=1e-5)
            self.assertEqual(rec["mesh"],repair.sha(path))


if __name__=="__main__":
    unittest.main()

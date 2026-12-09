from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import real_anchor_corridor as corridor
from experiments import real_anchor_surface as strict


def fixture(root, rear=1.06, track_count=2, protected=False):
    import open3d as o3d
    d=root/"inputs/scan24";d.mkdir(parents=True)
    vertices=np.array([[-.0025,-.0025,1.],[.0025,-.0025,1.],[.0025,.0025,1.],[-.0025,.0025,1.],
                       [-4.,-4.,rear],[4.,-4.,rear],[0.,4.,rear]])
    if rear<0:
        vertices[4:,0]+=20.;vertices[4:,2]=1.06
    faces=np.array([[0,1,2],[0,2,3],[4,6,5]])
    m=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    path=d/"source.ply";assert o3d.io.write_triangle_mesh(str(path),m)
    xyz=np.array([[-.0015,.0003,1.06],[.0015,-.0003,1.06]])[:track_count]
    centers={22:-.004,25:0.,28:.004}
    k=np.array([[800.,0.,127.5],[0.,800.,127.5],[0.,0.,1.]])
    uv=np.indices((256,256))[::-1].reshape(2,-1).T
    def project(cid):
        p=(xyz-np.array([centers[cid],0.,0.]))@k.T
        return p[:,:2]/p[:,2,None]
    files={};views={}
    for c in strict.VIEWS:
        e=np.eye(4);e[0,3]=-centers[c];others=[i for i in strict.VIEWS if i!=c]
        data=dict(K=k,w2c=e,median_m=np.full((256,256),rear if rear>0 else 1.06),
                  alpha=np.ones((256,256)),mapped_valid=np.ones((256,256),bool),
                  anchor_uv=project(c),anchor_xyz_world_m=xyz.copy(),anchor_z_m=xyz[:,2].copy(),
                  side_ids=np.array(others),anchor_sides=np.ones((len(xyz),2),bool),
                  anchor_side_uv=np.stack([project(i) for i in others],axis=1))
        if protected and c==22:
            data["anchor_z_m"][0]=1.
        data["raster_rays"]=strict.raw_rays(data,uv).reshape(256,256,6)
        f=d/f"view{c}.npz";np.savez_compressed(f,**data)
        files[str(c)]=dict(file=f.name,sha256=strict.sha(f));views[c]=data
    strict.put(d/"inputs.json",dict(mesh=str(path),mesh_sha256=strict.sha(path),views=files))
    return path,views


class Corridor(unittest.TestCase):
    def test_nonmanifold_and_disjoint_mesh_blocks(self):
        v=np.array([[-.002,-.002,0],[.002,-.002,0],[.002,.002,0],[-.002,.002,0],
                    [0,0,.003],[.0022,.002,0],[.0022,-.002,0],[.004,0,0]])
        f=np.array([[0,1,2],[0,2,3],[0,2,4],[5,6,7]])
        x=np.array([.001,0,0]);y=np.array([-.001,0,0])
        # A third incident face must censor the common edge even if that face had no Gaussian votes.
        graph=corridor.PatchGraph(v,f,np.array([True,True,False,True]))
        self.assertIsNone(graph.corridor(0,1,x,y))
        graph=corridor.PatchGraph(v,f[[0,1,3]],np.ones(3,bool))
        self.assertEqual(graph.corridor(0,1,x,y),[0,1])
        self.assertIsNone(graph.corridor(0,2,x,np.array([.003,0,0])))

    def test_frozen_pair_and_rear_vetos(self):
        for rear,tracks,protected,want in ((1.06,2,False,(2,2)),(1.15,2,False,(2,0)),
                                           (-1.,2,False,(0,0)),(1.06,1,False,(0,0)),
                                           (1.06,2,True,(0,0))):
            with self.subTest(rear=rear,tracks=tracks,protected=protected), TemporaryDirectory(
                    dir=Path(__file__).resolve().parent) as tmp:
                root=Path(tmp);source,views=fixture(root,rear,tracks,protected)
                strict_rec=strict.freeze(root,root/"metrics/local-surface",24,2)
                self.assertEqual(strict_rec["arms"]["anchor_gaussian"]["removed"],0)
                rec=corridor.freeze(root,24,2)
                self.assertEqual(rec["stages"]["trigger"],tracks==2)
                self.assertEqual(tuple(rec["arms"][a]["removed"] for a in corridor.ARMS[2:]),want)
                self.assertEqual(rec,corridor.check(root,24))
                self.assertEqual(rec["arms"]["original"]["mesh"],strict.sha(source))
                if want==(2,2):
                    prior,out=corridor.locations(root,24)
                    gt=np.full((256,256),1060.)
                    scores=corridor.ray_metrics(views,gt,out,rec,2)
                    score=scores["track_gaussian"]["all"]
                    self.assertGreater(score["rescued_20"],0)
                    self.assertEqual((score["lost"],score["new_severe_20"]),(0,0))
                    self.assertEqual(rec["strict_seal"],strict.sha(prior/"sealed.json"))
                    with np.load(out/"proposals.npz") as info:
                        self.assertEqual(set(info["path_faces"]),{0,1})
                    with (out/"track_gaussian/mesh.ply").open("ab") as f:
                        f.write(b"changed")
                    with self.assertRaises(ValueError):
                        corridor.check(root,24)


if __name__=="__main__":
    unittest.main()

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments import gaussian_front_probe as probe


class FrontChecks(unittest.TestCase):
    def test_transparent_depth_and_different_near_layers(self):
        alpha = np.array([np.nan,.499,.5,.8,.95,1.,1.])
        med = np.array([500,500,np.nan,505,650,790,840.])
        mesh = np.full(7,500.)
        gt = np.full(7,800.)
        row = probe.classify(gt,mesh,alpha,med,med,np.ones(7,bool))
        self.assertEqual(row["mesh_front_gt20"],7)
        self.assertEqual(set(row["front_bins"].values()),{1})
        self.assertEqual(row["gaussian_to_mesh"]["median_at_alpha_ge_half"]["paired"],4)
        self.assertEqual(row["gaussian_to_mesh"]["median_at_alpha_ge_half"]["worsened"],4)

    def test_native_remap_border_and_half_pixel_downscale(self):
        p,inside=probe.center_grid([4,3],[8,6],np.array([[-1,0],[0,0],[7,5],[8,5]]))
        np.testing.assert_equal(p,[[-1,0],[0,0],[3,2],[4,2]])
        np.testing.assert_equal(inside,[False,True,True,False])

    def test_frozen_model_config(self):
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            path=Path(d)/"cfg_args"
            path.write_text("Namespace(images='images', sh_degree=3, resolution=-1, render_items=['RGB'])")
            self.assertEqual(probe.model_config(path).resolution,-1)
            path.write_text("Namespace(images=invalid())")
            with self.assertRaises(ValueError):
                probe.model_config(path)

    def test_replay_and_matched_pair_on_metric_plane(self):
        # Analytic ray/plane oracle replaces only Open3D. The actual remap, camera-z
        # conversion, archive checks, support partitions, and paired scorer execute.
        import experiments
        k=np.array([[900.,0,600],[0,900,600],[0,0,1]])
        depthk=k.copy()
        depthk[:2,:]*=256/1200
        depthk[:2,2]+=(256/1200-1)/2
        gt=np.full((256,256),800.)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as d:
            root=Path(d)
            site=root/probe.layout.site(55)
            out=root/"scores"
            inp=site/"input"
            inp.mkdir(parents=True)
            mat=np.eye(4)
            mat[:3,:3]=k
            prep=inp/"cameras.npz"
            np.savez(prep,world_mat_0=mat,scale_mat_0=np.eye(4))
            rows=[dict(filename="000025.png",view=25,crop=[200,0,1200],K_depth=depthk.tolist(),world_to_camera_m=np.eye(4).tolist())]
            probe.put(inp/"input.json",dict(outputs={"cameras.npz":probe.sha(prep)},views=rows))
            ref=root/"e2/data/audit/scan55_25.pfm"
            ref.parent.mkdir(parents=True)
            ref.write_bytes(b"analytic-plane")
            hits=site/"metrics/final/visible/first_hits.npz"
            probe.save_npz(hits,{g:np.full(gt.shape,z) for g,z in zip(probe.GROUPS,(.5,.8))})
            meshes={}
            for g,z in zip(probe.GROUPS,(.5,.8)):
                mesh=site/"final_meshes"/g/probe.TETRA
                mesh.parent.mkdir(parents=True)
                mesh.write_text(str(z))
                meshes[g]=probe.sha(mesh)
                maps=out/g/"native.npz"
                zmap=np.full((450,600),.80,np.float32)
                probe.save_npz(maps,dict(median_m=zmap,expected_m=zmap,alpha=np.ones_like(zmap)))
                note=dict(maps=probe.sha(maps),camera=dict(width=1200,height=900,position=[0.,0.,0.],
                          rotation=np.eye(3).tolist()),render_wh=[600,450],focal_xy=[450.,450.],
                          source=dict(scan=55,group=g,view=25,mesh=meshes[g]))
                probe.put(out/g/"render.json",note)
            probe.put(hits.parent/"metrics.json",dict(gt_sha=probe.sha(ref),first_hits_sha=probe.sha(hits),meshes=meshes))
            def intersect(path,rays):
                self.assertEqual(rays.shape,(256,256,6))
                return (float(path.read_text())-rays[:,:,2])/rays[:,:,5]
            mocks=dict(audit=SimpleNamespace(read_depth=lambda p:(gt,None)),
                       dtu=SimpleNamespace(verify_truth=lambda p,s:probe.sha(p)),
                       matcha_visible=SimpleNamespace(render=intersect))
            with patch.multiple(experiments,create=True,**mocks):
                for g in probe.GROUPS:
                    report=probe.score(root,55,g,out/g)
                    self.assertGreater(report["outside_native_frame"],0)
            result=probe.paired(out)
            stats=result["strict"]["all"]["original_mesh_mm"]
            self.assertGreater(stats["paired"],40000)
            self.assertEqual(stats["paired"],stats["improved_gt20"])
            self.assertAlmostEqual(stats["delta_mae_mm"],-300.)
            gs=result["strict"]["all"]["median_mm"]
            self.assertEqual(gs["equal"],stats["paired"])
            self.assertTrue((out/"paired.json").exists())
            j=json.loads((out/probe.GROUPS[0]/"score.json").read_text())
            rec=j["regions"]["same_raster_ray_mesh"]
            self.assertEqual(rec["mesh_front_gt20"],rec["front_bins"]["gaussian_within20_of_gt"])


if __name__=="__main__":
    unittest.main()

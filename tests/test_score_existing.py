import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from experiments import score_existing as score


class IncrementalScoring(unittest.TestCase):
    def test_official_rectangular_rays_in_square_camera(self):
        h,w=384,512
        v,u=np.indices((h,w))
        k=np.array([[220.,0,127.5],[0,220.,127.5],[0,0,1.]])
        pose=np.eye(4)
        pose[:3,3]=[.14,.12,-.03]
        square=np.stack([(u+.5)/2-.5,(v+.5)/2-.5+32,np.ones_like(v)],axis=-1)
        cam=square @ np.linalg.inv(k).T * .91
        pts=((cam-pose[:3,3])*7.).astype(np.float32)
        z=np.full((h,w),.91*7.)
        result=score.chart_coordinates(pts,z,7.,pose,k)
        self.assertEqual(result["unique_camera256_pixels"],256*192)
        self.assertEqual(result["projected_inside"],h*w)
        self.assertEqual(result["pixel_min"],[0,32])
        self.assertEqual(result["pixel_max"],[255,223])
        self.assertLess(result["max_vertex_depth_error_mm"],.001)
        with self.assertRaisesRegex(ValueError,"Metric chart depth"):
            score.chart_coordinates(pts,z,7000.,pose,k)

    def test_final_requires_correct_mesh_receipt_and_model(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            scene=root/"e2/scan55"
            source=scene/"native"
            source.mkdir(parents=True)
            chart=source/"charts_data.npz"
            chart.write_bytes(b"a frozen chart")
            cam=source/"cameras.json"
            cam.write_bytes(b"cameras")
            common=dict(official=score.OFFICIAL_SHA,scene=str(source),cameras=score.sha(cam))
            score.write_json(source/"round2-align.json",dict(fingerprint=dict(common,stage="align"),
                             artifacts={"charts_data.npz":score.sha(chart)}))
            model=scene/"models/native"
            cloudname="point_cloud/iteration_7000/point_cloud.ply"
            cloud=model/cloudname
            cloud.parent.mkdir(parents=True)
            cloud.write_bytes(b"frozen model")
            score.write_json(model/"round2-refine.json",dict(fingerprint=dict(common,stage="refine",charts=score.sha(chart)),
                             artifacts={cloudname:score.sha(cloud)}))
            final=scene/"final_meshes/native"
            final.mkdir(parents=True)
            mesh=final/"tetra_mesh_binary_search_7.ply"
            mesh.write_bytes(b"frozen geometry")
            with self.assertRaises(score.Pending):
                score.stage_input(root,55,"final","native")
            score.write_json(final/"round2-mesh.json",dict(fingerprint=dict(common,stage="mesh",cloud=score.sha(cloud),model=str(model)),
                             artifacts={mesh.name:score.sha(mesh)}))
            self.assertEqual(score.stage_input(root,55,"final","native")[1],mesh)
            cloud.write_bytes(b"different model")
            with self.assertRaisesRegex(ValueError,"altered"):
                score.stage_input(root,55,"final","native")

    def test_isolated_publication_and_failure(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            site=root/"e2/scan55"
            site.mkdir(parents=True)
            mesh=site/"frozen.ply"
            mesh.write_bytes(b"geometry")
            script=root/"fixture_eval.py"
            script.write_bytes(b"fixture")
            dataset=root/"data"
            truth={}
            for name in ("ObsMask/ObsMask55_10.mat","ObsMask/Plane55.mat","Points/stl/stl055_total.ply"):
                path=dataset/name
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_bytes(b"claimed fixture data")
                truth[path.name]=score.sha(path)
            a=SimpleNamespace(root=root,repo=root,evaluator=script,dataset=dataset,workers=1)
            def dummy_evaluate(path,directory,src,n,out,workers):
                self.assertEqual(path,mesh)
                row=dict(inputs=dict(mesh=score.sha(mesh),truth=truth,evaluator=score.sha(script),scan=55,
                         seed=23,metres_to_mm=1000.,density_mm=.2,patch_mm=60.,truncation_mm=20.),
                         accuracy_mm=1.,completeness_mm=2.,chamfer_mm=1.5,prediction_points_retained=100,scan_points_retained=120)
                score.write_json(out/"metrics.json",row)
                return row
            def lock(path,name):
                path.mkdir(parents=True,exist_ok=True)
                return nullcontext()
            with patch.object(score,"stage_input",return_value=(site,mesh,{})), patch.object(score,"coordinate_audit",return_value={}), patch.object(score,"mesh_frame_audit",return_value={}), patch.object(score.matcha_batch,"shared_record",lock), patch.object(score.matcha_mesh,"EVALUATOR",score.sha(script)):
                with patch.object(score.matcha_mesh,"evaluate",side_effect=dummy_evaluate) as run:
                    self.assertEqual(score.score(a,55,"final","native")["chamfer_mm"],1.5)
                    self.assertEqual(score.score(a,55,"final","native")["chamfer_mm"],1.5)
                    self.assertEqual(run.call_count,1)
                    self.assertTrue((site/"metrics/final/native/coordinate-audit.json").exists())
                with patch.object(score.matcha_mesh,"evaluate",side_effect=ValueError("deliberate fixture error")):
                    with self.assertRaisesRegex(ValueError,"fixture error"):
                        score.score(a,55,"initial","shared_native")
                self.assertFalse((site/"metrics/initial/shared_native/metrics.json").exists())
                self.assertTrue(list((site/"score_existing/initial/shared_native").glob("attempt-*/failure.log")))


if __name__=="__main__":
    unittest.main()

from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from e1.io import backproject,project,read_json,sha
from e1.prepare import _roi
from experiments import candidate_track_choice as chooser,candidate_track_replay as replay,target_heldout_audit as original
from experiments.heldout_surface_truth import atomic_json
from experiments.interface_geometry import digest


K=np.array([[220.,0.,128.],[0.,220.,128.],[0.,0.,1.]])
E=np.eye(4)
UV=np.array([[120.,122.],[126.,125.],[132.,128.]])


def poses(positions):
    p=np.stack([E]*len(positions));p[:,0,3]=-np.asarray(positions)
    return p


def tracks(cam,depth):
    return np.stack([project(backproject(UV,depth,K),K,p)[0] for p in cam])


class CandidateTest(unittest.TestCase):
    def test_opposing_evidence_and_original_veto(self):
        p=poses([.6,-.6,.6,-.6]);z=np.tile([2.,1.75],(3,1));zero=np.zeros((3,2,2),np.int8)
        obs=tracks(p,z[:,1]);obs[2,1]=tracks(p,z[:,0])[2,1];obs[:,2]=np.nan
        zero[0,0,1]=-1
        out=chooser.choose(UV,z,K,p,obs,np.zeros(4),zero)
        np.testing.assert_array_equal(out["verdict"],[1,0,0]);self.assertFalse(out["select_joint"].any())
        self.assertEqual(out["theoretically_separable_frames"][2],4);self.assertEqual(out["separable_frames"][2],0)
        same=chooser.choose(UV,z,K,poses([0]*4),obs,np.zeros(4),zero);self.assertFalse(same["verdict"].any())
        pose3=np.stack([E,p[0],p[1]])
        mat=np.array([[1,*UV[0],*tracks(p,z[:,1])[0,0]],[2,*UV[0],*tracks(p,z[:,1])[1,0]]])
        checks=chooser.input_checks(UV,z,np.stack([K]*3),pose3,mat)
        np.testing.assert_array_equal(checks[0,:,1],[1,1]);np.testing.assert_array_equal(checks[0,:,0],[-1,-1])
        self.assertFalse(checks[1:].any())

    def test_freeze_then_score_real_and_generated_r13(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);assets=root/"assets";scan="scan40";raw=assets/"data"/scan
            (raw/"image").mkdir(parents=True)
            positions={25:0.,22:-.05,28:.05,23:-.6,24:-.35,26:.35,27:.6}
            _,crop=_roi(dict(size=[1600,1200]),(1200,1600))
            np.savez(raw/"cameras.npz",**{f"world_mat_{c}":np.linalg.inv(crop)@K@poses([v*1000])[0,:3] for c,v in positions.items()})
            decoded=np.zeros((1200,1600,3),np.uint8);_,png=cv2.imencode(".png",decoded)
            for i in (22,25,28):png.tofile(raw/"image"/f"{i:06d}.png")
            hashes=(sha(raw/"cameras.npz"),*[sha(raw/"image"/f"{i:06d}.png") for i in (22,25,28)])
            pin=patch.dict(original.HASHES,{40:hashes});pin.start();self.addCleanup(pin.stop)
            src=assets/"runs/dtu_e1"/scan;src.mkdir(parents=True);rgb=np.zeros((3,256,256,3),np.uint8)
            np.savez(src/"features.npz",images=rgb,K=np.stack([K]*3),w2c=poses([0,-.05,.05]),matches=np.empty((0,5)))
            fh=sha(src/"features.npz");atomic_json(src/"features.json",dict(scan=40,ids=[25,22,28],stage="complete",sha256=fh))
            for fit in (22,28):
                d=root/"candidates"/scan/f"fit{fit}";d.mkdir(parents=True)
                np.savez(d/"prediction.npz",base=np.full((256,256),2.),prop=np.full((256,256),1.75))
                atomic_json(d/"frozen.json",dict(identity=dict(scan=40,source=fh,source_receipt=sha(src/"features.json"),
                    train=fit,verifier=50-fit),sha=sha(d/"prediction.npz")))
            rels=[
                ("interface/scan40/adapter/seed23/positive/learned","learned",poses(np.linspace(0,.9,16))),
                ("interface/scan40/adapter/seed23/stationary/learned","learned",np.full((16,4,4),np.nan)),
                ("calibrated/scan40-23-24-26-27/known","known",poses([positions[i] for i in (23,24,26,27)]))]
            files_to_check={}
            for unit,reader,p in rels:
                d=root/"targets"/unit/"chain";d.mkdir(parents=True)
                valid=np.isfinite(p).all((1,2));checks=[dict(reason="ok",held_p90_px=.2) if v else dict(reason="no_pose") for v in valid]
                m=dict(unit=unit,pose_reader=reader,source_receipt="fixture-parent",ref_rgb=digest(rgb[0]),frames="fixture-rgb",
                       poses=digest(p),pose_checks=replay.ident(checks),depth="fixture",weak="fixture",hidden="fixture",
                       target=digest(UV),libraries={},numpy=np.__version__,cv2=cv2.__version__,weight="fixture")
                atomic_json(d/"geometry.json",dict(unit=unit,reader=reader,target_reader="chain",fixed=replay.ident(m),
                    valid_poses=int(valid.sum()),weak_seed_candidates=len(UV)))
                atomic_json(d/"manifest.json",dict(**m,target_reader="chain"))
                np.savez(d/"tracks.npz",poses=p)
                atomic_json(d/"diagnostics.json",dict(readout=dict(frame_checks=checks)))
                calls=[]
                if valid.any():
                    xy=tracks(p,[1.75,2.,1.75]);xy[:,2]=np.nan
                    fn="target-observations-00.npz";np.savez(d/fn,seed=0,seed_uv=UV,xy=np.concatenate(([UV],xy)))
                    calls=[dict(file=fn,seed=0,kind="weak",points=len(UV),seed_uv_sha256=digest(UV))]
                atomic_json(d/"target-calls.json",calls)
                outs={f.name:sha(f) for f in d.iterdir() if f.name!="manifest.json"}
                atomic_json(d/"geometry-complete.json",dict(manifest=sha(d/"manifest.json"),outputs=outs))
                files_to_check[d]=outs
            argv=["prog","--stage","predict","--assets",str(assets),"--out",str(root/"out"),
                  "--candidate-root",str(root/"candidates"),"--targets-root",str(root/"targets"),"--scans","40"]
            with patch.object(sys,"argv",argv):replay.main()
            cohort=next((root/"out").glob("cohort-*.json"));frozen=read_json(cohort)
            self.assertEqual(len(frozen["units"]),6);self.assertFalse(frozen["unavailable"])
            d=root/"truth"/scan;d.mkdir(parents=True);pfm=d/"depth_25.pfm"
            with pfm.open("wb") as f:
                f.write(b"Pf\n1600 1200\n-1\n");np.full((1200,1600),1750,"<f4").tofile(f)
            atomic_json(d/"truth.json",dict(scan=40,cameras_sha256=hashes[0],views=[dict(camera=25,pfm=pfm.name,sha256=sha(pfm))]))
            argv=["prog","--stage","score","--assets",str(assets),"--out",str(root/"out"),"--cohort",str(cohort),
                  "--truth-root",str(d.parent)]
            with patch.object(sys,"argv",argv):replay.main()
            report=read_json(next((root/"out").glob("summary-*.json")))
            self.assertEqual(report["unique_scored_scene_pixels"],3)
            for g in report["configurations"]:
                s=g["per_scene"][scan]
                self.assertEqual(s["valid_gt"],3);self.assertEqual(s["feasibility"]["both_candidates_supported_both_sides"],0)
                if "stationary" in g["configuration"]:
                    self.assertEqual(s["video_abstained"],3)
                else:
                    self.assertEqual(s["video_joint"],1);self.assertEqual(s["video_spatial"],1)
                    self.assertEqual(s["correct_joint"],1);self.assertEqual(s["incorrect_spatial"],1)
                    self.assertEqual(s["switched_better"],1);self.assertLess(s["selected_mae_mm"],s["spatial_mae_mm"])
                    self.assertEqual(s["strict_selected_mae_mm"],s["spatial_mae_mm"])
                if "positive" in g["configuration"]:
                    self.assertEqual(g["matched_known_control_same_pixels"][scan]["points"],3)
                    self.assertFalse(g["four_input_readout_budget_matched"])
            for folder,mapping in files_to_check.items():
                self.assertTrue(all(sha(folder/name)==h for name,h in mapping.items()))

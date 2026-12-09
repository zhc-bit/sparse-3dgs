from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np

from e1.io import read_json,sha
from experiments.heldout_surface_truth import atomic_json
from experiments import pose_noise_gate as gate,pose_noise_replay as replay


K=np.array([[220.,0,127.5],[0,220.,127.5],[0,0,1.]])
BOX=np.array([[-.16,-.16,1.9],[.16,.16,2.1]])


def lateral(length):
    p=np.tile(np.eye(4),(6,1,1))
    p[:,0,3]=-np.linspace(0,length,6)
    return p


class PoseNoiseTest(unittest.TestCase):
    def test_observability(self):
        noise=np.zeros(6)
        long=gate.allow(lateral(.4),K,BOX,noise,10)
        self.assertTrue(long["decisions"]["joint"]["keep"])
        self.assertFalse(gate.allow(lateral(.001),K,BOX,noise,None)["decisions"]["joint"]["keep"])
        self.assertFalse(gate.allow(lateral(.4),K,BOX,noise,500)["decisions"]["joint"]["keep"])
        rotated=lateral(0)
        for i,p in enumerate(rotated):
            a=.02*i;c,s=np.cos(a),np.sin(a);p[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]]
        self.assertLess(gate.allow(rotated,K,BOX,noise,0)["max_gap_px"],1e-8)
        two=lateral(.4);two[1:-1]=np.nan
        self.assertFalse(gate.allow(two,K,BOX,noise,None)["decisions"]["joint"]["keep"])

    def test_calibration_exclusions(self):
        make=lambda s,e,r,seed,v:dict(scene=s,entry=e,reader=r,seed=seed,diameter_mm=v)
        rows=[make("scan24","adapter","learned",23,900),make("scan40","adapter","learned",23,7),
              make("scan37","adapter","learned",23,3),make("scan106","official","learned",23,999),
              make("scan106","adapter","chain",23,999),make("scan106","adapter","learned",22,999)]
        self.assertEqual(gate.select_null(rows,"scan24","adapter","learned",23)["floor_mm"],7)
        rows[2]["diameter_mm"]=None
        self.assertIsNone(gate.select_null(rows,"scan24","adapter","learned",23)["floor_mm"])

    def test_cli_pairs_and_post_freeze_labels(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);original={}
            for scene,length,motion in [("scan24",.002,"stationary"),("scan37",.003,"stationary"),
                                       ("scan40",.004,"stationary"),("scan40",.004,"positive"),
                                       ("scan40",.4,"negative")]:
                rel=Path(scene,"adapter","seed23",motion,"learned");folder=root/"g"/rel
                folder.mkdir(parents=True);poses=lateral(length)
                n=191
                np.savez_compressed(folder/"prediction.npz",hidden_xyz=np.zeros((n,3)))
                np.savez_compressed(folder/"tracks.npz",poses=poses)
                np.savez_compressed(folder/"initial-and-targets.npz",K=np.array([K]*3),hidden_box=BOX)
                atomic_json(folder/"diagnostics.json",dict(readout=dict(frame_checks=[dict(reason="ok",held_p90_px=.2)]*6)))
                direction=[dict(expected_mm=[0,0,0] if motion=="stationary" else [100*i,0,0],
                                    estimated_mm=[1000*length*i/5,0,0]) for i in range(6)]
                atomic_json(folder/"geometry.json",dict(direction=dict(rows=direction)))
                atomic_json(folder/"manifest.json",dict(seed=23,entry="adapter",reader="learned",reference=scene,motion=motion))
                records={p.name:sha(p) for p in folder.iterdir() if p.name!="manifest.json"}
                receipt=folder/"geometry-complete.json"
                atomic_json(receipt,dict(outputs=records,manifest=sha(folder/"manifest.json")))
                original[str(rel)]={k:sha(folder/k) for k in records}
                d=root/"audit"/rel/"v1";gt=root/"truth.json"
                atomic_json(gt,{})
                states=dict(heldout_surface_only=0,heldout_free_only=0,heldout_surface_free_conflict=0,
                            heldout_inconclusive=191,supported_and_behind_all_three=0)
                atomic_json(d/"results.json",dict(source_before={"geometry-complete.json":sha(receipt)},
                    registration_status="verified",truth_manifest=str(gt),truth_sha256=sha(gt),
                    results=dict(submitted=191,by_cell=states)))
            argv=["gate","--geometry",str(root/"g"),"--audit",str(root/"audit"),"--out",str(root/"result")]
            with patch.object(sys,"argv",argv):
                replay.main()
            rows=read_json(next((root/"result").glob("*/summary*.json")))["units"]
            target={r["motion"]:r for r in rows if r["scene"]=="scan40"}
            self.assertEqual(target["stationary"]["gate"],target["positive"]["gate"])
            self.assertEqual(target["negative"]["hidden_after"]["joint"],191)
            self.assertEqual(target["stationary"]["hidden_after"]["joint"],0)
            self.assertEqual(target["stationary"]["scores"]["heldout_depth"]["variants"]["baseline"]["inconclusive"],191)
            self.assertEqual(target["stationary"]["scores"]["heldout_depth"]["variants"]["joint"]["surface_supported"],0)
            self.assertEqual(target["stationary"]["null"]["floor_mm"],3.)
            for rel,checks in original.items():
                self.assertEqual({k:sha(root/"g"/rel/k) for k in checks},checks)

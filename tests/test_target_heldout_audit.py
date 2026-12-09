from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from e1.io import read_json,sha
from e1.policy import lattice
from e1.prepare import _roi
from experiments import target_heldout_audit as audit
from experiments.heldout_surface_truth import atomic_json,HELD,INPUTS
from experiments.interface_geometry import digest
from experiments.replay_geometry import surface_audit


class TestTargetAudit(unittest.TestCase):
    def test_47c4c58_schema_without_optional_hashes_or_baseline_record(self):
        self.exercise(False)

    def test_extended_schema_with_manifest_array_hashes_and_baseline_record(self):
        self.exercise(True)

    def exercise(self,extended):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); assets=root/"assets"; raw=assets/"data/scan40";raw.mkdir(parents=True)
            d=root/"truth/scan40";d.mkdir(parents=True)
            K=np.array([[180.,0.,128.],[0.,180.,128.],[0.,0.,1.]])
            E=np.eye(4);_,crop=_roi(dict(size=[1600,1200]),(1200,1600))
            np.savez(raw/"cameras.npz",**{f"world_mat_{i}":np.linalg.inv(crop)@K@E[:3] for i in HELD+INPUTS})
            (raw/"image").mkdir()
            pixels=np.zeros((1200,1600,3),np.uint8)
            for i in INPUTS:
                ok,encoded=cv2.imencode(".png",pixels)
                self.assertTrue(ok);encoded.tofile(raw/"image"/f"{i:06d}.png")
            hashes=(sha(raw/"cameras.npz"),*[sha(raw/"image"/f"{i:06d}.png") for i in audit.VIEWS])
            pin=patch.dict(audit.HASHES,{40:hashes})
            pin.start();self.addCleanup(pin.stop)
            views=[]
            for cam in HELD+INPUTS:
                depth=2000 if cam in HELD else 1500
                p=d/f"{cam}.pfm"
                with p.open("wb") as handle:
                    handle.write(b"Pf\n1600 1200\n-1\n");np.full((1200,1600),depth,"<f4").tofile(handle)
                views.append(dict(camera=cam,pfm=p.name,sha256=sha(p)))
            atomic_json(d/"truth.json",dict(scan=40,cameras_sha256=sha(raw/"cameras.npz"),views=views,held_out=HELD))
            rel=Path("scan40/adapter/seed23/stationary/learned");unit="interface/"+rel.as_posix()
            parent=root/"pose"/rel;parent.mkdir(parents=True)
            box=np.array([[-.2,-.2,1.9],[.2,.2,2.1]])
            weak=np.zeros((256,256),bool);weak[126:130,126:130]=True
            snap=dict(K=np.stack([K]*3),w2c=np.stack([E]*3),hidden_box=box,weak=weak,
                      anchor_xyz=np.array([[0.,0.,1.5]]),anchor_uv=np.array([[128.,128.]]),
                      target_uv=np.array([[126.,126.]]),depth=np.full((256,256),1.5))
            poses=np.stack([E]*6)
            np.savez(parent/"initial-and-targets.npz",**snap);np.savez(parent/"tracks.npz",poses=poses)
            checks=[dict(reason="ok",held_p90_px=.2)]*len(poses)
            atomic_json(parent/"diagnostics.json",dict(readout=dict(frame_checks=checks)))
            baseline_xyz=np.c_[lattice(box)[0][:191],np.full(191,2.)]
            np.savez(parent/"prediction.npz",depth=snap["depth"],hidden_xyz=baseline_xyz)
            atomic_json(parent/"manifest.json",dict(reference="scan40",entry="adapter",seed=23,motion="stationary",
                                                    reader="learned",frames="fixed-frame"))
            f={k:sha(parent/k) for k in ("initial-and-targets.npz","tracks.npz","diagnostics.json","prediction.npz")}
            atomic_json(parent/"geometry-complete.json",dict(manifest=sha(parent/"manifest.json"),outputs=f))
            source=sha(parent/"geometry-complete.json")
            import hashlib,json
            fixed=dict(source_receipt=source,frames="fixed-frame",unit=unit,pose_reader="learned",poses=digest(poses),
                ref_rgb=digest(np.zeros((256,256,3),np.uint8)),weak=digest(snap["weak"]),hidden=digest(snap["hidden_box"]),
                depth=digest(snap["depth"]),target=digest(snap["target_uv"]),
                pose_checks=hashlib.sha256(json.dumps(checks,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                libraries={"target_replay.py":"fixture"},numpy=np.__version__,cv2=cv2.__version__,weight="fixture")
            if extended:
                for old,new in (("K","K"),("w2c","input_w2c"),("anchor_xyz","anchor_xyz"),("anchor_uv","anchor_uv")):
                    fixed[new]=digest(snap[old])
            fixed_sha=hashlib.sha256(json.dumps(fixed,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            source_hashes={}
            for mode,indices in (("chain",np.arange(191)),("learned",np.arange(10,225)),("refined",np.arange(10,225))):
                folder=root/"target"/unit/mode;folder.mkdir(parents=True)
                points=np.c_[lattice(box)[0][indices],np.full(len(indices),2.)]
                pred=dict(depth=snap["depth"],hidden_xyz=points)
                np.savez(folder/"prediction.npz",**pred)
                np.savez(folder/"tracks.npz",poses=poses)
                atomic_json(folder/"manifest.json",dict(**fixed,target_reader=mode))
                row=dict(unit=unit,target_reader=mode,reader="learned",fixed=fixed_sha,seed_sets=[],valid_poses=6,
                    hidden_cells=len(points),hidden_proposals=11,protected=surface_audit(snap,snap,pred))
                if mode=="chain" and extended:
                    row["baseline_check"]=dict(parent_receipt=source,prediction_equal=True,tracks_equal=True)
                atomic_json(folder/"geometry.json",row)
                files={k:sha(folder/k) for k in ("prediction.npz","geometry.json","tracks.npz")}
                atomic_json(folder/"geometry-complete.json",dict(manifest=sha(folder/"manifest.json"),outputs=files))
                source_hashes[folder]=dict(files)
            argv=["target-audit","--assets",str(assets),"--truth-root",str(d.parent),"--pose-root",str(root/"pose"),
                  "--targets-root",str(root/"target"),"--out",str(root/"score")]
            with patch.object(sys,"argv",argv):
                audit.main()
            summary=read_json(next((root/"score").glob("summary-*.json")))
            self.assertEqual(summary["count"],3)
            for result in summary["units"]:
                r=read_json(result["result"]);self.assertEqual(r["by_cell"]["heldout_surface_only"],r["submitted"])
                self.assertEqual(r["protected"]["damaged_view_anchor_rays"],0)
                self.assertEqual(r["input_verification"]["baseline_record_present"],extended)
                self.assertEqual(r["input_verification"]["camera_ids"],[25,22,28])
                if r["target_reader"]!="chain":
                    self.assertEqual((r["submitted"],r["paired_vs_chain"]["added_cells"],r["paired_vs_chain"]["removed_cells"]),(215,34,10))
            for folder,files in source_hashes.items():
                self.assertEqual(files,{k:sha(folder/k) for k in files})
            original=audit.original_inputs(assets,"scan40")
            original["K"][2,0,0]+=10
            folder=root/"target"/unit/"chain";chain=read_json(folder/"geometry.json")
            with self.assertRaisesRegex(ValueError,"three-view calibration"):
                audit.scene_snapshot([root/"pose"],rel,fixed,original,folder,chain)
            original=audit.original_inputs(assets,"scan40")
            if extended:
                with self.assertRaisesRegex(ValueError,"Extended target manifest"):
                    audit.scene_snapshot([root/"pose"],rel,dict(fixed,K="wrong"),original,folder,chain)
            else:
                # An internally consistent chain directory can still disagree with its frozen parent.
                np.savez(folder/"tracks.npz",poses=lateral_error(poses))
                with self.assertRaisesRegex(ValueError,"Chain differs"):
                    audit.scene_snapshot([root/"pose"],rel,fixed,original,folder,chain)
                np.savez(folder/"tracks.npz",poses=poses)
            changed=root/"target"/unit/"learned"/"prediction.npz"
            with changed.open("ab") as f:
                f.write(b"tampered")
            with patch.object(sys,"argv",argv),self.assertRaisesRegex(ValueError,"Frozen file changed"):
                audit.main()


def lateral_error(poses):
    p=poses.copy();p[2,0,3]+=.01
    return p

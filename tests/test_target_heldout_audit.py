from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import patch

import numpy as np

from e1.io import read_json,sha
from e1.policy import lattice
from e1.prepare import _roi
from experiments import target_heldout_audit as audit
from experiments.heldout_surface_truth import atomic_json,HELD,INPUTS
from experiments.interface_geometry import digest
from experiments.replay_geometry import surface_audit


class TestTargetAudit(unittest.TestCase):
    def test_registered_chain_vs_revised_215(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); assets=root/"assets"; raw=assets/"data/scan40";raw.mkdir(parents=True)
            d=root/"truth/scan40";d.mkdir(parents=True)
            K=np.array([[180.,0.,128.],[0.,180.,128.],[0.,0.,1.]])
            E=np.eye(4);_,crop=_roi(dict(size=[1600,1200]),(1200,1600))
            np.savez(raw/"cameras.npz",**{f"world_mat_{i}":np.linalg.inv(crop)@K@E[:3] for i in HELD+INPUTS})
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
                      anchor_xyz=np.array([[0.,0.,1.5]]),depth=np.full((256,256),1.5))
            poses=np.stack([E]*6)
            np.savez(parent/"initial-and-targets.npz",**snap);np.savez(parent/"tracks.npz",poses=poses)
            atomic_json(parent/"manifest.json",dict(reference="scan40",entry="adapter",seed=23,motion="stationary",
                                                    reader="learned",frames="fixed-frame"))
            f={k:sha(parent/k) for k in ("initial-and-targets.npz","tracks.npz")}
            atomic_json(parent/"geometry-complete.json",dict(manifest=sha(parent/"manifest.json"),outputs=f))
            source=sha(parent/"geometry-complete.json")
            fixed=dict(source_receipt=source,frames="fixed-frame",unit=unit,pose_reader="learned",poses=digest(poses))
            for old,new in (("hidden_box","hidden"),("K","K"),("w2c","input_w2c"),("weak","weak"),
                            ("anchor_xyz","anchor_xyz"),("depth","depth")):
                fixed[new]=digest(snap[old])
            import hashlib,json
            fixed_sha=hashlib.sha256(json.dumps(fixed,sort_keys=True,separators=(",",":")).encode()).hexdigest()
            source_hashes={}
            for mode,indices in (("chain",np.arange(191)),("learned",np.arange(10,225)),("refined",np.arange(10,225))):
                folder=root/"target"/unit/mode;folder.mkdir(parents=True)
                points=np.c_[lattice(box)[0][indices],np.full(len(indices),2.)]
                pred=dict(depth=snap["depth"],hidden_xyz=points)
                np.savez(folder/"prediction.npz",**pred)
                atomic_json(folder/"manifest.json",dict(**fixed,target_reader=mode))
                row=dict(unit=unit,target_reader=mode,reader="learned",fixed=fixed_sha,seed_sets=[],valid_poses=6,
                    hidden_cells=len(points),hidden_proposals=11,protected=surface_audit(snap,snap,pred))
                if mode=="chain":
                    row["baseline_check"]=dict(parent_receipt=source,prediction_equal=True,tracks_equal=True)
                atomic_json(folder/"geometry.json",row)
                files={k:sha(folder/k) for k in ("prediction.npz","geometry.json")}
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
                if r["target_reader"]!="chain":
                    self.assertEqual((r["submitted"],r["paired_vs_chain"]["added_cells"],r["paired_vs_chain"]["removed_cells"]),(215,34,10))
            for folder,files in source_hashes.items():
                self.assertEqual(files,{k:sha(folder/k) for k in files})
            changed=root/"target"/unit/"learned"/"prediction.npz"
            with changed.open("ab") as f:
                f.write(b"tampered")
            with patch.object(sys,"argv",argv),self.assertRaisesRegex(ValueError,"Frozen file changed"):
                audit.main()

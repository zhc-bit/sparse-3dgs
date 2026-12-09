import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from e1.io import load_npz, read_json, sha
from e1.policy import lattice
from e1.prepare import _roi
from experiments import dtu, scan40_all_audit as runner
from experiments.heldout_surface_truth import HELD, INPUTS, atomic_json


class TestExpandedAudit(unittest.TestCase):
    def test_registration_and_free_space_are_distinct(self):
        self.assertEqual(runner.categorize(["surface","free","behind"])["state"],"conflict")
        self.assertEqual(runner.categorize(["outside","depth_edge","invalid_front","behind"])["state"],"inconclusive")
        self.assertEqual(runner.categorize([])["cameras"],0)
        E=np.eye(4)
        E[:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]]
        E[:3,3]=[80,22,130]
        world=np.array([[-20,40,65],[24,88,60.]])
        points_m=(world@E[:3,:3].T+E[:3,3])/1000
        np.testing.assert_allclose(runner.world_xyz(points_m,E),world)

    def test_group_evidence_grid_overlap_and_veto(self):
        K=np.array([[100.,0,128],[0,100.,128],[0,0,1.]])
        front=lambda z:(K,np.eye(4),np.full((256,256),z))
        xyz=np.array([[0,0,2.]])
        views={cid:front(1.5) for cid in HELD}
        views.update({5:front(2),7:front(2),9:front(2.2)})
        groups=dict(original_four=list(HELD),additional=[5,7,9])
        reg=dict(cameras={c:dict(verified=c!=9) for c in views})
        old={"grid_xy":[0,0],"heldout_state":"heldout_inconclusive","camera_evidence":{}}
        for cid in HELD:
            old["camera_evidence"][str(cid)]=runner.view_value(runner.audit.camera_evidence(xyz,views[cid]),0)
        rows,r=runner.score_unit(dict(points=xyz,prior_cells=[old]),views,groups,reg,np.array([.2]))
        self.assertEqual(r["by_group"]["additional"]["conflict"],1)
        self.assertEqual(r["by_group"]["additional_registered"]["support_only_at_least_two_cameras"],1)
        self.assertEqual(r["by_group"]["original_four"]["all_cameras_behind"],1)
        self.assertEqual(r["stl_proximity_mm"]["within_5mm"],1)
        other=dict(rows[0],xyz_reference_m=[0,0,2.02])
        overlap=runner.overlap({"a":("same",rows),"b":("same",[other]),"c":("other",rows)})
        self.assertEqual(overlap["unique_box_xy"],2)
        self.assertEqual(overlap["by_submission_multiplicity"],{2:1,1:1})
        self.assertAlmostEqual(overlap["cells"][0]["submitted_z_span_mm"],20)
        old["camera_evidence"][str(HELD[0])]["state"]="free"
        with self.assertRaisesRegex(ValueError,"Original four-view"):
            runner.score_unit(dict(points=xyz,prior_cells=[old]),views,groups,reg,[.2])

    def test_full_cli_four_frozen_submissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            assets=root/"assets";raw=assets/"data/scan40";raw.mkdir(parents=True)
            (raw/"image").mkdir()
            K=np.array([[180.,0,128],[0,180.,128],[0,0,1.]])
            _,A=_roi(dict(size=[1600,1200]),(1200,1600))
            P=np.linalg.solve(A,K)@np.eye(4)[:3]
            cameras=INPUTS+HELD+(5,7,9)
            np.savez(raw/"cameras.npz",**{f"world_mat_{c}":P for c in cameras})
            ok,image=cv2.imencode(".png",np.zeros((1200,1600,3),np.uint8))
            self.assertTrue(ok)
            for c in INPUTS:
                image.tofile(raw/"image"/f"{c:06d}.png")
            pins=(sha(raw/"cameras.npz"),*[sha(raw/"image"/f"{c:06d}.png") for c in dtu.VIEWS])
            with patch.dict(dtu.HASHES,{40:pins}):
                self.full_fixture(root,assets,cameras,K)

    def full_fixture(self,root,assets,cameras,K):
        original=runner.source.original_inputs(assets,"scan40")
        previous=root/"prior"/"truth.json"; previous.parent.mkdir()
        expanded=root/"expanded"/"scan40";expanded.mkdir(parents=True)
        held=HELD+(5,7,9)
        rows=[]; old_views={}
        for cid in held:
            depth=1500 if cid in HELD else 2000 if cid in (5,7) else 2200
            f=expanded/f"depth_map_{cid:04d}.pfm"
            with f.open("wb") as h:
                h.write(b"Pf\n1600 1200\n-1\n");np.full((1200,1600),depth,"<f4").tofile(h)
            dig,crc=dtu.hashes(f)
            rows.append(dict(camera=cid,pfm=f.name,sha256=dig,crc32=crc,bytes=f.stat().st_size,entry=f"scan40/{f.name}"))
            if cid in HELD:
                old_views[cid]=(K,np.eye(4),np.full((256,256),depth*.001))
        csha=original["camera_archive_sha256"]
        prior=dict(scan=40,cameras_sha256=csha,zip_directory_sha256="fixture",views=rows[:4],held_out=HELD)
        atomic_json(previous,prior)
        pool=dict(calibrated=list(cameras),archived=list(cameras),initial_four=list(HELD),additional=[5,7,9])
        spec=expanded/"preregistered-cameras.json"
        atomic_json(spec,dict(pool=pool,cameras_sha256=csha,prior_truth_sha256=sha(previous),zip_directory_sha256="fixture"))
        atomic_json(expanded/"truth.json",dict(scan=40,views=rows,held_out=list(held),complete=True,pool_sha256=sha(spec),
                    cameras_sha256=csha,zip_directory_sha256="fixture"))
        # Write a real binary STL-format PLY of the three synthetic depth planes in mm.
        ply=assets/"data/audit/scan40.ply";ply.parent.mkdir(parents=True)
        y,x=np.indices((256,256)); y,x=y.ravel(),x.ravel()
        pts=np.concatenate([runner.raw_geometry.world_points(K,np.eye(4),x,y,np.full(len(x),z)) for z in (1500,2000,2200)])
        buffer=np.zeros(len(pts),dtype=[("p","<f4",3),("n","<f4",3),("rgb","u1",3)]);buffer["p"]=pts
        header="ply\nformat binary_little_endian 1.0\nelement vertex "+str(len(pts))+"\n"
        header+="".join(f"property float {v}\n" for v in ["x","y","z","nx","ny","nz"])
        header+="".join(f"property uchar {v}\n" for v in ["red","green","blue"])+"end_header\n"
        with ply.open("wb") as h:
            h.write(header.encode());buffer.tofile(h)
        stl,crc=dtu.hashes(ply);atomic_json(ply.with_suffix(".ply.json"),dict(bytes=ply.stat().st_size,crc=crc,sha256=stl))
        box=np.array([[-.18,-.18,1.9],[.18,.18,2.1]])
        xy,_=lattice(box)
        units=[]
        target=root/"targets";prior_root=root/"target-heldout-v2"
        for reader,num in zip(("chain","direct","learned","refined"),(191,215,171,206)):
            unit="interface/scan40/adapter/seed23/stationary/learned"
            src=target/unit/reader;src.mkdir(parents=True)
            xyz=np.c_[xy[:num],np.full(num,2.)]
            np.savez(src/"prediction.npz",hidden_xyz=xyz)
            atomic_json(src/"manifest.json",dict(unit=unit,target_reader=reader,source_receipt="parent",
                        frames="rgb",poses="poses",hidden="same-box"))
            atomic_json(src/"geometry-complete.json",dict(manifest=sha(src/"manifest.json"),
                        outputs={"prediction.npz":sha(src/"prediction.npz")}))
            h,_,files=runner.source.authenticated(src)
            stats,cells=runner.audit.evaluate_cells(xyz,box,old_views,None)
            dst=prior_root/Path(unit).relative_to("interface")/reader/"frozen"
            atomic_json(dst/"cells.json",dict(heldout=list(HELD),cells=cells))
            line=dict(unit=unit,target_reader=reader,submitted=num,by_cell=stats["by_cell"],target_receipt_sha256=h)
            data=dict(line,source_files=files,source_receipt="parent",frame_sha256="rgb",pose_sha256="poses",
                      truth_manifest_sha256=sha(previous),cells_sha256=sha(dst/"cells.json"),
                      input_verification=dict(chain_tracks_and_prediction_rechecked=True,camera_archive_sha256=csha,
                                              input_rgb_sha256=original["input_rgb_sha256"]))
            atomic_json(dst/"results.json",data)
            units.append(dict(line,result=str(dst/"results.json")))
        summary=prior_root/"summary-frozen.json";atomic_json(summary,dict(count=4,units=units))
        cmd=["audit","--assets",str(assets),"--prior-truth",str(previous),"--expanded-truth",str(expanded/"truth.json"),
             "--old-summary",str(summary),"--targets-root",str(target),"--out",str(root/"result")]
        with patch.dict(dtu.PLY_INFO,{40:(ply.stat().st_size,crc)}),patch.object(sys,"argv",cmd):
            runner.main()
        report=read_json(root/"result/summary.json")
        self.assertTrue(report["all_cameras_registered"])
        self.assertEqual(report["overlap"]["unique_box_xy"],215)
        self.assertEqual(report["overlap"]["total_submitted"],783)
        for r in report["units"].values():
            self.assertEqual(r["by_group"]["additional_registered"]["conflict"],r["submitted"])
            self.assertEqual(r["by_group"]["original_four"]["all_cameras_behind"],r["submitted"])
        bad=next(target.rglob("prediction.npz"))
        with bad.open("ab") as h:
            h.write(b"changed")
        with self.assertRaisesRegex(ValueError,"Frozen file changed"):
            runner.frozen_submissions(summary,[target],previous,original)


if __name__=="__main__":
    unittest.main()

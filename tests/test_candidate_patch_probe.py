from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from e1 import policy
from e1.io import read_json,sha
from e1.prepare import _read,_resize,_roi
from experiments import candidate_patch_match as match,candidate_patch_probe as probe,target_heldout_audit as old
from experiments.heldout_surface_truth import atomic_json,HELD
from experiments.interface_geometry import digest


def rig(centers):
    poses=np.stack([np.eye(4)]*len(centers));poses[:,0,3]=-np.array(centers)
    return poses


class ProbeTest(unittest.TestCase):
    def test_flat_and_rotation_cannot_discriminate(self):
        uv=np.array([[100.,100.],[140.,120.]])
        K=np.array([[150.,0,128.],[0,150.,128.],[0,0,1.]])
        im=np.zeros((256,256),np.float32);p=rig([-.2,-.12,.12,.2])
        args=(uv,np.array([[1.,1.5]]*2),K)
        r=match.classify(im,[im]*4,*args,p,np.zeros(4),np.zeros((2,2,2),np.int8))
        self.assertTrue((r["center_gap_px"]>4).any());self.assertFalse(r["verdict"].any())
        im=np.random.default_rng(5).uniform(0,255,(256,256)).astype(np.float32)
        r=match.classify(im,[im]*4,*args,rig([0]*4),np.zeros(4),np.zeros((2,2,2),np.int8))
        self.assertLess(np.nanmax(r["center_gap_px"]),1.e-8);self.assertFalse(r["verdict"].any())

    def test_real_and_generated_cli_and_pixel_calibration(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);assets=root/"assets";scene="scan40";raw=assets/"data"/scene;imgs=raw/"image";imgs.mkdir(parents=True)
            K=np.array([[150.,0,128.],[0.,150.,128.],[0,0,1.]])
            roi,transform=_roi(dict(size=[1600,1200]),(1200,1600))
            centers={25:0.,22:-.02,28:.02,23:-.20,24:-.12,26:.12,27:.20}
            rgb=np.random.default_rng(17).integers(0,256,(256,256,3),np.uint8)
            pics={}
            for cid,c in centers.items():
                frame=cv2.warpAffine(rgb,np.array([[1.,0,-150*c],[0,1,0.]]),(256,256))
                large=np.zeros((1200,1600,3),np.uint8)
                large[:,200:1400]=cv2.resize(frame,(1200,1200),interpolation=cv2.INTER_NEAREST)
                name=imgs/f"{cid:06d}.png"
                _,data=cv2.imencode(".png",cv2.cvtColor(large,cv2.COLOR_RGB2BGR));data.tofile(name)
                pics[cid]=_resize(_read(name,3),roi)
            np.savez(raw/"cameras.npz",**{f"world_mat_{i}":np.linalg.inv(transform)@K@rig([1000*c])[0,:3] for i,c in centers.items()})
            hashes=(sha(raw/"cameras.npz"),*[sha(imgs/f"{i:06d}.png") for i in (22,25,28)])
            sidefiles={f"{scene}/image/{i:06d}.png":((imgs/f"{i:06d}.png").stat().st_size,sha(imgs/f"{i:06d}.png")) for i in HELD}
            sidepatch=patch.dict(probe.side.HELDOUT_FILES,sidefiles);sidepatch.start();self.addCleanup(sidepatch.stop)
            pins=patch.dict(old.HASHES,{40:hashes});pins.start();self.addCleanup(pins.stop)
            src=assets/"runs/dtu_e1"/scene;src.mkdir(parents=True);views=np.stack([pics[i] for i in (25,22,28)])
            ks=np.stack([K]*3);ps=rig([centers[i] for i in (25,22,28)])
            np.savez(src/"features.npz",images=views,K=ks,w2c=ps,matches=np.empty((0,5)))
            feature=sha(src/"features.npz");atomic_json(src/"features.json",dict(stage="complete",ids=[25,22,28],scan=40,sha256=feature))
            ds=assets/"runs/weighted"/scene;ds.mkdir(parents=True)
            np.savez(ds/"spatial_median.npz",depth=np.full((256,256),1.5));np.savez(ds/"joint_median.npz",depth=np.ones((256,256)))
            atomic_json(ds/"summary.json",dict(scan=40,source=feature))
            weak=np.zeros((256,256),bool);weak[100:124,100:124]=True;uv=policy.target_features(dict(images=views,weak=weak))
            rel=Path("scan40/adapter/seed23/positive");base=root/"rgb"/rel;clip=base/"attempt";(clip/"frames").mkdir(parents=True)
            rgb16=np.stack([pics[HELD[j//4]] for j in range(16)]);p16=rig([centers[HELD[j//4]] for j in range(16)])
            for j,im in enumerate(rgb16):Image.fromarray(im).save(clip/"frames"/f"{j:03d}.png")
            fh=digest(rgb16);atomic_json(clip/"generation.json",dict(status="complete",frames_sha256=fh))
            atomic_json(base/"generated.json",dict(folder="attempt",generation_sha256=sha(clip/"generation.json")))
            atomic_json(base/"metrics.json",{})
            atomic_json(base/"complete.json",dict(generated=sha(base/"generated.json"),metrics=sha(base/"metrics.json"),
                        identity=dict(input_sha256=feature)))
            folder=root/"pose"/rel/"direct";folder.mkdir(parents=True)
            np.savez(folder/"initial-and-targets.npz",weak=weak,target_uv=uv,K=ks,w2c=ps)
            np.savez(folder/"tracks.npz",poses=p16);atomic_json(folder/"diagnostics.json",dict(readout=dict(frame_checks=[dict(reason="ok",held_p90_px=0.)]*16)))
            atomic_json(folder/"manifest.json",dict(reference=scene,source=feature,protocol=dict(weak_window=[100,100,24,24]),
                  generated=sha(base/"generated.json"),frames=fh,entry="adapter",seed=23,motion="positive"))
            outs={k:sha(folder/k) for k in ("initial-and-targets.npz","tracks.npz","diagnostics.json")}
            atomic_json(folder/"geometry-complete.json",dict(manifest=sha(folder/"manifest.json"),outputs=outs))
            # One of the archived target pixels has no original R20 score in this fixture.
            r20=root/"r20";r20.mkdir();np.savez(r20/"choice.npz",uv=uv)
            atomic_json(r20/"frozen.json",dict(identity=dict(scene=scene),choice_sha=sha(r20/"choice.npz")))
            hh=sha(r20/"frozen.json");atomic_json(r20/"score-fixture.json",dict(freeze=hh,points=[dict(x=int(x),y=int(y)) for x,y in uv[1:]]))
            atomic_json(r20/"cohort.json",dict(units=[dict(path=str(r20/"frozen.json"),sha=hh)]))
            args=["--assets",str(assets),"--pose-root",str(root/"pose"),"--out",str(root/"out"),"--scans","40","--full-weighted"]
            with patch.object(sys,"argv",["probe","audit",*args,"--r20-cohort",str(r20/"cohort.json")]):probe.main()
            rec=read_json(next((root/"out").glob("cohort-audit-*.json")))["seed_audits"][scene]
            self.assertEqual(rec["eroded_pixels"],400);self.assertEqual(rec["r20"]["pretruth_unique"],len(uv))
            self.assertEqual(rec["r20"]["posttruth_unique"],len(uv)-1)
            for mode in ("real","generated"):
                with patch.object(sys,"argv",["probe",mode,*args,"--predict-only","--interface",str(root/"rgb")]):probe.main()
            d=root/"truth"/scene;d.mkdir(parents=True);maps=[]
            for cid in centers:
                name=d/f"{cid}.pfm"
                with name.open("wb") as h:
                    h.write(b"Pf\n1600 1200\n-1\n");np.full((1200,1600),1000,"<f4").tofile(h)
                maps.append(dict(camera=cid,pfm=name.name,sha256=sha(name)))
            atomic_json(d/"truth.json",dict(scan=40,cameras_sha256=hashes[0],held_out=HELD,views=maps))
            paths=[next((root/"out").glob(f"cohort-{m}-*.json")) for m in ("real","generated")]
            with patch.object(sys,"argv",["probe","score",*args,"--cohort",*map(str,paths),"--truth-root",str(d.parent)]):probe.main()
            report=read_json(next((root/"out").glob("summary-*.json")))
            a,b=[r["subsets"]["global_grid"] for r in report["rows"]]
            self.assertGreater(a["correct_joint"],500);self.assertEqual(a["incorrect_joint"],0)
            self.assertLess(a["selected_mae_mm"],a["spatial_mae_mm"])
            self.assertLess(max(a["geometry_check"]["raw_projection_max_px_by_camera"]),1e-5)
            self.assertGreater(a["geometry_check"]["fraction_true_higher_than_shifted"],.95)
            self.assertEqual(a["decided"],b["decided"]);self.assertEqual(a["selected_mae_mm"],b["selected_mae_mm"])

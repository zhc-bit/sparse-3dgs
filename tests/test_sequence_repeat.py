from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from e1.io import read_json
from experiments import candidate_patch_match as matcher,sequence_repeat as probe,sequence_pose as stream
from experiments.candidate_track_replay import ident
from experiments.heldout_surface_truth import HELD,atomic_json
from experiments.interface_geometry import digest


class SequenceTest(unittest.TestCase):
    def test_protocol_registration_does_not_use_new_seeds(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(out=Path(tmp),r23_root=[],interface=[])
            x,y=np.meshgrid(8+8*np.arange(30),8+8*np.arange(30));uv=np.c_[x.ravel(),y.ravel()]
            def pointer(root,scene,src):
                return dict(scene=scene,branch=src,source=dict(source=dict(frames="rgb23")),sha=scene+src)
            def chart(p):
                z=np.ones((900,2));z[:,0]=1.1
                if p["scene"]=="scan24":z[:3]=[1.,1.1]
                picked=np.zeros(900,bool)
                if p["branch"]=="generated" and p["scene"] in ("scan40","scan106"):picked[0]=True
                if p["branch"]=="real" and p["scene"]=="scan24":picked[:3]=True
                return dict(uv=uv,candidates_m=z,select_joint=picked,original_input_state=np.zeros((900,2,2),np.int8))
            def generated(roots,scene,seed):
                self.assertEqual(seed,23)
                return None,dict(pixels="rgb23",condition="fixed")
            views={25:(None,None,np.ones((256,256)))}
            with (patch.object(probe,"grid_files",side_effect=pointer),patch.object(probe,"chart",side_effect=chart),
                  patch.object(probe.stream,"source",side_effect=generated),patch.object(probe,"scene_data",return_value={}),
                  patch.object(probe,"maps",return_value=(views,"hash"))):
                probe.register(a);probe.register(a)
            reg,h=probe.protocol(a)
            self.assertEqual([r["xy"] for r in reg["discovery_targets"]],[[8,8],[8,8]])
            self.assertEqual(len(reg["real_harm_targets"]),3)
            self.assertEqual(set(reg["seeds"]),{23,42,71})

    def test_static_and_reversed_rgb_keep_poses_fixed_and_audit_real_mistake(self):
        with TemporaryDirectory() as tmp:
            a=SimpleNamespace(out=Path(tmp))
            K=np.array([[150.,0,128.],[0,150.,128.],[0,0,1.]])
            E=np.stack([np.eye(4)]*4);E[:,0,3]=[-.20,-.12,.12,.20]
            ref=np.random.default_rng(5).integers(0,256,(256,256,3),np.uint8)
            images=np.stack([cv2.warpAffine(ref,np.array([[1.,0,150*e[0,3]],[0.,1,0]]),(256,256)) for e in E])
            uv=np.array([[64.,96.],[128.,128.],[160.,96.],[184.,128.]])
            z=np.tile([[1.25,1.]],(4,1));state=np.zeros((4,2,2),np.int8);noise=np.zeros(4)
            baseline=matcher.classify(matcher.gray(ref),[matcher.gray(i) for i in images],uv,z,K,E,noise,state)
            self.assertTrue(baseline["select_joint"].all())
            gt=np.ones((256,256));gt[96,64]=1.25
            views={25:(K,np.eye(4),gt),**{c:(K,e,np.ones((256,256))) for c,e in zip(HELD,E)}}
            scene="scan40";source=dict(sha="R23")
            reg=dict(scenes={scene:dict(real=source,generated=source,coordinates_sha=digest(uv),
                    eligible_grid_sha=digest(np.ones(4,bool)),gt_hash="gth")},
                discovery_targets=[dict(scene=scene,xy=[128,128])],real_harm_targets=[dict(scene=scene,xy=[64,96])])
            rx=dict(K=np.stack([K]*3),images=np.stack([ref]*3))
            def frames(args,scene,seed,sc,f):
                return images,E,noise,dict(frames="fixtures") if seed=="real" else dict(sample=dict(pixels="seed"+str(seed)))
            with (patch.object(probe,"chart",return_value=baseline),patch.object(probe,"scene_data",return_value=rx),
                  patch.object(probe,"frames",side_effect=frames),patch.object(probe,"maps",return_value=(views,"gth"))):
                for s in ("real",23,42,71):
                    probe.freeze(a,scene,s,reg,"lock");probe.score(a,scene,s,reg,"lock")
                probe.report(a,reg,"lock")
            score=read_json(a.out/"predictions/scan40/real/paired-scores.json")
            p=next(p for p in score["points"] if p["registered"])
            self.assertEqual(p["abs_joint_error_mm"],250.)
            self.assertEqual(p["orders"]["ordered"]["verdict"],1)
            self.assertFalse(p["static_reproduces_ordered_verdict"])
            self.assertFalse(p["reverse_reproduces_ordered_verdict"])
            self.assertEqual(p["calibrated_side_pfm_visibility"]["23"]["ref25_surface"]["state"],"behind")
            d=a.out/"predictions/scan40/42"
            ids=[read_json(d/name/"frozen.json")["identity"] for name in probe.ORDERS]
            self.assertEqual(len({r["poses"] for r in ids}),1);self.assertEqual(len(set(ids[1]["applied_images"])),1)
            self.assertEqual(ids[0]["applied_images"][::-1],ids[2]["applied_images"])
            report=read_json(next(a.out.glob("summary-*.json")));self.assertFalse(report["complete"])

    def test_new_pose_fit_uses_old_anchor_partition_and_fixed_ransac(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);base=root/"old";base.mkdir();scene="scan40"
            features=root/"assets/runs/dtu_e1"/scene/"features.npz";features.parent.mkdir(parents=True)
            xy=np.array([[20.,30.],[25.,45.],[90.,60.]])
            snap=dict(anchor_uv=xy,anchor_xyz=np.c_[xy,np.ones(3)],weak=np.zeros((256,256),bool))
            img=np.zeros((3,256,256,3),np.uint8);np.savez(features,images=img)
            np.savez(base/"initial-and-targets.npz",**snap)
            uv,xyz,held=stream.pose_probe.anchors(snap,snap);np.savez(base/"anchors.npz",anchor_uv=uv,anchor_xyz=xyz,held=held)
            atomic_json(base/"geometry-complete.json",{"test":True})
            fh=stream.sha(features);outputs={k:stream.sha(base/k) for k in ("initial-and-targets.npz","anchors.npz")}
            m=dict(generated="first",source=fh,frames="old")
            def sample(roots,scene,seed):
                return np.zeros((16,256,256,3),np.uint8),dict(condition="same",pixels="old" if seed==23 else "new",generation="first",input_features=fh)
            def fit(cfg,reader,data,init,rgb,models):
                self.assertEqual((reader,cfg.seed),("learned",23))
                return np.stack([np.eye(4)]*16),[dict(reason="ok",held_p90_px=.1)]*16,dict(anchor_uv=uv)
            args=SimpleNamespace(assets=root/"assets",out=root/"new",interface=[],pose_root=[],mast_repo=None,mast_weights=None)
            with (patch.object(stream,"source",side_effect=sample),patch.object(stream,"base",return_value=(base,dict(outputs=outputs),m)),
                  patch.object(stream.geom,"pose_for",side_effect=fit) as fn):
                stream.fit(args,scene,71,[]);stream.fit(args,scene,71,[])
                self.assertEqual(fn.call_count,1)

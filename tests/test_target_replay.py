from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from e1 import controlled, initialize, policy, readout
from e1.io import read_json, write_json
from experiments import real, target_replay as tr


class TargetCorrespondenceTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)

    def test_direct_and_learned_arbitrary_seed_and_rgb_order(self):
        rng=np.random.default_rng(23)
        im=rng.integers(0,255,(64,64,3),dtype=np.uint8)
        frames=[np.roll(im,k,axis=1) for k in range(5)]
        gray=[cv2.cvtColor(x,cv2.COLOR_RGB2GRAY) for x in frames]
        pts=np.array([[19.,22.],[34.,34.],[0.,0.]])
        with TemporaryDirectory() as temp:
            out=Path(temp)
            direct=tr.TargetTracker("direct",frames,None,[],out)
            xy=direct(gray,3,pts)
            for j in range(5):
                if j!=3:
                    np.testing.assert_allclose(xy[j],readout._tracks([gray[3],gray[j]],0,pts)[1],equal_nan=True)
            self.assertTrue(np.isnan(xy[3,2]).all())
            def paired(args,ref,ordered,p,key,net):
                self.assertTrue(np.array_equal(ref,frames[3]))
                self.assertEqual([tr.geo.digest(f) for f in ordered],[tr.geo.digest(frames[j]) for j in (0,1,2,4)])
                return np.stack([p+np.array([j-3,0]) for j in (0,1,2,4)])
            with patch.object(tr.geo,"cached_matches",side_effect=paired):
                for mode in ("learned","refined"):
                    matcher=tr.TargetTracker(mode,frames,None,[],out)
                    arr=matcher(gray,3,pts)
                    for j in range(5):
                        np.testing.assert_allclose(arr[j,:2],pts[:2]+[j-3,0],atol=.15)
                    self.assertTrue(np.isnan(arr[:,2]).all())
                    self.assertEqual(matcher.calls[0]["seed"],3)
                    self.assertEqual(matcher.calls[0]["kind"],"hidden")

    def test_frozen_full_pipeline_and_hidden_seeds(self):
        world=dict(seed=23,turns=0,weak_z=1.90,has_card=True)
        scene=controlled.observations(world)
        init=initialize.initialize(**{k:scene[k] for k in ("images","K","w2c","matches","mono","labels")})
        route=policy.motion("right",.38)
        frames=controlled.audit_frames(world,route)
        checks=[dict(reason="ok",held_p90_px=0.) for f in frames]
        with TemporaryDirectory() as temp:
            root=Path(temp);parent=root/"original";parent.mkdir()
            receipt=parent/"geometry-complete.json"
            uv=init["anchor_uv"]
            u,v=np.rint(uv).astype(int).T;bg=~scene["weak"][v,u]
            stored=readout.read_video(scene["images"][0],frames,scene["K"][0],init["anchor_xyz"][bg],uv[bg],
                policy.target_features(scene),scene["hidden_box"],reference_depth=init["depth"],
                verified_camera=(route,checks),trace_tracks=True)
            stored.pop("diagnostics")
            pred,_=policy.update(scene,init,stored)
            real.save(parent/"tracks.npz",**stored);real.save(parent/"prediction.npz",**pred)
            write_json(receipt,dict(fixture=True))
            unit=SimpleNamespace(scene=scene,init=init,frames=frames,poses=route,checks=checks,parent=parent,
                                 receipt=receipt,out=root/"paired",unit="controlled-known",key=None)
            a=SimpleNamespace(assets=root,out=root,cache=None,mast_repo=None,mast_weights=None,
                              source="interface",reference="controlled",pose_reader="known")
            old=tr.predict(a,unit,"chain",[])
            new=tr.predict(a,unit,"direct",[])
            self.assertGreater(old["weak_seed_candidates"],0)
            self.assertGreater(old["hidden_seed_candidates"],0)
            self.assertTrue(any(c["seed"]>0 for c in old["seed_sets"]))
            self.assertEqual(old["seed_sets"],new["seed_sets"])
            self.assertEqual(old["fixed"],new["fixed"])
            self.assertEqual(new,tr.predict(a,unit,"direct",[]))
            file=tr.score(a,unit,"direct")
            score=read_json(unit.out/"direct"/file)
            self.assertEqual(set(score["scores"]),{"card","empty"})
            self.assertEqual(score["frozen_geometry"],tr.sha(unit.out/"direct"/"geometry-complete.json"))

    def test_fewer_than_three_poses_never_loads_target_matcher(self):
        rng=np.random.default_rng(3);im=rng.integers(0,255,(64,64,3),dtype=np.uint8)
        poses=np.repeat(np.eye(4)[None],4,axis=0);poses[2:]=np.nan
        checks=[dict(reason="ok",held_p90_px=0.)]*2+[dict(reason="anchor_support")]*2
        def bad(*args):
            self.fail("No target matching should be run when poses are insufficient")
        r=readout.read_video(im,np.stack([im]*4),np.array([[70.,0,32],[0,70,32],[0,0,1.]]),
                    np.zeros((0,3)),np.zeros((0,2)),np.array([[30.,30.]]),np.array([[-.1,-.1,.8],[.1,.1,1.2]]),
                    verified_camera=(poses,checks),trace_tracks=True,target_tracker=bad)
        self.assertEqual(r["diagnostics"]["valid_poses"],2)
        self.assertEqual(len(r["weak_xyz"])+len(r["hidden_xyz"]),0)


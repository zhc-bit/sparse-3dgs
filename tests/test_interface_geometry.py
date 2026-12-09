"""Exercise geometry and partial depth labels without downloading DTU or model weights."""
import argparse
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from e1 import controlled
from e1.io import read_json,sha,write_json
from e1.prepare import _roi
from experiments import calibrated_video_control as control, cami_interface as frontend
from experiments import interface_geometry as geo, verified_visibility as visibility
from experiments.dtu import HASHES,hashes
from experiments.real import save


class GeometryInterface(unittest.TestCase):
    def test_development_reference_allowlist_and_feature_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=controlled.observations(dict(seed=23,turns=0,weak_z=1.9,has_card=True))
            args=argparse.Namespace(assets=root,features=None,raw_scan=None)
            for ref in frontend.DEVELOPMENT_REFERENCES:
                args.reference=ref
                i=frontend.development_scan(ref)
                f=root/"runs/dtu_e1"/ref;f.mkdir(parents=True)
                save(f/"features.npz",**{k:data[k] for k in ("images","K","w2c","matches","mono")})
                meta=dict(stage="complete",scan=i,ids=[25,22,28],inputs=HASHES[i],sha256=sha(f/"features.npz"))
                write_json(f/"features.json",meta)
                self.assertEqual(frontend.reference(args)[2],meta["sha256"])
                write_json(f/"features.json",dict(meta,inputs=list(reversed(HASHES[i]))))
                with self.assertRaisesRegex(ValueError,"input hashes"):
                    frontend.reference(args)
            for i in (55,63,65,69,83,97,105,110,114,118,122):
                args.reference=f"scan{i}"
                with self.assertRaisesRegex(ValueError,"Undeclared"):
                    frontend.reference(args)

    def test_depth_labels_have_explicit_unknowns(self):
        K=controlled.K; E=np.eye(4); front=np.ones((256,256))
        positions=np.array([[0,0,.8],[0,0,1.],[0,0,1.5]])
        test=visibility.depth_test(positions,(K,E,front),.005)
        self.assertEqual(test["seen"].tolist(),[False,True,False])
        self.assertEqual(test["free"].tolist(),[True,False,False])
        self.assertEqual(test["behind"].tolist(),[False,False,True])
        box=np.array([[-.4,-.4,1.9],[.4,.4,2.1]])
        self.assertIsNone(visibility.hidden_grid(box,{25:(K,E,front)},[],.005))
        views={i:(K,E,front) for i in (25,22,28)}
        views[30]=(K,E,2*front)
        hidden=visibility.hidden_grid(box,views,[30],.005)
        self.assertTrue(np.any(np.isfinite(hidden)))
        self.assertTrue(np.allclose(hidden[np.isfinite(hidden)],2.))
        with_missing=front.copy();with_missing[124:132,124:132]=0
        self.assertFalse(visibility.depth_test(positions,(K,E,with_missing),.005)["valid"].any())

    def test_replay_and_control_with_simulated_calibrated_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp); scan=root/"data/scan24"; scan.mkdir(parents=True)
            fake=controlled.observations(dict(seed=23,turns=0,weak_z=1.9,has_card=True))
            ids=[25,22,28]; transforms={}
            _,crop=_roi(dict(size=[1600,1200]),(1200,1600))
            for i,k,e in zip(ids,fake["K"],fake["w2c"]):
                e=e.copy();e[:3,3]*=1000
                transforms[f"world_mat_{i}"]=np.linalg.inv(crop)@k@e[:3]
            np.savez(scan/"cameras.npz",**transforms)
            f=root/"runs/dtu_e1/scan24";f.mkdir(parents=True)
            save(f/"features.npz",**{k:fake[k] for k in ("images","K","w2c","matches","mono")})
            write_json(f/"features.json",dict(stage="complete",scan=24,ids=ids,inputs=HASHES[24],sha256=sha(f/"features.npz")))
            args=argparse.Namespace(reference="scan24",assets=root,features=None,raw_scan=None)
            scene,init,source=frontend.reference(args)
            base=root/"samples/scan24/official/seed23/positive"
            clip=base/"attempt"; (clip/"frames").mkdir(parents=True)
            frames=np.repeat(scene["images"][0:1],16,axis=0)
            for j,im in enumerate(frames):
                Image.fromarray(im).save(clip/f"frames/{j:03d}.png")
            route=frontend.trajectory("positive")
            save(clip/"conditioned.npz",RT=route,K=np.repeat(fake["K"][:1],16,axis=0),
                c2w=np.linalg.inv(route),first_image_normalized=frames[0].astype("float32")/127.5-1)
            write_json(clip/"conditioning.json",dict(caption=["fixture"]))
            write_json(clip/"generation.json",dict(status="complete",frames_sha256=geo.digest(frames)))
            write_json(base/"generated.json",dict(folder=clip.name,generation_sha256=sha(clip/"generation.json"),
                      conditioned_sha256=sha(clip/"conditioned.npz"),caption_sha256=sha(clip/"conditioning.json")))
            write_json(base/"metrics.json",frontend.summarize_clip(clip,scene,init,frames,geo.digest(frames),route))
            ident=dict(reference_sha256=geo.digest(frames[0]),input_sha256=source,seed=23,entry="official",
                       motion="positive",reference="scan24")
            write_json(base/"complete.json",dict(identity=ident,metrics=sha(base/"metrics.json"),
                                                 generated=sha(base/"generated.json")))
            pfm=root/"25.pfm"
            with pfm.open("wb") as fo:
                fo.write(b"Pf\n1600 1200\n-1\n");np.full((1200,1600),1900,"<f4").tofile(fo)
            h,crc=hashes(pfm)
            write_json(str(pfm)+".json",dict(sha256=h,crc=crc,bytes=pfm.stat().st_size,
                                             entry="scan24/depth_map_0025.pfm"))
            argv=["replay","--assets",str(root),"--interface",str(root/"samples"),"--out",str(root/"output"),
                  "--reference","scan24","--entry","official","--motions","positive","--reference-pfm",str(pfm)]
            # Every generated test frame is the reference; exact same-pixel anchors
            # stand in only for descriptor inference. All four camera/geometry paths run.
            def known_matches(args,ref,frames,uv,ident,model):
                return np.tile(uv[None],(len(frames),1,1))
            with patch("sys.argv",argv),patch.object(geo,"cached_matches",side_effect=known_matches):
                geo.main()
                geo.main()
            summaries=list((root/"output/scan24/official/seed23").glob("summary-*.json"))
            rows=read_json(summaries[0])["rows"]
            self.assertEqual({r["reader"] for r in rows},set(geo.READERS))
            self.assertTrue(all(r["scores"]["weak"]["valid"]>0 and r["scores"]["hidden_recall"] is None for r in rows))
            self.assertTrue(all(r["hidden_cells"]==0 for r in rows))
            self.assertTrue(all(r.get("first_pose_difference_from_interface") is None for r in rows))
            command=["controls","--assets",str(root),"--out",str(root/"controls"),"--cameras","22","28",
                     "--readers","chain","direct","--reference-pfm",str(pfm)]
            with patch("sys.argv",command):
                control.main()
            m=read_json(root/"controls/calibrated/scan24-22-28/known/geometry.json")
            self.assertFalse(m["feasible_frame_count"])
            self.assertEqual(m["direction"]["valid"],2)

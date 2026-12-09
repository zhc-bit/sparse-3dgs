import hashlib
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import unittest

from experiments import round3_archive as arc


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(arc.encoded(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Round3Archive(unittest.TestCase):
    def test_incomplete_and_immutable_snapshot(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root=Path(temp).resolve()
            (root/"logs").mkdir();(root/"logs/run.log").write_text("started\n",encoding="utf8")
            (root/"logs/network.pt").write_bytes(b"sample large model")
            a=arc.audit(root)
            self.assertEqual(len(a.rows["video"]),24)
            self.assertEqual(len(a.rows["official_DTU"]),4)
            self.assertEqual(len(a.rows["E2_input_rays"]),6)
            r=arc.snapshot(a)
            self.assertEqual(r["status"],"partial");self.assertTrue(r["required_blockers"])
            f=Path(r["archive"]);self.assertEqual(arc.verify(f),2)
            with tarfile.open(f) as t:
                self.assertEqual(set(t.getnames()),{"logs/run.log","snapshot/summary.json","snapshot/members.json"})
            bad=root/"bad.tgz"
            with tarfile.open(bad,"w:gz") as t:
                members={};arc.add_bytes(t,members,"run.log",b"x")
                arc.add_bytes(t,members,"snapshot/members.json",arc.encoded({"members":{}}))
            with self.assertRaisesRegex(ValueError,"hashes"):
                arc.verify(bad)

    def test_full_clip_chain_then_pixel_corruption(self):
        from PIL import Image
        with TemporaryDirectory(dir=Path(__file__).parent) as temp:
            root=Path(temp).resolve();a=arc.Audit(root)
            e=root/"metrics/route3";c=root/"metrics/interface/scan24/official/seed101/positive"
            p=e/"protocol.json";dump(p,{"sha256":"prot","protocol":{"scenes":{"scan24":{"questions":"qq"}}}})
            gen=c/"attempt-1";(gen/"frames").mkdir(parents=True)
            rgb=hashlib.sha256()
            for j in range(16):
                im=Image.new("RGB",(1,1),(j,j,0));rgb.update(im.tobytes());im.save(gen/f"frames/{j:03d}.png")
            h=rgb.hexdigest();g=dump(gen/"generation.json",dict(status="complete",frames_sha256=h))
            cond=dump(gen/"conditioning.json",{});(gen/"conditioned.npz").write_bytes(b"cond")
            generated=dump(c/"generated.json",dict(folder=gen.name,generation_sha256=g,caption_sha256=cond,
                                                   conditioned_sha256=a.hash(gen/"conditioned.npz")))
            metric=dump(c/"metrics.json",dict(frame_digest=h))
            cfg=dict(entry="official",reference="scan24",motion="positive",seed=101)
            receipt=dump(c/"complete.json",dict(identity=cfg,generated=generated,metrics=metric))
            sample=dict(identity=cfg,query_receipt=receipt,generation=generated,frame_hash=h,conditions_sha="cc")
            q=e/"queries/scan24/101/positive";q.mkdir(parents=True)
            (q/"poses.npz").write_bytes(b"poses");(q/"readout.npz").write_bytes(b"readout")
            pose=dump(q/"pose.json",dict(identity=dict(sample=sample),archive=a.hash(q/"poses.npz")))
            dump(q/"frozen.json",dict(identity=dict(protocol="prot",questions="qq",sample=sample,pose_sha=pose),
                                    readout_sha=a.hash(q/"readout.npz"),valid_pose_exposures=4))
            self.assertEqual(arc.video_unit(a,e,root/"metrics/interface",24,101,"positive")["frames"],h)
            Image.new("RGB",(1,1)).save(gen/"frames/004.png")
            with self.assertRaisesRegex(ValueError,"RGB"):
                arc.video_unit(a,e,root/"metrics/interface",24,101,"positive")


if __name__=="__main__":
    unittest.main()

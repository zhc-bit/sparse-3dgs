"""Four-reader replay on rendered, explicitly synthetic archive data."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from e1 import controlled
from e1.io import load_npz, project, read_json, sha, write_json
from e1.run import execute, parser
from experiments.pose_probe import anchors
from experiments.replay_geometry import READERS, replay


class ReplayFixture(unittest.TestCase):
    def test_frozen_pixels_through_all_four_readers_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "cases/c0"
            twin = root / "cases/alt0"
            world = controlled.create(case)
            controlled.create(twin,far=True,empty=True)
            shutil.copyfile(case / "input/scene.npz", twin / "input/scene.npz")
            meta = read_json(twin / "audit/world.json")
            meta["input_sha256"] = sha(twin/"input/scene.npz")
            write_json(twin/"audit/world.json", meta)
            run = root / "runs/cami_main/slot-0"
            fixture = root / "fixture.txt"
            fixture.write_text("Synthetic archive for unit tests", encoding="utf-8")
            def render(args, data, route, folder):
                frames = controlled.audit_frames(world, route)
                (folder/"frames").mkdir(parents=True)
                for i, image in enumerate(frames):
                    Image.fromarray(image).save(folder/f"frames/{i:03d}.png")
                write_json(folder/"generation.json", dict(status="complete",seed=23,
                    model_units_per_metre=1.,checkpoint_sha256=sha(fixture),K_opencv=data["K"][0],
                    command_w2c_metres=route, ray_principal_point=data["K"][0,:2,2]+.5,
                    reference_sha256=hashlib.sha256(data["images"][0].tobytes()).hexdigest(),
                    frames_sha256=hashlib.sha256(frames.tobytes()).hexdigest()))
                return frames
            args = parser().parse_args(["--input",str(case/"input/scene.npz"),"--out",str(run),
                "--backend","cami","--baseline",".38","--fixed","right","--model-scale","1",
                "--checkpoint",str(fixture),"--repo",str(root)])
            with patch("e1.run.request_video",side_effect=render):
                state = execute(args)
            self.assertEqual(state["status"],"complete")
            src = run / state["policies"]["fixed"]["directory"]
            data = load_npz(case/"input/scene.npz")
            _,xyz,_ = anchors(data,load_npz(run/"initial.npz"))
            poses = np.array(read_json(src/"command.json")["w2c"])
            # Exact synthetic anchor correspondences are a positive unit-test control.
            tracks = np.stack([project(xyz,data["K"][0],pose)[0] for pose in poses])
            probe = root / "runs/pose_probe_cami_main/slot0-fixed.npz"
            probe.parent.mkdir()
            np.savez_compressed(probe,learned_tracks=tracks)
            gen = read_json(src/"clip/generation.json")
            write_json(probe.with_suffix(".json"),dict(raw=sha(probe),digest=gen["frames_sha256"]))
            for reader in READERS:
                with self.subTest(reader=reader):
                    row = replay(root,root/"out","cami_main",0,"fixed",reader)
                    self.assertGreater(row["valid_poses"],2)
                    self.assertGreater(row["hidden_cells"],0)
                    if reader in ("chain", "learned", "refined"):
                        self.assertGreater(row["scores"]["card"]["hidden"]["recall"],0)
                    self.assertGreater(row["scores"]["empty"]["hidden"]["false_m2"],0)
                    self.assertEqual(row["protected"]["protected_changed_m2"],0)
                    if reader=="chain":
                        self.assertIsNone(row["first_difference"]["prediction"])
                        self.assertIsNone(row["first_difference"]["tracks"])
                    self.assertEqual(row,replay(root,root/"out","cami_main",0,"fixed",reader))
            with (root/"out/cami_main/chain/slot0-fixed/prediction.npz").open("ab") as out:
                out.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Completed unit changed"):
                replay(root,root/"out","cami_main",0,"fixed","chain")

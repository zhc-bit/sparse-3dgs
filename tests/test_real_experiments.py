import importlib.util
import io
from contextlib import redirect_stdout
from pathlib import Path
import tempfile
import unittest

import numpy as np

from e1.io import read_json, sha, write_json
from experiments import gate, real, weighted


class RealProtocolTest(unittest.TestCase):
    def test_folds_keep_rounded_pixels_together_across_sources(self):
        m = np.array([[1, 31.75, 12, 13, 12], [2, 32.25, 12, 52, 12],
                      [1, 31, 12, 14, 12]], float)
        np.testing.assert_array_equal(real.folds(m), [1, 1, 0])
        np.testing.assert_array_equal(weighted.shared_pixels(m[:1, 1:3], m[1:, 1:3]),
                                      [True, False])

    def test_vote_requires_visibility_and_honors_veto(self):
        old = np.full((2, 4), .02)
        new = np.array([[0., 0., 0., 0.], [0., .04, .04, 0.]])
        valid = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], bool)
        policies = gate.decisions(old, new, valid)
        np.testing.assert_array_equal(policies["one_or_more"], [1, 0, 1, 0])
        np.testing.assert_array_equal(policies["both"], [1, 0, 0, 0])

    def test_shared_support_and_frozen_file_guard(self):
        scores = real.metrics({"a": [np.array([1., np.nan])], "b": [np.array([3., 9.])]})
        self.assertEqual(scores["b"]["mae_mm"], 3)
        self.assertEqual(scores["a"]["coverage"], .5)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs/dtu_e1/scan24"
            folder.mkdir(parents=True)
            np.savez(folder / "features.npz", x=np.ones(2))
            write_json(folder / "features.json", dict(scan=24, ids=real.IDS,
                                                       sha256="mismatch", stage="complete"))
            with self.assertRaises(ValueError):
                real.main(["holdout", "--root", tmp, "--scan", "24"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_cpu_replay_from_frozen_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "runs/dtu_e1/scan24"
            folder.mkdir(parents=True)
            y, x = np.indices((256, 256))
            mono = 1.0 + x / 500 + y / 700
            camera = np.array([[220., 0., 127.5], [0., 220., 127.5], [0., 0., 1.]])
            poses = np.tile(np.eye(4), (3, 1, 1))
            poses[1:, 0, 3] = [-.03, .03]
            pairs = []
            for i in (1, 2):
                for v in range(16, 240, 32):
                    for u in range(16 + (i - 1) * 3, 240, 32):
                        pairs.append([i, u, v, u + 220 * poses[i, 0, 3] * mono[v, u], v])
            path = folder / "features.npz"
            np.savez(path, images=np.zeros((3, 256, 256, 3), np.uint8), mono=mono,
                     K=np.stack([camera] * 3), w2c=poses, matches=np.array(pairs))
            digest = sha(path)
            write_json(folder / "features.json",
                       dict(scan=24, ids=real.IDS, sha256=digest, stage="complete"))
            runs = Path(tmp) / "replay"
            opts = ["--root", tmp, "--scan", "24", "--device", "cpu", "--runs", str(runs)]
            with redirect_stdout(io.StringIO()):
                real.main(["holdout", *opts])
                weighted.main(["spatial", *opts])
                weighted.main(["crosscam", *opts])
                gate.main(["predict", *opts])
            self.assertEqual(sha(path), digest)
            self.assertFalse((folder / "initial.npz").exists())
            for name in ["weighted", "crosscam"]:
                rows = read_json(runs / name / "scan24/summary.json")["results"]
                self.assertLess(rows["joint_median"]["mae_mm"], .01)
            predictions = runs / "photo_gate/scan24"
            self.assertTrue((predictions / "predictions.json").is_file())
            audit = Path(tmp) / "runs/audit_gt/scan24"
            audit.mkdir(parents=True)
            px = np.arange(16, 240, 16)
            truth = 1000 / mono[px, px]
            errors = {}
            for policy, key in (("one", "one"), ("always", "joint_median")):
                with np.load(predictions / f"{policy}.npz") as saved:
                    errors[key] = abs(truth - 1000 * saved["depth"][px, px])
            np.savez(audit / "errors.npz", x=px, y=px, gt=truth, **errors)
            with redirect_stdout(io.StringIO()):
                gate.main(["score", *opts])
            scores = read_json(predictions / "summary.json")["results"]
            self.assertEqual(scores["both"]["n"], len(px))
            (predictions / "both.npz").write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "Altered prediction"):
                gate.main(["score", *opts])

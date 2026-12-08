import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from e1.initialize import _anchors, _surface
from e1.io import read_json, sha, write_json
from experiments import stability as st


class StabilityTest(unittest.TestCase):
    def test_spatial_draws_keep_camera_pairs_together(self):
        matches = np.array([[source, x, y, x, y] for source in (1, 2)
                            for x in range(0, 256, 32) for y in range(0, 256, 32)])
        both = st.subset(matches, (256, 256), 23, 24, 0, 0)
        self.assertEqual(len(both), 96)
        np.testing.assert_array_equal(both[:48, 1:], both[48:, 1:])
        for draw, source in ((2, 1), (3, 2)):
            selected = st.subset(matches, (256, 256), 23, 24, draw, 0)
            self.assertEqual(len(selected), 48)
            self.assertTrue((selected[:, 0] == source).all())

    def test_fixed_budget_and_direction_reversal(self):
        base = np.ones((2, 3))
        anchor = np.zeros_like(base, bool)
        anchor[0, 0] = True
        prop = np.where(anchor, 1., 1.02)
        draws = np.repeat(prop[None], 4, axis=0)
        draws[3, 1, :] = .99
        p = st.confidence(base, prop, anchor, draws)
        np.testing.assert_array_equal(p["accepted"], [[False, True, True], [False] * 3])
        y, x = np.indices(base.shape).reshape(2, -1)
        gt = np.array([1000., 1020., 1020., 990., 990., 990.])
        audit = dict(x=x, y=y, gt=gt, one=abs(gt - 1000), joint_median=abs(gt - prop.ravel() * 1000))
        summary = st.evaluate(p, audit, 23)
        stable = summary["results"]["stable"]
        self.assertEqual(stable["updated"], summary["results"]["shuffled"]["updated"])
        self.assertEqual(stable["direction_accuracy"], 1)
        self.assertEqual(stable["risk5_given_update"], 0)
        for r in summary["curve"]:
            self.assertEqual(r["confidence"]["updated"], r["shuffled"]["updated"])
        draws[:, 0, 0] = .9
        with self.assertRaisesRegex(ValueError, "anchor"):
            st.confidence(base, prop, anchor, draws)

    def test_group_resume_rejects_damage_and_changed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "group_000.npz"
            first = st.checkpoint(path, "abc", 0, 4, lambda i: (np.full((2, 2), i), 0))
            again = st.checkpoint(path, "abc", 0, 4, lambda i: self.fail("recomputed"))
            np.testing.assert_array_equal(first, again)
            with self.assertRaises(ValueError):
                st.checkpoint(path, "def", 0, 4, None)
            path.write_bytes(b"damaged")
            with self.assertRaises(ValueError):
                st.checkpoint(path, "abc", 0, 4, None)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_cpu_interruption_then_independent_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real = root / "runs/dtu_e1/scan24"
            weighted = root / "runs/weighted/scan24"
            real.mkdir(parents=True)
            weighted.mkdir(parents=True)
            y, x = np.indices((64, 64))
            mono = 1 + .003 * x + .004 * y
            K = np.tile([[110., 0, 31.5], [0, 110., 31.5], [0, 0, 1.]], (3, 1, 1))
            poses = np.tile(np.eye(4), (3, 1, 1))
            poses[1:, 0, 3] = [-.03, .03]
            pairs = np.array([[i, u, v, u + 110 * poses[i, 0, 3] * mono[v, u], v]
                              for i in (1, 2) for u in range(8, 58, 8) for v in range(8, 58, 8)])
            path = real / "features.npz"
            np.savez(path, mono=mono, K=K, w2c=poses, matches=pairs)
            write_json(real / "features.json", dict(scan=24, ids=[25, 22, 28],
                                                    sha256=sha(path), stage="complete"))
            one = np.ones_like(mono, int)
            fit = _anchors(K, poses, pairs, one)
            base, _, _ = _surface(mono, one, fit)
            alt = base + .002
            u, v = np.rint(fit["anchor_uv"]).astype(int).T
            alt[v, u] = fit["anchor_xyz"][:, 2]
            np.savez(weighted / "joint_median.npz", depth=alt)
            write_json(weighted / "summary.json", dict(source=sha(path)))
            out = root / "runs/stability"
            opts = ["--root", tmp, "--out", str(out)]
            predict = ["predict", "--scan", "24", "--samples", "8", "--device", "cpu", *opts]
            draw = st.draw_depth

            def interrupt(data, one, mask, xy, args, index):
                if index == 4:
                    raise InterruptedError
                return draw(data, one, mask, xy, args, index)

            with patch.object(st, "draw_depth", interrupt), self.assertRaises(InterruptedError):
                st.main(predict)
            first = out / "scan24/group_000.npz"
            saved = first.stat().st_mtime_ns
            st.main(predict)
            self.assertEqual(saved, first.stat().st_mtime_ns)
            p = st.verified(out / "scan24")
            np.testing.assert_array_equal(p["stable"][v, u], fit["anchor_xyz"][:, 2])
            with self.assertRaisesRegex(ValueError, "configuration"):
                st.main(predict + ["--seed", "42"])
            audit = root / "runs/audit_gt/scan24"
            audit.mkdir(parents=True)
            gt = 1000 * base.ravel()
            np.savez(audit / "errors.npz", x=x.ravel(), y=y.ravel(), gt=gt,
                     one=np.zeros_like(gt), joint_median=abs(gt - 1000 * alt.ravel()))
            st.main(["score", "--scans", "24", *opts])
            result = read_json(out / "summary.json")
            self.assertAlmostEqual(result["macro"]["one"]["mae_mm"], 0, places=10)
            self.assertEqual(len(result["scenes"]["scan24"]["curve"]), 10)

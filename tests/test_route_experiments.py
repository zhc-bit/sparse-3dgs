"""Small CPU-only fixtures for the equal-budget oracle ablations."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from e1.controlled import create
from e1.io import read_json, sha
from e1.run import execute, parser
from experiments import hull, routes, timing


class RouteExperiments(unittest.TestCase):
    def test_schedule_keeps_path_length_endpoints_and_frame_count(self):
        for name, axis in routes.DIRECTIONS.items():
            for route in timing.schedules(name, .38).values():
                self.assertEqual(route.shape, (16, 4, 4))
                centers = -route[:, :2, 3]
                np.testing.assert_allclose(centers[0], 0)
                np.testing.assert_allclose(centers[-1], .38 * np.array(axis))
                steps = np.diff(centers, axis=0)
                self.assertTrue((steps @ axis > 0).all())
                self.assertAlmostEqual(np.linalg.norm(steps, axis=1).sum(), .38)

    def test_interrupted_visibility_does_not_count_as_a_track(self):
        pixels = np.zeros((6, 1, 2))
        pixels[:, 0, 0] = np.arange(6) * 3
        visible = np.ones((6, 1), bool)
        self.assertEqual(timing.utility(visible, pixels, np.ones(6)), (1., 1.))
        exposed, score = timing.utility(visible, pixels, [1, 1, 1, .4, 1, 1])
        self.assertGreater(exposed, 0)
        self.assertEqual(score, 0.)
        self.assertEqual(timing.utility(visible, pixels * 0, np.ones(6))[1], 0.)

    def test_hull_intersection_preserves_original_and_auxiliary_arrays(self):
        pred = dict(hidden_xyz=np.array([[.4, .4, 1.], [.81, .4, 1.]]),
                    hidden_tangent=np.ones((2, 2, 3)), hidden_scale=np.ones((2, 2)),
                    hidden_alpha=np.array([.25, .75]), depth=np.ones((3, 3)))
        pts = np.array([[.2, .2, 1.], [.2, .8, 1.], [.8, .8, 1.], [.8, .2, 1.],
                        [.4, .4, 1.], [.95, .4, 1.8]])
        clipped = hull.restrict(pred, pts, np.array([[0., 0., .5], [1., 1., 2.]]))
        for key in pred:
            if key.startswith("hidden_"):
                np.testing.assert_array_equal(clipped[key], pred[key][:1])
                self.assertEqual(len(pred[key]), 2)
        np.testing.assert_array_equal(clipped["depth"], pred["depth"])

    def test_paired_f1_charges_empty_scene_hallucinations(self):
        rows = [dict(case=name, baseline="ideal038", scores={"policy": vals})
                for name, vals in (("c0", [1, 0, 1, 4, 0]), ("alt0", [0, 1, 0, 4, 0]))]
        self.assertAlmostEqual(timing.summarize(rows)[0]["paired_micro_f1"], 2 / 3)

    def test_frozen_pair_replay_is_read_only_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for case in ("c0", "alt0"):
                d = root / "cases" / case
                create(d, far=case == "alt0", empty=case == "alt0")
                p = root / "runs/ideal038" / case
                execute(parser().parse_args([
                    "--input", str(d / "input/scene.npz"), "--backend", "oracle",
                    "--world", str(d / "audit/world.json"), "--baseline", ".38", "--out", str(p)]))
            parent = root / "runs/ideal038"
            digests = {p: sha(p) for p in parent.rglob("*") if p.is_file()}
            opts = ["--root", temp, "--families", "ideal038", "--turns", "0"]
            hull.main(opts)
            self.assertEqual(len(read_json(root / "runs/replay_hull/summary.json")), 4)
            self.assertEqual(digests, {p: sha(p) for p in parent.rglob("*") if p.is_file()})
            with self.assertRaises(FileExistsError):
                hull.main(opts)
            with (parent / "c0/initial.npz").open("ab") as f:
                f.write(b"x")
            with self.assertRaisesRegex(ValueError, "invalid frozen case"):
                routes.main(opts + ["--out", "tamper-check"])


if __name__ == "__main__":
    unittest.main()

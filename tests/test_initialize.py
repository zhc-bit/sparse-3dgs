"""Small CPU-only, analytic camera tests. No files or model weights are fetched."""
from pathlib import Path
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from e1.features import extract, main
from e1.initialize import initialize, make_surfels


class InitializationTest(unittest.TestCase):
    def setUp(self):
        self.images = np.zeros((3, 32, 48, 3), dtype=np.uint8)
        self.K = np.repeat(np.array([[[60., 0, 23.5], [0, 60., 15.5], [0, 0, 1.]]]), 3, 0)
        self.rt = np.repeat(np.eye(4)[None], 3, 0)
        self.rt[1, 0, 3] = -.15
        self.rt[2, 1, 3] = .17
        self.labels = np.ones((32, 48), dtype=np.int32)
        self.mono = np.full((32, 48), 1.1)

    def match(self, i, u, v, z):
        xyz = np.linalg.solve(self.K[0], [u, v, 1]) * z
        proj = self.K[i] @ (self.rt[i, :3, :3] @ xyz + self.rt[i, :3, 3])
        return [i, u, v, *(proj[:2] / proj[2])]

    def solve(self, matches):
        return initialize(self.images, self.K, self.rt, matches, self.mono, self.labels)

    def test_rotated_camera_and_two_pairs(self):
        c, s = np.cos(.08), np.sin(.08)
        self.rt[1, :3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        self.K[1, 0, 0] = 76.
        rows = [self.match(i, u, 10, 2.) for i in (1, 2) for u in (10, 28)]
        r = self.solve(rows + rows[:1])
        self.assertEqual(len(r["anchor_uv"]), 2)
        np.testing.assert_allclose(r["depth"], 2.)
        np.testing.assert_allclose(r["anchor_xyz"][:, 2], 2.)
        self.assertTrue(np.isnan(r["mono_affine"]).all())

    def test_positive_alignment_prior_only_and_metric_gradient(self):
        x = np.indices(self.labels.shape)[1]
        inverse = .3 + x * .005
        self.mono = 2. * inverse + .12
        self.labels[:, 30:] = 2
        rows = [self.match(1, u, 14, 1. / inverse[14, u]) for u in (9, 14, 19, 24)]
        r = self.solve(rows)
        np.testing.assert_allclose(r["mono_affine"], [.5, -.06], atol=1e-10)
        np.testing.assert_allclose(r["depth"], 1. / inverse, atol=1e-8)
        self.assertTrue((r["support"][:, 30:] == 1).all())
        self.assertTrue((r["support"][:, :30] == 2).all())

    def test_conflicting_depths_and_bad_coordinates(self):
        bad = self.match(1, 12, 19, 2.)
        bad[-1] += 4.
        rows = [self.match(1, 25, 12, 1.5), self.match(2, 25, 12, 3.),
                bad, [2, -500, 0, 12, 10], [1, 20, 20, np.nan, 0]]
        r = self.solve(rows)
        np.testing.assert_allclose(r["ambiguous_depth"], [[1.5, 3.]])
        self.assertEqual(len(r["anchor_xyz"]), 0)
        self.assertTrue(np.isnan(r["depth"]).all())
        self.assertEqual(r["surfel_tangent"].shape, (0, 2, 3))

    def test_disconnected_labels_and_reversed_prior(self):
        self.labels[:, 27] = 0
        self.mono[:, 16:] = .9
        r = self.solve([self.match(1, 8, 8, 3.), self.match(1, 20, 8, 2.)])
        self.assertTrue(np.isnan(r["mono_affine"]).all())
        self.assertTrue(np.isnan(r["depth"][:, 27:]).all())
        self.assertAlmostEqual(r["depth"][8, 20], 2.)
        self.assertAlmostEqual(r["depth"][8, 8], 3.)

    def test_zero_baseline_and_no_edges(self):
        self.rt[:, :3, 3] = 0
        self.assertFalse(self.solve([self.match(1, 20, 10, 2.)])["support"].any())
        self.assertFalse(self.solve([])["support"].any())
        self.rt[0, 1, 3] = .1
        with self.assertRaises(ValueError):
            self.solve([])

    def test_surface_frames_are_right_handed_and_do_not_bridge_cuts(self):
        self.labels[:, 24:] = 2
        depth = np.where(self.labels == 2, 2.05, 2.)
        result = make_surfels(self.images[0], self.K[0], depth, self.labels, stride=1)
        a, b = result["surfel_tangent"].transpose(1, 0, 2)
        np.testing.assert_allclose(np.cross(a, b), result["surfel_normal"], atol=1e-10)
        np.testing.assert_allclose(result["surfel_normal"][:, 2], -1., atol=1e-10)
        np.testing.assert_allclose(result["surfel_scale"][:, 0], depth.ravel() * .6 / 60.)

    def test_missing_local_assets_fail_before_model_import(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "not-present"
            with self.assertRaises(FileNotFoundError):
                extract(np.zeros((3, 256, 256, 3), np.uint8), mast_repo=folder,
                        mast_weights=missing, da_repo=folder, da_weights=missing, device="cpu")

    def test_feature_cli_passes_only_real_inputs_and_never_overwrites(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            data = dict(images=np.zeros((3, 256, 256, 3), np.uint8), K=self.K, w2c=self.rt,
                        labels=np.ones((256, 256), np.int32), weak=np.ones((256, 256), bool),
                        hidden_box=np.array([[0., 0., 1.], [1., 1., 3.]]))
            source, target = path / "input.npz", path / "scene.npz"
            np.savez(source, **data, audit_depth=np.ones((256, 256)))
            cli = [str(source), str(target), "--mast-repo", folder, "--mast-weights", str(source),
                   "--da-repo", folder, "--da-weights", str(source)]
            with patch("e1.features._paths", return_value=(path, source, path, source)), \
                 patch("e1.features.extract", return_value=(np.empty((0, 5)), np.ones((256, 256)))):
                main(cli)
                with self.assertRaises(FileExistsError):
                    main(cli)
            with np.load(target, allow_pickle=False) as result:
                self.assertEqual(set(result.files), set(data) | {"matches", "mono"})
            note = json.loads(target.with_suffix(".features.json").read_text(encoding="utf-8"))
            self.assertEqual(note["state"], "complete")

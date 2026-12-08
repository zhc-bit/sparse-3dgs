"""Controlled checks. No video model, external imagery or GPU is used."""
import json
import unittest

import cv2
import numpy as np

from e1.controlled import K, audit_frames, observations
from e1.initialize import initialize
from e1.readout import _camera, _triangulate, read_video


class ReadoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = dict(seed=23, turns=0, weak_z=1.90, has_card=True)
        scene = observations(cls.world)
        data = initialize(**{k: scene[k] for k in
                              ("images", "K", "w2c", "matches", "mono", "labels")})
        cls.ref = scene["images"][0]
        weak = cv2.erode(scene["weak"].astype(np.uint8), np.ones((11, 11), np.uint8))
        targets = cv2.goodFeaturesToTrack(
            cv2.cvtColor(cls.ref, cv2.COLOR_RGB2GRAY), 64, .01, 5, mask=weak)
        cls.inputs = dict(K=K, anchor_xyz=data["anchor_xyz"], anchor_uv=data["anchor_uv"],
                          target_uv=targets[:, 0], hidden_box=scene["hidden_box"],
                          reference_depth=data["depth"])
        cls.poses = np.tile(np.eye(4), (16, 1, 1))
        cls.poses[:, 0, 3] = np.linspace(0, -.38, len(cls.poses))

    def test_fits_video_not_commands(self):
        frames = audit_frames(self.world, self.poses)
        result = read_video(self.ref, frames, **self.inputs)
        json.dumps(result["diagnostics"], allow_nan=False)
        self.assertGreaterEqual(result["diagnostics"]["valid_poses"], 13)
        self.assertLess(abs(result["poses"][-1, 0, 3]+.38), .02)
        self.assertGreater(len(result["weak_xyz"]), 6)
        self.assertAlmostEqual(np.median(result["weak_xyz"][:, 2]), 1.90, delta=.07)
        self.assertGreater(len(result["hidden_xyz"]), 8)
        self.assertAlmostEqual(np.median(result["hidden_xyz"][:, 2]), 2.20, delta=.13)

    def test_no_card(self):
        empty = dict(self.world, has_card=False)
        frames = audit_frames(empty, self.poses)
        result = read_video(self.ref, frames, **self.inputs)
        # A stray match is allowed, a supported layer is not.
        self.assertLess(len(result["hidden_xyz"]), 4)

    def test_no_pose_support_does_not_invent_cameras(self):
        frames = np.stack([self.ref]*4)
        inputs = dict(self.inputs, anchor_uv=[], anchor_xyz=[])
        result = read_video(self.ref, frames, **inputs)
        self.assertTrue(np.isnan(result["poses"]).all())
        self.assertEqual(result["weak_xyz"].shape, (0, 3))
        self.assertEqual(result["hidden_xyz"].shape, (0, 3))

    def test_held_anchors_are_independent(self):
        x, p = self.inputs["anchor_xyz"], self.inputs["anchor_uv"].copy()
        check = np.arange(len(x)) % 3 == 0
        p[check] += [3., 2.]
        pose, reason = _camera(K, x, p, check, self.ref.shape[:2])
        self.assertIsNone(pose)
        self.assertEqual(reason["reason"], "held_reprojection")

    def test_pure_rotation_and_switching_depth(self):
        rays = np.array([.1, -.1, 1.])
        turns = np.tile(np.eye(4), (16, 1, 1))
        for j in range(16):
            turns[j, :3, :3] = cv2.Rodrigues(np.array([0., .01*j, 0.]))[0]
        for poses, depth in [(turns, 2.), (self.poses, np.r_[np.ones(8), np.ones(8)*4][:, None])]:
            h = (poses[:, :3, :3] @ rays * depth + poses[:, :3, 3]) @ K.T
            observed = h[:, :2] / h[:, 2:]
            self.assertIsNone(_triangulate(K, poses, observed, 0, np.zeros(16)))


if __name__ == "__main__":
    unittest.main()

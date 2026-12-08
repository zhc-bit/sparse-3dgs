"""Offline API and calibration regression tests. No input files, network or GPU."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from e1 import cami


def inputs():
    image = np.zeros((256, 256, 3), np.uint8)
    image[0, 0] = [0, 127, 255]
    K = np.array([[240., 0., 123.], [0., 226., 130.], [0., 0., 1.]])
    poses = np.repeat(np.eye(4)[None], 16, axis=0)
    poses[:, 1, 3] = -np.linspace(0., 0.1, 16)
    return image, K, poses


class AdapterTest(unittest.TestCase):
    def test_calibration_rejects_invalid_commands(self):
        image, K, poses = inputs()
        for index, value in [(0, image[..., 0]), (1, -K), (2, poses[1:]),
                             (3, -1), (4, 0), (4, float("nan"))]:
            args = [image, K, poses, 42, 1.]
            args[index] = value
            with self.assertRaises(ValueError):
                cami._validate(*args)
        poses[1, 0, 0] = -1.
        with self.assertRaises(ValueError):
            cami._validate(image, K, poses, 42, 1.)

    def test_output_and_failure_are_distinct(self):
        image, K, poses = inputs()
        frames = np.repeat(image[None], 16, axis=0)
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "run"
            args = dict(repo=root, checkpoint="unused", seed=42, model_scale=0.5, output=output)
            with patch.object(cami, "_verify"), patch.object(cami, "_infer", return_value=frames):
                out = cami.generate(image, K, poses, **args)
            np.testing.assert_array_equal(out, frames)
            self.assertEqual(len(list((output / "frames").glob("*.png"))), 16)
            with Image.open(output / "frames" / "015.png") as rendered:
                np.testing.assert_array_equal(np.asarray(rendered), image)
            meta = json.loads((output / "generation.json").read_text())
            self.assertEqual(meta["status"], "complete")
            self.assertEqual(meta["sampler"]["ddim_steps"], 25)
            self.assertEqual(meta["command_w2c_metres"][-1][1][3], -0.1)
            with self.assertRaises(FileExistsError):
                cami.generate(image, K, poses, **args)
            args["output"] = failed = Path(root) / "fail"
            with patch.object(cami, "_verify"), patch.object(cami, "_infer", side_effect=RuntimeError("oom")):
                with self.assertRaisesRegex(RuntimeError, "oom"):
                    cami.generate(image, K, poses, **args)
            self.assertEqual(json.loads((failed / "generation.json").read_text())["status"], "failed")
            self.assertIn("RuntimeError: oom", (failed / "error.txt").read_text())
            self.assertFalse((failed / "frames").exists())

    def test_real_tensor_contract_if_torch_available(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch tests")
        image, K, poses = inputs()

        class Mock:
            def ray_condition(self, k):
                return k

            def log_images(self, batch, **kwargs):
                self.kwargs = kwargs
                return {"samples": batch["video"]}

        model = Mock()
        batch = cami._batch(torch, image, K, poses, "cpu")
        cami._align_ray_centres(model)
        ray_k = model.ray_condition(batch["camera_intrinsics"])
        np.testing.assert_array_equal(ray_k[0, 0, :2, 2].numpy(), K[:2, 2] + 0.5)
        np.testing.assert_array_equal(batch["camera_intrinsics"][0, 0].numpy(), K)
        np.testing.assert_allclose(batch["RT"][0].numpy(), poses, atol=1e-7)
        output = cami._sample(torch, model, batch, 0.5, "unused")
        self.assertEqual(model.kwargs["trace_scale_factor"], 0.5)
        self.assertEqual(model.kwargs["ddim_eta"], 1.0)
        np.testing.assert_array_equal(output, np.repeat(image[None], 16, axis=0))
        batch["video"][0, 0, 1, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            cami._sample(torch, model, batch, 0.5, "unused")


if __name__ == "__main__":
    unittest.main()

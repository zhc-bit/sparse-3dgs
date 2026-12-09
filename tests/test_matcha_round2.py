import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np


def module(name):
    path = Path(__file__).resolve().parents[1] / "experiments" / (name + ".py")
    spec = importlib.util.spec_from_file_location("experiments." + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


inputs = module("matcha_input")
charts = module("matcha_charts")
stage = module("matcha_stage")
visible = module("matcha_visible")


class MetricCharts(unittest.TestCase):
    def test_three_calibrated_images_sorted_and_centred(self):
        with TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "source", Path(tmp) / "ready"
            (src / "image").mkdir(parents=True)
            K = np.array([[800,0,810],[0,810,605],[0,0,1.]])
            fields = {}
            for j, view in enumerate((22, 25, 28)):
                ext = np.eye(4)
                ext[0,-1] = j * 100.
                p = np.eye(4)
                p[:3] = K @ ext[:3]
                fields[f"world_mat_{view}"] = p
                img = np.full((1200,1600,3), j*25, dtype=np.uint8)
                cv2.imencode(".png", img)[1].tofile(src / "image" / f"{view:06d}.png")
            np.savez(src / "cameras.npz", **fields)
            record = inputs.prepare(src, out)
            self.assertEqual([v["view"] for v in record["views"]], [22,25,28])
            with np.load(out / "cameras.npz") as prepared:
                self.assertEqual(prepared["world_mat_1"][0,2], 610)
                self.assertAlmostEqual(prepared["world_mat_1"][0,3], 80)
                np.testing.assert_array_equal(prepared["scale_mat_0"], np.eye(4))
            self.assertEqual(record["outputs"], inputs.prepare(src, out)["outputs"])
            (out / "images/000025.png").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError,"differs"):
                inputs.prepare(src, out)

    def test_ray_projection_with_rotation_translation_and_out_of_bounds(self):
        k = np.array([[10.,0,128],[0,10.,128],[0,0,1.]])
        pose = np.eye(4)
        pose[:3,:3] = np.array([[0,0,1.],[0,1.,0],[-1.,0,0]])
        pose[:3,3] = [.12,-.02,.01]
        old = np.array([[[0,0,1.], [.3,.1,1.], [100.,.1,1.]]])
        scale = 13.
        pts = ((old - pose[:3,3]) @ pose[:3,:3] * scale).astype(np.float32)
        depths = old[...,2]*scale
        new_depths = np.full((256,256),1.25, np.float32)
        new_depths[129,131] = 1.45
        meta = dict(K_depth=k, world_to_camera_m=pose)
        p, z, note = charts.replace_depth(pts, depths, scale, new_depths, meta, np.linalg.inv(pose))
        self.assertEqual(note["accepted"], 2)
        np.testing.assert_allclose(z/scale, [[1.25,1.45,1.]])
        np.testing.assert_array_equal(p[0,2], pts[0,2])
        self.assertLess(note["max_pixel_drift"], .0001)
        with self.assertRaisesRegex(ValueError, "coordinate"):
            charts.replace_depth(pts, depths, scale, new_depths, meta, np.eye(4))

    def test_missing_iteration_is_a_failure(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError,"expected"):
                stage.artifact_paths("refine", Path(tmp))

    def test_common_rays_and_first_hit_denominators(self):
        pose = np.eye(4)
        pose[:3,3] = [-.2,.1,-.05]
        rays = visible.rays_for_camera(np.eye(3),pose,size=2)
        np.testing.assert_allclose(rays[1,1], [.2,-.1,.05,1,1,1])
        a = np.array([[1.,1.006],[np.nan,1.]])
        b = np.array([[1.,np.nan],[.98,1.]])
        measured = np.ones_like(a)
        ref = 1000*measured
        out = visible.summarize(dict(a=a,b=b),ref,measured,np.ones(a.shape,bool))
        self.assertEqual(out["a"]["common_pixels"],2)
        self.assertEqual(out["a"]["common_mae_mm"],0)
        self.assertEqual(out["a"]["missing_anchor_hits"],1)
        self.assertEqual(out["a"]["first_hit_beyond_anchor_gt5mm"],1)
        self.assertEqual(out["b"]["first_hit_before_anchor_gt5mm"],1)


if __name__ == "__main__":
    unittest.main()

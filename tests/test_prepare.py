"""Check DTU and explicit calibrations with a non-identity real reference."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from e1.io import load_npz, read_json, sha
from e1.prepare import prepare


class PrepareTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.manifest = self.base/"scene.json"
        self.output = self.base/"input"/"raw.npz"
        self.spec = dict(metres_per_unit=.001, hidden_box=[[-.5,-.5,1.], [.5,.5,2.]],
                         labels="labels.png", weak="weak.png", views=[])
        labels = np.ones((512, 640), np.uint16) * 301
        weak = np.zeros((512, 640), np.uint8)
        weak[128:320, 112:222] = 255
        self.save("labels.png", labels)
        self.save("weak.png", weak)
        self.cams = {}
        K = np.array([[630., 0., 320.], [0., 600., 239.], [0., 0., 1.]])
        for i, idx in enumerate((22, 25, 28)):
            rgb = np.full((512, 640, 3), [5, 12, 120+i], np.uint8)
            self.save(f"{idx:03d}.png", rgb)
            E = np.eye(4)
            E[:3, :3] = cv2.Rodrigues(np.array([.1, .2 + .04*i, 0.]))[0]
            E[:3, 3] = np.array([100. + 60*i, 30., 800.])
            view = dict(rgb=f"{idx:03d}.png", size=[640, 512], K=K.tolist(), w2c=E.tolist())
            self.spec["views"].append(view)
            P = np.eye(4)
            P[:3] = K @ E[:3]
            self.cams[f"world_mat_{idx}"] = P

    def save(self, name, data):
        cv2.imencode(".png", data)[1].tofile(self.base/name)

    def execute(self, target=None):
        self.manifest.write_text(json.dumps(self.spec), encoding="utf-8")
        return prepare(self.manifest, target or self.output)

    def test_explicit_and_idr_agree_without_unselected_data(self):
        info = self.execute()
        x = load_npz(self.output)
        self.assertEqual(set(x), {"images", "K", "w2c", "weak", "labels", "hidden_box"})
        self.assertEqual(info["sha256"], sha(self.output))
        self.assertEqual(read_json(self.output.with_suffix(".prepare.json"))["views"][0]["crop"],
                         [64, 0, 512])
        np.testing.assert_allclose(x["K"][0], [[315.,0.,127.75],[0.,300.,119.25],[0.,0.,1.]])
        np.testing.assert_array_equal(x["images"][0, 0, 0], [120, 12, 5])
        self.assertEqual(x["labels"].max(), 301)
        self.assertEqual(x["weak"].sum(), 96*55)
        self.assertTrue(x["weak"][64, 24])
        e0, e1 = (np.array(v["w2c"]) for v in self.spec["views"][:2])
        expected = e1 @ np.linalg.inv(e0)
        expected[:3, 3] *= .001
        np.testing.assert_allclose(x["w2c"][1], expected, atol=1e-8)
        self.spec["cameras_npz"] = "cameras_sphere.npz"
        # Object arrays would trigger allow_pickle=False if accessed.
        np.savez(self.base/"cameras_sphere.npz", **self.cams,
                 scale_mat_22=np.array([None]), world_mat_0=np.array([None]))
        for v, i in zip(self.spec["views"], (22, 25, 28)):
            del v["K"], v["w2c"]
            v["camera_id"] = i
        target = self.base/"idr.npz"
        result = self.execute(target)
        y = load_npz(target)
        for key in x:
            np.testing.assert_allclose(y[key], x[key], atol=1e-7)
        self.assertLess(max(v["roundtrip_px"] for v in result["views"]), 1e-6)

    def test_reject_ambiguous_inputs(self):
        for name, bad in [("metres_per_unit", 0.), ("views", self.spec["views"][:2]),
                          ("depth_gt", "must_not_be_read")]:
            with self.subTest(name=name):
                old = self.spec.copy()
                self.spec[name] = bad
                with self.assertRaises(ValueError):
                    self.execute()
                self.spec = old
        self.assertFalse(self.output.exists())

    def test_crop_and_size_guards(self):
        self.spec["views"][0]["crop"] = [0, 0, 800]
        with self.assertRaisesRegex(ValueError, "crop"):
            self.execute()
        self.spec["views"][0]["crop"] = [32, 64, 384]
        self.spec["views"][1]["size"] = [123, 512]
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.execute()
        self.spec["views"][1]["size"] = [640, 512]
        info = self.execute()
        self.assertEqual(info["views"][0]["crop"], [32, 64, 384])
        with self.assertRaisesRegex(ValueError, "fresh"):
            self.execute()


if __name__ == "__main__":
    unittest.main()

"""Offline validation of the DTU member, coordinate, and shared-mask contracts."""
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from e1.io import write_json
from experiments.audit import aggregate, read_depth, read_points, strata, world_points
from experiments.dtu import PLY_INFO, RangeReader, hashes, verify_truth


class DTUExperiments(unittest.TestCase):
    def test_scan40_member_from_official_directory(self):
        self.assertEqual(PLY_INFO[40], (118_039_091, 0x839A7246))

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_depth_flip_crop_and_hash(self):
        path = self.root / "scan24_25.pfm"
        z = np.zeros((1200, 1600), dtype="<f4")
        z[2, 202], z[-3, -203] = 777, 888
        with path.open("wb") as f:
            f.write(b"Pf\n1600 1200\n-1\n")
            z[::-1].tofile(f)
        target, center = read_depth(path)
        self.assertEqual((center[0], center[-1]), (2, 1197))
        self.assertEqual((target[0, 0], target[-1, -1]), (777, 888))
        digest, crc = hashes(path)
        write_json(str(path) + ".json", dict(sha256=digest, crc=crc, bytes=path.stat().st_size,
                                             entry="Depths/scan24/depth_map_0025.pfm"))
        self.assertEqual(verify_truth(path, 24), digest)
        with self.assertRaises(ValueError):
            verify_truth(path, 37)
        with path.open("r+b") as f:
            f.write(b"X")
        with self.assertRaises(ValueError):
            verify_truth(path, 24)

    def test_points_layout_and_truncation(self):
        fields = ["float " + item for item in ("x", "y", "z", "nx", "ny", "nz")]
        fields += ["uchar " + item for item in ("red", "green", "blue")]
        header = ["ply", "format binary_little_endian 1.0", "element vertex 1"]
        header.extend("property " + item for item in fields)
        header.append("end_header")
        path = self.root / "one.ply"
        path.write_bytes(("\n".join(header) + "\n").encode() +
                         np.array([4, 5, 6, 1, 0, 0], "<f4").tobytes() + bytes(3))
        np.testing.assert_equal(read_points(path), [[4., 5., 6.]])
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_points(path)

    def test_world_transform_uses_original_camera_mm(self):
        K = np.array([[400., 0, 200], [0, 500, 100], [0, 0, 1]])
        E = np.array([[0., -1, 0, 10], [1, 0, 0, 20], [0, 0, 1, 800], [0, 0, 0, 1]])
        pts = world_points(K, E, [220], [150], np.array([1000.]))
        np.testing.assert_allclose(pts, [[80., -40., 200.]])

    def test_equal_scene_weight_and_strata(self):
        rows = {i: {"results": {"test": dict(n=n, mae_mm=v)}} for i, n, v in
                [(0, 1, 10.), (1, 9000, 20.)]}
        self.assertEqual(aggregate(rows), {"test": {"mae_mm": 15.}})
        groups = strata(np.array([700., 900.]), np.array([0., 9.]),
                        {"joint_median": np.array([1., 99.])})
        self.assertEqual(groups["far"]["count"], 1)
        self.assertAlmostEqual(groups["gap"]["error_share"], .99)

    def test_range_reader_never_accepts_a_full_response(self):
        response = io.BytesIO(b"unrequested full body")
        response.status, response.headers = 200, {}
        with patch("experiments.dtu.urlopen", return_value=response):
            with self.assertRaises(OSError):
                RangeReader("https://example.invalid/zip")

    def test_tail_reads_and_repeated_seeks(self):
        blob = bytes(range(255)) * 4000

        def reply(request, **kwargs):
            a, b = map(int, request.get_header("Range").split("=")[1].split("-"))
            f = io.BytesIO(blob[a:b + 1])
            f.status, f.headers = 206, {"Content-Range": f"bytes {a}-{b}/{len(blob)}"}
            return f

        with patch("experiments.dtu.urlopen", side_effect=reply):
            with RangeReader("https://example.invalid/archive") as f:
                f.seek(-16, 2)
                self.assertEqual(f.read(), blob[-16:])
                f.seek(22)
                self.assertEqual(f.read(300), blob[22:322])
                f.seek(40)
                self.assertEqual(f.read(8), blob[40:48])


if __name__ == "__main__":
    unittest.main()

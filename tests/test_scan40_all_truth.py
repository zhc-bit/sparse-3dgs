"""Offline reproduction using real-size, synthetic little-endian PFM members."""
import hashlib
import io
import json
import shutil
import struct
import sys
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from e1.io import read_json, sha
from experiments import scan40_all_truth as fetcher
from experiments.heldout_surface_truth import HELD, INPUTS, atomic_json


def signature(z):
    rows = [(f.filename, f.file_size, f.compress_size, f.CRC) for f in z.infolist()]
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


class Scan40AllTruthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = Path.cwd() / "runs" / "qa-scan40-fetch"
        scratch.mkdir(parents=True, exist_ok=True)
        cls.tmp = tempfile.TemporaryDirectory(dir=scratch)
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.assets = cls.root / "assets"
        cls.camera_file = cls.assets / "data/scan40/cameras.npz"
        cls.camera_file.parent.mkdir(parents=True)
        cls.added = (7, 9)
        calibrated = (*HELD, *INPUTS, *cls.added, 45)
        np.savez(cls.camera_file, **{f"world_mat_{i}": np.eye(4) for i in calibrated})
        cls.archive = cls.root / "Depths_raw.zip"
        cls.prior = cls.root / "prior/scan40/truth.json"
        cls.prior.parent.mkdir(parents=True)
        old_views = []
        with zipfile.ZipFile(cls.archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for i in (*HELD, *INPUTS, *cls.added, 46):
                member = f"raw/scan40/depth_map_{i:04d}.pfm"
                raw = b"Pf\n1600 1200\n-1\n" + struct.pack("<f", float(100 + i)) * (1600*1200)
                # Keep one member uncompressed so a test can damage its payload without changing the directory.
                compression = zipfile.ZIP_STORED if i == 9 else zipfile.ZIP_DEFLATED
                z.writestr(member, raw, compress_type=compression)
                if i in HELD:
                    path = cls.prior.parent / Path(member).name
                    path.write_bytes(raw)
                    info = z.getinfo(member)
                    old_views.append(dict(camera=i, pfm=path.name, entry=member, bytes=len(raw),
                                          sha256=sha(path), crc32=info.CRC))
            z.writestr("raw/scan41/depth_map_0045.pfm", b"wrong scan")
            z.writestr("raw/scan40/camera.txt", b"unused")
        with zipfile.ZipFile(cls.archive) as z:
            signed = signature(z)
        atomic_json(cls.prior, dict(scan=40, cameras_sha256=sha(cls.camera_file), held_out=HELD,
                                    zip_directory_sha256=signed, views=old_views))

    def setUp(self):
        self.work = tempfile.TemporaryDirectory(dir=self.root)
        self.addCleanup(self.work.cleanup)
        self.args = SimpleNamespace(assets=self.assets, prior_truth=self.prior,
                                    zip_file=self.archive, out=Path(self.work.name)/"new")
        pin = patch.dict(fetcher.HASHES, {40: (sha(self.camera_file),)})
        pin.start()
        self.addCleanup(pin.stop)
        offline = patch.object(fetcher, "RangeReader", side_effect=AssertionError("Network forbidden"))
        offline.start()
        self.addCleanup(offline.stop)

    def fetch(self):
        with redirect_stdout(io.StringIO()):
            return fetcher.fetch(self.args)

    def change_prior(self, transform):
        target = Path(self.work.name)/"old-copy"
        shutil.copytree(self.prior.parent, target, dirs_exist_ok=True)
        self.args.prior_truth = target/self.prior.name
        prior = read_json(self.args.prior_truth)
        transform(prior)
        atomic_json(self.args.prior_truth, prior)

    def test_cli_freezes_intersection_before_fetch_and_reproduces_original_four(self):
        args = ["scan40-fetch", "--assets", str(self.assets), "--prior-truth", str(self.prior),
                "--zip-file", str(self.archive), "--out", str(self.args.out)]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()):
            fetcher.main()
        out = self.args.out/"scan40"
        spec = read_json(out/"preregistered-cameras.json")
        self.assertEqual(spec["pool"]["additional"], list(self.added))
        self.assertEqual(spec["pool"]["calibration_without_pfm"], [45])
        self.assertEqual(spec["pool"]["pfm_without_calibration"], [46])
        self.assertEqual(spec["prior_truth_sha256"], sha(self.prior))
        truth = read_json(out/"truth.json")
        self.assertEqual(truth["pool_sha256"], sha(out/"preregistered-cameras.json"))
        self.assertEqual(truth["held_out"], list(HELD+self.added))
        self.assertTrue(truth["complete"])
        self.assertEqual({p.name for p in out.glob("*.pfm")},
                         {f"depth_map_{i:04d}.pfm" for i in HELD+self.added})
        old = {v["camera"]:v for v in read_json(self.prior)["views"]}
        with zipfile.ZipFile(self.archive) as z:
            for record in truth["views"]:
                cid = record["camera"]
                self.assertEqual(record["sha256"], sha(out/record["pfm"]))
                self.assertEqual(record["crc32"], z.getinfo(record["entry"]).CRC)
                self.assertEqual(record["bytes"], 7680016)
                if cid in HELD:
                    self.assertEqual(record["source"], "existing_asset")
                    self.assertEqual(record["sha256"], old[cid]["sha256"])
                else:
                    self.assertEqual(record["source"], "selected_zip_member")

    def test_duplicate_member_rejected_even_if_metadata_looks_like_a_valid_pfm(self):
        with np.load(self.camera_file, allow_pickle=False) as cams, zipfile.ZipFile(self.archive) as z:
            duplicate = zipfile.ZipInfo("another/scan40/depth_map_0007.pfm")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                fetcher.enumerate_views(cams.files, [*z.infolist(), duplicate])

    def test_mismatched_directory_rejected_before_any_depth_map_is_written(self):
        self.args.zip_file = Path(self.work.name)/"different.zip"
        shutil.copyfile(self.archive, self.args.zip_file)
        with zipfile.ZipFile(self.args.zip_file, "a") as z:
            z.writestr("added", "changed central directory")
        with self.assertRaisesRegex(ValueError, "central directory"):
            self.fetch()
        self.assertFalse(any(self.args.out.rglob("*.pfm")))

    def test_changed_old_file_rejected(self):
        self.change_prior(lambda p: None)
        old_file = self.args.prior_truth.parent/"depth_map_0023.pfm"
        with old_file.open("r+b") as f:
            f.seek(-2, 2)
            f.write(b"xx")
        with self.assertRaisesRegex(ValueError, "Frozen prior map"):
            self.fetch()

    def test_missing_and_repeated_old_views_rejected(self):
        for mode in ("missing", "duplicate"):
            with self.subTest(mode=mode):
                def alter(p):
                    if mode == "missing":
                        p["views"].pop()
                    else:
                        p["views"].append(p["views"][-1])
                self.change_prior(alter)
                with self.assertRaisesRegex(ValueError, "unique camera IDs"):
                    self.fetch()

    def test_same_central_directory_corrupt_payload_rejected_with_partial_receipt(self):
        self.args.zip_file = Path(self.work.name)/"damaged.zip"
        shutil.copyfile(self.archive, self.args.zip_file)
        with zipfile.ZipFile(self.args.zip_file) as z:
            entry = z.getinfo("raw/scan40/depth_map_0009.pfm")
        with self.args.zip_file.open("r+b") as f:
            f.seek(entry.header_offset+26)
            name_len, extra_len = struct.unpack("<HH", f.read(4))
            pos = entry.header_offset + 30 + name_len + extra_len + entry.file_size//2
            f.seek(pos)
            old = f.read(1)[0]
            f.seek(pos)
            f.write(bytes([old^255]))
        with self.assertRaises((zipfile.BadZipFile, ValueError)):
            self.fetch()
        path = self.args.out/"scan40/truth.json"
        prior = read_json(path)
        self.assertFalse(prior["complete"])
        self.assertEqual([v["camera"] for v in prior["views"]], list(HELD)+(list(self.added[:1])))
        self.assertFalse((path.parent/"depth_map_0009.pfm").exists())
        before = {v["camera"]: sha(path.parent/v["pfm"]) for v in prior["views"]}
        self.args.zip_file = self.archive
        recovered = read_json(self.fetch())
        self.assertTrue(recovered["complete"])
        self.assertEqual({v["camera"]: v["sha256"] for v in recovered["views"] if v["camera"] in before}, before)
        self.assertEqual(read_json(self.fetch()), recovered)
        with (path.parent/"depth_map_0007.pfm").open("r+b") as f:
            f.seek(-2, 2)
            f.write(b"xx")
        with self.assertRaisesRegex(ValueError, "CRC mismatch"):
            self.fetch()


if __name__ == "__main__":
    unittest.main()

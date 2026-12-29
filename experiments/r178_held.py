"""R178 post-freeze DTU evaluation inputs, full 1600x1200, no extraction.

Export V and J, install this file under J and upload held178.json and the
five held178-*.zip files to V. Run:

    python -Bu r178_held.py prepare [--in-place]
    python -Bu r178_held.py verify

prepare checks all package hashes, ZIP tables and camera archives, then
hard-links the uploads under J/data/held178 if supported. --in-place keeps
the inputs at V. Neither mode moves, changes or deletes an upload.
verify independently checks the full set and decodes all 375 targets on CPU.

After prepare, camera(scan, view) returns K, E. read(scan, view) returns
View(K, E, rgb, fg, depth_mm, valid). rgb is native uint8 RGB. Use .rgb01
for float32 [0,1]. depth_mm is axial Z. valid means depth_mm > 0. For
r33_full.measure use regions(fg) for the whole and foreground support.
Only the fixed test cameras may be requested. No prediction code is imported.
"""
import argparse
import errno
from functools import lru_cache
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import time
from typing import NamedTuple
import zipfile
import zlib

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENCV_OPENCL_RUNTIME="disabled",
                      OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

import cv2
import numpy as np


THIS = Path(__file__).absolute()
MANIFEST = "b9971bd4b0247f89cbbea84a9c4a5a49fdeb20f7f3788a6e54165c55974dee7c"
REV = "70ec15cd824556d17493e1c18e7e6c8b79f3ad94"
SCANS = (24, 37, 40, 106, 55, 63, 65, 69, 83, 97, 105, 110, 114, 118, 122)
TEST = (1, 2, 9, 10, 11, 12, 14, 15, 23, 24, 26, 27, 29, 30, 31, 32, 33, 34, 35, 41, 42, 43, 45, 46, 47)
SOURCES = (22, 25, 28, 4, 38, 0, 8, 44, 18, 40)
H, W = 1200, 1600
FILES = ("held178.json",) + tuple(f"held178-{i:02d}.zip" for i in range(1, 6))


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def safe(p, root):
    need(p.is_absolute() and root in p.parents and not p.is_symlink() and p.resolve() == p, p)
    return p


def roots():
    v, j = (Path(os.environ[key]) for key in ("V", "J"))
    need(__debug__ and v.name == "VRLab" and v.is_absolute() and v.is_dir() and v.resolve() == v,
         "export absolute V ending in VRLab")
    need(j.parent == v and safe(j, v).is_dir() and safe(THIS, j).is_file(), "install under V/J")
    if os.name == "nt":
        need(v.drive.upper() == "D:", "D drive test only")
    return v, j, safe(j / "data/held178", j)


def stamp(p):
    s = p.lstat()
    need(stat.S_ISREG(s.st_mode), ("not a regular file", p))
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bytes_checked(p, expected):
    t = stamp(p)
    b = p.read_bytes()
    need(stamp(p) == t and sha(b) == expected, ("SHA-256", p))
    return b


@lru_cache(maxsize=12)
def _check_zip_hash(p, fingerprint, digest):
    # Retain verification of unchanged files only. Never cache target pixels.
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    need(stamp(p) == fingerprint and h.hexdigest() == digest, ("ZIP SHA-256", p))


def _seal(d, name, obj):
    """Create an immutable receipt. Existing identical receipts are reusable."""
    p = safe(d / name, d)
    b = (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    if not p.exists():
        with p.open("xb") as f:
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
    bytes_checked(p, sha(b))
    return sha(b)


def _ids(scan, view):
    need(isinstance(scan, (int, np.integer)) and not isinstance(scan, bool) and scan in SCANS,
         ("outside the 15 scenes", scan))
    need(isinstance(view, (int, np.integer)) and not isinstance(view, bool)
         and view in TEST and view not in SOURCES, ("not a held-out camera", view))
    return int(scan), int(view)


def _names(n, v):
    return (f"scan{n}/image/{v:06d}.png", f"scan{n}/mask/{v:03d}.png",
            f"scan{n}/depth/depth_map_{v:04d}.pfm")


def _catalog(p):
    db = json.loads(bytes_checked(p, MANIFEST))
    need(db["schema"] == 1 and db["revision"] == REV and db["dataset"] == "turandai/gaussian-surfels-dtu"
         and tuple(db["scans"]) == SCANS and tuple(db["views"]) == TEST and not set(TEST).intersection(SOURCES)
         and set(db["cameras"]) == set(map(str, SCANS)), "protocol")
    need(tuple(pack["file"] for pack in db["packages"]) == FILES[1:]
         and db["counts"] == dict(image=375, mask=375, depth=375), "package list")
    required = set()
    for i, pack in enumerate(db["packages"]):
        need(tuple(pack["scans"]) == SCANS[3*i:3*i+3] and pack["count"] == 225, pack["file"])
        for n in pack["scans"]:
            for v in TEST:
                for k, name in zip(("image", "mask", "depth"), _names(n, v)):
                    row = db["files"][name]
                    need((row["scan"], row["camera"], row["kind"]) == (n, v, k), name)
                    required.add(name)
    need(set(db["files"]) == required and len(required) == 1125, "file inventory")
    return db


def _zip_table(z, db, pack):
    expected = [name for n in pack["scans"] for v in TEST for name in _names(n, v)]
    need(z.namelist() == expected and not z.comment, ("ZIP order or names", pack["file"]))
    for info in z.infolist():
        row = db["files"][info.filename]
        need(info.file_size == row["size"] and info.compress_size == row["packed"]
             and info.compress_type == row["method"] == (8 if row["kind"] == "depth" else 0)
             and info.CRC == int(row["crc32"], 16) and info.external_attr >> 16 == 0o100644
             and info.flag_bits == 0, ("member metadata", info.filename))


def _zip_check(p, db, pack):
    t = stamp(p)
    need(t[2] == pack["bytes"], ("ZIP size", p))
    _check_zip_hash(p, t, pack["sha256"])
    with zipfile.ZipFile(p) as z:
        _zip_table(z, db, pack)
    need(stamp(p) == t, ("changed ZIP", p))


def _camera_file(j, n, db):
    path = safe(j / f"data/small_overlap/scan{n}/cameras.npz", j)
    return bytes_checked(path, db["cameras"][str(n)])


def _calibration(b, v):
    # e1.prepare._projection / _calibration, followed by r46_fifteen_eval.bank.
    # Read only world_mat_<v>. Neither scale_mat nor a training pose enters.
    with np.load(io.BytesIO(b), allow_pickle=False) as bank:
        P = np.array(bank[f"world_mat_{v}"], dtype=np.float64, copy=True)
    need(P.shape in ((3, 4), (4, 4)) and np.isfinite(P).all(), "projection")
    P = P[:3, :]
    need(np.linalg.matrix_rank(P[:, :3]) == 3, "singular projection")
    if np.linalg.det(P[:, :3]) < 0:
        P *= -1.
    K, R, center = cv2.decomposeProjectionMatrix(P)[:3]
    need(abs(center[3, 0]) >= 1e-12 and abs(K[2, 2]) >= 1e-12, "camera at infinity")
    K /= K[2, 2]
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ (center[:3, 0] / center[3, 0])
    need(np.isfinite(K).all() and np.isfinite(E).all() and min(K[0, 0], K[1, 1]) > 0
         and np.allclose(K[2], [0, 0, 1]) and abs(K[0, 1]) <= .01 and abs(K[1, 0]) <= 1e-6
         and np.allclose(R @ R.T, np.eye(3), atol=1e-5) and np.isclose(np.linalg.det(R), 1, atol=1e-5),
         "invalid pinhole")
    K[0, 1] = K[1, 0] = 0.
    E[:3, 3] *= .001
    xy = np.array([[0., 0., 1.], [0., 1199., 1.], [1599., 0., 1.], [1599., 1199., 1.], [799.5, 599.5, 1.]])
    ray = xy @ np.linalg.inv(K).T
    xyz = (np.array([.45, .65, .75, .95, 1.10])[:, None]*ray - E[:3, 3]) @ R
    uv = (xyz*1000.) @ P[:, :3].T + P[:, 3]
    err = float(np.abs(uv[:, :2]/uv[:, 2:] - xy[:, :2]).max())
    need(err < .003, ("reprojection in pixels", err))
    return K, E, err


class View(NamedTuple):
    K: np.ndarray               # float64 [3,3], full frame, integer pixel centres
    E: np.ndarray               # float64 [4,4], OpenCV world-to-camera, translation in m
    rgb: np.ndarray             # uint8 [1200,1600,3], RGB
    fg: np.ndarray              # bool [1200,1600], original mask > 127
    depth_mm: np.ndarray        # float32 [1200,1600], upright, camera Z in mm
    valid: np.ndarray           # bool [1200,1600], independent of foreground

    @property
    def rgb01(self):
        return self.rgb.astype(np.float32) / np.float32(255.)


def _support(mask):
    return cv2.erode(mask.astype(np.uint8), np.ones((11, 11), np.uint8))[5:-5, 5:-5] > 0


def regions(fg):
    """Return (colour pixels, valid SSIM centres). For depth also intersect with View.valid."""
    need(fg.dtype == np.bool_ and fg.shape == (H, W), "foreground")
    return {"whole": (np.ones_like(fg), np.ones((H-10, W-10), np.bool_)), "fg": (fg, _support(fg))}


def _member(z, db, name):
    row = db["files"][name]
    b = z.read(name)
    need(len(b) == row["size"] and zlib.crc32(b) == int(row["crc32"], 16)
         and sha(b) == row["sha256"], ("member digest", name))
    return b


def _decode(z, db, n, v, K, E):
    rgb_name, mask_name, pfm_name = _names(n, v)
    def png(name, mode):
        return cv2.imdecode(np.frombuffer(_member(z, db, name), np.uint8), mode)
    bgr = png(rgb_name, cv2.IMREAD_UNCHANGED)
    need(bgr is not None and bgr.shape == (H, W, 3) and bgr.dtype == np.uint8, rgb_name)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask = png(mask_name, cv2.IMREAD_GRAYSCALE)
    need(mask is not None and mask.shape == (H, W) and mask.dtype == np.uint8, mask_name)
    fg = mask > 127
    mr = db["files"][mask_name]
    need(.005 < fg.mean() < .9999 and int(fg.sum()) == mr["foreground"]
         and int(_support(fg).sum()) == mr["ssim_windows"], ("mask support", mask_name))
    b = _member(z, db, pfm_name)
    need(len(b) == 7680016 and b[:16] == b"Pf\n1600 1200\n-1\n", pfm_name)
    depth = np.frombuffer(b, "<f4", offset=16).reshape(H, W)[::-1].astype(np.float32, order="C", copy=True)
    valid = depth > 0.
    dr = db["files"][pfm_name]
    need(np.isfinite(depth).all() and int(valid.sum()) == dr["positive"]
         and int((valid & fg).sum()) == dr["fg_positive"] > 0, ("depth support", pfm_name))
    return View(K, E, rgb, fg, depth, valid)


def _locations(v, d, where):
    need(set(where) == set(FILES) and set(where.values()) <= {"local", "upload"}, "locations")
    return {name: safe(base / name, base) for name in FILES
            for base in [d if where[name] == "local" else v]}


def _receipt(where):
    return dict(schema=1, manifest=MANIFEST, loader=sha(THIS.read_bytes()), locations=where)


def prepare(in_place=False):
    """Pin all upload content before any link. A retry can reuse existing valid links."""
    v, j, d = roots()
    d.mkdir(parents=True, exist_ok=True)
    if safe(d / "ready.json", d).exists():
        bank = Held()
        bank.check_sources()
        return bank.ready
    where = {name: "local" if safe(d/name, d).exists() else "upload" for name in FILES}
    paths = _locations(v, d, where)
    db = _catalog(paths[FILES[0]])
    initial = {name: stamp(path) for name, path in paths.items()}
    for pack in db["packages"]:
        _zip_check(paths[pack["file"]], db, pack)
        print("ZIP", pack["file"], pack["count"], pack["sha256"], flush=True)
    for n in SCANS:
        _camera_file(j, n, db)
    for name, path in paths.items():
        need(stamp(path) == initial[name], ("upload changed", path))
        if in_place or where[name] == "local":
            continue
        dst = safe(d / name, d)
        try:
            os.link(path, dst)
        except OSError as exc:
            if exc.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES, errno.EMLINK,
                                 errno.ENOSYS, errno.EOPNOTSUPP, errno.EROFS):
                raise
            print("IN_PLACE", name, exc.errno, flush=True)
        else:
            need(stamp(dst)[:4] == initial[name][:4] and dst.samefile(path), "hard link")
            where[name] = "local"
    proof = _receipt(where)
    _seal(d, "ready.json", proof)
    return proof


class Held:
    """Reusable, read-only evaluation handle. All arrays returned are caller-owned."""
    def __init__(self):
        v, self.j, self.d = roots()
        proof = safe(self.d / "ready.json", self.d)
        stamp(proof)
        self.ready = json.loads(proof.read_bytes())
        where = self.ready["locations"]
        self.paths = _locations(v, self.d, where)
        need(self.ready == _receipt(where), "wrong loader or manifest")
        self.db = _catalog(self.paths[FILES[0]])

    def check_sources(self):
        for pack in self.db["packages"]:
            p = self.paths[pack["file"]]
            _zip_check(safe(p, p.parent), self.db, pack)
        for n in SCANS:
            _camera_file(self.j, n, self.db)

    def camera(self, scan, view):
        n, v = _ids(scan, view)
        return _calibration(_camera_file(self.j, n, self.db), v)[:2]

    def read(self, scan, view):
        n, v = _ids(scan, view)
        K, E = self.camera(n, v)
        pack = self.db["packages"][SCANS.index(n)//3]
        p = self.paths[pack["file"]]
        t = stamp(safe(p, p.parent))
        need(t[2] == pack["bytes"], "archive length")
        _check_zip_hash(p, t, pack["sha256"])
        with zipfile.ZipFile(p) as z:
            _zip_table(z, self.db, pack)
            out = _decode(z, self.db, n, v, K, E)
        need(stamp(p) == t, "changed during read")
        return out


def camera(scan, view):
    """K, E for an evaluation camera. Does not access PNGs or depth."""
    n, v = _ids(scan, view)
    return Held().camera(n, v)


def read(scan, view):
    """One held camera and its three original data members."""
    n, v = _ids(scan, view)
    return Held().read(n, v)


def verify():
    """Full CPU verification and content-only receipt. No worker or model code."""
    bank = Held()
    _check_zip_hash.cache_clear()
    bank.check_sources()
    stats = {}
    for pack in bank.db["packages"]:
        p = bank.paths[pack["file"]]
        t = stamp(safe(p, p.parent))
        _check_zip_hash(p, t, pack["sha256"])
        with zipfile.ZipFile(p) as z:
            _zip_table(z, bank.db, pack)
            for n in pack["scans"]:
                buf = _camera_file(bank.j, n, bank.db)
                counts = dict(views=0, foreground=0, valid=0, fg_valid=0, windows=0)
                errors = []
                for v in TEST:
                    K, E, err = _calibration(buf, v)
                    view = _decode(z, bank.db, n, v, K, E)
                    counts["views"] += 1
                    counts["foreground"] += int(view.fg.sum())
                    counts["valid"] += int(view.valid.sum())
                    counts["fg_valid"] += int((view.fg & view.valid).sum())
                    counts["windows"] += int(_support(view.fg).sum())
                    errors.append(err)
                    del view
                stats[str(n)] = counts
                print("HELD", n, counts["views"], counts["fg_valid"], f"max_px={max(errors):.8g}", flush=True)
        need(stamp(p) == t, "changed during audit")
    need(sum(s["views"] for s in stats.values()) == 375, "coverage")
    proof = dict(ready=bank.ready, scans=stats, views=375, members=1125,
                 cameras=bank.db["cameras"], packages=bank.db["packages"])
    return _seal(bank.d, "verified.json", proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("prepare", "verify"))
    parser.add_argument("--in-place", action="store_true", help="prepare without creating upload hard links")
    a = parser.parse_args()
    if a.mode != "prepare" and a.in_place:
        parser.error("--in-place applies to prepare")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    start = time.monotonic()
    if a.mode == "prepare":
        print("READY", MANIFEST, prepare(a.in_place)["locations"], flush=True)
    else:
        print("VERIFIED", 375, 1125, verify(), flush=True)
    print("SECONDS", round(time.monotonic()-start, 2), flush=True)


if __name__ == "__main__":
    main()

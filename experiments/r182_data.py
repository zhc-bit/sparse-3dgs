"""Freeze the ten DP-GS-stride T&T inputs. No SfM points, scores or GT enter the manifest."""
import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
from PIL import Image


# Frame counts from the official image-set directory listings, independent of SfM failures.
COUNTS = {"Truck": 251, "Caterpillar": 383, "Barn": 410, "Ignatius": 263}
REV = "f5c9529539ab3e93dc33362f84034c6704bd7256"
TRUCK = {
    "sparse/0/cameras.bin": "f183f5e1a0ddbca7bb4e1e12c74ee2939069ea69929710a5af0692d3f53e3ac5",
    "sparse/0/images.bin": "437cdb07de6e45ecb4bdf986f7faa0017148879437b66497145ecdb7ec31403e",
    "images/000001.jpg": "38063d904ed164b1e32193ab9b087b939e0a873767582e52162672f5d25beb56",
    "images/000028.jpg": "d214813dfae5e1b6c7d3c18496561b22e5972486d4a02a0c310e198b03272b04",
    "images/000055.jpg": "6df74985b165baa7536d9ecaa938001fc0c333998e23a2826bd1c8035f97834d",
    "images/000082.jpg": "5da059fcc506b6b1eeb9dc571d10f1d0c468e6ebc4aaa7d705061375900b354e",
    "images/000109.jpg": "d600f94fcf6347fee7fb87f6fac6a3375798b9cecf2b56e34086f5e7f209bd5c",
    "images/000136.jpg": "b81ad1b13a8665820d45aedc31a714d19dea2f541f65fff4577a63a847727582",
    "images/000163.jpg": "adbd3bb10f182a460d637ce8c4377adc0833ad14c4bdb6e4fb9ad6c1e3ff799a",
    "images/000190.jpg": "f208b721f092114a26e6bc60553025d84a263179fc5b97211244013a5831ba24",
    "images/000217.jpg": "9a2642a94f59cf079f7e28e68bb61cef00c41c5627157f811950011d91303aed",
    "images/000244.jpg": "54e6a1d12a8e83edb0d4c8dc44807fdb9b526288e1912dafabfe741b0bf9dcf3",
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unpack(f, fmt):
    s = struct.Struct("<" + fmt)
    return s.unpack(f.read(s.size))


def read_cameras(p):
    cams = {}
    with p.open("rb") as f:
        n, = unpack(f, "Q")
        for _ in range(n):
            cid, model, w, h = unpack(f, "iiQQ")
            need(model in (0, 1), "undistorted PINHOLE or SIMPLE_PINHOLE required")
            params = unpack(f, "4d" if model else "3d")
            fx, fy, cx, cy = params if model else (params[0], *params)
            need(cid not in cams and min(fx, fy, w, h) > 0 and np.isfinite(params).all(), "bad K")
            cams[cid] = (w, h, [[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
        need(not f.read(1), "trailing camera bytes")
    return cams


def read_poses(p, wanted):
    out = {}
    with p.open("rb") as f:
        n, = unpack(f, "Q")
        for _ in range(n):
            iid, qw, x, y, z, tx, ty, tz, cid = unpack(f, "i7di")
            raw = bytearray()
            while True:
                c = f.read(1)
                need(c and len(raw) < 4096, "invalid image name")
                if c == b"\x00":
                    break
                raw += c
            name = raw.decode("utf8")
            count, = unpack(f, "Q")
            f.seek(24 * count, os.SEEK_CUR)  # skip all point / track records
            if name not in wanted:
                continue
            need(name not in out, "duplicate registered name " + name)
            q = np.array([qw, x, y, z], dtype=np.float64)
            need(abs(np.linalg.norm(q) - 1) < 1e-5, "invalid quaternion " + name)
            qw, x, y, z = q / np.linalg.norm(q)
            E = np.array([
                [1-2*(y*y+z*z), 2*(x*y-z*qw), 2*(x*z+y*qw), tx],
                [2*(x*y+z*qw), 1-2*(x*x+z*z), 2*(y*z-x*qw), ty],
                [2*(x*z-y*qw), 2*(y*z+x*qw), 1-2*(x*x+y*y), tz],
                [0., 0., 0., 1.],
            ])
            need(np.isfinite(E).all() and abs(np.linalg.det(E[:3, :3])-1) < 1e-7, "bad E")
            out[name] = (cid, iid, E)
        need(f.tell() == p.stat().st_size, "COLMAP images.bin size mismatch")
    need(set(out) == set(wanted), f"missing calibrated images: {sorted(set(wanted)-set(out))}")
    return out


def selected(scene):
    n = COUNTS[scene]
    names = [f"{i+1:06}.jpg" for i in range(n)][::n // 9]
    need(len(names) == 10, "DP-GS stride did not yield ten images")
    return names


def freeze(root, scene, source):
    base = (root / "tnt" / scene).resolve(strict=True)
    need(root in base.parents, "scene outside R")
    names = selected(scene)
    files = ["sparse/0/cameras.bin", "sparse/0/images.bin"] + ["images/" + i for i in names]
    checks = {}
    for rel in files:
        p = (base / rel).resolve(strict=True)
        need(root in p.parents and p.is_file(), "not a file under R: " + rel)
        checks[rel] = sha(p)
        if source == "nvs-bench":
            need(scene == "Truck" and checks[rel] == TRUCK[rel], "nvs-bench hash mismatch " + rel)
    cams = read_cameras(base / files[0])
    poses = read_poses(base / files[1], names)
    photos, centers = [], []
    for name in names:
        rel = "images/" + name
        cid, iid, E = poses[name]
        cw, ch, raw_K = cams[cid]
        with Image.open(base / rel) as im:
            w, h = im.size
            need(im.getexif().get(274, 1) == 1, "invalid EXIF " + name)
            im.load()
        if (cw, ch) != (w, h):
            need(scene == "Truck" and source == "nvs-bench" and
                 (cw, ch, w, h) == (1957, 1091, 979, 546) and
                 (raw_K[0][2], raw_K[1][2]) == (978.5, 545.5), "calibration mismatch " + name)
        # COLMAP uses pixel corners as coordinates, so rescale before any -0.5 conversion.
        sx, sy = w/cw, h/ch
        K = np.diag([sx, sy, 1.]) @ raw_K
        np.testing.assert_allclose(np.diag([1/sx, 1/sy, 1.]) @ K, raw_K, rtol=1e-12, atol=1e-12)
        if (cw, ch) != (w, h):
            np.testing.assert_allclose(K[:2, 2], [w/2, h/2], rtol=0., atol=1e-10)
        centers.append(-E[:3, :3].T @ E[:3, 3])
        photos.append(dict(name=name, file=rel, sha256=checks[rel], width=w, height=h,
                           K=K.tolist(), E=E.tolist(), camera_id=cid, image_id=iid,
                           calibration_width=cw, calibration_height=ch, K_original=raw_K,
                           scale_xy=[sx, sy]))
    c = np.stack(centers)
    d = np.linalg.norm(c[:, None] - c[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    need(d.min() > 1e-9, "repeated camera center")
    data = dict(scene=scene, photos=photos, convention="colmap", extrinsic="world_to_camera",
                frame="original_COLMAP_arbitrary_scale", calibration_source=source,
                source_revision=REV if source == "nvs-bench" else None,
                calibration_sha256={k: checks[k] for k in files[:2]}, n_all=COUNTS[scene],
                selection="DP-GS sorted full image names [::len(names)//9]; exactly ten",
                training_inputs="only listed RGB, K, E; no point tracks, foreground masks or GT")
    path = base / "input.json"
    payload = (json.dumps(data, indent=2, allow_nan=False) + "\n").encode()
    need(not path.is_symlink(), "symlink manifest")
    if path.exists():
        need(path.read_bytes() == payload, "different manifest already exists")
    else:
        tmp = path.with_name(f".input.{os.getpid()}.tmp")
        with tmp.open("xb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    print("R182_INPUT", path, sha(path), names, "median nearest baseline (COLMAP)",
          float(np.median(d.min(axis=1))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", choices=COUNTS, default="Truck")
    parser.add_argument("--source", default="nvs-bench", help="nvs-bench checks pinned Truck hashes")
    parser.add_argument("--list", action="store_true")
    a = parser.parse_args()
    if a.list:
        print(*selected(a.scene))
    else:
        freeze(Path(os.environ["R"]).resolve(strict=True), a.scene, a.source)

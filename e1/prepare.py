"""Prepare exactly three calibrated RGB inputs before server-side features."""
import argparse
from contextlib import nullcontext
import hashlib
from pathlib import Path

import cv2
import numpy as np

from .io import read_json, sha, validate, write_json


def _keys(obj, required, optional=()):
    if not isinstance(obj, dict) or not set(required) <= obj.keys() or (
            obj.keys() - set(required) - set(optional)):
        raise ValueError(f"expected keys {required}, optional {optional}")


def _read(path, nd):
    # Unchanged also suppresses automatic EXIF rotation relative to calibration.
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim != nd:
        raise ValueError(f"invalid image channels for {path.name}")
    if nd == 3:
        if im.shape[2] != 3 or im.dtype != np.uint8:
            raise ValueError("expected three-channel uint8 RGB")
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if path.suffix.lower() != ".png" or im.dtype not in (np.uint8, np.uint16):
        raise ValueError("masks must be single-channel uint8/16 PNG")
    return im


def _projection(P):
    P = np.array(P, dtype=np.float64, copy=True)
    if P.shape not in ((3, 4), (4, 4)) or not np.isfinite(P).all():
        raise ValueError("expected a finite 3x4 or 4x4 world_mat")
    P = P[:3, :]
    if np.linalg.matrix_rank(P[:, :3]) != 3:
        raise ValueError("singular camera projection")
    if np.linalg.det(P[:, :3]) < 0:
        P *= -1.
    K, R, center = cv2.decomposeProjectionMatrix(P)[:3]
    if abs(center[3, 0]) < 1e-12 or abs(K[2, 2]) < 1e-12:
        raise ValueError("camera at infinity")
    K /= K[2, 2]
    E = np.eye(4)
    E[:3, :3] = R
    E[:3, 3] = -R @ (center[:3, 0]/center[3, 0])
    return K, E, P


def _calibration(v, cameras):
    if cameras is None:
        K, E = np.asarray(v["K"], float), np.asarray(v["w2c"], float)
        if E.shape == (3, 4):
            E = np.vstack([E, [0., 0., 0., 1.]])
        if K.shape != (3, 3) or E.shape != (4, 4):
            raise ValueError("expected K[3,3] and w2c[3,4] or [4,4]")
        K = K.copy()
        P, source = K @ E[:3], "explicit"
    else:
        idx = v["camera_id"]
        if type(idx) is not int or idx < 0:
            raise ValueError("camera_id must be the nonnegative integer in world_mat_ID")
        source = f"world_mat_{idx}"
        # Do not use scale_mat, a dense reconstruction or any unused cameras.
        K, E, P = _projection(cameras[source])
    if (not np.isfinite(K).all() or not np.isfinite(E).all()
            or not np.allclose(K[2], [0, 0, 1]) or min(K[0, 0], K[1, 1]) <= 0
            or abs(K[0, 1]) > .01 or abs(K[1, 0]) > 1e-6
            or not np.allclose(E[3], [0, 0, 0, 1])
            or not np.allclose(E[:3, :3] @ E[:3, :3].T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(E[:3, :3]), 1, atol=1e-5)):
        raise ValueError("expected rigid OpenCV w2c and undistorted zero-skew pinhole")
    K[0, 1] = K[1, 0] = 0.  # numerical noise from decomposing rounded projections
    return K, E, P, source


def _roi(v, shape):
    h, w = shape[:2]
    if v["size"] != [w, h]:
        raise ValueError("RGB dimensions differ from calibrated [width,height]")
    s = min(h, w)
    roi = v.get("crop", [(w-s)//2, (h-s)//2, s])
    if len(roi) != 3 or not all(type(i) is int for i in roi):
        raise ValueError("crop must have integer [left,top,side]")
    left, top, s = roi
    if min(left, top) < 0 or s <= 0 or left+s > w or top+s > h:
        raise ValueError("crop outside image")
    r = 256./s
    A = np.array([[r, 0., r*(.5-left)-.5], [0., r, r*(.5-top)-.5], [0., 0., 1.]])
    return roi, A


def _resize(im, roi, mask=False):
    x, y, s = roi
    mode = cv2.INTER_NEAREST_EXACT if mask else (cv2.INTER_AREA if s > 256 else cv2.INTER_LINEAR)
    return cv2.resize(im[y:y+s, x:x+s], (256, 256), interpolation=mode)


def _reprojection(P, A, K_out, E_ref, E_rel, metres):
    # Probe points in this camera; independently compare the original projection
    # evaluated in raw world units and the metric, reference-relative projection.
    uvz = np.array([[16., 30., 1.], [127.5, 127.5, 1.], [239., 211., 1.]])
    cam = (uvz @ np.linalg.inv(K_out).T) * np.array([[.7], [1.4], [2.5]])
    X = np.column_stack([cam, np.ones(3)]) @ np.linalg.inv(E_rel).T
    world = X @ np.linalg.inv(E_ref).T
    world[:, :3] /= metres
    pix = world @ P.T @ A.T
    if np.any(pix[:, 2] <= 0):
        raise ValueError("projection has negative optical depth")
    err = float(np.max(np.abs(pix[:, :2]/pix[:, 2:] - uvz[:, :2])))
    if not np.isfinite(err) or err > .05:
        raise ValueError(f"calibration round-trip exceeded .05 px ({err})")
    return err


def prepare(manifest, output):
    manifest, output = Path(manifest), Path(output)
    note = output.with_suffix(".prepare.json")
    if output.suffix != ".npz" or output.exists() or note.exists():
        raise ValueError("choose a fresh .npz path and sidecar")
    m = read_json(manifest)
    _keys(m, ("metres_per_unit", "hidden_box", "labels", "weak", "views"), ("cameras_npz",))
    scale = m["metres_per_unit"]
    if type(scale) not in (float, int) or not np.isfinite(scale) or scale <= 0:
        raise ValueError("declare a positive conversion from camera units to metres")
    views = m["views"]
    if not isinstance(views, list) or len(views) != 3:
        raise ValueError("supply exactly three input views")
    root = manifest.parent
    dtu = "cameras_npz" in m
    for v in views:
        _keys(v, ("rgb", "size", "camera_id") if dtu else ("rgb", "size", "K", "w2c"), ("crop",))
    if (len({(root/v["rgb"]).resolve() for v in views}) != 3 or
            (dtu and len({v["camera_id"] for v in views}) != 3)):
        raise ValueError("repeated image or camera")
    meta = dict(kind="three_calibrated_views", manifest_sha256=sha(manifest),
                metres_per_unit=scale, cameras_npz=m.get("cameras_npz"), views=[])
    images, intrinsics, extrinsics = [], [], []
    context = np.load(root/m["cameras_npz"], allow_pickle=False) if dtu else nullcontext()
    with context as cams:
        for i, v in enumerate(views):
            path = root/v["rgb"]
            im = _read(path, 3)
            roi, A = _roi(v, im.shape)
            K, E, P, source = _calibration(v, cams)
            em = E.copy()
            em[:3, 3] *= scale
            if i == 0:
                ref = em.copy()
                reference_roi, reference_shape = roi, im.shape[:2]
            rel = em @ np.linalg.inv(ref)
            k = A @ K
            err = _reprojection(P, A, k, ref, rel, scale)
            images.append(_resize(im, roi))
            intrinsics.append(k)
            extrinsics.append(rel)
            digest = hashlib.sha256(P.astype("<f8").tobytes()).hexdigest()
            meta["views"].append(dict(rgb=v["rgb"], sha256=sha(path), calibration=source,
                projection_sha256=digest, projection=P, size=v["size"], crop=roi, A=A,
                K_original=K, w2c_original=E, K=k, w2c_relative_m=rel, roundtrip_px=err))
    centers = np.array([-e[:3, :3].T @ e[:3, 3] for e in extrinsics])
    if any(np.linalg.norm(centers[i]-centers[j]) <= 1e-8 for i, j in ((0, 1), (1, 2), (0, 2))):
        raise ValueError("three distinct camera centres are required for this experiment")
    out = dict(images=np.stack(images), K=np.stack(intrinsics), w2c=np.stack(extrinsics),
               hidden_box=np.array(m["hidden_box"], dtype=float))
    for key in ("labels", "weak"):
        path = root/m[key]
        mask = _read(path, 2)
        if mask.shape != reference_shape:
            raise ValueError("reference masks must be at original reference resolution")
        if key == "weak" and not np.isin(mask, [0, 1, 255, 65535]).all():
            raise ValueError("weak mask must be binary")
        mask = _resize(mask, reference_roi, True)
        out[key] = mask.astype(np.int32) if key == "labels" else mask > 0
        meta[key] = dict(file=m[key], sha256=sha(path))
    if np.any(out["weak"] & (out["labels"] == 0)):
        raise ValueError("weak pixels require positive chart IDs")
    validate(out)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, **out)
    meta.update(sha256=sha(output), hidden_box_m=out["hidden_box"])
    write_json(note, meta)
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args(argv)
    info = prepare(args.manifest, args.output)
    print(f"Prepared {args.output} (sha256 {info['sha256']})")


if __name__ == "__main__":
    main()

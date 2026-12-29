"""R178 CPU metrics. Call only after freezing the field and the independent meshes.

    metric = LPIPS()  # offline, unavailable if the weights have not been staged
    g[v] = gaussian_score(view, z=z, rgb=rgb, alpha=alpha, lpips=metric)
    m[v] = mesh_score(view, z=mesh_z)
    per_scene = summarize(g)
    study = aggregate({scan: g})

Optional reference_z is the same representation and camera of a fixed baseline.
Optional partitions are region masks used only for evaluation. All input z arrays
are axial camera depth in metres. Keep the return values, protocol(), metric.status
and the renderer/baseline identities in the caller's sealed record.
"""
import io
import json
import math
import os
from pathlib import Path
import re
import zipfile

import cv2
import numpy as np

if __package__:
    from . import r178_held as H
else:
    import r178_held as H

THIS = Path(__file__).absolute()
LOADER = "e81d00fce0c34eb2c3da35582e931b9c39bb16c5a67b5b0326ddaacd4c08c7b3"
WHEEL = "lpips-0.1.4-py3-none-any.whl"
BACKBONE = "squeezenet1_1-b8a52dc0.pth"
HEAD = "lpips/weights/v0.1/squeeze.pth"
LP_SPEC = "LPIPS-Squeeze/0.1, lpips 0.1.4 head, torchvision SqueezeNet1_1, CPU float32"
need = H.need
CAPS = (5, 20, 200)
LEVELS = (1, 5)
COUNTS = ("n", "hit", "miss", "early", "late", "within1", "within5")
PAIR_COUNTS = ("old_within", "both_right", "wrong_to_right", "right_to_wrong", "both_wrong")
BASE_METRICS = ("hit1", "hit5", "miss_rate", "early_rate", "late_rate", "L5", "L20", "L200")
RGB_METRICS = ("mse", "psnr", "ssim", "mean_alpha", "lpips")
PAIR_METRICS = ("old_hit", "wrong_to_right_rate", "right_to_wrong_rate", "net_rate",
                "repair_given_wrong", "damage_given_right")


def _scope():
    v, j, _ = H.roots()
    need(H.safe(THIS, j).is_file(), "install r178_metrics under J")
    return v, j


def protocol():
    _scope()
    H.bytes_checked(H.THIS, LOADER)
    return dict(schema="r178.metrics.1", metrics_sha256=H.sha(THIS.read_bytes()),
                held_sha256=LOADER, manifest=H.MANIFEST, numpy=np.__version__, cv2=cv2.__version__,
                views=list(H.TEST), size_wh=[H.W, H.H], scene_ids=list(H.SCANS),
                camera="OpenCV axial Z. float32 prediction m > 0.01 and finite, float64 mm errors",
                depth="n = region AND GT > 0. inclusive 1/5 mm. misses fail and cost the full 5/20/200 mm cap",
                paired="same fixed n. rates / n. conditional rates use old wrong or old right support",
                rgb="clipped RGB [0,1], PSNR dB, region pixels independent of depth. +inf string at zero MSE",
                ssim="r33_full float32 Gaussian 11x11 sigma 1.5, RGB mean, complete region windows",
                lpips=LP_SPEC, lpips_input="native full frame RGB [-1,1]. fg composites both on RGB 0.5",
                aggregate="camera arithmetic per scene, scene arithmetic primary. pixel pooled separately",
                zero_support="null and explicit support. macro reports contributing counts for each metric")


class LPIPS:
    """Offline-only CPU LPIPS. A supplied but invalid weight pin is a hard error.

    R178_LPIPS_SHA256 pins lpips178.json in J/data/lpips178 or directly in V.
    It contains the three SHA256 values keyed by WHEEL, BACKBONE and HEAD.
    The head is read from the wheel as data. No package code is imported from it.
    """
    def __init__(self):
        v, j = _scope()
        self.status = dict(available=False, spec=LP_SPEC, reason="weights not pinned")
        pin = os.environ.get("R178_LPIPS_SHA256")
        if not pin:
            return
        need(re.fullmatch("[0-9a-f]{64}", pin), "R178_LPIPS_SHA256")
        self.status.update(manifest=pin, reason="pinned manifest or weights missing")
        path = H.safe(j / "data/lpips178/lpips178.json", j)
        if not path.is_file():
            path = H.safe(v / "lpips178.json", v)
        if not path.is_file():
            return
        hashes = json.loads(H.bytes_checked(path, pin))
        need(set(hashes) == {WHEEL, BACKBONE, HEAD}
             and all(re.fullmatch("[0-9a-f]{64}", val) for val in hashes.values())
             and hashes[BACKBONE].startswith("b8a52dc0"), "LPIPS identity")
        files = {k: H.safe(path.parent / k, path.parent) for k in (WHEEL, BACKBONE)}
        if not all(p.is_file() for p in files.values()):
            return
        with zipfile.ZipFile(io.BytesIO(H.bytes_checked(files[WHEEL], hashes[WHEEL]))) as archive:
            need(archive.namelist().count(HEAD) == 1 and archive.getinfo(HEAD).file_size < 1 << 20, HEAD)
            head = archive.read(HEAD)
        need(H.sha(head) == hashes[HEAD], "LPIPS calibration digest")
        weights = H.bytes_checked(files[BACKBONE], hashes[BACKBONE])
        self._init_cpu(head, weights)
        self.status.update(available=True, reason=None, weights=hashes)

    def _init_cpu(self, head, weights):
        # lpipsPyTorch SqueezeNet/LPIPS used in r6_perceptual. Only the feature
        # extractor is needed. weights=None avoids all implicit downloads.
        import torch
        import torchvision
        self.torch = torch
        self.status.update(torch=str(torch.__version__), torchvision=str(torchvision.__version__))
        def load(buf):
            return torch.load(io.BytesIO(buf), map_location="cpu", weights_only=True)
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            model = torchvision.models.squeezenet1_1(weights=None)
            model.load_state_dict(load(weights), strict=True)
            self.net = model.features.float().eval().requires_grad_(False)
        self.head = {}
        linear = load(head)
        channels = {2: 64, 5: 128, 8: 256, 10: 384, 11: 384, 12: 512, 13: 512}
        for i, (layer, width) in enumerate(channels.items()):
            w = linear.pop(f"lin{i}.model.1.weight")
            need(w.shape == (1, width, 1, 1) and w.dtype == torch.float32
                 and torch.isfinite(w).all().item(), "LPIPS linear weight")
            self.head[layer] = w
        need(not linear, "unexpected LPIPS calibration keys")
        self.mu = torch.tensor([-.030, -.088, -.188], device="cpu", dtype=torch.float32)[None, :, None, None]
        self.std = torch.tensor([.458, .448, .450], device="cpu", dtype=torch.float32)[None, :, None, None]
        a = np.zeros((64, 64, 3), np.float32)
        need(self._distance(a, a) == 0. and self._distance(a, 1. - a) > 0., "LPIPS sanity check")

    def _distance(self, a, b):
        torch = self.torch
        with torch.inference_mode(), torch.autocast(device_type="cpu", enabled=False):
            # Evaluate both images together. Keep one layer at a time.
            x = torch.from_numpy(np.stack((a, b))).permute(0, 3, 1, 2).contiguous()
            x = (x * 2. - 1. - self.mu) / self.std
            scores = []
            for i, block in enumerate(self.net, 1):
                x = block(x)
                if i in self.head:
                    y = x / (torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True)) + 1e-10)
                    diff = (y[0:1] - y[1:2]) ** 2
                    scores.append(torch.nn.functional.conv2d(diff, self.head[i]).mean())
                    del y, diff
            value = float(torch.stack(scores).sum().item())
        need(math.isfinite(value), "nonfinite LPIPS")
        return value

    def __call__(self, a, b, mask=None):
        if not self.status["available"]:
            return None
        if mask is None:
            return self._distance(a, b)
        neutral = np.float32(.5)
        return self._distance(np.where(mask[..., None], a, neutral),
                              np.where(mask[..., None], b, neutral))


def _ratio(x, n):
    return x / n if n else None


def _psnr(mse):
    if mse is None:
        return None
    return -10. * math.log10(mse) if mse else "+inf"


def _array(x, shape, dtype, name):
    need(isinstance(x, np.ndarray) and x.shape == shape and x.dtype == dtype, name)


def _prediction(z):
    _array(z, (H.H, H.W), np.float32, "Z must be float32 metres")
    need((z >= 0.).all(), "negative or NaN Z")
    # Threshold BEFORE promoting, as in r33_eval.depths.
    zz = z.astype(np.float64)
    zz[z <= np.float32(.01)] = np.inf
    return zz * 1000.


def _ssim(a, b):
    """r33_full.structure on CPU, no image padding enters the result."""
    kernel = cv2.getGaussianKernel(11, 1.5).astype(np.float32)
    unit = np.ones((1, 1), np.float32)
    def smooth(x):
        y = cv2.sepFilter2D(x, -1, unit, kernel)[5:-5]
        return cv2.sepFilter2D(y, -1, kernel, unit)[:, 5:-5]
    x, y = smooth(a), smooth(b)
    s, t, u = smooth(a*a), smooth(b*b), smooth(a*b)
    term = ((2*x*y + .0001) * (2*(u - x*y) + .0009)) / (
        (x*x + y*y + .0001) * (s - x*x + t - y*y + .0009))
    need(np.isfinite(term).all(), "nonfinite SSIM")
    return term.mean(axis=-1)


def _paired(d, n, now):
    before = d["old_within"]
    good, bad = d["wrong_to_right"], d["right_to_wrong"]
    need(sum(d[k] for k in PAIR_COUNTS[1:]) == n and d["both_right"] + bad == before
         and now - before == good - bad, "paired conservation")
    d.update(old_hit=_ratio(before, n), wrong_to_right_rate=_ratio(good, n),
             right_to_wrong_rate=_ratio(bad, n), net_rate=_ratio(good - bad, n),
             repair_given_wrong=_ratio(good, n - before), damage_given_right=_ratio(bad, before))
    return d


def _rates(r):
    n = r["n"]
    need(n == r["miss"] + r["hit"] and r["within1"] <= r["within5"]
         and r["within5"] + r["early"] + r["late"] == r["hit"], "depth conservation")
    r.update(hit1=_ratio(r["within1"], n), hit5=_ratio(r["within5"], n),
             miss_rate=_ratio(r["miss"], n), early_rate=_ratio(r["early"], n),
             late_rate=_ratio(r["late"], n))
    for q in CAPS:
        r[f"L{q}"] = _ratio(r[f"sum_L{q}"], n)
    if r["paired"] is not None:
        for q in LEVELS:
            _paired(r["paired"][str(q)], n, r[f"within{q}"])
    if r["kind"] == "gaussian":
        r.update(mse=_ratio(r["sum_mse"], r["pixels"]), ssim=_ratio(r["sum_ssim"], r["windows"]),
                 mean_alpha=_ratio(r["sum_alpha"], r["pixels"]))
        r["psnr"] = _psnr(r["mse"])
    return r


def _geometry(delta, old, support):
    d = delta[support]
    hit = np.isfinite(d)
    err = np.abs(d)
    n = int(err.size)
    r = dict(n=n, hit=int(hit.sum()), miss=n-int(hit.sum()), early=int((d < -5.).sum()),
             late=int(((d > 5.) & hit).sum()), paired={} if old is not None else None)
    for q in CAPS:
        r[f"sum_L{q}"] = float(np.minimum(err, q).sum())
    ref = old[support] if old is not None else None
    for q in LEVELS:
        new = err <= q
        r[f"within{q}"] = int(new.sum())
        if ref is not None:
            prev = ref <= q
            r["paired"][str(q)] = dict(old_within=int(prev.sum()), both_right=int((new & prev).sum()),
                                       wrong_to_right=int((new & ~prev).sum()),
                                       right_to_wrong=int((~new & prev).sum()),
                                       both_wrong=int((~new & ~prev).sum()))
    return r


def _score(view, z, reference_z, partitions, rgb=None, alpha=None, lpips=None):
    _scope()
    shape = H.H, H.W
    _array(view.depth_mm, shape, np.float32, "GT axial depth")
    _array(view.valid, shape, np.bool_, "GT support")
    need(np.isfinite(view.depth_mm).all() and np.array_equal(view.valid, view.depth_mm > 0),
         "GT validity must match positive depth")
    regions = H.regions(view.fg)
    for name, mask in (partitions or {}).items():
        need(isinstance(name, str) and name.strip() and name not in regions, "reserved region name")
        _array(mask, shape, np.bool_, "partition " + name)
        regions[name] = mask, H._support(mask)
    delta = _prediction(z) - view.depth_mm
    old = None if reference_z is None else np.abs(_prediction(reference_z) - view.depth_mm)
    colour = rgb is not None
    if colour:
        _array(rgb, shape+(3,), np.float32, "RGB prediction")
        _array(alpha, shape, np.float32, "alpha prediction")
        _array(view.rgb, shape+(3,), np.uint8, "RGB GT")
        need(np.isfinite(rgb).all() and np.isfinite(alpha).all(), "nonfinite colour or alpha")
        pred, truth = np.clip(rgb, 0., 1.), view.rgb01
        mse = np.square(pred - truth).mean(axis=-1)
        structural = _ssim(truth, pred)
    result = {}
    for name, (mask, windows) in regions.items():
        r = _geometry(delta, old, mask & view.valid)
        r.update(kind="gaussian" if colour else "mesh", pixels=int(mask.sum()), windows=int(windows.sum()))
        if colour:
            value = pin = None
            if lpips is not None and name in ("whole", "fg") and r["pixels"]:
                value = lpips(pred, truth, None if name == "whole" else mask)
                if value is not None:
                    pin = lpips.status["manifest"]
            r.update(sum_mse=float(mse[mask].sum(dtype=np.float64)),
                     sum_alpha=float(alpha[mask].sum(dtype=np.float64)),
                     sum_ssim=float(structural[windows].sum(dtype=np.float64)), lpips=value, lpips_pin=pin)
        result[name] = _rates(r)
    return result


def gaussian_score(view, *, z, rgb, alpha, reference_z=None, partitions=None, lpips=None):
    """Depth and RGB of one held camera. Alpha is reported, never a support mask."""
    need(rgb is not None and alpha is not None, "missing field appearance")
    return _score(view, z, reference_z, partitions, rgb, alpha, lpips)


def mesh_score(view, *, z, reference_z=None, partitions=None):
    """Independent mesh ray hits. No colour or borrowed field depth."""
    return _score(view, z, reference_z, partitions)


def _indices(rows, allowed, complete):
    """Accept dicts as produced by the driver or by a JSON round trip."""
    need(isinstance(rows, dict) and rows, "missing rows")
    numeric = {}
    for key, value in rows.items():
        need(type(key) is int or isinstance(key, np.integer)
             or (isinstance(key, str) and re.fullmatch(r"[1-9][0-9]*", key)), ("bad identifier", key))
        n = int(key)
        need(n in allowed and n not in numeric, ("duplicate or outside protocol", key))
        numeric[n] = value
    if complete:
        need(set(numeric) == set(allowed), ("missing identifiers", sorted(set(allowed) - set(numeric))))
    return {n: numeric[n] for n in allowed if n in numeric}


def _pooled(rows):
    kind = rows[0]["kind"]
    paired = rows[0]["paired"] is not None
    keys = COUNTS + ("pixels", "windows") + tuple(f"sum_L{q}" for q in CAPS)
    if kind == "gaussian":
        keys += ("sum_mse", "sum_ssim", "sum_alpha")
    need(kind in ("gaussian", "mesh") and all(r["kind"] == kind
         and (r["paired"] is not None) == paired for r in rows), "mixed geometry or baseline")
    pool = dict(kind=kind, paired=None)
    for k in keys:
        pool[k] = sum(r[k] for r in rows)
    if paired:
        pool["paired"] = {
            str(q): {k: sum(r["paired"][str(q)][k] for r in rows) for k in PAIR_COUNTS}
            for q in LEVELS}
    # LPIPS is an image metric. There is deliberately no pixel-pooled value.
    if kind == "gaussian":
        pins = {r["lpips_pin"] for r in rows if r["pixels"]}
        need(len(pins) <= 1 and all((r["lpips"] is None) == (r["lpips_pin"] is None)
                                    for r in rows), "inconsistent LPIPS coverage or weights")
        pool.update(lpips=None, lpips_pin=None)
    return _rates(pool)


def _means(rows, metrics):
    result = dict(count=len(rows), contributing={})
    for key in metrics:
        values = [r[key] for r in rows if r[key] is not None]
        result["contributing"][key] = len(values)
        if key == "psnr" and "+inf" in values:
            result[key] = "+inf"
        else:
            result[key] = _ratio(math.fsum(values), len(values))
    return result


def _macro(rows):
    kind = rows[0]["kind"]
    out = _means(rows, BASE_METRICS + (RGB_METRICS if kind == "gaussian" else ()))
    out.update(kind=kind, paired=None)
    if rows[0]["paired"] is not None:
        out["paired"] = {str(q): _means([r["paired"][str(q)] for r in rows], PAIR_METRICS)
                         for q in LEVELS}
    return out


def _summaries(cameras):
    names = set(cameras[0])
    need({"whole", "fg"} <= names and all(set(x) == names for x in cameras),
         "inconsistent regions or missing whole/fg")
    need(len({(r["kind"], r["paired"] is not None) for x in cameras for r in x.values()}) == 1,
         "mixed field/mesh or paired/unpaired rows")
    result = dict(camera_count=len(cameras), pixel={}, camera={})
    for name in sorted(names):
        rows = [x[name] for x in cameras]
        result["pixel"][name] = _pooled(rows)
        result["camera"][name] = _macro(rows)
    return result


def summarize(by_camera):
    """One fixed arm of one scan, with the exact 25 held cameras."""
    _scope()
    cameras = _indices(by_camera, H.TEST, True)
    return _summaries(list(cameras.values()))


def aggregate(by_scene):
    """One arm, one or more complete scans. Subsets are always labelled."""
    _scope()
    scans = _indices(by_scene, H.SCANS, False)
    grouped = {n: list(_indices(rows, H.TEST, True).values()) for n, rows in scans.items()}
    out = _summaries([row for group in grouped.values() for row in group])
    by_scan = [_summaries(group)["camera"] for group in grouped.values()]
    out.update(scene_ids=list(scans), scene_count=len(scans), all15=len(scans) == len(H.SCANS),
               missing_scenes=[n for n in H.SCANS if n not in scans],
               scene={part: _macro([x[part] for x in by_scan]) for part in out["camera"]})
    return out

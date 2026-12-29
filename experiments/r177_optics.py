"""R177. Ordered Pile extinction for the nested 3/5/10 calibrated inputs.

Call solve(C, w, data, cache, d) after r177_motion. C comes from the pinned
r173_port.runtime. d belongs to this attempt. Return a two-coefficient field
for r46_rowengine and plain diagnostics. No side photos or scanner geometry.

The legacy 3-view Pile and MeanPile use C.custom. For the other arms only one
view/scale is expanded at a time. Every row still considers the entire field,
and a single Adam update follows the sum of all view/scale gradients.
"""
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch


PIN = "1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0"
ORDER = (22, 25, 28, 4, 38, 0, 8, 44, 18, 40)
SIZE = (504, 672)
SCALES = (1, -3, 3)
LABELS = ("Pile", "MeanPile", "Original")
KERNELS = ("collect", "pick", "lines", "solve", "direct34")
EXTRA = ("prepare75", "risk75", "layer132", "aggregate132")
GIB = 1 << 30


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def _inputs(C, w, data, cache, label, ids):
    N = len(data["z"])
    need(N in (3, 5, 10) and label in LABELS, (N, label))
    source = ORDER[:N] if ids is None else tuple(map(int, ids))
    need(source == ORDER[:N] and np.array_equal(w["ids"], np.arange(N)), "camera order")
    shape = (N, *SIZE)
    for name, size in dict(K=(N, 3, 3), E=(N, 4, 4), rgb=(*shape, 3), z=shape).items():
        need(w[name].shape == size and np.isfinite(w[name]).all(), name)
    need(w["rgb"].dtype == np.uint8, "source bytes")
    for name in ("z", "target", "mask"):
        x = data[name]
        need(x.shape == shape and x.dtype == (np.bool_ if name == "mask" else np.float32)
             and np.isfinite(x).all(), name)
    z, y, mask = C.T(data["z"]), C.T(data["target"]), C.T(data["mask"], torch.bool)
    for name in ("mass", "mean", "zmm", "ori"):
        x = cache[name]
        need(x.device == z.device and x.dtype == torch.float32 and x.shape == shape
             and torch.isfinite(x).all(), name)
    need(z.min() > .01 and torch.equal(z * 1000., cache["zmm"]), "depth units or stale cache")
    need(mask.any() and torch.equal(torch.where(mask, y, 0.), cache["ori"])
         and torch.equal(cache["ori"] > 0., mask), "direct observations")
    need(cache["mass"].min() >= 0. and cache["mass"].max() <= 1., "propagation probability")
    return source, z, y, mask


def _raw(C, x):
    return C.k.rawsha(C.k.arr(x))


def _axes(H):
    return torch.stack([H[0].new_full((len(H[0]),), p) for p in (.24, .86)])


def _terms(cache, i, scale, sub):
    def flat(name):
        return sub(cache[name][i]).flatten().contiguous()
    goal = flat("ori")
    pool = flat("mass") if scale == 1 else torch.zeros_like(goal)
    propagated = torch.where(goal > 0., 0., pool)
    return goal, torch.where(goal > 0., 1., pool), flat("mean"), propagated


def _prior(e, q, zmm, label):
    # layer132 uses the complete ordered overlap, including foreign charts.
    # The pile=1 branch has no depth taper. Its target transmittance is .14.
    n = q["n"]
    t = zmm.new_empty(n)
    e("layer132", n, q["ptr"], q["factor"], q["depth"], zmm.contiguous(), t, n, 1)
    need(torch.isfinite(t).all() and t.min() >= -1.e-5 and t.max() <= 1.00001, "Pile prior")
    raw = t.clamp(0., 1.)
    mu = raw.double().mean()
    if label == "MeanPile":
        t = torch.full_like(raw, float(mu))
    elif label == "Original":
        t = torch.ones_like(raw)
    else:
        need(label == "Pile", label)
        t = raw
    if label != "Original":
        need(abs(float(t.double().mean() - mu)) < 1.e-6, "per-camera mean")
    return t, [q["view"], float(mu), float(t.std()), float((t < 1.e-5).float().mean()),
               float((t > .99999).float().mean())], raw


def _collect(C, e, w, H, cache, i, scale):
    O = C.O
    K, E = w["K"][i], w["E"][i]
    h, b, sub, ds = O.coords(*SIZE, scale)
    cam = O.calibration(O.lattice(K, ds), E, h, b)
    x, stat = O.incidence(e, K, E, *SIZE, H, scale)
    need(stat["changed"] < .001 * stat["n"] and stat["mean_c"] < .0001, stat)
    goal, mass, ref, propagated = _terms(cache, i, scale, sub)
    n = goal.numel()
    need(n == stat["n"] and x["g"].numel() == stat["events"] == x["ids"].numel()
         == x["z"].numel(), "CSR counts")
    # Risk4 and the post-fit certificate use only the z picks.
    pick = x["ptr"].new_empty((n, 2))
    aux = torch.empty_like(goal)
    e("pick", n, x["ptr"], x["g"], x["z"], goal, pick, aux, 2.5, n)
    cover = torch.where(x["aa"] >= .5, (-torch.log1p(-x["aa"].clamp_max(.99999))).clamp(.72, 1.60), 0.)
    packed = dict(ptr=x["ptr"], ids=x["ids"], factor=x["g"], depth=x["z"],
                  full=x["aa"], base=x["za"], goal=goal, mass=mass, ref=ref,
                  choice=pick, coverage=cover)
    stat.update(index=i, on=int((goal > 0.).sum()), possible=int((pick[:, 0] >= 0).sum()),
                propagated=float(propagated.sum()))
    return cam, packed, propagated, stat


def _expand(e, meta, packed, device, train):
    q = dict(meta)
    q.update({key: t.to(device) for key, t in packed.items()})
    q["picks"] = {"z": q.pop("choice")}
    v, n = q["factor"], q["n"]
    lo, bias, hi = (torch.empty_like(v) for _ in range(3))
    e("lines", v.numel(), v, lo, bias, hi, v.numel())
    q.update(lo=lo, offset=bias, hi=hi)
    if train:
        cost = torch.empty_like(v)
        e("prepare75", n, q["ptr"], q["depth"], q["goal"], q["mass"], q["ref"],
          q["goal"], cost, n, 1)
        q["cost"] = cost
    return q


class _Stream:
    """Replay compact CSR, without quantization or changing the summation order."""

    def __init__(self, C, e, X, f0, cuda_cache_gib, host_cache_gib):
        self.C, self.e, self.X, self.f0 = C, e, X, f0
        self.entries = []
        self.limits = {}
        self.used = dict(cpu=0, cuda=0)
        self.passes = 0
        for place, cap in (("cuda", cuda_cache_gib), ("cpu", host_cache_gib)):
            need(math.isfinite(cap) and cap >= 0., (place, cap))
            self.limits[place] = int(cap * GIB)

    def add(self, meta, packed):
        need(all(t.is_contiguous() and t.dtype in (torch.float32, torch.int32)
                 for t in packed.values()), "packed CSR")
        size = sum(t.numel() * t.element_size() for t in packed.values())
        keep = (self.X.is_cuda and self.used["cuda"] + size <= self.limits["cuda"]
                and torch.cuda.mem_get_info(self.X.device)[0] >= 8 * GIB)
        place = "cuda" if keep else "cpu"
        need(self.used[place] + size <= self.limits[place],
             ("CSR cache limit", place, size, self.used, self.limits))
        self.entries.append((meta, packed if keep else {k: v.cpu() for k, v in packed.items()}))
        self.used[place] += size
        return place, size

    def __iter__(self):
        self.passes += 1
        for meta, packed in self.entries:
            q = _expand(self.e, meta, packed, self.X.device, train=True)
            q["mix"] = self.C.AF.blend(q["cam"], self.X, self.f0)
            yield q
            # fit_w still holds the previous loop variable when requesting the next one.
            q.clear()


def _graph(C, e, w, H, cache, label, source, bank, emit):
    N = len(source)
    X, f0 = bank.X, bank.f0
    priors, values, raw, matrices = [], [], [], []
    actual = torch.zeros_like(cache["mass"])
    nominal = torch.where(cache["ori"] > 0., 0., cache["mass"])
    original = _raw(C, f0)
    for i, src in enumerate(source):
        for scale in SCALES:
            cam, packed, prop, st = _collect(C, e, w, H, cache, i, scale)
            meta = dict(n=st["n"], view=i, s=scale, cam=cam, margin=2.5)
            slot = actual[i, 1::3, 1::3] if scale == -3 else actual[i]
            slot.add_(prop.reshape_as(slot))
            if scale == 1:
                t, summary, local = _prior(e, {**meta, **packed}, cache["zmm"][i], label)
                priors.append(t)
                values.append(summary)
                raw.append(local)
            place, size = bank.add(meta, packed)
            st.update(view=src, storage=place, bytes=size)
            matrices.append(st)
            emit("incidence", dict(view=src, scale=scale, events=st["events"],
                                   changed=st["changed"], bytes=size, storage=place))
            del packed, prop
    need(len(bank.entries) == N * len(SCALES) and torch.equal(actual, nominal), "propagated mass")
    prior = torch.stack(priors)
    # Test each reference camera on its own chart. All cross-chart weights
    # are still evaluated on the complete X in _Stream.__iter__ / AF.query.
    parts = X.chunk(N)
    for meta, _ in bank.entries:
        i, scale = meta["view"], meta["s"]
        t = C.AF.blend(meta["cam"], parts[i], f0.chunk(N)[i])
        need((t - (1. if scale > 0 else 0.)).abs().max() < 1.e-4, "uncalibrated mix")
    if label != "Original":
        f0.mul_((1.125 / (.125 + prior.flatten())).sqrt())
    err = []
    for meta, _ in bank.entries:
        i, scale = meta["view"], meta["s"]
        t = C.AF.blend(meta["cam"], parts[i], f0.chunk(N)[i])
        expected = prior[i] if scale == 1 else (1. if scale == 3 else 0.)
        err.append(float((t - expected).abs().max()))
    need(max(err) < 1.e-4, ("calibrated mix", err))
    freq = dict(mix=values, original=original, fingerprint=_raw(C, f0),
                prior=_raw(C, prior), local=_raw(C, torch.stack(raw)), max_error=max(err))
    if label == "Original":
        need(freq["original"] == freq["fingerprint"], "frequency drift")
    return dict(frequency=freq, propagated=float(actual.sum()), mass=_raw(C, actual),
                matrices=matrices, events=sum(st["events"] for st in matrices))


def _check(C, e, w, M, bank, source):
    # Same sums as quality_w. Combine the three direct-only diagnostics and
    # the full render certificate in a single final pass over host memory.
    hit, checks = 0, []
    sums = {k: bank.X.new_zeros(()) for k in C.W.LOSSES}
    with patch.object(C.W.constraints, "SOURCES", source):
        for meta, packed in bank.entries:
            q = _expand(e, meta, packed, bank.X.device, train=False)
            G = C.F.query(q["cam"], M)
            a = G[4].flatten().contiguous()
            hit += int((q["goal"] > 0).sum())
            for i, k in enumerate(C.W.LOSSES):
                sums[k] += C.W.direct34(e, q, i, a, a, 1., False)[:, 0].sum()
            checks.append(C.F.check_predictions(e, q, w, G, "field", 0))
            del G, q, a
    need(hit > 0, "no direct measurements")
    return {k: float(v / hit) for k, v in sums.items()}, checks


def _streamed(C, w, H, c0, cache, d, label, source, trace, emit, cuda_cache_gib, host_cache_gib):
    e = C.k.Device(d, C.k.PROGRAM_W + C.MIX, KERNELS + EXTRA)
    C.micro(e)
    tests = C.k.verify34(e)
    f0 = torch.cat([C.AF.freq(C.O.calibration(k, ex, *SIZE), part)
                    for k, ex, part in zip(w["K"], w["E"], H[0].chunk(len(source)))])
    need((f0 > 0.).all() and torch.isfinite(f0).all(), "source frequencies")
    bank = _Stream(C, e, H[0], f0, cuda_cache_gib, host_cache_gib)
    try:
        info = _graph(C, e, w, H, cache, label, source, bank, emit)
        emit("graph", dict(events=info["events"], csr_bytes=bank.used.copy()))
        # The pinned optimizer initializes the quadratic prior gradient once,
        # adds all 3*N contributions, then steps. Only the value is normalized.
        with patch.object(C.W, "direct34", C.risk):
            coef, loss = C.W.fit_w(0, e, bank, _axes(H), "Risk4", trace)
        need(bank.passes == 49, "48 updates and evaluation")
        emit("extinction", loss.copy())
        M = C.F.make(H, f0, coef, c0)
        scores, checks = _check(C, e, w, M, bank, source)
        info.update(backend="streamed", program=C.P, ptx=e.sha, tests=tests,
                    loss=loss, hash=_raw(C, coef), checks=checks, scores=scores,
                    csr_bytes=bank.used, limits=bank.limits, passes=bank.passes)
        return M, info
    finally:
        bank.entries.clear()


def _triplet(C, w, H, c0, y, mask, cache, d, label, trace, emit):
    # r46_singlesh.solve up through its independent render checks.
    F = C.F
    with patch.object(C, "cache", cache), C.custom(label, d)():
        e = C.k.Device(d, C.k.PROGRAM_W, KERNELS)
        tests = C.k.verify34(e)
        f0 = F.reference_cam(w, H)
        bank = F.collect34w(e, 0, w, H, y, mask)
        F.mix_mats(w, H, f0, bank)
        emit("graph", dict(events=sum(len(q["ids"]) for q in bank)))
        coef, loss = F.fit_w(0, e, bank, _axes(H), "Risk4", trace)
        emit("extinction", loss.copy())
        M = F.make(H, f0, coef, c0)
        scores = F.quality_w(e, bank, coef)
        checks = [F.check_predictions(e, q, w, F.query(q["cam"], M), "field", 0) for q in bank]
        info = C.R.read(d / "optics168.json")
        need(info["hash"] == _raw(C, coef) and info["frequency"]["fingerprint"] == _raw(C, f0)
             and info["loss"] == loss and info["program"] == C.P, "legacy optics receipt")
        info.update(backend="r168_pair15.custom", ptx=e.sha, tests=tests,
                    checks=checks, scores=scores, events=sum(len(q["ids"]) for q in bank))
        return M, info


def _memory():
    import resource
    return dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(), peak_reserved=torch.cuda.max_memory_reserved(),
                peak_scope="since caller reset", process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


@torch.no_grad()
def solve(C, w, data, cache, d, *, label="Pile", ids=None, event=None,
          cuda_cache_gib=0., host_cache_gib=40.):
    """event(name, dict) is optional. Use distinct d per scan, label and attempt.

    CUDA cache is an optional budget for unexpanded sparse rows. The default
    retains those on the host. The original 3-view solver has its own storage.
    The caller owns GPU peak resets, stage receipts and subsequent SH fitting.
    """
    need(__debug__ and C.P == PIN and not torch.is_inference_mode_enabled(), "pinned engine and gradient test")
    d = Path(d)
    need(C.J in d.parents and d == d.resolve() and not (d / "ptx").exists()
         and not (d / "optics168.json").exists(), "fresh optics path under J")
    d.mkdir(parents=True, exist_ok=True)
    torch.cuda.synchronize()
    start = time.monotonic()
    marks = {}

    def emit(name, detail):
        if name in ("graph", "extinction", "geometry_checks"):
            torch.cuda.synchronize()
            marks[name] = time.monotonic() - start
        if event is not None:
            event(name, detail)

    source, z, y, mask = _inputs(C, w, data, cache, label, ids)
    H = C.F.build(w, z)
    c0 = C.T(w["rgb"]).reshape(-1, 3) / 255.
    need(z.is_cuda and all(x.shape == (z.numel(), k) and x.is_cuda and x.dtype == torch.float32
                            for x, k in zip(H, (3, 4, 2, 3, 1))) and len(H) == 5
         and torch.equal(c0, H[3]), "chart layout and source order")
    trace = []
    if len(source) == 3 and label in ("Pile", "MeanPile"):
        M, info = _triplet(C, w, H, c0, y, mask, cache, d, label, trace, emit)
    else:
        M, info = _streamed(C, w, H, c0, cache, d, label, source, trace, emit,
                            cuda_cache_gib, host_cache_gib)
    checks = info["checks"]
    need([(q["view"], q["scale"]) for q in checks] == [(i, s) for i in source for s in SCALES]
         and all(q["invalid"] == q["error"] == 0 for q in checks), ("reprojection", checks))
    need([q["iteration"] for q in trace] == [0, 1, 4, 8, 16, 24, 32, 40, 48], "fit history")
    for row in trace:
        row.update(arm="field", loss_type="Risk4")
    rate = dict(arm="field", objective="Risk4", geom=C.F.digest(H[:3]),
                meanlow=float(M["a"][0].mean()), meanhigh=float(M["a"][1].mean()),
                **info["loss"], **info["scores"])
    del H, c0, z, y, mask
    emit("geometry_checks", dict(error=0, invalid=0, rows=len(checks)))
    info.update(label=label, source=list(source), scan=int(cache["n"]), points=len(M["reference"]),
                scales=list(SCALES), rate=rate, trace=trace, seconds_cumulative=marks, memory=_memory())
    return M, info

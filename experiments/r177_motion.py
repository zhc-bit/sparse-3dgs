"""R177B / R179B: bounded chart motion and source-only geometric remeasurement.

C is the already verified r168_pair15 module returned by r173_port.runtime.
The driver owns files, hashes, CUDA resource accounting, and stage checkpoints.
This module never reads held-out data or executes appearance / extinction fitting.
"""
from types import SimpleNamespace
import math
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from . import r177_consensus as consensus
else:
    import r177_consensus as consensus

ORDER = (22, 25, 28, 4, 38, 0, 8, 44, 18, 40)
SIZE = (504, 672)
NATIVE = (1200, 1600)
DEV = (24, 37, 40, 106)


def need(ok, message):
    if not ok:
        raise ValueError(str(message))


def check_front(w):
    N = len(w["center"])
    need(N in (3, 5, 10) and np.array_equal(w["ids"], np.arange(N)), "source indices")
    shape = (N, *SIZE)
    for name in ("z", "center", "low", "high", "keep", "delta", "basis", "K", "E", "rgb"):
        dims = dict(basis=(N, 3, *SIZE), K=(N, 3, 3), E=(N, 4, 4), rgb=(*shape, 3))
        need(w[name].shape == dims.get(name, shape) and np.isfinite(w[name]).all(), name)
    need(w["z"].min() > .01 and w["center"].min() > .01 and
         -24 <= w["low"].min() <= w["low"].max() <= 0 <= w["high"].min() <= w["high"].max() <= 24,
         "depth or bounds")
    return N


def check_trip(w, trip):
    N = len(w["center"])
    K, E, photos, hs = trip
    need(K.shape == (N, 3, 3) and E.shape == (N, 4, 4) and len(photos) == len(hs) == N,
         "camera table length")
    need(all(x.shape == (*NATIVE, 3) and x.dtype == np.uint8 for x in photos), "native RGB")
    np.testing.assert_allclose(E, w["E"], atol=1e-7, rtol=0.)
    sx, sy = SIZE[1]/NATIVE[1], SIZE[0]/NATIVE[0]
    scale = np.array([[sx, 0., (sx-1)/2], [0., sy, (sy-1)/2], [0., 0., 1.]])
    np.testing.assert_allclose(scale @ K, w["K"], atol=.0005, rtol=1e-6)


def check_move(C, w, u):
    dx = C.T(u["delta"])
    need(dx.shape == w["center"].shape == u["z"].shape and
         torch.equal(dx, dx.clamp(C.T(w["low"]), C.T(w["high"]))) and
         torch.equal(C.T(u["z"]), C.T(w["center"])+.001*dx), "motion not based on this D7")
    need(np.isfinite(u["z"]).all() and u["z"].min() > .01, "moved depth")


@torch.no_grad()
def make_scene(C, w):
    """Equivalent to r50_half.model for all-camera training. No cross-only evaluation pass."""
    h, T = C.A.H, C.T
    z, rgb = T(w["center"]), T(w["rgb"])/255.
    raw = np.ascontiguousarray(w["basis"].transpose(1, 0, 2, 3))*.001+w["z"][None]
    modes = (1000*(T(raw)-z[None])).clamp(-24, 24).permute(1, 0, 2, 3).contiguous().clamp(-15.9, 15.9)
    views, parts, rates = [], [], []
    for K, E, depth, photo in zip(w["K"], w["E"], z, rgb):
        g, ok = h.F22.form(depth, K, E, photo)
        need(bool(ok.all()), "invalid source surface")
        parts.append(g)
        origin = T(-E[:3, 3] @ E[:3, :3])
        rates.append((g[0]-origin)/depth.reshape(-1, 1)*.001)
        views.append(h.F22.calibration(K, E, *SIZE))
    # Concatenate complete source charts before rasterization. The rasterizer
    # therefore performs a single global depth sort for each observed view.
    p0 = h.F22.fuse(parts)
    slope = torch.cat(rates)
    refs = [h.F23.render(v, *p0)["alpha"].detach().contiguous() for v in views]
    return SimpleNamespace(z=z, rgb=rgb, modes=modes, bound=(T(w["low"]), T(w["high"])),
                           p0=p0, slope=slope, cameras=views, refs=refs)


@torch.enable_grad()
def fit(C, w, steps):
    """Use the historical controller verbatim for three sources."""
    h = C.A.H
    N = len(w["center"])
    if N == 3:
        m = h.model(w)
        ctx = h.controller(m)
        dx, _, trace = h.train(m, ctx, 0, steps, steps, "C")
        return dx, ctx[2].detach(), ctx[3].detach(), trace
    m = make_scene(C, w)
    geo = m.z.new_zeros((N, 3, 16, 21), requires_grad=True)
    paint = m.z.new_zeros((N, 3, SIZE[0]//4, SIZE[1]//4), requires_grad=True)
    params = [dict(params=[x], lr=.045) for x in (geo, paint)]
    opt = torch.optim.Adam(params, lr=.045, eps=1.e-8)
    trace = []
    ok = torch.ones_like(m.z[0], dtype=torch.bool)
    X, Q, S, _, A = m.p0
    for i in range(steps):
        j = i % N
        opt.zero_grad(set_to_none=True)
        rate = .045*(.1+.9*(1+math.cos(math.pi*i/steps))*.5)
        for group in opt.param_groups:
            group["lr"] = rate
        # Reuse the exact bilinear synthesis, clamp, paint and regularizers.
        dx, col, penalty = C.A.state_of(m, [geo], paint)
        xyz = X+dx.reshape(-1, 1)*m.slope
        out = h.F23.render(m.cameras[j], xyz, Q, S, col.reshape(-1, 3), A)
        loss = h.F23.loss_image(out["rgb"], m.rgb[j], ok)
        lost = ((m.refs[j]-out["alpha"]).relu()*ok).sum()/ok.sum()
        total = loss+penalty+.05*lost
        total.backward()
        g = torch.nn.utils.clip_grad_norm_([geo, paint], .05, error_if_nonfinite=True)
        if i == 0:
            need(float(g) > 0, "zero gradient")
        opt.step()
        if i < N or (i+1) % 15 == 0 or i+1 == steps:
            trace.append(dict(step=i+1, view=j, lr=rate, photo=float(loss.detach()),
                              penalty=float(penalty.detach()), alpha_loss=float(lost.detach()),
                              grad=float(g), move=float(dx.detach().abs().mean()),
                              sat=float((geo.detach().tanh().abs() > .98).float().mean())))
        del out, xyz, total, dx, col, penalty, loss, lost
    with torch.no_grad():
        dx, col, _ = C.A.state_of(m, [geo], paint)
        need(torch.isfinite(col).all() and torch.isfinite(dx).all() and
             all(int(opt.state[p]["step"]) == steps for p in (geo, paint)), "invalid fit")
        return dx.detach().clone(), geo.detach(), paint.detach(), trace


def motion(C, n, w, steps=180):
    N = check_front(w)
    need(type(steps) is int and steps in (180, 60*N), "motion schedule")
    C.k.precise()
    C.k.reset39()
    dx, geo, paint, trace = fit(C, w, steps)
    need(geo.shape == (N, 3, 16, 21) and torch.isfinite(geo).all() and
         torch.isfinite(paint).all(), "controller")
    shrunk = (dx*.70).clamp(C.T(w["low"]), C.T(w["high"]))
    need(torch.equal(shrunk, dx*.70), "shrink clipped")
    u = dict(delta=C.k.arr(shrunk), z=C.k.arr(C.T(w["center"])+.001*shrunk))
    check_move(C, w, u)
    digest = lambda x: C.k.rawsha(C.k.arr(x))
    meta = dict(scan=n, source=list(ORDER[:N]), steps=steps, per_source=steps//N,
                parameters=geo.numel(), paint_parameters=paint.numel(), fraction=.70,
                geo=digest(geo), paint=digest(paint), before=digest(dx), trace=trace,
                output={k: C.k.rawsha(v) for k, v in u.items()},
                backend="r50_half.train" if N == 3 else "all-camera cycle")
    return u, meta


def relation(N, graph, n, branch, third):
    need(graph["scan"] == n and graph["N"] == N and tuple(graph["source"]) == ORDER[:N], "source order")
    need(branch in ("sparse", "full", "none"), "measurement branch")
    need(not third or (branch == "sparse" and n in DEV and N > 3 and graph.get("third")),
         "third-neighbour diagnostic")
    g = graph["third"] if third else graph
    nb = g["neighbors"]
    def row(i):
        return tuple(nb[str(i)] if isinstance(nb, dict) and str(i) in nb else nb[i])
    rows = [row(i) for i in range(N)]
    for i, q in enumerate(rows):
        need(len(q) == len(set(q)) == (3 if third else 2) and i not in q and
             all(type(j) is int and 0 <= j < N for j in q), "invalid neighbour")
    direct = {(i, j) for i in range(N) for j in rows[i]}
    closed = direct | {(j, i) for i, j in direct}
    for field, expected in (("directed", direct), ("closure", closed)):
        need(len(g[field]) == len(expected) and set(map(tuple, g[field])) == expected, field)
    if branch == "full":
        return all_neighbors(N, N)
    if branch == "none":
        return [() for _ in range(N)]
    return rows


def all_neighbors(total, count):
    return [tuple(j for j in range(total) if j != i) for i in range(count)]


def directions(C, w, z, i, neighbors, d):
    """Acute or obtuse viewing angle at each candidate point in world space."""
    e = C.T(w["E"])
    centers = -torch.bmm(e[:, None, :3, 3], e[:, :3, :3]).squeeze(1)
    ray = C.G.uvgrid(*SIZE) @ torch.linalg.inv(C.T(w["K"][i])).T @ e[i, :3, :3]
    xyz = ray[None]*(z[i]+.001*d)[..., None]+centers[i]
    other = xyz-centers[list(neighbors), None, None]
    cos = (F.normalize(ray, dim=-1)[None]*F.normalize(other, dim=-1)).sum(-1)
    return cos.clamp(-1., 1.).acos().rad2deg()


def bank_for(C, w, K, im, z, rows, width):
    """Keep only displacement and checked mask per selected direction."""
    wanted = {(i, j) for i, row in enumerate(rows) for j in row}
    pairs = sorted({tuple(sorted(p)) for p in wanted})
    edge_log, bank = [], {}
    for a, b in pairs:
        pair = {}
        for i, j in ((a, b), (b, a)):
            proposal = C.G.sweep(0, w, K, im, z, i, j, 49, width)
            pair[i, j] = {k: proposal[k] for k in ("d", "folded", "q", "t")}
            del proposal
        for i, j in pair:
            C.G.cycle(z, pair, i, j)
            p = pair[i, j]
            edge_log.append(dict(i=i, j=j, src=ORDER[i], dst=ORDER[j], folded=int(p["folded"].sum()),
                                 checked=int(p["cycle"].sum()), voting=(i, j) in wanted))
            if (i, j) in wanted:
                bank[i, j] = (p["d"], p["cycle"])
        del pair, p
    need(set(bank) == wanted, "missing measurements")
    return bank, edge_log

def masked_mean(x, mask):
    return float(x[mask].double().mean()) if bool(mask.any()) else None


def combine(C, w, z, bank, rows):
    items, reports = [], []
    for i, row in enumerate(rows):
        ds, flags = zip(*(bank[i, j] for j in row))
        d, valid = torch.stack(ds), torch.stack(flags)
        angles = directions(C, w, z, i, row, d)
        q = consensus.window(d, valid, [ORDER[j] for j in row], angles)
        ok = q["cycle_valid"]
        bits = torch.tensor([1 << j for j in row], device=z.device, dtype=torch.int32)[:, None, None]
        selected = (q["support"]*bits).sum(0, dtype=torch.int32)
        items.append(dict(cycle=q["cycle"], cycle_valid=ok, count=q["count"], rms_mm=q["rms_mm"],
                          angle=q["mean_angle_deg"], support_bits=selected,
                          conflict=q["no_consistent_pair"] | q["tied_maxima"]))
        reports.append(dict(src=ORDER[i], voting=[ORDER[j] for j in row],
                            checked=int(q["available"].sum()), valid=int(ok.sum()),
                            no_pair=int(q["no_consistent_pair"].sum()), tied=int(q["tied_maxima"].sum()),
                            angle_deg=masked_mean(q["mean_angle_deg"], ok), rms_mm=masked_mean(q["rms_mm"], ok)))
    return {k: torch.stack([q[k] for q in items]) for k in items[0]}, reports


def merge(major, minor):
    q = consensus.dual_window(major, minor)
    for k in ("angle", "support_bits"):
        q[k] = torch.where(q["filled"], minor[k], major[k])
    q["conflict"] = (~q["cycle_valid"]) & (major["conflict"] | minor["conflict"])
    return q


def digest_map(C, arrays):
    return {k: C.k.rawsha(C.k.arr(v)) for k, v in arrays.items()}


def overview(C, q):
    ok = q["cycle_valid"]
    return dict(valid=int(ok.sum()), major=int((q["width"] == 7).sum()), fill=int(q["filled"].sum()),
                dismissed_conflict=int(q["conflict"].sum()), rms_mm=masked_mean(q["rms_mm"], ok),
                angle_deg=masked_mean(q["angle"], ok),
                count_hist=torch.bincount(q["count"][ok].long(), minlength=1).tolist(),
                signatures=digest_map(C, {k: q[k] for k in ("cycle", "cycle_valid", "support_bits", "width")}))


def contrast(old, q):
    a, b = old["cycle_valid"], q["cycle_valid"]
    shared = a & b
    diff = q["cycle"]-old["cycle"]
    used = q["support_bits"] >= 8  # one or more compact indices >= 3
    cuts = [0., .001, .5, 1.75, 2.5, 24.001]
    delta = diff[shared].abs()
    return dict(original=int(a.sum()), original_missing=int((~a).sum()),
                added=int((~a & b).sum()), lost=int((a & ~b).sum()),
                lost_to_conflict=int((a & q["conflict"]).sum()), shared=int(shared.sum()),
                changed=int((delta > 0).sum()), unchanged=int((delta == 0).sum()),
                abs_change_high_mm=cuts[1:],
                abs_change_counts=[int(((delta > x) & (delta <= y)).sum()) for x, y in zip(cuts, cuts[1:])],
                abs_change_mean_mm=masked_mean(diff.abs(), shared), signed_change_mean_mm=masked_mean(diff, shared),
                used_auxiliary=int(used.sum()), new_with_auxiliary=int((used & ~a).sum()))


def preserve(C, dest, q, prefix=""):
    if dest is not None:
        for k in ("cycle", "cycle_valid", "count", "width", "rms_mm", "angle", "support_bits", "conflict"):
            dest[prefix+k] = C.k.arr(q[k])


@torch.no_grad()
def measure(C, w, trip, z, rows, evidence=None, auxiliary=False):
    K, im = C.T(trip[0]), C.T(np.stack(trip[2]))/255.
    main, original, reports = [], [], {}
    for width in (7, 5):
        bank, edges = bank_for(C, w, K, im, z, rows, width)
        obs, per_view = combine(C, w, z, bank, rows)
        main.append(obs)
        report = dict(edges=edges, views=per_view, executed=len(edges),
                      selected=sum(map(len, rows)), failed=[e for e in edges if not e["checked"]])
        if auxiliary:
            baseline, ref = combine(C, w, z, bank, all_neighbors(3, 3))
            original.append(baseline)
            report.update(original_views=ref,
                          aux_checked=sum(x["checked"] for x in edges if x["i"] < 3 <= x["j"]))
        reports[str(width)] = report
        del bank
    q = merge(*main)
    info = dict(windows=reports, current=overview(C, q))
    preserve(C, evidence, q)
    if auxiliary:
        old = merge(*original)
        info.update(original=overview(C, old), comparison=contrast(old, q))
        preserve(C, evidence, old, "original_")
    return dict(cycle=q["cycle"], cycle_valid=q["cycle_valid"]), info


@torch.no_grad()
def writeback(C, n, w, u, obs):
    """The leading 3 in the original chart solver denotes (dz,du,dv), not view count."""
    k, T, z = C.k, C.T, C.T(u["z"])
    if obs is None:
        # No positional update, no new goal, and no propagated support.
        y = T(w["z"])*torch.exp(T(w["delta"])*.001)*1000.
        mask = T(w["keep"], torch.bool)
        ok = torch.zeros_like(mask)
        s, p, mean = z, torch.zeros_like(z), z*1000.
        diagnostics = dict(original=int(mask.sum()), extra=0, joint=0, disagree=0, revised=0)
        shifts = torch.zeros_like(z)
        trace = {}
    else:
        ok, shifts = obs["cycle_valid"], obs["cycle"]
        need(ok.shape == shifts.shape == z.shape and ok.dtype == torch.bool, "writeback shape")
        tr = []
        s, y, mask, diagnostics = k.refine39(0, w, u, obs, tr)
        op = C.operators(w, u, ok)
        x, dx_residual, dx_steps = op(ok*shifts)
        need(torch.equal(z+.001*x, s), "position solve mismatch")
        prob, mass_residual, mass_steps = op(ok.float(), 256)
        p = prob.clamp(0., 1.)
        mean = z*1000.+(x/p.clamp_min(1.e-6)).clamp(-12., 12.)
        trace = dict(position=tr, check_residual=dx_residual, check_steps=dx_steps,
                     mass_residual=mass_residual, mass_steps=mass_steps)
    need(all(bool(torch.isfinite(v).all()) for v in (s, y, p, mean)) and s.min() > .01, "nonfinite solve")
    data = dict(z=k.arr(s), target=k.arr(y), mask=k.arr(mask))
    cache = dict(zmm=s*1000., n=n, mass=p, mean=mean, ori=torch.where(mask, y, 0.))
    # C.custom reads this legacy global when N=3. Return an independent mapping
    # so later invocations cannot clear the caller's sealed cache.
    C.cache.clear()
    C.cache.update(cache)
    details = dict(measured=int(ok.sum()), direct=int(mask.sum()), propagated=float(p[~mask].sum()),
                   d=k.rawsha(k.arr(shifts)), valid=k.rawsha(k.arr(ok)), mass=k.rawsha(k.arr(p)),
                   mean=k.rawsha(k.arr(mean)), anchors=diagnostics, solver=trace)
    return data, cache, details


def check_graph_inputs(C, graph, trip):
    if "input" in graph:
        K, E, photos, hs = trip
        need(graph["input"] == dict(K=C.k.rawsha(K), E=C.k.rawsha(E), rgb=list(hs),
                                    pixels=[C.k.rawsha(x) for x in photos]), "changed native inputs")


@torch.no_grad()
def prep(C, n, w, trip, u, graph, third=False, branch="sparse", evidence=None):
    """Default N=3 uses C.prep itself. Supplying evidence requests the audited N-view path."""
    N = check_front(w)
    check_trip(w, trip)
    check_graph_inputs(C, graph, trip)
    check_move(C, w, u)
    rows = relation(N, graph, n, branch, third)
    need(evidence is None or (isinstance(evidence, dict) and not evidence), "fresh evidence dictionary")
    if N == 3 and evidence is None and branch != "none":
        data, details = C.prep(n, w, trip, u)
        return data, dict(C.cache), dict(details, backend="r168_pair15.prep", branch=branch, source=list(ORDER[:3]))
    if branch == "none":
        obs, audit = None, dict(windows={})
    else:
        obs, audit = measure(C, w, trip, C.T(u["z"]), rows, evidence)
    data, cache, details = writeback(C, n, w, u, obs)
    return data, cache, dict(details, backend="r177_motion", branch=branch,
                             source=list(ORDER[:N]), third=third, **audit)


@torch.no_grad()
def auxiliary(C, n, w3, trip3, u3, w10, trip10, graph10, evidence=None):
    """R179B. Keep A's original three-source centres and z'. Use 2 or 7 extra
    camera depths only to test candidate visibility and perform reverse search.
    """
    N = check_front(w10)
    need(check_front(w3) == 3 and N in (5, 10), "auxiliary scope")
    need(evidence is None or (isinstance(evidence, dict) and not evidence), "fresh evidence dictionary")
    check_trip(w3, trip3)
    check_trip(w10, trip10)
    check_move(C, w3, u3)
    check_graph_inputs(C, graph10, trip10)
    relation(N, graph10, n, "sparse", False)
    need(all(np.array_equal(x, y[:3]) for x, y in zip(trip3, trip10)), "original photographs or cameras changed")
    geom = {k: np.concatenate([w3[k], w10[k][3:]]) for k in ("K", "E")}
    depth = np.concatenate([u3["z"], w10["center"][3:]])
    rows = all_neighbors(N, 3)
    obs, audit = measure(C, geom, trip10, C.T(depth), rows, evidence, auxiliary=True)
    data, cache, details = writeback(C, n, w3, u3, obs)
    ident = {k: C.k.rawsha(w3[k]) for k in ("center", "basis", "low", "high", "keep", "delta")}
    return data, cache, dict(details, backend="r177_motion", branch="auxiliary", source=list(ORDER[:3]),
                             observers=list(ORDER[3:N]), temporary_depth="D7 center",
                             temporary_sha=C.k.rawsha(depth[3:]), source_front=ident,
                             source_motion={k: C.k.rawsha(u3[k]) for k in ("delta", "z")}, **audit)


def predict(C, n, w, trip, graph, steps=180, third=False, branch="sparse", evidence=None):
    u, meta = motion(C, n, w, steps)
    data, cache, report = prep(C, n, w, trip, u, graph, third, branch, evidence)
    return data, cache, dict(report, motion=meta)

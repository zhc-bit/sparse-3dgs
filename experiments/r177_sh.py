"""R177 sparse direction SH3. Observations at two scales share a camera ID.

The independently verifiable unit is a single positive-support bucket. All
systems are SPD with diagonal regularization. Input b is the R46 right hand
side v*f - grad, not an RGB target. Coefficients use world X-to-camera rays.
This module has no scene-specific dependencies except the R43 real SH basis.
"""
import hashlib
import struct
from pathlib import Path

import numpy as np
import torch
if __package__:
    from .r43_points import design
else:
    from experiments.r43_points import design

REG = .035
MAX32 = (1 << 32) - 1
HEADER = struct.Struct("<8sIIQQ32s")
MAGIC = b"SH3R177\0"
EPS = 1.e-5


def need(condition, message):
    if not condition:
        raise ValueError(message)


def unit(x):
    x = x.double()
    norm = x.norm(dim=-1, keepdim=True)
    need(torch.isfinite(norm).all() and (norm > 0).all(), "non-finite or zero direction")
    return x / norm


def kernel(a, b):
    u = -.5 * (a[:, :, None] - b[:, None]).square().sum(-1)
    return u * (36 + u * (21 + 5 * u)) / 12


def groups(ids, weight, rhs):
    """Pool scale-level tensors by *camera*, preserving sorted camera order."""
    ids = tuple(map(int, ids))
    need(len(ids) == weight.shape[1] and rhs.shape == (*weight.shape, 3), "view shape")
    need(torch.isfinite(weight).all() and (weight >= 0).all() and
         torch.isfinite(rhs).all() and (rhs[weight == 0] == 0).all(), "invalid observation")
    cameras = sorted(set(ids))
    need(0 < len(cameras) <= 32, "camera count")
    by_id = [[j for j, c in enumerate(ids) if c == k] for k in cameras]
    combine = lambda x: torch.stack([x[:, g].double().sum(1) for g in by_id], dim=1)
    return cameras, combine(weight), combine(rhs)


def explicit(d, v, b, c):
    """Independent primal solve including the shifted constant term."""
    d, v, b = unit(d), v.double(), b.double()
    h = v.sum(1, keepdim=True)
    q = v / torch.where(h > 0, h, 1.)
    sh = design(d, 3)
    mean = (q[..., None] * sh).sum(1, keepdim=True)
    u = sh - mean
    ut = u.transpose(1, 2)
    lam = v.new_tensor([1.] * 3 + [3.] * 5 + [6.] * 7) * REG
    coef = torch.linalg.solve((ut * v[:, None]) @ u + lam.diag(), ut @ b)
    return c.double() - (mean @ coef).squeeze(1), coef, u @ coef


def fit(d, v, b):
    """Primal predictions and dual coefficients in one nonempty bucket."""
    d, v, b = unit(d), v.double(), b.double()
    need((v > 0).all(), "bucket includes zero weight")
    q = v / v.sum(1, keepdim=True)
    k = kernel(d, d)
    z = k @ q.unsqueeze(-1)
    g = (k - z - z.transpose(1, 2) + (q[:, :, None] * z).sum(1, keepdim=True)) / REG
    g = .5 * (g + g.transpose(1, 2))
    s = v.sqrt()[:, :, None]
    p = torch.eye(v.shape[1], dtype=v.dtype, device=v.device) + s * g * s.transpose(1, 2)
    a = b - s * torch.cholesky_solve(s * (g @ b), torch.linalg.cholesky(p))
    w = (a - q[:, :, None] * a.sum(1, keepdim=True)) / REG
    return g @ a, w, z


def slots(mask, literal, n):
    """Cumulative RGB counts; never accumulate in the serialized type."""
    need(0 < n <= 32, "number of directions")
    need(mask.dtype == np.dtype("<u4") and literal.dtype == np.uint8 and
         mask.ndim == 1 and literal.shape == mask.shape, "index type/shape")
    need((literal <= 1).all() and (mask <= (1 << n) - 1).all(), "out-of-range mask or flag")
    pop = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    m = pop[np.ascontiguousarray(mask).view(np.uint8).reshape(-1, 4)].sum(1, dtype=np.int64)
    need(not ((m >= 16) & (literal == 0)).any() and not ((m < 2) & (literal > 0)).any(), "bad bucket")
    size = np.where(literal, 15, np.maximum(m - 1, 0))
    offsets = np.empty(len(m) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(size, dtype=np.int64, out=offsets[1:])
    need(offsets[-1] <= MAX32, "RGB offset overflow")
    return offsets.astype("<u4")


def bucketize(mask):
    order = torch.argsort(mask, stable=True)
    keys, counts = torch.unique_consecutive(mask[order], return_counts=True)
    for key, rows in zip(keys.tolist(), torch.split(order, counts.tolist())):
        yield key, rows


def bound(dc, coef):
    # For every real unit query ray the norm of each SH band is one.
    return (dc.abs() + sum(x.norm(dim=1) for x in coef.split((3, 5, 7), dim=1))).amax(dim=1)


def pack(d, v, b, c, block=4096):
    """Pack scene rows in original order. b must vanish outside support.

    FP64 primal coefficients certify both the RGB interpretation and FP32
    storage. The angular support is per point, not per pixel or per scale.
    """
    rows, n = v.shape
    need(rows > 0 and 0 < n <= 32 and block > 0 and c.shape == (rows, 3)
         and d.shape == b.shape == (rows, n, 3), "field shape")
    need(torch.isfinite(v).all() and (v >= 0).all() and torch.isfinite(b).all()
         and torch.isfinite(c).all() and (b[v == 0] == 0).all(), "invalid input")
    mask = ((v > 0).long() << torch.arange(n, device=v.device)).sum(1)
    dc = c.float().clone()
    literal = torch.zeros(rows, dtype=torch.uint8, device=v.device)
    pieces = []
    drift = v.new_zeros((), dtype=torch.float64)
    cert = (dc.double() - c.double()).abs().amax()
    for key, idx in bucketize(mask):
        cols = [i for i in range(n) if (key >> i) & 1]
        m = len(cols)
        if m < 2:
            continue
        for r in idx.split(block):
            D = unit(d[r][:, cols])
            V, B, C = v[r][:, cols], b[r][:, cols], c[r].double()
            dc0, slope, y0 = explicit(D, V, B, C)
            y, w, z = fit(D, V, B)
            drift = torch.maximum(drift, (y - y0).abs().amax())
            if m < 16:
                beta = w[:, :-1].float()
                recon = torch.cat([beta.double(), -beta.double().sum(1, keepdim=True)], 1)
                constant = (C - (recon * z).sum(1)).float()
                sh = design(D, 3) / D.new_tensor([1.] * 3 + [3.] * 5 + [6.] * 7)
                encoded = sh.transpose(1, 2) @ recon
                err = bound(constant.double() - dc0, encoded - slope)
                good = (err <= .98 * EPS) & torch.isfinite(err)
                dc[r[good]] = constant[good]
                cert = torch.maximum(cert, err.masked_fill(~good, 0.).amax())
                pieces.append((r[good], beta[good]))
                bad = ~good
            else:
                bad = torch.ones(len(r), dtype=torch.bool, device=v.device)
            rr = r[bad]
            if len(rr):
                literal[rr] = 1
                dc[rr] = dc0[bad].float()
                fp = slope[bad].float()
                pieces.append((rr, fp))
                err = bound(dc[rr].double() - dc0[bad], fp.double() - slope[bad])
                cert = torch.maximum(cert, err.amax())
    need(float(drift) < 1.e-7 and float(cert) <= EPS, "SH3 accuracy")
    codes = mask.cpu().numpy().astype("<u4")
    flags = literal.cpu().numpy()
    offsets = slots(codes, flags, n)
    values = np.empty((int(offsets[-1]), 3), dtype="<f4")
    for r, chunk in pieces:
        start = offsets[r.cpu().numpy()].astype(np.int64)
        values[start[:, None] + np.arange(chunk.shape[1])[None]] = chunk.cpu().numpy()
    pack = codes, flags, offsets, dc.cpu().numpy(), values
    return pack, dict(primal_dual=float(drift), bound=float(cert), literals=int(flags.sum()),
                      payload=sum(x.nbytes for x in pack))


def check(data, n):
    mask, literal, off, dc, values = data
    need(np.array_equal(off, slots(mask, literal, n)) and off.dtype == np.dtype("<u4"),
         "wrong RGB offsets")
    for a, rows in ((dc, len(mask)), (values, int(off[-1]))):
        need(a.shape == (rows, 3) and a.dtype == np.dtype("<f4") and np.isfinite(a).all(),
             "invalid payload")


def save(path, data, centers, geometry):
    """FP64 centers in camera-table order, FP32 coefficients, whole-file digest."""
    centers = np.ascontiguousarray(centers, dtype="<f8")
    n = len(centers)
    need(centers.shape == (n, 3) and np.isfinite(centers).all() and len(geometry) == 64,
         "invalid geometry")
    check(data, n)
    mask, _, off, _, _ = data
    need(len(mask) > 0, "empty field")
    head = HEADER.pack(MAGIC, 2, n, len(mask), int(off[-1]), bytes.fromhex(geometry))
    h = hashlib.sha256()
    with Path(path).open("xb") as f:
        f.write(head)
        h.update(head)
        for x in (centers, *data):
            buf = memoryview(np.ascontiguousarray(x)).cast("B") if x.size else b""
            f.write(buf)
            h.update(buf)
        f.write(h.digest())
        return f.tell()


def load(path, geometry):
    raw = Path(path).read_bytes()
    need(len(raw) >= HEADER.size + 32 and hashlib.sha256(memoryview(raw)[:-32]).digest() == raw[-32:],
         "damaged file")
    magic, version, n, rows, size, key = HEADER.unpack_from(raw)
    need(magic == MAGIC and version == 2 and key.hex() == geometry and 0 < n <= 32
         and rows > 0 and size <= MAX32, "wrong file or geometry")
    need(len(raw) == HEADER.size + 24 * n + 21 * rows + 4 + 12 * size + 32, "length")
    offset = HEADER.size

    def take(dtype, *shape):
        nonlocal offset
        x = np.frombuffer(raw, dtype=dtype, count=int(np.prod(shape)), offset=offset).reshape(shape).copy()
        offset += x.nbytes
        return x

    centers = take("<f8", n, 3)
    need(np.isfinite(centers).all(), "invalid camera centers")
    data = (take("<u4", rows), take("u1", rows), take("<u4", rows + 1),
            take("<f4", rows, 3), take("<f4", size, 3))
    check(data, n)
    return data, centers


def evaluate(data, xyz, centers, query, block=8192):
    """Read without access to targets or weights. Query shape [Q,3] or [R,Q,3]."""
    mask, flags, off, dc, values = data
    need(block > 0 and xyz.shape == (len(mask), 3), "point shape")
    device = xyz.device
    centers = torch.as_tensor(centers, dtype=torch.float64, device=device)
    check(data, len(centers))
    need(centers.shape == (len(centers), 3), "camera centers")
    if query.ndim == 2:
        query = query[None].expand(len(xyz), -1, -1)
    need(query.ndim == 3 and query.shape[0] == len(mask) and query.shape[2] == 3, "query shape")
    out = torch.as_tensor(dc, device=device).double()[:, None, :].expand(-1, query.shape[1], -1).clone()
    key = torch.as_tensor(np.where(flags > 0, -1, mask.astype(np.int64)), device=device)
    index = torch.as_tensor(off.astype(np.int64), device=device)
    beta = torch.as_tensor(values, device=device)
    for k, idx in bucketize(key):
        cols = [i for i in range(len(centers)) if (k >> i) & 1]
        width = 15 if k == -1 else len(cols) - 1
        if width < 1:
            continue
        for r in idx.split(block):
            q = unit(query[r])
            coef = beta[index[r, None] + torch.arange(width, device=device)[None]].double()
            if k == -1:
                out[r] += design(q, 3) @ coef
            else:
                d = unit(centers[cols][None] - xyz[r, None].double())
                z = kernel(q, d)
                out[r] += (z[:, :, :-1] - z[:, :, -1:]) @ coef
    return out

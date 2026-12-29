"""Pre-flight correctness checks for the standalone R177 codec. No measured scene claims."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from . import r177_sh as S


def rejection(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("invalid input accepted")


@torch.no_grad()
def test(dest, device):
    torch.set_num_threads(2)
    torch.manual_seed(1772026)
    dest.mkdir(parents=True, exist_ok=False)
    rows = 128
    rand = lambda *shape: torch.rand(*shape, device=device, dtype=torch.float64)
    for n in (3, 5, 10, 20, 32):
        x, centers = rand(rows, 3) - .5, rand(n, 3) * 2.
        centers[-2:] = centers[0]  # exact repeats
        centers[1] = 2. * centers[0]
        x[3] = 0.  # collinear with cameras 0 and 1
        directions = S.unit(centers[None] - x[:, None])
        q = S.unit(rand(rows, 23, 3) - .5)
        c = rand(rows, 3)
        w = rand(rows, n)
        w[w < .45] = 0
        w[0] = 0
        w[1] = 0
        w[1, -1] = 1
        w[2:12] = 1
        if n > 8:
            w[4, 8:] = 0
        rhs = (rand(rows, n, 3) - .5) * w[:, :, None]
        base, coeff, _ = S.explicit(directions, w, rhs, c)
        target = base[:, None] + S.design(q, 3) @ coeff
        mixed = torch.randperm(2 * n, device=device)
        ids, merged, b = S.groups([j % n for j in mixed.tolist()],
                                  torch.cat([.4 * w, .6 * w], 1)[:, mixed],
                                  torch.cat([.2 * rhs, .8 * rhs], 1)[:, mixed])
        assert ids == list(range(n)) and torch.allclose(w, merged) and torch.allclose(rhs, b)
        dataset, info = S.pack(directions, merged, b, c, block=11)
        if n > 8:
            assert dataset[0][4] == 255 and dataset[1][4] == 0
        assert (dataset[2][:3] == 0).all() and dataset[0][1] == 1 << (n - 1)
        geom = hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest()
        p = dest / f"n{n}.bin"
        size = S.save(p, dataset, centers.cpu().numpy(), geom)
        rejection(lambda: S.load(p, '0' * 64))
        copy, eyes = S.load(p, geom)
        assert all(np.array_equal(u, v) for u, v in zip(dataset, copy))
        rgb = S.evaluate(copy, x, eyes, q, block=7)
        err = float((target - rgb).abs().amax())
        assert err < S.EPS and err <= info["bound"] + 1.e-10
        perm = torch.randperm(n, device=device)
        other, _ = S.pack(directions[:, perm], w[:, perm], rhs[:, perm], c)
        delta = float((S.evaluate(other, x, centers[perm], q) - target).abs().amax())
        assert delta < S.EPS
        corrupt = bytearray(p.read_bytes())
        corrupt[-40] ^= 1
        bad = dest / f"invalid{n}.bin"
        bad.write_bytes(corrupt)
        rejection(lambda: S.load(bad, geom))
        print(json.dumps(dict(n=n, rows=rows, directions=23, bytes=size, error=err,
                              permuted_error=delta, **info)), flush=True)
    size = 3386880
    a = S.slots(np.full(size, 1023, dtype='<u4'), np.zeros(size, dtype='u1'), 10)
    assert int(a[-1]) == 30481920 and int(a[2000000]) == 18000000 and (np.diff(a) == 9).all()
    rejection(lambda: S.slots(np.array([32], dtype='<u4'), np.zeros(1, dtype='u1'), 5))
    rejection(lambda: S.slots(np.array([65535], dtype='<u4'), np.zeros(1, dtype='u1'), 16))
    rejection(lambda: S.groups([5], torch.zeros(1, 1), torch.ones(1, 1, 3)))
    print(json.dumps(dict(offset_max=int(a[-1]), offset_at_2M=int(a[2000000]),
                          torch=torch.__version__, device=device, result="PASS")))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    cli.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = cli.parse_args()
    test(args.dest, args.device)

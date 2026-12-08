"""Vary image support while keeping the three real cameras and GT-free fit fixed."""
import argparse
from pathlib import Path
import numpy as np

from e1.io import read_json, sha, write_json
from e1.initialize import _anchors, _surface
from . import real, weighted
from .stability import writer
from .dtu import HASHES


def windows():
    # All crops lie inside the same central 1200x1200 support.
    return [[200 + x, y, s] for s in (960, 720, 1080)
            for y in (0, (1200-s)//2, 1200-s)
            for x in (0, (1200-s)//2, 1200-s)]


def predict(args, index):
    crop = windows()[index]
    args.name = f"scan{args.scan}"
    args.runs = args.root / "runs" / "regions" / f"roi{index:02d}"
    folder = args.runs / "dtu_e1" / args.name
    with writer(folder):
        final = folder / "surface.npz"
        note = folder / "surface.json"
        real.features(args, folder, crop=crop)
        data, digest = real.frozen(args)
        meta = read_json(folder / "features.json")
        if tuple(meta["inputs"]) != HASHES[args.scan] or meta["crop"] != crop:
            raise ValueError("Wrong camera or window")
        identity = dict(scan=args.scan, crop=crop, features=digest, code=sha(__file__),
                        weighted=sha(weighted.__file__), real=sha(real.__file__))
        if note.exists():
            if read_json(note) != dict(identity, surface=sha(final)):
                raise ValueError("Region provenance changed")
            print("verified", index, args.scan)
            return
        mono = data["mono"].astype(float)
        labels = np.ones(mono.shape, np.int32)
        fit = _anchors(data["K"], data["w2c"], data["matches"], labels)
        one, _, _ = _surface(mono, labels, fit)
        mask = np.zeros_like(labels, bool)
        x, y = np.rint(fit["anchor_uv"]).astype(int).T
        mask[y, x] = True
        xy = np.argwhere(~mask)[:, ::-1].copy()
        z = weighted.estimate(fit, mono, xy, args.device)
        arrays = {}
        for i, name in enumerate(weighted.METHODS):
            a = one.copy()
            a[~mask] = z[:, i]
            arrays[name] = a
        real.save(final, one=one, anchor=mask, **arrays)
        write_json(note, dict(identity, surface=sha(final)))
        print("complete", index, args.scan, crop, len(data["matches"]), int(mask.sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=int, choices=HASHES)
    parser.add_argument("--index", required=True, type=int, choices=range(len(windows())))
    parser.add_argument("--device", default="cuda")
    params = parser.parse_args()
    params.root = params.root.resolve(strict=True)
    predict(params, params.index)

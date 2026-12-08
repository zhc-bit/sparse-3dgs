"""Real-view photometric votes. Prediction and reference-depth scoring are separate stages."""
import os

import numpy as np

from e1.initialize import _surface, make_surfels
from e1.io import load_npz, read_json, sha, write_json
from .real import arguments, frozen, save

POLICIES = ("one", "always", "one_or_more", "both")


def decisions(cost_base, cost_prop, valid):
    """Accept a proposal with a supporting vote and zero opposing votes, or two votes."""
    change = cost_base - cost_prop
    positive = valid & (change > .005)
    veto = valid & (change < -.005)
    shape = valid.shape[1:]
    return dict(one=np.zeros(shape, bool), always=np.ones(shape, bool),
                one_or_more=positive.any(0) & ~veto.any(0), both=positive.all(0))


def photometric_costs(data, depths, device):
    import torch
    import torch.nn.functional as F

    def tensor(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32)

    def avg(a):
        return F.avg_pool2d(a.float()[None, None], 5, 1, 2)[0, 0]

    K, E = tensor(data["K"]), tensor(data["w2c"])
    images = tensor(data["images"]).permute(0, 3, 1, 2) / 255
    h, w = images.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device),
                          indexing="ij")
    pix = torch.stack((x, y, torch.ones_like(x)), dim=-1).float()
    ray = pix @ torch.linalg.inv(K[0]).T
    norm = tensor([(w - 1) / 2, (h - 1) / 2])
    for z in depths:
        xyz = ray * tensor(z)[..., None]
        costs, valid = [], []
        for i in (1, 2):
            p = (xyz @ E[i, :3, :3].T + E[i, :3, 3]) @ K[i].T
            uv = p[..., :2] / p[..., 2:]
            inside = (p[..., 2] > 0) & ((uv > 1) & (uv < 2 * norm - 1)).all(-1)
            warped = F.grid_sample(images[i:i + 1], (uv / ((w - 1) / 2) - 1 if w == h else uv / norm - 1)[None],
                                   mode="bilinear", align_corners=True)[0]
            residual = (images[0] - warped).abs().clamp(max=.15).mean(0)
            support = avg(inside)
            costs.append(avg(torch.where(inside, residual, 0.)) / support.clamp_min(1e-6))
            valid.append(support > .8)
        yield torch.stack(costs).cpu().numpy(), torch.stack(valid).cpu().numpy()


def predict(args, out):
    import torch
    torch.set_num_threads(1)
    data, digest = frozen(args)
    real = args.runs / "dtu_e1" / args.name
    weighted = args.runs / "weighted" / args.name
    proposal_path = weighted / "joint_median.npz"
    summary = read_json(real / "summary.json")
    if (summary["features_sha256"] != digest or read_json(weighted / "summary.json")["source"] != digest
            or summary["initial_sha256"] != sha(real / "initial.npz")):
        raise ValueError("Prediction inputs come from different runs")
    initial = load_npz(real / "initial.npz")
    one = np.ones((256, 256), np.int32)
    base, _, _ = _surface(data["mono"].astype(float), one, initial)
    prop = load_npz(proposal_path)["depth"]
    (c0, v0), (c1, v1) = photometric_costs(data, [base, prop], args.device)
    valid = v0 & v1
    choices = decisions(c0, c1, valid)
    provenance = dict(features_sha=digest, proposal_sha=sha(proposal_path), script=sha(__file__),
                      device=os.getenv("CUDA_VISIBLE_DEVICES"),
                      protocol="5x5 truncated RGB, .005 vote margin, same three input views")
    save(out / "votes.npz", cost_base=c0, cost_prop=c1, valid=valid, **choices)
    u, v = np.rint(initial["anchor_uv"]).astype(int).T
    for name, mask in choices.items():
        z = np.where(mask, prop, base)
        if not np.allclose(z[v, u], initial["anchor_xyz"][:, 2]):
            raise ValueError(f"Measured anchors changed under {name}")
        path = out / f"{name}.npz"
        save(path, depth=z, **make_surfels(data["images"][0], data["K"][0], z, one))
        provenance[name] = sha(path)
        print(name, float(mask.mean()))
    write_json(out / "predictions.json", provenance)


def score(args, out):
    audit = args.runs / "audit_gt" / args.name / "errors.npz"
    if not audit.exists():
        audit = args.root / "runs/audit_gt" / args.name / "errors.npz"
    data = load_npz(audit)
    x, y, gt = data["x"], data["y"], data["gt"]
    provenance = read_json(out / "predictions.json")
    rows = {}
    for key in POLICIES:
        path = out / f"{key}.npz"
        if sha(path) != provenance[key]:
            raise ValueError(f"Altered prediction for {key}")
        z = load_npz(path)["depth"][y, x] * 1000
        err = abs(gt - z)
        if key == "one":
            base = err
        reference = {"one": "one", "always": "joint_median"}.get(key)
        if reference and not np.allclose(err, data[reference]):
            raise ValueError(f"Audit mismatch for {key}")
        rows[key] = dict(n=len(gt), mae_mm=float(err.mean()), med_mm=float(np.median(err)),
                         p90_mm=float(np.percentile(err, 90)), within10=float(np.mean(err <= 10)),
                         improve5=float(np.mean(base - err > 5)), damage5=float(np.mean(err - base > 5)))
    write_json(out / "summary.json", dict(results=rows, provenance=provenance, audit_sha=sha(audit)))
    print(rows)


def main(argv=None):
    args = arguments(["predict", "score"], argv)
    out = args.runs / "photo_gate" / args.name
    out.mkdir(exist_ok=True, parents=True)
    if args.stage == "predict":
        predict(args, out)
    else:
        score(args, out)


if __name__ == "__main__":
    main()

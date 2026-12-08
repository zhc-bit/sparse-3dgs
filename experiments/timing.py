"""Equal-distance 16-frame schedules on the same selected ideal camera path."""
import numpy as np

from e1.io import backproject, project, write_json
from e1.policy import lattice, motion, raster, visible
from .routes import arguments, cases, measures, replay

ALPHAS = {"uniform": 0., "lead35": .35, "lead65": .65, "lag35": -.35, "lag65": -.65}


def schedules(direction, baseline):
    orig = motion(direction, baseline)
    t = np.linspace(0, 1, len(orig))
    paths = {}
    for key, alpha in ALPHAS.items():
        frac = t + alpha * t * (1 - t)
        route = orig.copy()
        route[:, :2, 3] = frac[:, None] * orig[-1, :2, 3]
        paths[key] = route
    return paths


def utility(visible_points, pixels, anchor_support):
    """Require contiguous visibility through the final frame and two useful views."""
    v = np.array(visible_points) & (np.array(anchor_support)[:, None] >= .45)
    q = np.array(pixels)
    tail = np.logical_and.accumulate(v[::-1], axis=0)[::-1]
    disparity = np.linalg.norm(q - q[-1], axis=-1)
    useful = (tail & (disparity >= 2)).sum(0) >= 2
    span = (disparity * tail).max(0)
    score = useful * np.minimum(tail.sum(0) / 6, 1) * np.minimum(span / 8, 1)
    return float(v.mean()), float(score.mean())


def rank(scene, init, direction, baseline):
    K, box = scene["K"][0], scene["hidden_box"]
    xy, _ = lattice(box, 10)
    pts = np.vstack([np.c_[xy, np.full(len(xy), z)] for z in np.linspace(*box[:, 2], 5)[1:-1]])
    depth = init["depth"]
    y, x = np.where(np.isfinite(depth) & ~scene["weak"])
    fg = backproject(np.c_[x, y], depth[y, x], K)
    for kin, E in zip(scene["K"], scene["w2c"]):
        pts = pts[~visible(pts, kin, E, raster(fg, kin, E))]
    if not len(pts):
        raise ValueError("fixture has no hidden query points")
    paths = schedules(direction, baseline)
    ranks = {}
    for key, route in paths.items():
        views, pixels, support = [], [], []
        for E in route:
            buf = raster(fg, K, E)
            views.append(visible(pts, K, E, buf))
            pixels.append(project(pts, K, E)[0])
            support.append(visible(init["anchor_xyz"], K, E, buf).mean())
        exposure, readable = utility(views, pixels, support)
        ranks[key] = dict(alpha=ALPHAS[key], exposure=exposure, readable=readable,
                          possible=len(pts), support=float(np.mean(support)))
    chosen = {k: max(ranks, key=lambda name: ranks[name][k]) for k in ("readable", "exposure")}
    return ranks, paths, dict(chosen, uniform="uniform")


def summarize(rows):
    summary = []
    for fam in [*sorted({r["baseline"] for r in rows}), "ALL"]:
        subset = [r for r in rows if fam == "ALL" or r["baseline"] == fam]
        for method in rows[0]["scores"]:
            groups = [[r["scores"][method] for r in subset if r["case"].startswith(prefix)]
                      for prefix in ("c", "alt")]
            if not groups[0] or len(groups[0]) != len(groups[1]):
                raise ValueError("need both members of each twin pair")
            pos, neg = [np.mean(g, axis=0) for g in groups]
            tp, fp, gt, weak, changes = pos
            # Sum empty-scene hallucinations into the paired F1 denominator.
            f1 = 2 * tp / (tp + gt + fp + neg[1])
            summary.append(dict(family=fam, method=method, recall=tp / gt,
                                pos_false_m2=fp, empty_false_m2=neg[1], weak_mm=weak,
                                protected=changes + neg[-1], paired_micro_f1=f1))
    return summary


def main(argv=None):
    a = arguments("timing", argv)
    rows = []
    for case in cases(a):
        out = a.out / ("dir" + case.name[-1]) / case.family / case.name
        out.mkdir(parents=True)
        direction = case.state["selected"]
        ranks, paths, chosen = rank(case.scene, case.init, direction, case.baseline)
        write_json(out / "plan.json", dict(source=case.state["config"], direction=direction,
                                           ranking=ranks, chosen=chosen, paths=paths))
        values = {}
        for key, path in paths.items():
            reuse = "active" if key == "uniform" else None
            metrics, _ = replay(case, path, out / key, reuse)
            values[key] = measures(metrics)
        scores = {name: values[key] for name, key in chosen.items()}
        rows.append(dict(case=case.name, baseline=case.family, choices=chosen,
                         scores={**scores, **values}))
        write_json(a.out / "progress.json", rows)
        print(case.family, case.name, chosen, flush=True)
    summary = summarize(rows)
    write_json(a.out / "summary.json", dict(rows=rows, aggregate=summary))
    for row in summary:
        if row["family"] == "ALL":
            print(row["method"], "paired F1", round(row["paired_micro_f1"], 6))


if __name__ == "__main__":
    main()

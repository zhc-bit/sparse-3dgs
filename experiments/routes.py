"""Paired ideal-frame route ablation. Only the renderer and scorer see the world."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from e1.controlled import audit_frames
from e1.evaluate import audit_targets, score
from e1.io import load_npz, read_json, sha, write_json
from e1.policy import DIRECTIONS, motion, plan, target_features, update
from e1.readout import read_video

FAMILIES = ("ideal018", "ideal028", "ideal038", "ideal048")
TOLERANCE_M = .05


def arguments(name, argv=None):
    p = argparse.ArgumentParser(description="Replay a frozen E1 oracle experiment.")
    p.add_argument("--root", type=Path, required=True, help="contains cases/ and runs/ideal*/")
    p.add_argument("--out", type=Path, help="fresh output directory, relative to root or absolute")
    p.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES)
    p.add_argument("--turns", type=int, nargs="+", choices=range(4), default=range(4))
    a = p.parse_args(argv)
    a.root = a.root.resolve(strict=True)
    a.out = (a.root / (a.out or f"runs/replay_{name}")).resolve()
    if len(set(a.turns)) != len(a.turns) or len(set(a.families)) != len(a.families):
        p.error("duplicate rotations or baselines")
    if any(parent == a.out or parent in a.out.parents for parent in
           [a.root / "cases", *(a.root / "runs" / f for f in FAMILIES)]):
        p.error("keep output outside the frozen cases and oracle results")
    a.out.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    write_json(a.out / "protocol.json", dict(
        experiment=name, ideal_frames_only=True, tolerance_m=TOLERANCE_M,
        families=list(a.families), turns=list(a.turns), opencv=cv2.__version__,
        numpy=np.__version__, sources={f: sha(Path(__file__).with_name(f + ".py"))
                                      for f in {"routes", name}}))
    return a


@dataclass
class Frozen:
    name: str
    family: str
    path: Path
    world_file: Path
    state: dict
    scene: dict
    init: dict

    @property
    def baseline(self):
        return self.state["config"]["baseline_m"]

    def world(self):
        cfg = self.state["config"]
        world = read_json(self.world_file)
        if (sha(self.world_file) != cfg["world_sha256"]
                or world["input_sha256"] != cfg["input_sha256"]
                or world["turns"] != int(self.name[-1])
                or world["has_card"] != self.name.startswith("c")):
            raise ValueError(f"mismatched audit world for {self.name}")
        return world

    def prediction(self, policy):
        rec = self.state["policies"][policy]
        path = self.path / rec["prediction"]
        if rec["status"] != "complete" or sha(path) != rec["sha256"]:
            raise ValueError(f"invalid frozen prediction {path}")
        return path


def cases(a):
    for family in a.families:
        for turns in a.turns:
            twin = None
            for prefix in ("c", "alt"):
                name = prefix + str(turns)
                path = a.root / "runs" / family / name
                state = read_json(path / "run.json")
                cfg = state["config"]
                data = a.root / "cases" / name
                scene = data / "input/scene.npz"
                init = path / "initial.npz"
                if (state["status"] != "complete" or cfg["backend"] != "oracle"
                        or not np.isclose(cfg["baseline_m"], int(family[-3:]) / 100)
                        or cfg["fixed"] != "down" or sha(scene) != cfg["input_sha256"]
                        or sha(init) != state["initial_sha256"]):
                    raise ValueError(f"invalid frozen case {path}")
                if twin is not None and twin != cfg["input_sha256"]:
                    raise ValueError(f"paired input differs for {name}")
                twin = cfg["input_sha256"]
                yield Frozen(name, family, path, data / "audit/world.json",
                             state, load_npz(scene), load_npz(init))


def replay(case, route, out, reuse=None):
    """Re-score a frozen prediction or render one unused route with the same reader."""
    out.mkdir(parents=True)
    scene, init = case.scene, case.init
    world = case.world()
    if reuse is not None:
        path = case.prediction(reuse)
        pred = load_npz(path)
        write_json(out / "reused.json", dict(source=str(path), sha256=sha(path)))
    else:
        cv2.setRNGSeed(case.state["config"]["seed"])
        frames = audit_frames(world, route)
        u, v = np.rint(init["anchor_uv"]).astype(int).T
        bg = ~scene["weak"][v, u]
        read = read_video(scene["images"][0], frames, scene["K"][0],
                          init["anchor_xyz"][bg], init["anchor_uv"][bg],
                          target_features(scene), scene["hidden_box"],
                          reference_depth=init["depth"])
        pred, _ = update(scene, init, read)
        path = out / "prediction.npz"
        np.savez_compressed(path, **pred)
        np.savez_compressed(out / "tracks.npz",
                            **{k: v for k, v in read.items() if k != "diagnostics"})
        write_json(out / "readout.json", read["diagnostics"])
    result = score(scene, init, pred, *audit_targets(scene, world), TOLERANCE_M)
    write_json(out / "metrics.json", result)
    return result, path


def measures(metrics):
    h, w = metrics["hidden"], metrics["weak"]
    return [h["recovered_m2"], h["false_m2"], h["valid_true_m2"],
            w["mae_after_mm"], w["protected_changes"]]


def choose(scene, init, baseline):
    active, ranks = plan(scene, init, baseline)
    selections = {key: max(ranks, key=lambda tag: ranks[tag][key])
                  for key in ("reveal", "anchors", "weak")}
    return dict(fixed="down", active=active, **selections), ranks


def aggregate(rows):
    # The random policy is its exact expectation over four one-clip choices.
    result = []
    for family in sorted({r["family"] for r in rows}):
        for prefix in ("c", "alt"):
            subset = [r for r in rows if r["family"] == family and r["case"].startswith(prefix)]
            for method in [*subset[0]["selected"], "uniform"]:
                vals = []
                for row in subset:
                    tags = DIRECTIONS if method == "uniform" else [row["selected"][method]]
                    vals.extend(row["outcomes"][t] for t in tags)
                fields = ("recovered_m2", "false_m2", "gt_m2", "mae", "protected")
                means = {k: float(np.mean([v[k] for v in vals])) for k in fields}
                result.append(dict(family=family, group=prefix, method=method,
                                   cases=len(subset), **means))
    return result


def main(argv=None):
    a = arguments("routes", argv)
    rows = []
    for case in cases(a):
        dst = a.out / case.family / case.name
        dst.mkdir(parents=True)
        selected, ranks = choose(case.scene, case.init, case.baseline)
        if selected["active"] != case.state["selected"]:
            raise ValueError("recomputed route differs from frozen policy")
        write_json(dst / "plan.json", dict(select=selected, scores=ranks,
                                           source=case.state["config"]))
        outcomes = {}
        for tag in DIRECTIONS:
            reuse = next((k for k in ("active", "fixed")
                          if case.state["policies"][k]["direction"] == tag), None)
            metrics, path = replay(case, motion(tag, case.baseline), dst / tag, reuse)
            tp, fp, gt, mae, changes = measures(metrics)
            outcomes[tag] = dict(prediction=str(path), recovered_m2=tp, false_m2=fp,
                                 gt_m2=gt, mae=mae, protected=changes)
        rows.append(dict(case=case.name, family=case.family, selected=selected, outcomes=outcomes))
        write_json(a.out / "progress.json", rows)
        print(case.family, case.name, selected, flush=True)
    write_json(a.out / "summary.json", rows)
    write_json(a.out / "aggregate.json", aggregate(rows))


if __name__ == "__main__":
    main()

"""R173 D1 diagnostics and R174 replay worker. No edits to DP-GS or R173.

Source run.env and export Q=/.../r173_queue.py (r173_monitor.py next to it).
    python -Bu r174_replay.py capture 122 65 83 110 40 --verify
    python -Bu r174_replay.py capture 122 65 83 110 40
D1 adds observations only. Keep events.jsonl, events.jsonl.fork.pt and the
.sha256 sidecar together. Pairing is a separate command in r174_replay_pair.py.

A pre-step copy includes original Parameter objects' values, both optimizers,
camera queue, RNGs, occlusion and density accumulators. It is deep-copied on
device every step until the first failure, before LR adjustment or camera
selection. Only a failure persists that copy. Two R173 rolling files remain.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


SCRIPT = Path(__file__).absolute()
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
MODEL = "1fe6da761bedeb7a16f409a838a7692195891b2f617b532a21c7044f817f88a6"
GENERAL = "6bf010659a0118efb2248870a9f50114e0752571a9b9941be67a09e3e34d89c5"


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe(p, root):
    check(p.is_absolute() and root in p.parents and p.resolve() == p, p)
    return p


def checked_import(p, digest):
    check(sha(p) == digest, p)
    spec = importlib.util.spec_from_file_location(p.stem, p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def configure():
    v, j, dp = (Path(os.environ[k]) for k in ("V", "J", "DP"))
    check(v.parts[:3] == ("/", "XYAIFS00", "HOME") and v.name == "VRLab" and
          v.resolve(strict=True) == v and j.parent == v, "invalid job root")
    safe(j, v)
    safe(SCRIPT, j)
    safe(dp, j)
    for name in ("logs", "home", "tmp", "lib", "cache", "data", "out", "src"):
        check(safe(j/name, j).is_dir(), name)
    for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR"):
        safe(Path(os.environ[key]), j)
    os.environ.update(TMP=str(j/"tmp"), TEMP=str(j/"tmp"), PYTHONDONTWRITEBYTECODE="1",
                      MPLBACKEND="Agg", MPLCONFIGDIR=str(safe(j/"cache/mpl", j)),
                      TORCH_HOME=str(safe(j/"cache/torch", j)),
                      NUMBA_CACHE_DIR=str(safe(j/"cache/numba", j)),
                      HF_HOME=str(safe(j/"cache/hf", j)))
    path = safe(Path(os.environ["Q"]), j)
    q = checked_import(path, QUEUE)
    m = checked_import(safe(path.with_name("r173_monitor.py"), j), q.MONITOR)
    check(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dp,
                                  text=True).strip() == q.DP_PIN, "DP-GS checkout")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=dp, check=True)
    for rel, h in (("train.py", q.TRAIN), ("render_and_mesh_extract.py", q.MESH),
                   ("scene/gaussian_model.py", MODEL), ("utils/general_utils.py", GENERAL)):
        check(sha(safe(dp/rel, j)) == h, rel)
    return j, dp, q, m


def trace_code(code, isolate=False, seed=0):
    """Add calls to a SHA-pinned, already instrumented D1 or D2 source."""
    def before(line, added):
        nonlocal code
        check(code.count(line+"\n") == 1, line)
        code = code.replace(line+"\n", added+"\n"+line+"\n", 1)

    before("        iter_start.record()", "        _obs.before(iteration, viewpoint_stack)")
    before("                        weights = weights.reshape(-1)[valid_indices]",
           "                        _obs.batch('ncc_indices', valid_indices)")
    before("            pixels_nearest = pixels_valid + random_xy",
           "            _obs.batch('smooth_indices', valid_indices)\n"
           "            _obs.batch('random_xy', random_xy)")
    if isolate:
        before("        loss.backward()", "        _obs.isolate(locals())\n        return")
    if seed:
        check(seed in (1, 2), "unsupported sensitivity seed")
        before("    torch.autograd.set_detect_anomaly(args.detect_anomaly)",
               f"    setup_seed({seed})  # separate R174 sensitivity arm after safe_state")
    return code


def freeze(x, torch):
    """Independent copies are required: Adam and several density buffers mutate in place."""
    if isinstance(x, torch.nn.Parameter):
        return torch.nn.Parameter(x.detach().clone(), requires_grad=x.requires_grad)
    if torch.is_tensor(x):
        return x.detach().clone()
    if isinstance(x, dict):
        return {k: freeze(v, torch) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return type(x)(freeze(v, torch) for v in x)
    return x


def state_hash(x):
    """Compare restored values independent of save container and CUDA device number."""
    import numpy as np
    import torch
    h = hashlib.sha256()

    def put(s):
        buf = s.encode("utf8")
        h.update(len(buf).to_bytes(8, "little"))
        h.update(buf)

    def visit(y):
        if torch.is_tensor(y):
            put("parameter" if isinstance(y, torch.nn.Parameter) else "tensor")
            put(str(y.requires_grad))
            put(str(y.stride()))
            y = y.detach().contiguous().cpu().numpy()
        if isinstance(y, np.ndarray):
            put(f"{y.dtype.str}|{y.shape}")
            h.update(y.tobytes())
        elif isinstance(y, dict):
            put(f"map {len(y)}")
            for k in sorted(y, key=repr):
                visit(k)
                visit(y[k])
        elif isinstance(y, (list, tuple)):
            put(f"{type(y).__name__} {len(y)}")
            for item in y:
                visit(item)
        else:
            put(repr(y))

    visit(x)
    return h.hexdigest()


def rng_state(torch, np):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def start_state(obs, stack, m, torch, np):
    for opt in (obs.g.optimizer, obs.app.optimizer):
        check(all(p.grad is None for g in opt.param_groups for p in g["params"]),
              "unexpected gradient at start of step")
    # np.get_state(), get_rng_state() and getstate() already return copies.
    state = dict(pin=m.PIN, monitor=obs.monitor_sha, args=obs.spec,
                 cameras=obs.cameras, step=obs.iteration, model=obs.g.capture(),
                 until=obs.opt.densify_until_iter, use_app=obs.g.use_app,
                 app=obs.app.state_dict(), app_opt=obs.app.optimizer.state_dict(),
                 queue=[cam.image_name for cam in stack], occ=obs.occ)
    return dict(freeze(state, torch), **rng_state(torch, np))


def persist(p, state, torch):
    check(not p.exists() and not p.with_suffix(".sha256").exists(), "duplicate fork")
    partial = p.with_suffix(".pt.partial")
    with partial.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    digest = sha(partial)
    os.replace(partial, p)
    side = p.with_suffix(".sha256")
    temp = side.with_suffix(".sha256.partial")
    with temp.open("x", encoding="ascii") as f:
        f.write(digest+"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, side)
    return digest


def diagnostic(m, role, target, seed):
    class Observer(m.Monitor):
        def __init__(self, *args, **kwargs):
            self.prior = None
            self.inputs = {}
            self.monitor_sha = sha(Path(m.__file__))
            self.did_restore = False
            super().__init__(*args, **kwargs)
            self.emit("r174", role=role, driver=str(SCRIPT), sha256=sha(SCRIPT),
                      target=target, seed=seed, command=sys.argv)

        def setup(self, d):
            i = super().setup(d)
            check(m.torch.initial_seed() == seed, "unexpected effective seed")
            if role in ("capture", "seed"):
                self.track_structure()
            return i

        def track_structure(self):
            # The pinned code appends selected rows in ascending index order,
            # repeating the selected block N times for splitting. Record row
            # indices before each edit, so lineage can be reconstructed later.
            append = self.g.densification_postfix
            prune = self.g.prune_points

            def append_with_ids(*a, **kw):
                caller = sys._getframe(1)
                kind = caller.f_code.co_name
                check(kind in ("densify_and_clone", "densify_and_split"), kind)
                mask = caller.f_locals["selected_pts_mask"]
                repeat = caller.f_locals["N"] if kind == "densify_and_split" else 1
                del caller
                n = len(self.g._xyz)
                result = append(*a, **kw)
                self.lineage(kind, n, mask, repeat)
                return result

            def prune_with_ids(mask):
                n = len(self.g._xyz)
                result = prune(mask)
                self.lineage("prune", n, mask, 0)
                return result

            self.g.densification_postfix = append_with_ids
            self.g.prune_points = prune_with_ids

        def lineage(self, kind, n, mask, repeat):
            ids = mask.detach().flatten().nonzero().flatten().int().cpu().numpy()
            after = len(self.g._xyz)
            check(after == n+(repeat if repeat else -1)*len(ids), "unexpected topology edit")
            dest = self.path.parent/"lineage"
            dest.mkdir(exist_ok=True)
            p = dest/f"{self.iteration:05d}-{self.edit}-{kind}.npy"
            with p.open("xb") as f:
                m.np.save(f, ids, allow_pickle=False)
            self.emit("lineage", kind=kind, order=self.edit, before=n, after=after,
                      count=len(ids), repeat=repeat, path=str(p), sha256=sha(p))
            self.edit += 1

        def before(self, iteration, stack):
            self.edit = 0
            self.inputs.clear()
            self.prior = None
            check(iteration == self.iteration+1, "step discontinuity")
            if self.fault is not None:
                return
            if role in ("capture", "seed"):
                self.prior = start_state(self, stack, m, m.torch, m.np)
            elif not self.did_restore:
                restored = start_state(self, stack, m, m.torch, m.np)
                h = state_hash(restored)
                del restored
                src = Path(os.environ["R173_REPLAY"])
                expected = state_hash(m.torch.load(src, map_location="cpu", weights_only=False))
                self.emit("restored", expected=expected, actual=h, matches=h == expected)
                check(h == expected, "restored state differs from saved state")
                self.did_restore = True

        def batch(self, name, x):
            if self.fault is None:
                self.inputs[name] = x.detach()

        def pre(self, mask, conf):
            super().pre(mask, conf)
            self.batch("pre_mask", mask)

        def propagated(self, z, pred, mask):
            super().propagated(z, pred, mask)
            self.batch("final_mask", mask)
            self.batch("depth_pred", pred)

        def forward(self, d):
            super().forward(d)
            self.batch("depth", d["depth"])
            self.batch("rgb", d["image"])
            self.scalar("depth_max", d["depth"].detach().amax())
            normal = d["render_pkg"]["rendered_normal"].detach()
            self.scalar("normal_min", normal.amin())
            self.scalar("normal_max", normal.amax())
            self.scalar("opacity_before", self.g._opacity.detach().abs().amax())
            self.scalar("smooth_count", self.inputs["smooth_indices"].numel()
                        if "smooth_indices" in self.inputs else -1)
            self.scalar("lr_xyz", self.g.optimizer.param_groups[0]["lr"])
            if self.iteration == target:
                self.forward_event()

        def forward_event(self):
            self.emit("batch", view=self.view, near=self.near,
                      n=self.n, inputs={k: state_hash(v) for k, v in self.inputs.items()},
                      rng=state_hash(rng_state(m.torch, m.np)))

        def emit(self, event, **attrs):
            if event == "first_nonfinite" and self.prior is not None:
                p = self.path.with_name(self.path.name+".fork.pt")
                digest = persist(p, self.prior, m.torch)
                super().emit("fork", path=str(p), sha256=digest, size=p.stat().st_size,
                             previous=self.prior["step"], state=state_hash(self.prior))
                self.prior = None
            super().emit(event, **attrs)

        def grad(self, d):
            super().grad(d)
            # No extra backward pass here. If this is the first bad step, the
            # trigger's camera and samples must be recorded before topology RNG.
            if self.fault is None and self.prior is not None:
                _, bad = self.collect()
                if bad:
                    self.forward_event()

        def finish(self, d):
            had_error = self.fault
            super().finish(d)
            if had_error is None and self.fault is not None and role in ("capture", "seed"):
                self.emit("post_failure_inputs", view=self.view, near=self.near,
                          inputs={k: state_hash(v) for k, v in self.inputs.items()})
            self.inputs.clear()
            self.prior = None

        def isolate(self, d):
            """Separate one-step process, never used to update a trained field."""
            check(self.iteration == target and role == "isolate", "wrong isolation step")
            names, params = [], []
            for opt in (self.g.optimizer, self.app.optimizer):
                for group in opt.param_groups:
                    names.append(group["name"])
                    params.append(group["params"][0])
            losses = {k: d[k] for k in ("image_loss", "normal_loss", "ncc_loss",
                                        "normal_guided_depth_loss", "depth_smooth_loss",
                                        "gt_normal_loss", "loss")}
            if d["visibility_filter"].sum() > 0:
                losses["scale_loss"] = d["opt"].scale_loss_weight*d["min_scale_loss"].mean()
            for k, x in losses.items():
                if not m.torch.is_tensor(x) or not x.requires_grad:
                    self.emit("isolation", name=k, active=False)
                    continue
                gs = m.torch.autograd.grad(x, params, retain_graph=True, allow_unused=True)
                bad = {name: int((~m.torch.isfinite(g)).sum())
                       for name, g in zip(names, gs) if g is not None}
                self.emit("isolation", name=k, active=True, scalar=str(float(x.detach())), bad=bad)

    return Observer


def run_worker(args):
    j, dp, q, m = configure()
    role = os.environ["R174_ROLE"]
    target = int(os.environ.get("R174_TARGET", "0"))
    seed = int(os.environ.get("R174_SEED", "0"))
    mode = os.environ["R173_MODE"]
    check(role in ("capture", "replay", "isolate", "seed"), role)
    check(mode == "D1" or (mode == "D2" and role == "replay"), mode)
    check(seed in ((1, 2) if role == "seed" else (0,)), "seed")
    check(Path.cwd() == dp and os.environ["R174_DRIVER_SHA"] == sha(SCRIPT), "worker identity")
    log = safe(Path(os.environ["R173_LOG"]), j/"out")
    check(not log.exists() and log.parent.is_dir(), log)
    src = safe(Path(args[args.index("-s")+1]), j/"data/small_overlap")
    check(args == q.train_options(src, safe(log.parent/"model", j)), "train command")
    if role in ("replay", "isolate"):
        ck = safe(Path(os.environ["R173_REPLAY"]), j/"out/D1")
        check(1 <= target <= 10000 and ck.name == "events.jsonl.fork.pt" and
              ck.parent.parent.name == src.name and sha(ck) == os.environ["R174_CHECKPOINT_SHA"]
              and safe(ck.with_suffix(".sha256"), j).read_text().strip() == sha(ck), "fork")
    else:
        check(target == 0 and "R173_REPLAY" not in os.environ, "unexpected replay")
    prior = m.instrument
    m.instrument = lambda source, branch: trace_code(prior(source, branch), role == "isolate", seed)
    m.Monitor = diagnostic(m, role, target, seed)
    sys.argv = [str(SCRIPT), *args]
    m.main()


def receipt(role, **more):
    return dict(driver=str(SCRIPT), sha256=sha(SCRIPT), role=role, **more)


def worker_env(base, record):
    env = dict(base, R174_ROLE=record["role"], R174_DRIVER_SHA=record["sha256"],
               R174_TARGET=str(record.get("target", 0)), R174_SEED=str(record.get("seed", 0)))
    if "checkpoint" in record:
        env.update(R173_REPLAY=record["checkpoint"], R174_CHECKPOINT_SHA=record["checkpoint_sha256"])
    else:
        env.pop("R173_REPLAY", None)
    return env


def main():
    if sys.argv[1:2] == ["_worker"]:
        return run_worker(sys.argv[2:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("capture",))
    p.add_argument("scans", type=int, nargs="*", default=[122, 65, 83, 110, 40])
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    j, dp, q, m = configure()
    check(len(a.scans) == len(set(a.scans)) and all(str(n) in q.SCANS for n in a.scans), "scans")
    for mode in ("D1", "D2"):
        compile(trace_code(m.instrument((dp/"train.py").read_text(), mode)), "diagnostic", "exec")
    orig = q.execute

    def capture(actor, wd, state, entry, command, env):
        if entry == "train":
            check(actor == dp and state["mode"] == "D1" and command[3] == m.__file__, "unexpected queue")
            state["r174"] = receipt("capture", seed=0)
            command = command[:3]+[str(SCRIPT), "_worker"]+command[4:]
            env = worker_env(env, state["r174"])
        return orig(actor, wd, state, entry, command, env)

    q.execute = capture
    sys.argv = [q.__file__, "D1", *map(str, a.scans)]+(["--verify"] if a.verify else [])
    q.main()


if __name__ == "__main__":
    main()

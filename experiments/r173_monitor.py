"""Diagnostic launcher for the unmodified DP-GS dc1ce835 checkout.

Run from the author directory with the normal train.py arguments, an explicit
-m, R173_MODE=D1 or D2 and R173_LOG=/absolute/path/run.jsonl.  R173_EVERY=250
keeps two rolling states adjacent to the log. Set 0 for no snapshots.
R173_REPLAY may point to a verified snapshot from this launcher. Use a new
log and a new model directory on replay. The source tree stays read-only.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys
import time


PIN = "473bc983627b67783febeb0114dc1b5d9591abfd82c6c8eabfadf8e9b0a6e298"


def instrument(src, mode):
    if hashlib.sha256(src.encode()).hexdigest() != PIN:
        raise ValueError("train.py is not from dc1ce835 (LF-normalized)")
    if mode not in ("D1", "D2"):
        raise ValueError("R173_MODE must be D1 or D2")

    def sub(old, new):
        nonlocal src
        if src.count(old) != 1:
            raise ValueError("bad instrumentation anchor: " + old)
        src = src.replace(old, new, 1)

    def after(line, extra):
        sub(line + "\n", line + "\n" + extra + "\n")

    after('    d_mask = torch.ones(size=(image_height, image_width)).cuda().bool()',
          '    first_iter = _obs.setup(locals())')
    after('        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack)-1))',
          '        _obs.begin(iteration, viewpoint_cam, gaussians)\n'
          '        ncc_loss = normal_loss = 0.0\n'
          '        nearest_cam = None')
    after('        # single-view loss', '        _obs.scale(loss, image_loss)')
    after('            depth_mask = (ncc_confidence_mean > args.ncc_confidence_threshold).float()',
          '            _obs.pre(depth_mask, ncc_confidence_mean)')
    after('                        depth_mask_tmp = (depth_mask_tmp > 0.01).float()',
          '                        _obs.count(depth_mask_tmp)')
    numerator = 'torch.sum(torch.abs(depth - depth_pred) * depth_mask_tmp)'
    quotient = 'normal_guided_depth_loss = ' + numerator + ' / torch.sum(depth_mask_tmp)'
    after('                    # print(f"depth propagation time: {time.time()-start_time:.4f} seconds")',
          '                _obs.propagated(depth, depth_pred, depth_mask_tmp)')
    if mode == "D2":
        # Branch before division. The original value/gradient graph is retained
        # verbatim for every nonempty final mask, including a singleton.
        first = src.index('                ' + quotient)
        end = src.index('\n', src.index('                loss += normal_guided_depth_loss', first))
        original = src[first:end]
        sub(original, '                if depth_mask_tmp.sum() > 0:\n' +
            '\n'.join('    ' + line for line in original.splitlines()) +
            '\n                else:\n                    _obs.skipped = True')
    sub('        loss.backward()\n', '        _obs.forward(locals())\n'
        '        loss.backward()\n        _obs.grad(locals())\n')
    after('                gaussians.opacity_decay(factor=args.opacity_decay_factor)',
          '                _obs.tensor("decay.opacity", gaussians._opacity)')
    after('            # Optimizer step', '            _obs.structure(locals())')
    after('                app_model.optimizer.zero_grad(set_to_none = True)',
          '            _obs.finish(locals())')
    return src


def fingerprint(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Monitor:
    def __init__(self, log, mode, every):
        self.path = log
        self.mode = mode
        self.every = every
        self.slot = 0
        self.fault = None
        self.iteration = 0
        self.stream = log.open("a", encoding="utf8")
        self.emit("launch", mode=mode, train=PIN, monitor=fingerprint(Path(__file__)),
                  command=sys.argv, every=every, pid=os.getpid(), cwd=os.getcwd())

    def emit(self, event, **attrs):
        attrs.update(event=event, step=self.iteration, time=round(time.time(), 4))
        self.stream.write(json.dumps(attrs, allow_nan=False, separators=(",", ":")) + "\n")
        if event != "step" or self.iteration % 10 == 0:
            self.stream.flush()
        if event != "step" or self.iteration % 250 == 0:
            os.fsync(self.stream.fileno())

    def setup(self, d):
        global torch, np
        import torch
        import numpy as np
        if d["args"].start_checkpoint:
            raise ValueError("use R173_REPLAY for the complete diagnostic state")
        self.g = g = d["gaussians"]
        self.app = app = d["app_model"]
        self.opt = opt = d["opt"]
        self.stack = d["viewpoint_stack"]
        self.occ = d["occ_mask_all"]
        self.spec = {k: v for k, v in vars(d["args"]).items()
                     if k not in ("model_path", "quiet", "ip", "port")}
        self.cameras = [cam.image_name for cam in self.stack]
        self.emit("setup", cameras=self.cameras, args=self.spec, model=d["scene"].model_path,
                  torch=torch.__version__, device=torch.cuda.get_device_name(),
                  points=len(g._xyz), seed=torch.initial_seed())
        replay = os.environ.get("R173_REPLAY")
        if replay:
            src = Path(replay).resolve(strict=True)
            expected = src.with_suffix(".sha256").read_text().strip()
            if fingerprint(src) != expected:
                raise ValueError("snapshot hash mismatch")
            # Only load snapshots produced locally by this experiment.
            state = torch.load(src, weights_only=False)
            if (state["args"] != self.spec or state["cameras"] != self.cameras
                    or state["pin"] != PIN or state["monitor"] != fingerprint(Path(__file__))):
                raise ValueError("replay configuration mismatch")
            self.iteration = state["step"]
            opt.densify_until_iter = state["until"]
            g.restore(state["model"], opt)
            g.use_app = state["use_app"]
            app.load_state_dict(state["app"])
            app.optimizer.load_state_dict(state["app_opt"])
            self.occ.update(state["occ"])
            lookup = {x.image_name: x for x in self.stack}
            self.stack[:] = [lookup[name] for name in state["queue"]]
            random.setstate(state["python"])
            np.random.set_state(state["numpy"])
            torch.set_rng_state(state["cpu"])
            torch.cuda.set_rng_state(state["cuda"])
            self.emit("replay", source=str(src), sha256=expected, points=len(g._xyz))
        self.values = {}
        self.detail = {}
        self.inspect("initial", adam=True)
        _, bad = self.collect()
        if bad:
            self.emit("bad_initial", bad=bad)
            self.fault = self.iteration
        if self.every and self.fault is None and not replay:
            self.checkpoint(self.stack)
        return self.iteration

    def checkpoint(self, stack):
        p = Path(str(self.path) + ".%d.pt" % self.slot)
        temp = p.with_suffix(".pt.partial")
        state = dict(pin=PIN, monitor=fingerprint(Path(__file__)), args=self.spec,
                     cameras=self.cameras, step=self.iteration, model=self.g.capture(),
                     until=self.opt.densify_until_iter, use_app=self.g.use_app,
                     app=self.app.state_dict(), app_opt=self.app.optimizer.state_dict(),
                     queue=[cam.image_name for cam in stack], occ=self.occ,
                     python=random.getstate(), numpy=np.random.get_state(),
                     cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())
        with temp.open("wb") as f:
            torch.save(state, f)
            f.flush()
            os.fsync(f.fileno())
        sha = fingerprint(temp)
        os.replace(temp, p)
        check = p.with_suffix(".sha256")
        tmp = check.with_suffix(".sha256.partial")
        tmp.write_text(sha + "\n", encoding="ascii")
        os.replace(tmp, check)
        self.emit("checkpoint", path=str(p), sha256=sha, size=p.stat().st_size)
        self.slot ^= 1

    def begin(self, iteration, cam, g):
        self.iteration = iteration
        self.view = cam.image_name
        self.n = len(g._xyz)
        self.values, self.detail = {}, {}
        self.counts = 0
        self.skipped = False

    def scalar(self, key, val):
        self.values[key] = val.detach() if torch.is_tensor(val) else float(val)

    def tensor(self, key, val):
        if val is None or not val.numel():
            return
        x = val.detach()
        self.values[key] = x.abs().amax()
        if self.fault is None:
            self.detail[key] = x

    def scale(self, loss, image):
        self.scalar("scale_delta", loss.detach() - image.detach())

    def pre(self, mask, conf):
        self.scalar("pre", mask.detach().sum())
        self.tensor("ncc_conf", conf)

    def count(self, mask):
        self.counts += 1
        self.scalar("cnt" + str(self.counts), mask.detach().sum())

    def propagated(self, z, pred, mask):
        self.scalar("denom", mask.detach().sum())
        self.scalar("numer", ((z.detach() - pred.detach()).abs() * mask.detach()).sum())
        self.tensor("depth_pred", pred)

    def forward(self, d):
        self.near = getattr(d["nearest_cam"], "image_name", None)
        self.tensor("depth", d["depth"])
        self.scalar("z_min", d["depth"].detach().amin())
        self.tensor("normal", d["render_pkg"].get("rendered_normal"))
        self.tensor("rgb", d["image"])
        for key in ("image_loss", "normal_loss", "ncc_loss", "normal_guided_depth_loss",
                    "depth_smooth_loss", "gt_normal_loss", "loss"):
            self.scalar(key, d[key])

    def inspect(self, phase, adam=False, grad=False):
        for optimizer in (self.g.optimizer, self.app.optimizer):
            for group in optimizer.param_groups:
                x = group["params"][0]
                key = phase + "." + group["name"]
                self.tensor(key, x.grad if grad else x)
                if adam:
                    state = optimizer.state.get(x, {})
                    for name in ("exp_avg", "exp_avg_sq"):
                        self.tensor(key + "." + name, state.get(name))

    def grad(self, d):
        self.inspect("grad", grad=True)
        for key in ("viewspace_points", "viewspace_points_abs"):
            x = d["render_pkg"].get(key)
            if x is not None and x.retains_grad:
                self.tensor("grad." + key, x.grad)

    def structure(self, d):
        if (self.n != len(self.g._xyz) or self.iteration % self.opt.densification_interval == 0
                or self.iteration % self.opt.opacity_reset_interval == 0):
            self.inspect("struct")
        for name in ("xyz_gradient_accum", "xyz_gradient_accum_abs", "denom",
                     "denom_abs", "max_radii2D", "max_weight"):
            self.tensor("acc." + name, getattr(self.g, name, None))

    def collect(self):
        cpu = {k: v for k, v in self.values.items() if not torch.is_tensor(v)}
        gpu = {k: v for k, v in self.values.items() if torch.is_tensor(v)}
        if gpu:
            cpu.update(zip(gpu, torch.stack(list(gpu.values())).cpu().tolist()))
        bad = {}
        for k, v in cpu.items():
            if not math.isfinite(v):
                cpu[k] = str(v)
                bad[k] = str(v)
        return cpu, bad

    def finish(self, d):
        self.inspect("post", adam=True)
        metrics, bad = self.collect()
        counts = [int(metrics.pop("cnt" + str(i + 1))) for i in range(self.counts)]
        if bad and self.fault is None:
            self.fault = self.iteration
            indices = {}
            for k in bad:
                if k in self.detail:
                    x = self.detail[k]
                    invalid = ~torch.isfinite(x)
                    indices[k] = [int(invalid.sum()), int(invalid.flatten().byte().argmax())]
            self.emit("first_nonfinite", view=self.view, near=self.near, pre=metrics.get("pre"),
                      counts=counts, bad=bad, invalid_count_first_flat=indices, metrics=metrics)
        self.detail.clear()
        if metrics.get("denom") == 0:
            self.emit("empty_final", view=self.view, near=self.near,
                      pre=metrics["pre"], counts=counts, skipped=self.skipped)
        self.emit("step", view=self.view, near=self.near, n=self.n, n_after=len(self.g._xyz),
                  counts=counts, skipped=self.skipped, bad=list(bad), metrics=metrics)
        if (self.every and self.fault is None and self.iteration % self.every == 0
                and self.iteration < self.opt.iterations):
            self.checkpoint(d["viewpoint_stack"])


def main():
    src = Path.cwd() / "train.py"
    mode = os.environ.get("R173_MODE", "D1")
    log = Path(os.environ["R173_LOG"])
    if not log.is_absolute() or not any(x in ("-m", "--model_path") or
                                        x.startswith("--model_path=") for x in sys.argv):
        raise ValueError("use absolute R173_LOG and explicit -m")
    log.parent.mkdir(parents=True, exist_ok=True)
    obs = Monitor(log, mode, int(os.environ.get("R173_EVERY", "250")))
    try:
        code = instrument(src.read_text(encoding="utf8"), mode)
        sys.argv[0] = str(src)
        sys.path.insert(0, str(src.parent))
        ns = {"__file__": str(src), "__name__": "__main__", "_obs": obs}
        exec(compile(code, str(src), "exec"), ns)
        obs.emit("complete", first_nonfinite=obs.fault)
    except BaseException as exc:
        obs.emit("error", error=repr(exc))
        raise
    finally:
        obs.stream.close()


if __name__ == "__main__":
    main()

"""R175 guarded DP-GS. New D2 training, disjoint from D0 and replay.

Source run.env and export Q, GT173, SCORE173 and GUARDED175_SHA.
verify [--scans N ...] [--inputs-only] [--manifest PATH --reviewed-sha HEX]
run --scans N ... --manifest PATH --reviewed-sha HEX [--protocol both]
score --scans N ... [--protocol author|fixed23|both]

The reviewer supplies the SHA256 printed as VERIFIED174 for a successful
r174_forkreport manifest. Verify without evidence checks readiness only.
Resume by repeating run with the same evidence. Never resume an iteration.
"""
import argparse
import ast
import csv
from functools import partial
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

SCRIPT = Path(__file__).absolute()
SCORE = "85803f1fc9c0fdc1fc78bf765bc6ceca2133194e2e24f0b131dd92209e82a566"
BATCH = "e25f69283ff3c1e3d682bc91f890b9498a67abc4dd3692212f6c29c53110d67e"
RNG = "6bf010659a0118efb2248870a9f50114e0752571a9b9941be67a09e3e34d89c5"
ORDER = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
LABEL = "R175-guarded-D2"
FIELD = "point_cloud/iteration_10000/point_cloud.ply"
MESH = "train/ours_10000/fuse_post.ply"


def need(value, reason):
    if not value:
        raise ValueError(str(reason))


FORKREPORT = "5df19c56c0216d93ebc0afdfceda2f8bd3957b44a2f23bac8ad849774b85dd32"
FORKADAPTER = "92e2a0511175539fc56915c154c12da7757a4cfca31ee6ef9b913dfe945bb889"
CHECKPOINT = "486358f8d1a3362a2ac08d7977b37889757eb12b8f31a6b8131c92acd255f366"
JOBS = ("r174-2918555-g0", "r174-2918555-g1")
PARTITIONS = {JOBS[0]: [24, 63, 65, 69, 97, 106, 114, 122],
              JOBS[1]: [37, 40, 55, 83, 105, 110, 118]}
GUIDED = "normal_guided_depth_loss"


def pin(x):
    need(type(x) is str and re.fullmatch("[0-9a-f]{64}", x), "expected lowercase SHA256")
    return x


def parse(b):
    def unique(pairs):
        need(len(dict(pairs)) == len(pairs), "duplicate keys")
        return dict(pairs)
    return json.loads(b, object_pairs_hook=unique,
                      parse_constant=lambda x: need(False, ("invalid JSON", x)))


def approval(path, digest):
    """The g1 exception only grants read access to three files. Never load a pickle."""
    base = j.parent/JOBS[1]/"out/R174/forkreport"
    need(path.name == "manifest.json" and path.parent.parent == base and path.parent.name.isdecimal()
         and path.resolve(strict=True) == path and path.is_file(), "forkreport location")
    def checked(name, expected):
        p = g.safe(path.with_name(name), path.parent)
        need(p.is_file() and p.stat().st_size < (16 << 20), p)
        data = p.read_bytes()
        need(hashlib.sha256(data).hexdigest() == pin(expected), ("reviewed evidence changed", name))
        return data
    files = parse(checked(path.name, digest))
    need(set(files) == {"summary.json", "brief.txt"}, "manifest contents")
    checked("brief.txt", files["brief.txt"])
    obj = parse(checked("summary.json", files["summary.json"]))
    need(obj["schema"] == "r174.forkreport.1" and
         (obj["scan"], obj["seed"], obj["step"], obj["branch_after"]) == (110, 2, 7814, 7813),
         "wrong incident")
    need(obj["gate"] == "paired_diagnostics" and obj["local_evidence"] is True and
         obj["no_attribution_reasons"] == [] and obj["subsequent_100_finite"] is True,
         "no verified isolated correction and finite follow-up")
    evidence = obj["evidence_sha256"]
    req = obj["request"]
    a = req["r174"]
    need((req["scan"], req["source"], req["commit"], req["queue"], req["monitor"]) ==
         (110, q.SCANS["110"], q.DP_PIN, s.QUEUE, q.MONITOR) and
         (a["role"], a["seed"], a["target"], a["sha256"], a["checkpoint_sha256"]) ==
         ("replay", 2, 7814, FORKADAPTER, CHECKPOINT), "fork identity")
    need(evidence[a["driver"]] == FORKADAPTER and evidence[a["checkpoint"]] == CHECKPOINT and
         evidence[str(Path(obj["attempt"])/"report.json")] == pin(obj["report_sha256"]) and
         {FORKREPORT, s.QUEUE} <= set(evidence.values()), "missing evidence hashes")
    test = obj["original_test"]
    need(all(test[k] is True for k in ("batch_equal", "other_loss_terms_equal", "step_corrected",
                                        "subsequent_finite")) and
         test["subsequent_steps"] == test["subsequent_expected"] == 100, "correction test")
    arms = obj["arms"]
    need(arms["isolate_D1"]["isolation_ok"] is True, "failed isolation")
    state = pin(obj["fork_state"])
    for key in ("replay_D1", "isolate_D1", "replay_D2"):
        arm = arms[key]
        r = arm["restored"]
        need(r["matches"] is True and r["actual"] == r["expected"] == state and
             r["step"] == 7813 and arm["match"]["differences"] == [], ("unmatched fork", key))
    for key in ("seed_D1", "replay_D1", "replay_D2"):
        z = arms[key]["trigger"]
        protected = key == "replay_D2"
        need(z["counts"] == [0]*10 and z["pre"] == 1 and z["numer"] == z["denom"] == 0 and
             z["skipped"] is protected and bool(z["bad_gradients"]) != protected, ("wrong trigger", key))
        if protected:
            need(z["guided"] == 0 and not z["bad"] and z["gradients"] and
                 z["post100_bad"] == [] and z["post100_finite"] is True, "protected witness")
    return dict(manifest=str(path), reviewed_sha=digest, files=files, forkreport=FORKREPORT,
                fork_state=state, checkpoint=CHECKPOINT, report=obj["report_sha256"],
                local_evidence=True, subsequent_100_finite=True,
                diagnostics={k: obj[k] for k in ("complete_monitor_finite", "terminal_field_finite",
                                                 "three_verified", "missing_scores", "cd_mm")})


def regression(monitor, train):
    """Test the actual inserted branch on CPU, without importing the author code."""
    import torch
    src = train.read_text(encoding="utf8")
    d1 = ast.parse(monitor.instrument(src, "D1"))
    d2 = ast.parse(monitor.instrument(src, "D2"))
    branch, = [x for x in ast.walk(d2) if isinstance(x, ast.If)
               and ast.unparse(x.test) == "depth_mask_tmp.sum() > 0"]
    need(len(branch.orelse) == 1 and ast.unparse(branch.orelse[0]) == "_obs.skipped = True",
         "unexpected alternative branch")
    class Undo(ast.NodeTransformer):
        def visit_If(self, node):
            return node.body if node is branch else self.generic_visit(node)
    need(ast.dump(Undo().visit(d2)) == ast.dump(d1), "changes outside guard")
    original, = [x for x in ast.walk(ast.parse(src)) if isinstance(x, ast.If) and
                 ast.unparse(x.test) == "depth_mask.sum() > 0"]
    need(len(branch.body) == 3 and all(ast.dump(x) == ast.dump(y)
         for x, y in zip(original.body[-3:], branch.body)), "loss differs from author code")
    codes = [compile(ast.Module(body=body, type_ignores=[]), str(train), "exec")
             for body in (branch.body, [branch], [])]
    def evaluate(code, bits):
        depth = torch.tensor([[[.1, .3, .5], [.7, .8, .9]]], dtype=torch.float32, requires_grad=True)
        obs = SimpleNamespace(skipped=False)
        env = dict(depth=depth, depth_pred=torch.full_like(depth, .4), torch=torch, _obs=obs,
                   args=SimpleNamespace(normal_guided_depth_weight=.5),
                   depth_mask_tmp=torch.tensor(bits, dtype=depth.dtype).view_as(depth),
                   normal_guided_depth_loss=0., loss=.1*depth.square().sum())
        exec(code, env)
        grad, = torch.autograd.grad(env["loss"], depth)
        return torch.cat((env["loss"].detach().view(1), torch.as_tensor(env[GUIDED]).detach().view(1),
                          grad.flatten())), obs.skipped
    out = {}
    for k, mask in (("multi", [1,0,0,1,1,1]), ("single", [0,0,1,0,0,0]), ("empty", [0]*6)):
        (a, old), (b, skip), (base, _) = [evaluate(code, mask) for code in codes]
        need(not old and skip == (k == "empty") and bool(torch.isfinite(b).all()), ("guard", k))
        if skip:
            need(not torch.isfinite(a[0]) and not torch.isfinite(a[2:]).all() and
                 torch.equal(b, base), "empty mask regression")
        else:
            need(torch.equal(a, b) and not torch.equal(a, base), ("nonempty regression", k))
        out[k] = dict(count=sum(mask), skipped=skip, protected=b.tolist(),
                      reference="other_loss_only" if skip else "author", exact=True)
    return dict(cpu=True, torch=str(torch.__version__), other_branch_changes=False, cases=out)


def configure(args):
    global s, q, g, j, dp, root, plan, plan_id, monitor_path, monitor
    job, scorer = Path(os.environ["J"]), Path(os.environ["SCORE173"])
    need(__debug__ and sys.platform == "linux" and job.name in JOBS, "unexpected environment")
    need(os.environ["GUARDED175_SHA"] == hashlib.sha256(SCRIPT.read_bytes()).hexdigest(), "driver pin")
    os.environ.update(GIT_OPTIONAL_LOCKS="0", PYTHONDONTWRITEBYTECODE="1")
    for f in (SCRIPT, scorer):
        need(job in f.parents and f.resolve(strict=True) == f, f)
    with scorer.open("rb") as f:
        need(hashlib.file_digest(f, "sha256").hexdigest() == SCORE, "score code")
    spec = importlib.util.spec_from_file_location(scorer.stem, scorer)
    s = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    j, dp, g, q = s.configure()
    if args.action != "verify":
        need(set(args.scans) <= set(PARTITIONS[j.name]), ("foreign partition", j.name, args.scans))
    need([int(k) for k in q.SCANS] == ORDER, "unexpected scan order")
    for name, digest in (("train.py", q.TRAIN), ("render_and_mesh_extract.py", q.MESH),
                         ("scripts/run_dtu_sparse_parallel.py", BATCH), ("utils/general_utils.py", RNG)):
        need(s.sha(g.safe(dp/name, j)) == digest, name)
    monitor_path = g.safe(Path(os.environ.get("MONITOR175", Path(q.__file__).with_name("r173_monitor.py"))), j)
    os.environ["MONITOR175"] = str(monitor_path)
    monitor = s.load(j, "MONITOR175", monitor_path.name, q.MONITOR)
    root = g.safe(j/"out/R175/guarded", j)
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(TMP=str(j/"tmp"), TEMP=str(j/"tmp"), MPLBACKEND="Agg",
                      PYTHONDONTWRITEBYTECODE="1", MPLCONFIGDIR=str(g.safe(j/"cache/mpl", j)),
                      TORCH_HOME=str(g.safe(j/"cache/torch", j)),
                      NUMBA_CACHE_DIR=str(g.safe(j/"cache/numba", j)), HF_HOME=str(g.safe(j/"cache/hf", j)))
    candidate = g.safe(root/"plan.json", root)
    if args.action in ("score", LABEL):
        item = s.read(candidate)["approval"]
        evidence = approval(Path(item["manifest"]), item["reviewed_sha"])
    elif args.manifest:
        evidence = approval(args.manifest, args.reviewed_sha)
    else:
        need(args.action == "verify", "run requires reviewed manifest")
        evidence = None
    plan = dict(round=175, mode="D2", label=LABEL, guarded=True, approval=evidence,
                monitor=q.MONITOR, monitor_every=0, correction="skip propagation term only for empty final mask",
                order=ORDER, partitions=PARTITIONS, commit=q.DP_PIN, trainer=q.TRAIN, extractor=q.MESH,
                batch=BATCH, seed_script=RNG, seed_calls=[22, 0], effective_default_seed=0,
                driver=s.sha(SCRIPT), queue=s.QUEUE, scorer=SCORE, evaluator=s.SCRIPTS, gt=s.TRUTH,
                inputs=q.SCANS, camera_ids=[22, 25, 28], overlap="small_overlap",
                truth={str(n): {name: g.GT[name][-1] for name in g.names(n)} for n in ORDER},
                train=q.train_options("SOURCE", "MODEL"),
                extract={str(n): q.mesh_options(n, "MODEL") for n in ORDER},
                primary_score="author", native_mesh=MESH, recovery="validated stage boundaries only")
    plan_id = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def freeze_plan(write=False):
    need(plan["approval"], "missing approval")
    path = g.safe(root/"plan.json", root)
    if write and not path.exists():
        q.save(path, plan)
    need(s.read(path) == plan, "R175 plan mismatch")


def preflight(session, truth, scans):
    test = regression(monitor, dp/"train.py")
    q.save(session/"regression.json", test)
    print("CPU_REGRESSION_OK", list(test["cases"]), flush=True)
    report = dict(plan=plan_id, inputs={}, truth={}, errors={}, free_bytes=shutil.disk_usage(j).free)
    for n in scans:
        try:
            h = q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n)
            report["inputs"][str(n)] = h
            if truth:
                report["truth"][str(n)] = g.check(j, n)
            print("CHECK", n, h, "truth" if truth else "training", flush=True)
        except Exception as exc:
            report["errors"][str(n)] = repr(exc)
        q.save(session/"preflight.json", report)
    need(not report["errors"], report["errors"])


def gpu_rows(fields):
    result = subprocess.check_output(["nvidia-smi", "-i", smi_id, "--query-gpu="+fields,
                                      "--format=csv,noheader,nounits"], timeout=10, text=True)
    lines = list(csv.reader(result.strip().splitlines(), skipinitialspace=True))
    need(len(lines) == 1, "expected one visible GPU")
    return lines[0]


def telemetry(dest, stop, device):
    """Two-second whole-device samples, not a process or allocator high-water mark."""
    rows, errors = [], []
    with (dest/"gpu.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["unix_s", "uuid", "memory_used_MiB", "util_percent", "power_W"])
        while True:
            try:
                row = gpu_rows("uuid,memory.used,utilization.gpu,power.draw")
                need(row[0] == device, "GPU changed")
                rows.append((float(row[1]), float(row[2])))
                writer.writerow([time.time(), *row])
                f.flush()
            except Exception as exc:
                errors.append([time.time(), repr(exc)])
            if stop.wait(2):
                break
    q.save(dest/"gpu.json", dict(samples=len(rows), errors=errors,
           peak_sampled_device_MiB=max((x[0] for x in rows), default=None),
           mean_util_percent=sum(x[1] for x in rows)/len(rows) if rows else None))


def command(n, wd, phase):
    model = wd/"model"
    prefix = [sys.executable, "-u", "-B"]
    if phase == "train":
        return prefix+[str(monitor_path)]+q.train_options(j/f"data/small_overlap/scan{n}", model)
    return prefix+["render_and_mesh_extract.py"]+q.mesh_options(n, model)


def state_of(n, wd, phase, folder):
    path = g.safe(folder/"status.json", wd)
    if not path.is_file():
        return None
    state = s.read(path)
    entry = state[phase]
    need(state["plan"] == plan_id and state["scan"] == n and state["attempt"] == str(wd)
         and entry["command"] == command(n, wd, phase)
         and entry["log"] == str(folder/(phase+".log")), "stage mismatch")
    return entry


def stage(n, wd, phase, folder, lock, device, session):
    folder.mkdir()
    state = dict(scan=n, plan=plan_id, attempt=str(wd), session=str(session), device=device)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("R173_", "R174_"))}
    if phase == "train":
        need(s.sha(monitor_path) == q.MONITOR and s.sha(dp/"train.py") == q.TRAIN, "training code changed")
        need(not g.safe(wd/"events.jsonl", wd).exists(), "existing monitor log")
        env.update(R173_MODE="D2", R173_LOG=str(wd/"events.jsonl"), R173_EVERY="0")
    else:
        need(s.sha(dp/"render_and_mesh_extract.py") == q.MESH, "extractor changed")
    stop = threading.Event()
    sampler = threading.Thread(target=telemetry, args=(folder, stop, device), daemon=True)
    sampler.start()
    try:
        # The subprocess inherits the same flock. If the manager is killed,
        # the GPU remains locked until the real author process also exits.
        process = SimpleNamespace(Popen=partial(subprocess.Popen, pass_fds=(lock.fileno(),),
                                               stdin=subprocess.DEVNULL), STDOUT=subprocess.STDOUT)
        with patch.object(q, "subprocess", process):
            q.execute(dp, folder, state, phase, command(n, wd, phase), env)
    finally:
        stop.set()
        sampler.join()
    return state_of(n, wd, phase, folder)


def validate_cfg(model, n):
    # The unmodified author extractor later calls eval on cfg_args.
    tree = ast.parse(g.safe(model/"cfg_args", model).read_text(), mode="eval").body
    need(isinstance(tree, ast.Call) and isinstance(tree.func, ast.Name)
         and tree.func.id == "Namespace" and not tree.args and all(k.arg for k in tree.keywords), "cfg_args")
    args = {k.arg: ast.literal_eval(k.value) for k in tree.keywords}
    need(args["model_path"] == str(model) and args["source_path"] == str(j/f"data/small_overlap/scan{n}")
         and args["dataset_name"] == "DTU" and args["sfm_type"] == "mast3r_sfm"
         and args["resolution"] == 2 and args["iterations"] == 10000 and args["opacity_decay"]
         and args["depth_smooth_weight"] == 0.03 and args["depth_propagation_iters"] == 10
         and args["start_checkpoint"] is None, "unexpected training configuration")
    need([x.name for x in g.safe(model/"point_cloud", model).iterdir()] == ["iteration_10000"],
         "unexpected additional field iteration")
    cameras = s.read(g.safe(model/"cameras.json", model))
    need(sorted(int(row["img_name"]) for row in cameras) == [22, 25, 28], "camera set")


def trace(n, wd, train):
    """Validate every step. This includes empty pre-masks, outside the D2 branch."""
    path = g.safe(wd/"events.jsonl", wd)
    file_hash = hashlib.sha256()
    steps = pre_zero = active = single = bad_steps = 0
    skips, bad_by_stage = [], {}
    marker = first = pending = None
    complete = False
    with path.open("rb") as stream:
        for line, b in enumerate(stream):
            file_hash.update(b)
            e = parse(b)
            event, i = e["event"], e["step"]
            need(not complete, "data after completion")
            if line == 0:
                need(event == "launch" and i == 0 and e["mode"] == "D2" and e["train"] == q.TRAIN
                     and e["monitor"] == q.MONITOR and e["command"] == train["command"][3:]
                     and e["pid"] == train["pid"] and e["cwd"] == str(dp) and e["every"] == 0, "launch")
                continue
            if line == 1:
                need(event == "setup" and i == 0 and e["seed"] == 0 and e["model"] == str(wd/"model")
                     and e["args"]["source_path"] == str(j/f"data/small_overlap/scan{n}")
                     and sorted(e["cameras"]) == ["0022", "0025", "0028"], "monitor setup")
                continue
            if event == "bad_initial":
                need(line == 2 and i == 0 and e["bad"], "bad initial flag")
                first = 0
                continue
            if event == "complete":
                need(steps == i == 10000 and marker is pending is None and e["first_nonfinite"] == first,
                     "inconsistent completion")
                complete = True
                continue
            need(i == steps+1 and i <= 10000, ("step continuity", i))
            if event == "first_nonfinite":
                need(first is pending is None and e["bad"], "unexpected fault")
                pending = e
                continue
            if event == "empty_final":
                need(marker is None, "duplicate empty marker")
                marker = e
                continue
            need(event == "step" and e["view"] in ("0022", "0025", "0028"), ("unexpected event", event))
            z, cnt = e["metrics"], e["counts"]
            need("loss" in z and GUIDED in z, ("missing terms", i))
            bad = {k: v for k, v in z.items() if not math.isfinite(float(v))}
            need(len(bad) == len(e["bad"]) and set(bad) == set(e["bad"]), ("bad flags", i))
            if bad:
                bad_steps += 1
                for k in bad:
                    bad_by_stage.setdefault(k.split(".")[0], i)
                if first is None:
                    need(pending and pending["bad"] == bad and pending["metrics"] == z
                         and pending["counts"] == cnt and pending["view"] == e["view"], "fault witness")
                    first, pending = i, None
            need(pending is None, "spurious fault marker")
            pre = z.get("pre")
            if pre is not None:
                need(i > 4000 and pre >= 0 and int(pre) == pre, ("pre-mask", i))
                pre_zero += int(pre == 0)
            if pre:
                active += 1
                need(len(cnt) == 10 and all(type(c) is int and c >= 0 for c in cnt)
                     and cnt[-1] == z["denom"] and "numer" in z, ("propagation counts", i))
                single += int(cnt[-1] == 1)
            else:
                need(cnt == [] and "denom" not in z and "numer" not in z and z[GUIDED] == 0,
                     ("pre-mask handling", i))
            empty = z.get("denom") == 0
            need(e["skipped"] is empty and empty == (marker is not None), ("incorrect skip", i))
            if empty:
                need(z[GUIDED] == 0 and marker["pre"] == pre
                     and all(marker[k] == e[k] for k in ("counts", "skipped", "view", "near")),
                     ("empty witness", i))
                skips.append(i)
                marker = None
            steps += 1
    need(complete, "missing terminal event")
    return dict(steps=steps, active=active, pre_zero=pre_zero, inactive=steps-active-pre_zero,
                singletons=single, empty=len(skips), skips=len(skips), skip_steps=skips,
                finite=first is None, first=first, bad_steps=bad_steps, first_by_stage=bad_by_stage,
                events_sha256=file_hash.hexdigest())


def disk_check(session, n, args):
    used = 0
    for item in root.rglob("*"):
        need(not item.is_symlink(), "symlink in guarded tree")
        if item.is_file():
            used += item.stat().st_size
    free = shutil.disk_usage(j).free
    allowance = args.per_scene_mib << 20
    q.save(session/f"disk-{n}.json", dict(used=used, free=free, allowance=allowance,
                                          budget=args.budget_gib << 30, floor=args.reserve_gib << 30))
    need(free >= (args.reserve_gib << 30) + allowance and used + allowance <= (args.budget_gib << 30),
         "disk threshold reached, no files removed")


def trained(n, wd, train):
    model = g.safe(wd/"model", wd)
    need(train["rc"] == 0 and train["command"] == command(n, wd, "train"), "training incomplete")
    validate_cfg(model, n)
    files = ["cfg_args", "input.ply", "cameras.json", "app_model/iteration_10000/app.pth"]
    hashes = {k: s.sha(g.safe(model/k, model)) for k in files}
    need(hashes["input.ply"] == s.sha(g.safe(j/f"data/small_overlap/scan{n}/mast3r/points.ply", j)),
         "initial cloud differs from verified MASt3R input")
    receipt = g.safe(wd/"trained.json", wd)
    field = g.safe(model/FIELD, model)
    if receipt.is_file():
        saved = s.read(receipt)
        need(saved["hashes"] == hashes and saved["plan"] == plan_id and saved["train"] == train
             and saved["field"]["path"] == str(field) and s.sha(field) == saved["field"]["sha256"],
             "sealed training outputs changed")
        need(saved["trace"]["events_sha256"] == s.sha(g.safe(wd/"events.jsonl", wd)) and
             saved["train_log"] == s.sha(g.safe(Path(train["log"]), wd)), "training evidence changed")
        return saved["field"], saved["trace"]
    info = q.ply_status(field)
    need(info["vertices"] > 0, "empty field")
    hist = trace(n, wd, train)
    q.save(receipt, dict(plan=plan_id, hashes=hashes, field=info, train=train, trace=hist,
                         train_log=s.sha(g.safe(Path(train["log"]), wd))))
    return info, hist


def validate(n):
    parent = g.safe(root/f"scan{n}", root)
    receipt = g.safe(parent/"complete.json", parent)
    state = s.read(receipt)
    wd = g.safe(Path(state["attempt"]), parent)
    need(wd.parent == parent and re.fullmatch(r"attempt-\d+", wd.name) and
         s.read(g.safe(wd/"complete.json", wd)) == state and state["label"] == LABEL and
         state["guarded"] is True and state["reviewed_sha"] == plan["approval"]["reviewed_sha"] and
         s.read(g.safe(wd/"status.json", wd)) == state and state["plan"] == plan_id and
         state["round"] == 175 and state["mode"] == "D2" and state["scan"] == n and
         state["monitor"] == q.MONITOR and state["queue"] == s.QUEUE and state["commit"] == q.DP_PIN and
         state["source"] == q.SCANS[str(n)] and state["status"] == "exported_unscored", "R175 receipt")
    for key in ("train", "extract"):
        folder = g.safe(Path(state[key]["log"]), wd).parent
        need(folder.parent == wd and state[key]["rc"] == 0 and state_of(n, wd, key, folder) == state[key]
             and s.sha(folder/(key+".log")) == state["logs"][key], key)
    need(g.safe(wd/"trained.json", wd).is_file() and
         trained(n, wd, state["train"]) == (state["field"], state["trace"]) and
         state["events_sha256"] == state["trace"]["events_sha256"],
         "training receipt")
    mesh = g.safe(wd/"model"/MESH, wd)
    need(str(mesh) == state["mesh"]["path"] and s.sha(mesh) == state["mesh"]["sha256"]
         and state["mesh"]["bad"] == 0 and state["mesh"]["faces"] > 0, "native mesh")
    return state


def gpu_record(entry):
    folder = Path(entry["log"]).parent
    summary, table = g.safe(folder/"gpu.json", root), g.safe(folder/"gpu.csv", root)
    return dict(samples=s.read(summary) if summary.exists() else None,
                csv=str(table), sha256=s.sha(table) if table.exists() else None)


def run_one(n, lock, device, session, args):
    retry_failed = args.retry_failed
    parent = g.safe(root/f"scan{n}", root)
    parent.mkdir(exist_ok=True)
    q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n)
    done = g.safe(parent/"complete.json", parent)
    if done.is_file():
        result = validate(n)
        print("CACHED_R175", n, result["attempt"], flush=True)
        return result
    disk_check(session, n, args)
    history = sorted(parent.glob("attempt-*"))
    wd = g.safe(history[-1], parent) if history else None
    train = None
    if wd:
        need(not any(f.is_symlink() for f in wd.rglob("*")), "symlink in previous run")
        train = state_of(n, wd, "train", wd/"train")
        if train and train.get("rc", 0) > 0:
            need(retry_failed, f"explicit train failure retained at {wd}")
    if train is None or train.get("rc") != 0:
        prior = str(wd) if wd else None
        wd = g.safe(parent/f"attempt-{time.time_ns()}", parent)
        wd.mkdir()
        q.save(wd/"start.json", dict(plan=plan_id, scan=n, time=time.time(),
               prior=prior, retry_failed=retry_failed, source=q.SCANS[str(n)], command=command(n, wd, "train")))
        train = stage(n, wd, "train", wd/"train", lock, device, session)
    field, hist = trained(n, wd, train)
    print("TRAINED_GUARDED", n, "active", hist["active"], "skips", hist["skips"],
          "first_bad", hist["first"], "bad_field", field["bad"], flush=True)
    exports = sorted(wd.glob("extract-*"))
    extract = state_of(n, wd, "extract", exports[-1]) if exports else None
    if extract is None or extract.get("rc") != 0:
        if extract and extract.get("rc", 0) > 0:
            need(retry_failed, f"explicit extraction failure retained at {wd}")
        # Preserve partial extraction products before the author writes the
        # same filenames. The source, trained model and logs stay in place.
        old = g.safe(wd/"model/train", wd)
        if old.exists():
            old.rename(g.safe(wd/f"partial-mesh-{time.time_ns()}", wd))
        extract = stage(n, wd, "extract", wd/f"extract-{time.time_ns()}", lock, device, session)
    mesh = q.ply_status(g.safe(wd/"model"/MESH, wd))
    need(mesh["faces"] and mesh["bad"] == 0, "unusable author mesh")
    state = dict(round=175, plan=plan_id, mode="D2", label=LABEL, guarded=True, scan=n,
                 source=q.SCANS[str(n)], commit=q.DP_PIN, reviewed_sha=plan["approval"]["reviewed_sha"],
                 monitor=q.MONITOR, trace=hist, events_sha256=hist["events_sha256"], queue=s.QUEUE, attempt=str(wd), train=train, extract=extract,
                 field=field, mesh=mesh, status="exported_unscored", start=train["start"], end=extract["end"],
                 gpu=dict(train=gpu_record(train), extract=gpu_record(extract)),
                 logs={key: s.sha(g.safe(Path(st["log"]), wd)) for key, st in (("train", train), ("extract", extract))})
    need(trained(n, wd, train) == (field, hist), "field changed during extraction")
    for file in (wd/"status.json", wd/"complete.json", done):
        if g.safe(file, parent).exists():
            need(s.read(file) == state, "conflicting export")
        else:
            q.save(file, state)
    print("EXPORTED_R175", n, "field_bad", field["bad"], "faces", mesh["faces"], done, flush=True)
    return state


def score_request(n, protocol):
    state = validate(n)
    need(q.verify_data(g.safe(j/f"data/small_overlap/scan{n}", j), n) == state["source"], "input changed")
    return dict(scan=n, mode="D2", label=LABEL, protocol=protocol, seed=None if protocol == "author" else 23,
                complete=str(root/f"scan{n}/complete.json"), mesh_sha=state["mesh"]["sha256"],
                events_sha256=state["events_sha256"], monitor=q.MONITOR, guarded=True,
                source=state["source"], field=state["field"], mesh=state["mesh"],
                receipt=s.sha(root/f"scan{n}/complete.json"), plan=plan_id, truth=g.check(j, n),
                commit=q.DP_PIN, scripts=s.SCRIPTS, queue=s.QUEUE, gt_script=s.TRUTH,
                score_script=SCORE, adapter=s.sha(SCRIPT), density_mm=0.2, truncation_mm=20,
                patch_mm=60, mask_cull=False, workers=2, threads=1, gpu=False)


def score_one(n, protocol, worker=None):
    import fcntl
    req = score_request(n, protocol)
    with patch.object(s, "inputs", lambda *unused: req), patch.object(s, "SCRIPT", SCRIPT):
        if worker:
            wd = g.safe(worker, j/f"out/scores/{LABEL}/{protocol}/scan{n}")
            need(wd.parent == j/f"out/scores/{LABEL}/{protocol}/scan{n}" and
                 re.fullmatch(r"attempt-\d+", wd.name), "score worker directory")
            return s.measure(j, dp, g, q, wd, n, LABEL, protocol)
        with g.safe(j/"logs/dtu-score.lock", j).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            s.score(j, dp, g, q, n, LABEL, protocol)


def submit_score(n, session, protocol):
    cmd = [sys.executable, "-Bu", str(SCRIPT), "score", "--scans", str(n), "--protocol", protocol]
    log = session/f"score-{n}.log"
    with log.open("xb") as f:
        proc = subprocess.Popen(cmd, cwd=dp, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                env=dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"))
    q.save(session/f"score-{n}.json", dict(pid=proc.pid, command=cmd, log=str(log), start=time.time()))
    return proc


def run(session, args):
    global smi_id
    import fcntl
    smi_id = os.environ["CUDA_VISIBLE_DEVICES"]
    need(smi_id == str(JOBS.index(j.name)) or re.fullmatch("GPU-[0-9a-fA-F-]{36}", smi_id),
         ("select one matching device", j.name, smi_id))
    jobs, errors = {}, []
    status = dict(session=str(session), plan=plan_id, start=time.time(), pid=os.getpid(),
                  argv=sys.argv, requested=args.scans, protocol=args.protocol, label=LABEL,
                  exported=[], scored=[], errors=errors, device=smi_id)
    q.save(session/"run.json", status)
    with g.safe(j/"logs/r173.lock", j).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        preflight(session, args.protocol != "none", args.scans)
        freeze_plan(write=True)
        gpu = gpu_rows("uuid,name,memory.total,driver_version")
        need(not smi_id.startswith("GPU-") or gpu[0] == smi_id, "queried GPU does not match CUDA")
        status.update(gpu=gpu, python=sys.version, torch=importlib.metadata.version("torch"),
                      run_env=s.sha(g.safe(j/"run.env", j)))
        q.save(session/"run.json", status)
        for n in args.scans:
            try:
                run_one(n, lock, gpu[0], session, args)
                status["exported"].append(n)
                if args.protocol != "none":
                    jobs[n] = submit_score(n, session, args.protocol)
            except Exception as ex:
                errors.append([n, repr(ex)])
                traceback.print_exc()
            q.save(session/"run.json", status)
    for n, proc in jobs.items():
        rc = proc.wait()
        path = session/f"score-{n}.json"
        q.save(path, dict(s.read(path), rc=rc, observed_end=time.time()))
        if rc:
            errors.append([n, "score", rc])
        else:
            status["scored"].append(n)
        q.save(session/"run.json", status)
    status.update(end=time.time(), rc=int(bool(errors)))
    q.save(session/"run.json", status)
    print(LABEL, len(status["exported"]), "exports", len(status["scored"]), "scored scenes", args.protocol,
          "failures", errors, session, flush=True)
    return status["rc"]


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=("verify", "run", "score", LABEL))
    p.add_argument("scene", type=int, nargs="?", help=argparse.SUPPRESS)
    p.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    p.add_argument("--scans", type=int, nargs="+")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--reviewed-sha", type=pin)
    p.add_argument("--inputs-only", action="store_true", help="verify without GT")
    p.add_argument("--protocol", choices=("none", "author", "fixed23", "both"), default="both")
    p.add_argument("--retry-failed", action="store_true", help="retain and retry diagnosed failures")
    p.add_argument("--budget-gib", type=int, default=12, help="admission budget per guarded root")
    p.add_argument("--reserve-gib", type=int, default=4, help="keep at least this much free at admission")
    p.add_argument("--per-scene-mib", type=int, default=1024, help="allowance before each uncached scan")
    a = p.parse_args(argv)
    need((a.action == LABEL) == bool(a.worker) == (a.scene is not None), "worker context")
    need(a.action == "run" or not a.retry_failed, "invalid retry")
    need(a.action == "verify" or not a.inputs_only, "use run --protocol none to skip GT and scores")
    need(a.budget_gib > 0 and a.reserve_gib >= 4 and a.per_scene_mib >= 512, "disk thresholds")
    need(bool(a.manifest) == bool(a.reviewed_sha), "provide both manifest and reviewed SHA")
    need(a.action != "run" or a.manifest, "D2 needs approved forkreport")
    need(a.action not in ("score", LABEL) or (not a.manifest and a.protocol != "none"), "score arguments")
    if a.worker:
        need(a.protocol in ("author", "fixed23") and not a.scans, "worker arguments")
        a.scans = [a.scene]
    if a.action == "verify" and a.scans is None:
        a.scans = ORDER[:]
    need(a.scans and set(a.scans) <= set(ORDER) and len(set(a.scans)) == len(a.scans), "specify --scans")
    return a


def main():
    args = arguments()
    configure(args)
    if args.action in ("score", LABEL):
        freeze_plan()
        if args.worker:
            score_one(args.scene, args.protocol, args.worker)
            return 0
        failures = []
        for n in args.scans:
            for protocol in (("author", "fixed23") if args.protocol == "both" else (args.protocol,)):
                try:
                    score_one(n, protocol)
                except Exception:
                    traceback.print_exc()
                    failures.append([n, protocol])
        if failures:
            raise SystemExit(f"failed scores {failures}")
        return 0
    session = g.safe(root/f"{args.action}-{time.time_ns()}", root)
    session.mkdir()
    print(LABEL, args.action, plan_id, session, flush=True)
    rc = 1
    try:
        q.save(session/"candidate.json", plan)
        if args.action == "verify":
            preflight(session, not args.inputs_only, args.scans)
            if plan["approval"] and (root/"plan.json").exists():
                freeze_plan()
            print("VERIFIED_GUARDED", args.scans, "reviewed" if plan["approval"] else "readiness_only",
                  "inputs_only" if args.inputs_only else "with_truth", flush=True)
            rc = 0
        else:
            rc = run(session, args)
        return rc
    finally:
        q.save(session/"exit.json", dict(pid=os.getpid(), time=time.time(), rc=rc))


if __name__ == "__main__":
    raise SystemExit(main())

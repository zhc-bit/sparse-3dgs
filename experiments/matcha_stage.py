"""Run one official MAtCha stage, preserving commands, real exit status and artifact hashes."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import shlex
import subprocess
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from e1.io import read_json, sha, write_json


OFFICIAL_SHA = "b119fd96e484fc81eb40623c1ea92ad3dbd3c21e"
SCRIPTS = dict(sfm="run_sfm", align="align_charts", refine="refine_free_gaussians", mesh="extract_tetra_mesh")
WEIGHTS = dict(
    MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric="e28f91b488554653e2b46ddae9c78c1143e0bcb2e27d3e26cdb0b717f1568eb2",
    depth_anything_v2_vitl="a7ea19fa0ed99244e67b624c72b8580b7e9553043245905be58796a608eb9345")
MAST3R = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"


def artifact_paths(stage, output):
    paths = {
        "sfm": ["cameras.json", "sparse/0/cameras.bin", "sparse/0/images.bin", "sparse/0/points3D.bin",
                "points.ply", *(f"pointmaps/{v:06d}.json" for v in (22,25,28)),
                *(f"images/{v:06d}.png" for v in (22,25,28))],
        "align": ["charts_data.npz"],
        "refine": ["point_cloud/iteration_7000/point_cloud.ply"],
        "mesh": ["tetra_mesh_binary_search_7.ply"]}
    files = [output / name for name in paths[stage]]
    if any(not p.is_file() or not p.stat().st_size for p in files):
        raise RuntimeError("Official stage did not produce all expected nonempty artifacts")
    return {p.relative_to(output).as_posix(): sha(p) for p in files}


def shared_training_code(repo, cwd, initial_count):
    """Use the sampling branch already present in the fixed upstream trainer."""
    source = repo / "2d-gaussian-splatting"
    overlay = cwd / source.name
    overlay.mkdir()
    original = source / "train_with_charts.py"
    contents = original.read_text(encoding="utf-8")
    literal = "        n_max_gaussians = -1\n"
    if contents.count(literal) != 1:
        raise ValueError("Pinned upstream Gaussian budget assignment has changed")
    replacement = (f"        n_max_gaussians = {initial_count}\n"
                   "        if len(gaussian_params['means']) < n_max_gaussians:\n"
                   "            raise ValueError('Insufficient valid Gaussians for frozen initial budget')\n")
    target = overlay / original.name
    target.write_text(contents.replace(literal, replacement), encoding="utf-8")
    for p in source.iterdir():
        if p.name != original.name:
            (overlay / p.name).symlink_to(p, target_is_directory=p.is_dir())
    return sha(target)


def run(args):
    root = args.root.resolve(strict=True)
    repo = args.repo.resolve(strict=True)
    scene = args.scene.resolve(strict=True)
    output = args.out.resolve()
    for path in (repo, scene, output, args.model.resolve() if args.model else scene):
        if root not in path.parents:
            raise ValueError(f"Path outside task root: {path}")
        if any(char.isspace() for char in str(path)):
            raise ValueError("Official scripts join command arguments with whitespace")
    if subprocess.check_output(["git","rev-parse","HEAD"], cwd=repo, text=True).strip() != OFFICIAL_SHA:
        raise ValueError("Require the pinned official MAtCha source")
    if subprocess.check_output(["git","status","--porcelain","--untracked-files=no"], cwd=repo, text=True).strip():
        raise ValueError("Tracked MAtCha source files differ from the pinned commit")
    stage = args.stage
    if args.initial_count is not None and (stage != "refine" or args.initial_count < 1):
        raise ValueError("--initial-count requires refine and a positive frozen count")
    output.mkdir(parents=True, exist_ok=True)
    meta = output / ("round2-" + stage + ".json")
    events = output / ("round2-" + stage + ".jsonl")
    def event(action, **fields):
        entry = dict(time=datetime.now(timezone.utc).isoformat(), stage=stage, action=action, **fields)
        with events.open("a", encoding="utf-8") as f:
            print(json.dumps(entry), file=f, flush=True)

    cmd = [str(repo / "scripts" / (SCRIPTS[stage] + ".py"))]
    fingerprint = dict(official=OFFICIAL_SHA, adapter=sha(__file__), stage=stage, scene=str(scene),
                       initial_count=args.initial_count,
                       model=str(args.model.resolve()) if args.model else None)
    if stage == "sfm":
        fingerprint["manifest"] = sha(scene / "input.json")
        base = repo / "mast3r/checkpoints"
        if sha(base / (MAST3R + ".pth")) != WEIGHTS[MAST3R]:
            raise ValueError("MASt3R model hash mismatch")
        retr = "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric_retrieval_"
        fingerprint["retriever"] = {n: sha(base / (retr+n)) for n in ("trainingfree.pth","codebook.pkl")}
        cmd += ["--source_path",str(scene),"--output_path",str(output),"--config","posed"]
    elif stage == "align":
        if output != scene:
            raise ValueError("Save native charts next to their native SfM data")
        fingerprint["sfm"] = sha(scene / "round2-sfm.json")
        file = repo / "Depth-Anything-V2/checkpoints/depth_anything_v2_vitl.pth"
        if sha(file) != WEIGHTS["depth_anything_v2_vitl"]:
            raise ValueError("Depth Anything V2 Large hash mismatch")
        cmd += ["--source_path",str(scene),"--mast3r_scene",str(scene),"--output_path",str(output)]
    elif stage == "refine":
        fingerprint["charts"] = sha(scene / "charts_data.npz")
        fingerprint["cameras"] = sha(scene / "cameras.json")
        cmd += ["--mast3r_scene",str(scene),"--output_path",str(output)]
    else:
        if not args.model:
            raise ValueError("mesh requires --model")
        model = args.model.resolve(strict=True)
        fingerprint["cloud"] = sha(model / "point_cloud/iteration_7000/point_cloud.ply")
        fingerprint["cameras"] = sha(scene / "cameras.json")
        cmd += ["--mast3r_scene",str(scene),"--model_path",str(model),"--output_path",str(output),"--interpolate_views"]
    pending = output / ("round2-" + stage + "-input.json")
    if pending.exists() and read_json(pending) != fingerprint:
        raise ValueError("Incomplete stage uses different inputs. Use a new run directory.")
    if meta.exists():
        note = read_json(meta)
        if note.get("fingerprint") == fingerprint and note.get("artifacts") == artifact_paths(stage, output):
            print("Verified completed", stage, output, flush=True)
            return
        raise ValueError("Existing stage completion differs. Use a new run directory.")
    write_json(pending, fingerprint)

    # Official SfM uses ./tmp and deletes it. Give each stage an isolated working directory.
    cwd = Path(mkdtemp(prefix="official-" + stage + "-", dir=output))
    for name in ("scripts","configs","mast3r","Depth-Anything-V2","matcha","2d-gaussian-splatting"):
        if name == "2d-gaussian-splatting" and args.initial_count is not None:
            digest = shared_training_code(repo, cwd, args.initial_count)
            event("trainer", initial_count=args.initial_count, sha256=digest)
            continue
        (cwd / name).symlink_to(repo / name, target_is_directory=True)
    event("started", command=cmd, fingerprint=fingerprint, cwd=str(cwd))
    initial_cwd = Path.cwd()
    def invoke(command):
        argv = shlex.split(command)
        if argv[0] != "python":
            raise RuntimeError("Unexpected official subcommand: " + argv[0])
        argv[0] = sys.executable
        if stage == "refine":
            argv.extend(["--checkpoint_iterations", *map(str, range(1000,7000,1000))])
            if args.resume_from is not None:
                ckpt = output / f"chkpnt{args.resume_from}.pth"
                if not ckpt.is_file():
                    raise ValueError("No checkpoint at requested iteration")
                event("resume", iteration=args.resume_from, sha256=sha(ckpt),
                      scope="official optimizer state; random camera scheduling restarts")
                argv.extend(["--start_checkpoint",str(ckpt)])
        event("subprocess", argv=argv)
        subprocess.run(argv, check=True)
        return 0
    try:
        os.chdir(cwd)
        # The official wrapper uses os.system() and discards its exit status.
        with patch.object(sys, "argv", cmd), patch.object(os, "system", invoke):
            runpy.run_path(cmd[0], run_name="__main__")
        artifacts = artifact_paths(stage, output)
        write_json(meta, dict(fingerprint=fingerprint, artifacts=artifacts))
        event("complete", artifacts=artifacts)
    except BaseException as exc:
        event("failed", error=str(exc))
        raise
    finally:
        os.chdir(initial_cwd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=tuple(SCRIPTS))
    for name in ("root","repo","scene","out"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--model", type=Path)
    p.add_argument("--initial-count", type=int, help="Initial Gaussian count for the shared comparison")
    p.add_argument("--resume-from", type=int, choices=range(1000,7000,1000))
    args = p.parse_args()
    if args.resume_from and args.stage != "refine":
        p.error("--resume-from applies only to refine")
    # One writer per native scene/stage or shared group on the Linux cluster.
    import fcntl
    out, root = args.out.resolve(), args.root.resolve(strict=True)
    if root not in out.parents:
        p.error("output must be below root")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ("round2-" + args.stage + ".lock")).open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

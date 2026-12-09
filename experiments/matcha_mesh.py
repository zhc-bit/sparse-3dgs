"""Freeze/export official chart geometry and score metre meshes in the DTU scan frame."""
import argparse
import inspect
import multiprocessing
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import NamedTemporaryFile
from unittest.mock import patch
import zipfile

import numpy as np

from e1.io import read_json, sha, write_json
from experiments.dtu import RangeReader, fetch_truth, hashes


SERVER = "https://roboimagedata2.compute.dtu.dk/data/MVS/"
EVALUATOR = "927f7dd95eb8a61db65f910c8a8f7d577e599ad92f35139fd1d4cd75186e59ba"


def fetch(directory, scans):
    for name in ("SampleSet.zip", "Points.zip"):
        paths = ([f"ObsMask/{file}{i}{suffix}.mat" for i in scans
                  for file, suffix in (("ObsMask","_10"), ("Plane",""))] if name == "SampleSet.zip"
                 else [f"Points/stl/stl{i:03d}_total.ply" for i in scans])
        cached = set()
        for member in paths:
            path = directory / member
            meta = path.with_suffix(path.suffix + ".json")
            if path.is_file() and meta.is_file() and read_json(meta)["sha256"] == sha(path):
                cached.add(member)
        if len(cached) == len(paths):
            continue
        with RangeReader(SERVER + name) as stream, zipfile.ZipFile(stream) as archive:
            for member in (s for s in paths if s not in cached):
                tail = "/" + member
                choices = [x for x in archive.infolist() if ("/" + x.filename.replace(chr(92),"/")).endswith(tail)]
                if len(choices) != 1:
                    raise ValueError(f"Expected one official member {member}, found {len(choices)}")
                entry = choices[0]
                out = directory / member
                out.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=out.parent, prefix=out.name+".part-", delete=False) as f:
                    tmp = Path(f.name)
                    with archive.open(entry) as src:
                        shutil.copyfileobj(src, f, 4 << 20)
                digest, crc = hashes(tmp)
                if crc != entry.CRC or tmp.stat().st_size != entry.file_size:
                    raise ValueError(f"Archive member failed integrity check: {member}")
                tmp.replace(out)
                write_json(out.with_suffix(out.suffix+".json"),
                           dict(url=SERVER+name, member=entry.filename, sha256=digest, bytes=entry.file_size, crc32=crc))
                print("Verified", out, digest, flush=True)


def export_chart(repo, scene, out):
    import torch
    import trimesh

    sys.path.insert(0, str(repo.resolve()))
    sys.path.insert(0, str((repo / "2d-gaussian-splatting").resolve()))
    from matcha.dm_scene import charts

    out.parent.mkdir(parents=True, exist_ok=True)
    data = charts.load_charts_data(str(scene / "charts_data.npz"))
    # Capture the mesh produced by the upstream confidence and aspect-ratio filters.
    # Vertex colour is unused in the geometry evaluation.
    def take_mesh(**kwargs):
        return kwargs["mesh"]
    with torch.no_grad(), patch.object(charts, "get_gaussian_surfel_parameters_from_mesh", take_mesh):
        m = charts.get_gaussian_parameters_from_charts_data(
            data, torch.zeros_like(data["pts"]), conf_th=-1., ratio_th=5.)
    verts, faces = m.verts_packed().cpu().numpy(), m.faces_packed().cpu().numpy()
    if not len(faces) or not np.isfinite(verts).all():
        raise ValueError("Empty or invalid official chart mesh")
    tmp = out.with_suffix(".partial.ply")
    trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(tmp)
    tmp.replace(out)
    write_json(out.with_suffix(".json"), dict(charts=sha(scene / "charts_data.npz"), mesh=sha(out),
               unit="metres", vertices=len(verts), faces=len(faces), aspect_ratio_limit=5.,
               confidence_min=-1., chart_code=sha(inspect.getfile(charts.get_gaussian_parameters_from_charts_data))))


def evaluate(mesh, directory, script, scan, out, workers, *, seed=23):
    import open3d as o3d

    if sha(script) != EVALUATOR:
        raise ValueError("Require the pinned jzhangbs/DTUeval-python 45b4fec eval.py")
    files = [directory / "ObsMask" / f"ObsMask{scan}_10.mat", directory / "ObsMask" / f"Plane{scan}.mat",
             directory / "Points/stl" / f"stl{scan:03d}_total.ply"]
    inputs = dict(mesh=sha(mesh), truth={f.name:sha(f) for f in files}, evaluator=EVALUATOR,
                  scan=scan, seed=seed, metres_to_mm=1000., density_mm=.2, patch_mm=60., truncation_mm=20.)
    out.mkdir(parents=True, exist_ok=True)
    done = out / "metrics.json"
    if done.is_file():
        if read_json(done)["inputs"] != inputs:
            raise ValueError("Scoring inputs changed; use a new output directory")
        return read_json(done)
    geom = o3d.io.read_triangle_mesh(str(mesh))
    verts = np.asarray(geom.vertices)
    if not len(geom.triangles) or not np.isfinite(verts).all():
        raise ValueError("Expected a nonempty finite triangle mesh in DTU world metres")
    geom.scale(1000., center=(0.,0.,0.))
    path = out / "mesh-in-dtu-mm.ply"
    if not o3d.io.write_triangle_mesh(str(path), geom):
        raise OSError(f"Could not write metric mesh: {path}")
    rng = np.random.default_rng
    shuffle_seed = seed
    pool = multiprocessing.Pool
    # Keep the equations and mesh sampler of the pinned implementation.
    params = [str(script), "--data",str(path),"--scan",str(scan),"--mode","mesh",
              "--dataset_dir",str(directory),"--vis_out_dir",str(out)]
    with patch.object(sys, "argv", params), patch.object(np.random, "default_rng", lambda seed=None: rng(shuffle_seed if seed is None else seed)), patch.object(multiprocessing,"Pool", lambda: pool(processes=workers)):
        z = runpy.run_path(str(script), run_name="__main__")
    d2s, s2d = float(z["mean_d2s"]), float(z["mean_s2d"])
    if not np.isfinite([d2s,s2d]).all():
        raise ValueError("No valid distances for one DTU metric")
    result = dict(inputs=inputs, accuracy_mm=d2s, completeness_mm=s2d, chamfer_mm=(d2s+s2d)/2,
                  surface_samples_down=int(len(z["data_down"])), prediction_points_in_mask=int(len(z["dist_d2s"])),
                  prediction_points_retained=int((z["dist_d2s"] < 20).sum()),
                  scan_points_above_plane=int(len(z["dist_s2d"])), scan_points_retained=int((z["dist_s2d"] < 20).sum()))
    write_json(done, result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="action", required=True)
    f = s.add_parser("fetch")
    f.add_argument("--dataset",type=Path,required=True)
    f.add_argument("--scans",type=int,nargs="+",required=True)
    f=s.add_parser("pfm")
    f.add_argument("--root",type=Path,required=True)
    f.add_argument("--scan",type=int,required=True)
    e = s.add_parser("chart")
    for name in ("repo","scene","out"):
        e.add_argument("--"+name,type=Path,required=True)
    e = s.add_parser("score")
    for name in ("mesh","dataset","eval-script","out"):
        e.add_argument("--"+name,type=Path,required=True)
    e.add_argument("--scan",type=int,required=True)
    e.add_argument("--workers",type=int,default=4)
    a = p.parse_args()
    if a.action == "fetch":
        fetch(a.dataset, a.scans)
    elif a.action == "pfm":
        fetch_truth(a.root,[a.scan],"depth")
    elif a.action == "chart":
        export_chart(a.repo, a.scene, a.out)
    else:
        if a.workers <= 0:
            p.error("workers must be positive")
        print(evaluate(a.mesh,a.dataset,a.eval_script,a.scan,a.out,a.workers),flush=True)


if __name__ == "__main__":
    main()

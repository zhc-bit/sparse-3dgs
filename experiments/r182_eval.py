"""Sealed ten-view Pile, MAtCha and FatesGS meshes under one protocol on four T&T scenes."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time
import numpy as np
import r182_truth as T
import r182_gof as G
import r182_data as D
from r182_truth import need, save, sha

GT_DIRECTORY = "8b2dc4e942e9a4bed70667bfc9f51738ebb5c328186d0bd0be87a61e81e0ae24"
CONTRACTS = {
    "R182": ("Pile", "Pile/surface_world.ply"),
    "R182-MAtCha": ("MAtCha", "mesh/tetra_mesh_binary_search_7.ply"),
    "R182-FatesGS": ("FatesGS", "mesh/surface_world.ply"),
}


def plans(host, scene):
    n = 131072
    entries = G.directory(G.pull("https://" + host + T.BASE, T.SIZE, T.SIZE-n, n), T.SIZE, GT_DIRECTORY)
    def get(k):
        return entries[scene + "/" + scene + k]
    members = {}
    for suffix in (".json", ".ply", "_COLMAP_SfM.log", "_mapping_reference.txt", "_trans.txt"):
        z = get(suffix)
        members[scene+suffix] = (z.header_offset, z.compress_size, z.file_size, z.CRC)
    start = get("_COLMAP_SfM.log").header_offset
    end = get("_trans.txt")
    meta = (start, end.header_offset + 30 + len(end.filename) + end.compress_size - 1)
    laser = (get(".json").header_offset, get("_COLMAP.ply").header_offset-1)
    if scene == "Truck":
        need(members == T.ZIP and laser == T.PLY, "different Truck archive")
        meta = T.TAIL
    return members, meta, laser


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("attempt", type=Path)
    ap.add_argument("--sha256", required=True, help="complete.json digest from driver")
    ap.add_argument("--host", choices=["hf-mirror.com", "huggingface.co"], default="hf-mirror.com")
    ap.add_argument("--align-only", action="store_true")
    a = ap.parse_args()
    r, d = Path(os.environ["R"]), a.attempt
    key, scene = d.parent.parent.name, d.parent.name
    need(r.resolve() == r and any(k in r.parents for k in G.ROOTS) and d.resolve() == d and
         key in CONTRACTS and scene in D.COUNTS and d.parent == r/"out"/key/scene and
         d.name.startswith("attempt-"), "unapproved path")
    method, rel = CONTRACTS[key]
    mesh, complete, inputs = d/rel, d/"complete.json", d/"inputs.json"
    for p in (mesh, complete, inputs):
        need(p.resolve() == p and p.is_file(), "unsafe file " + str(p))
    need(sha(complete) == a.sha256, "wrong completion digest")
    done = json.loads(complete.read_bytes())
    world, config = done["world"], done["config"]
    need(config["scene"] == scene and config["N"] == world["sources"] == 10 and
         sha(inputs) == done["files"]["inputs.json"] and
         sha(mesh) == world["sha"] == done["files"][rel], "changed seal or incorrect scene")
    receipt = json.loads(inputs.read_bytes())
    inp = Path(receipt["input"])
    need(inp in (r/"tnt"/scene/"input.json", r/"gof/tnt"/scene/"input.json") and
         inp.resolve() == inp and sha(inp) == receipt["input_sha256"], "changed input")
    data = json.loads(inp.read_bytes())
    photos = data["photos"]
    need(data["scene"] == scene and len(photos) == len(receipt["cameras"]) == 10,
         "not exactly ten photos")
    for p, q in zip(photos, receipt["cameras"]):
        need(p["name"] == q["name"] and p["sha256"] == q["sha256"] and
             np.array_equal(p["E"], q["original_w2c"]), "pose drift")
    base = r/"eval/R182"/scene
    out = base/method/d.name/f"eval-{time.time_ns()}"
    need(out.resolve() == out, "unsafe destination")
    out.mkdir(parents=True)
    print("R182_EVAL", out, flush=True)
    code = {Path(p).name:sha(Path(p)) for p in (__file__, T.__file__, D.__file__, G.__file__)}
    save(out/"seal.json", dict(method=method, scene=scene, complete_sha256=a.sha256, mesh_sha256=world["sha"],
         attempt=str(d), input_sha256=receipt["input_sha256"], code=code, source=T.BASE,
         directory_sha256=GT_DIRECTORY, host=a.host))
    lock = base/"ranges.lock"
    need(not lock.is_symlink(), "unsafe lock")
    with lock.open("a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        members, meta, laser = plans(a.host, scene)
        T.extract(base, "tail.range", meta, a.host, scene, members)
        status = T.alignment(base, photos, scene, D.COUNTS[scene])
        status["metadata_sha256"] = sha(base/"tail.range")
        if method == "Pile":
            status["solver_unit_m"] = status["meters_per_input_unit"]*receipt["gauge"]["scale"]
        save(out/"alignment.json", status)
        print("R182_ALIGNMENT", json.dumps(status), flush=True)
        need(status["aligned"], "ambiguous camera correspondence; scoring refused")
        if a.align_only:
            return
        T.extract(base, "laser.range", laser, a.host, scene, members)
        save(out/"truth.json", dict(crc_files=members, sha256={n:sha(base/n) for n in members},
                                  ranges=[meta,laser], range_sha256=sha(base/"laser.range")))
    result = T.evaluate(base, mesh, world, status["original_to_gt"], scene)
    need(sha(mesh) == world["sha"] and sha(complete) == a.sha256, "changed after freeze")
    result.update(method=method, input_sha256=receipt["input_sha256"], scene=scene)
    save(out/"result.json", result)
    print("R182_SCORE", method, scene, result["precision"], result["recall"], result["f1"],
          out/"result.json", sha(out/"result.json"), flush=True)


if __name__ == "__main__":
    main()

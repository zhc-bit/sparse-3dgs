"""TNT R185. Freeze five original RGBs and calibration in sorted-name order.

R=... python -Bu r185_data.py Barn
R=... python -Bu r185_data.py Truck --verify
Python environment as for r182_data.py. Download only missing images.
The five files follow MAtCha mast3r/run_mast3r.py (b119fd96), lines 324-338.
Use all five once selected, not a second stride on these five.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.request
import numpy as np
from PIL import Image
import r182_data as D
import r182_gof as G
from r182_data import need, sha

ROOT = Path("/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330")
SCENES = {"Truck": 251, "Caterpillar": 383, "Barn": 410, "Ignatius": 263}
METADATA = ("sparse/0/cameras.bin", "sparse/0/images.bin")
GOF = G.SOURCE + "@" + G.REV
SELECTION = "MAtCha sorted full image names [i*(len(names)//4) for i in range(5)]"


def selected(scene):
    return ["%06d.jpg" % (1+i*(SCENES[scene]//4)) for i in range(5)]


def checked(path):
    need(ROOT in path.parents and path.resolve() == path and not path.is_symlink(), path)
    return path


def immutable(path, data):
    checked(path)
    if not path.exists():
        tmp = path.with_name("." + path.name + ".%d.tmp" % time.time_ns())
        with tmp.open("xb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    need(path.read_bytes() == data, "cache changed " + str(path))


def write(path, obj):
    immutable(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def keys(scene):
    return list(METADATA) + ["images/" + name for name in selected(scene)]


def download_jpg(url, dst):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=75) as response:
                need(response.status == 200 and response.geturl().startswith("https://"), "protocol")
                data = response.read(8 << 20)
                need(data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
                     and len(data) < (8 << 20), "JPEG stream")
                need(int(response.headers.get("Content-Length", len(data))) == len(data), "size")
                etag = response.headers.get("ETag", "").strip('"')
                if re.fullmatch("[0-9a-f]{40}", etag):
                    need(hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == etag, "Git blob")
            immutable(dst, data)
            return
        except (ValueError, OSError, EOFError) as exc:
            print("R185_DOWNLOAD_RETRY", dst.name, attempt, type(exc).__name__, flush=True)
            if attempt == 3:
                raise
            time.sleep(attempt+1)


def stage(scene, dst, args, nvs):
    old = checked(ROOT / ("tnt" if nvs else "gof/tnt") / scene)
    old_manifest = checked(old / "input.json")
    if not old_manifest.is_file() and scene == "Truck" and not nvs:
        # A downloaded, unscored alternate registration may have only the ZIP receipt.
        old_manifest = checked(old/"source.json")
        package = json.loads(old_manifest.read_bytes())
        need(package["source"] == G.PATH and package["central_sha256"] == G.CHECK, "Truck GOF ZIP revision")
        prior = {i["name"].split("/Truck/")[-1]:i["sha256"] for i in package["records"]}
        ten = dict(scene=scene, n_all=SCENES[scene], calibration_source=GOF,
                   photos=[dict(name=n, file="images/"+n, sha256=prior["images/"+n]) for n in D.selected(scene)],
                   calibration_sha256={k:prior[k] for k in METADATA})
    else:
        ten = json.loads(old_manifest.read_bytes())
    need(ten["scene"] == scene and ten["n_all"] == SCENES[scene] == D.COUNTS[scene]
         and [i["name"] for i in ten["photos"]] == D.selected(scene), "old input lineage")
    need(ten["calibration_source"] == ("nvs-bench" if nvs else GOF), "source changed")
    if nvs:
        need(scene == "Truck" and ten["source_revision"] == D.REV, "Truck revision")
    gold = {p["file"]: p["sha256"] for p in ten["photos"]}
    gold.update(ten["calibration_sha256"])
    for key in keys(scene):
        path = checked(dst / key)
        if key in gold:
            ref = checked(old / key)
            need(sha(ref) == gold[key] and (not nvs or D.TRUCK[key] == gold[key]), key)
            immutable(path, ref.read_bytes())
        elif not path.exists() and checked(old / key).is_file():
            immutable(path, (old / key).read_bytes())
    if nvs:
        prefix = args.nvs_prefix
        need(re.fullmatch(r"/datasets/[\w.-]+/[\w.-]+/resolve/" + D.REV + r"/(?:[\w.-]+/)*", prefix)
             and ".." not in prefix, "Truck dataset revision/path")
        def missing(name):
            path = checked(dst / "images" / name)
            if not path.exists():
                download_jpg("https://" + args.host + prefix + "images/" + name, path)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(missing, selected(scene)))
        origin = dict(source=prefix)
    else:
        url = "https://" + args.host + G.PATH
        tail = checked(dst.parent / "gof-directory.bin")
        if not tail.exists():
            block = G.pull(url, G.SIZE, G.SIZE-G.TAIL, G.TAIL)
            need(hashlib.sha256(block).hexdigest() == G.CHECK, "ZIP directory")
            immutable(tail, block)
        entries = G.directory(tail.read_bytes(), G.SIZE, G.CHECK)
        prefix = "TNT_GOF/TrainingSet/" + scene + "/"
        names = sorted(k[len(prefix+"images/"):] for k in entries
                       if k.startswith(prefix+"images/") and k.endswith(".jpg"))
        need(len(names) == SCENES[scene] and
             [names[i*(len(names)//4)] for i in range(5)] == selected(scene), "GOF image order")
        with ThreadPoolExecutor(3) as pool:
            records = list(pool.map(
                lambda k: G.fetch(url, G.SIZE, entries[prefix+k], checked(dst/k)), keys(scene)))
        origin = dict(source=G.PATH, central_sha256=G.CHECK, records=records)
    origin.update(ten_sha256=sha(old_manifest), scene=scene, selection=SELECTION,
                  reused={key: gold[key] for key in keys(scene) if key in gold},
                  files={key: sha(dst/key) for key in keys(scene)})
    write(dst/"source.json", origin)


def freeze(scene, dst, nvs, verify):
    src = json.loads(checked(dst/"source.json").read_bytes())
    checks = {key: sha(checked(dst/key)) for key in keys(scene)}
    need(("/resolve/" + D.REV + "/") in src["source"] if nvs else src["source"] == G.PATH, "source")
    need(src["files"] == checks and src["scene"] == scene and src["selection"] == SELECTION,
         "input receipt changed")
    need(sorted(p.name for p in (dst/"images").iterdir()) == selected(scene), "image inventory")
    cams = D.read_cameras(dst/METADATA[0])
    poses = D.read_poses(dst/METADATA[1], selected(scene))
    photos, centers = [], []
    for name in selected(scene):
        rel = "images/" + name
        cid, iid, E = poses[name]
        cw, ch, raw_K = cams[cid]
        with Image.open(dst/rel) as im:
            w, h = im.size
            need(im.format == "JPEG" and im.mode == "RGB" and im.getexif().get(274, 1) == 1, name)
            im.load()
        if nvs:
            need((cw, ch, w, h) == (1957, 1091, 979, 546)
                 and (raw_K[0][2], raw_K[1][2]) == (978.5, 545.5), "Truck image size or principal point")
        else:
            need((cw, ch) == (w, h), "calibration mismatch " + name)
        sx, sy = w/cw, h/ch
        K = np.diag([sx, sy, 1.]) @ raw_K
        np.testing.assert_allclose(np.diag([1/sx, 1/sy, 1.]) @ K, raw_K, rtol=1e-12, atol=1e-12)
        centers.append(-E[:3, :3].T @ E[:3, 3])
        photos.append(dict(name=name, file=rel, sha256=checks[rel], width=w, height=h,
                           K=K.tolist(), E=E.tolist(), camera_id=cid, image_id=iid,
                           calibration_width=cw, calibration_height=ch, K_original=raw_K,
                           scale_xy=[sx, sy]))
    c = np.stack(centers)
    d = np.linalg.norm(c[:, None]-c[None, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    need(d.min() > 1e-9, "repeated camera center")
    data = dict(scene=scene, photos=photos, convention="colmap", extrinsic="world_to_camera",
                frame="original_COLMAP_arbitrary_scale", calibration_source="nvs-bench" if nvs else GOF,
                source_revision=D.REV if nvs else None,
                calibration_sha256={k: checks[k] for k in METADATA}, n_all=SCENES[scene],
                selection=SELECTION, training_inputs="only listed RGB, K, E; no point tracks, foreground masks or GT")
    manifest = checked(dst/"input.json")
    if verify:
        need(manifest.is_file(), "no sealed input")
    write(manifest, data)
    print("R185_INPUT", scene, sha(manifest), selected(scene), data["calibration_source"],
          "median_nearest", float(np.median(d.min(axis=1))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", choices=SCENES)
    p.add_argument("--verify", action="store_true", help="offline verification only")
    p.add_argument("--list", action="store_true")
    p.add_argument("--host", choices=["hf-mirror.com", "huggingface.co"], default="hf-mirror.com")
    p.add_argument("--nvs-prefix", default="")
    p.add_argument("--gof-truck", action="store_true", help="explicit separate GOF Truck release")
    args = p.parse_args()
    if args.list:
        print(*selected(args.scene))
        return
    need(Path(os.environ["R"]) == ROOT and ROOT.resolve() == ROOT, "expected restricted A100 workdir")
    dst = checked(ROOT/"tnt5"/args.scene)
    nvs = args.scene == "Truck" and not args.gof_truck
    if not args.verify:
        for sub in ("images", "sparse/0"):
            checked(dst/sub).mkdir(parents=True, exist_ok=True)
        stage(args.scene, dst, args, nvs)
    freeze(args.scene, dst, nvs, args.verify)


if __name__ == "__main__":
    main()

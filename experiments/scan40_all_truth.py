"""Enumerate and fetch the complete scan40 held-out PFM intersection from the registered ZIP."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import zipfile

import numpy as np

from e1.io import read_json, sha
from .dtu import ARCHIVES, HASHES, RangeReader
from .heldout_surface_truth import HELD, INPUTS, acquire, atomic_json, selected_info
from .stability import writer


def enumerate_views(names, members):
    calibrated = sorted({int(m[1]) for name in names if (m := re.fullmatch(r"world_mat_(\d+)", name))})
    archived = []
    for x in members:
        m = re.search(r"(?:^|/)scan40/depth_map_(\d{4})\.pfm$", x.filename.replace(chr(92), "/"))
        if m:
            archived.append(int(m[1]))
    if len(archived) != len(set(archived)):
        raise ValueError("Duplicate scan40 depth camera in source ZIP")
    joint = sorted(set(calibrated) & set(archived))
    if not set(INPUTS + HELD).issubset(joint):
        raise ValueError("Original cameras or initial four scoring views missing in intersection")
    extra = sorted(set(joint) - set(INPUTS + HELD))
    if not extra:
        raise ValueError("No additional held-out cameras in intersection")
    return dict(calibrated=calibrated, archived=sorted(archived), initial_four=list(HELD),
                model_inputs_excluded=list(INPUTS), additional=extra,
                calibration_without_pfm=sorted(set(calibrated)-set(archived)),
                pfm_without_calibration=sorted(set(archived)-set(calibrated)))


def fetch(args):
    camera = args.assets/"data/scan40/cameras.npz"
    previous = read_json(args.prior_truth)
    if (previous["scan"] != 40 or sha(camera) != HASHES[40][0] or
            previous["cameras_sha256"] != HASHES[40][0] or sorted(previous["held_out"]) != sorted(HELD)):
        raise ValueError("Prior truth or pinned scan40 calibration identity mismatch")
    previous_views = {int(v["camera"]):v for v in previous["views"]}
    if len(previous_views) != len(previous["views"]) or not set(HELD).issubset(previous_views):
        raise ValueError("Prior truth must identify all four original maps with unique camera IDs")
    folder = args.out/"scan40"
    if (args.out.resolve().is_relative_to(args.prior_truth.parent.resolve())
            or args.prior_truth.parent.resolve().is_relative_to(args.out.resolve())
            or args.out.resolve().is_relative_to((args.assets/"data").resolve())):
        raise ValueError("Use a separate truth directory outside the original truth or data")
    with writer(folder), ExitStack() as stack:
        stream = None if args.zip_file else stack.enter_context(RangeReader(ARCHIVES["depth"]))
        archive = stack.enter_context(zipfile.ZipFile(args.zip_file or stream))
        members = archive.infolist()
        central = [(v.filename,v.file_size,v.compress_size,v.CRC) for v in members]
        signature = hashlib.sha256(json.dumps(central,separators=(",",":")).encode()).hexdigest()
        if signature != previous["zip_directory_sha256"]:
            raise ValueError("Archive central directory differs from original four-view source")
        with np.load(camera,allow_pickle=False) as cams:
            pool = enumerate_views(cams.files,members)
        spec = dict(scan=40, cameras_sha256=sha(camera), prior_truth_sha256=sha(args.prior_truth),
                    archive=ARCHIVES["depth"], zip_directory_sha256=signature, pool=pool,
                    scope="post-hoc development only; original four and additional non-input views separate")
        manifest = folder/"preregistered-cameras.json"
        if manifest.exists() and read_json(manifest) != spec:
            raise ValueError("Existing pool differs; select a fresh directory")
        atomic_json(manifest,spec)
        ids = pool["initial_four"] + pool["additional"]
        print("enumerated",len(ids),"non-input cameras; initial",pool["initial_four"],
              "additional",pool["additional"],flush=True)
        views = []
        progress = folder/"truth.json"
        old = read_json(progress) if progress.exists() else {}
        if old and old["pool_sha256"] != sha(manifest):
            raise ValueError("Existing result belongs to a different pool")
        prior_done = {v["camera"]:v for v in old.get("views",[])}
        if len(prior_done) != len(old.get("views",[])) or not set(prior_done).issubset(ids):
            raise ValueError("Invalid camera IDs in existing progress")
        for idx,cid in enumerate(ids):
            info = selected_info(archive,40,cid)
            src = args.assets/"data/audit"/f"scan40_{cid}.pfm"
            if cid in previous_views:
                side = previous_views[cid]
                relative = Path(side["pfm"])
                if (relative.is_absolute() or ".." in relative.parts or not
                        (args.prior_truth.parent/relative).resolve().is_relative_to(args.prior_truth.parent.resolve())):
                    raise ValueError(f"Invalid prior map path for camera {cid}")
                src = args.prior_truth.parent/relative
                if (sha(src) != side["sha256"] or side["entry"] != info.filename
                        or side["crc32"] != info.CRC or side["bytes"] != info.file_size):
                    raise ValueError(f"Frozen prior map differs from canonical member for camera {cid}")
            dst = folder/f"depth_map_{cid:04d}.pfm"
            record = acquire(archive,info,dst,src)
            if cid in previous_views and record["sha256"] != previous_views[cid]["sha256"]:
                raise ValueError(f"Verified map SHA differs from the prior map for camera {cid}")
            if cid in prior_done:
                old_row = prior_done[cid]
                if any(old_row[k] != record[k] for k in ("entry","sha256","crc32","bytes")):
                    raise ValueError(f"Downloaded map changed for camera {cid}")
                record["source"] = old_row["source"]
            views.append(dict(camera=cid,pfm=dst.name,**record))
            # Resuming verifies existing files, preserving the previously recorded digest list.
            current = {**prior_done,**{v["camera"]:v for v in views}}
            complete = idx == len(ids)-1
            atomic_json(progress,dict(scan=40,cameras_sha256=spec["cameras_sha256"],
                        pool_sha256=sha(manifest),zip_directory_sha256=signature,
                        held_out=ids,views=[current[i] for i in ids if i in current],complete=complete))
            print(cid,record["source"],record["sha256"],flush=True)
    return progress


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--prior-truth",type=Path,required=True,help="Original four-view scan40/truth.json")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--zip-file",type=Path,help="Optional local original Depths_raw.zip")
    fetch(p.parse_args())


if __name__=="__main__":
    main()

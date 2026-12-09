"""Fetch only the selected DTU PFM ZIP members into a separate post-freeze audit directory."""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
import zipfile

from e1.io import read_json,sha
from .dtu import ARCHIVES,HASHES,RangeReader,SCANS,hashes


HELD=(23,24,26,27)
INPUTS=(25,22,28)


def atomic_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with NamedTemporaryFile(mode="w",encoding="utf8",dir=path.parent,delete=False) as handle:
        tmp=Path(handle.name)
        json.dump(obj,handle,indent=2,ensure_ascii=False,allow_nan=False)
        handle.write("\n")
    os.replace(tmp,path)


def selected_info(archive,scan,camera):
    suffix=f"/scan{scan}/depth_map_{camera:04d}.pfm"
    items=[i for i in archive.infolist() if ("/"+i.filename.replace(chr(92),"/")).endswith(suffix)]
    if len(items)!=1 or items[0].file_size!=7680016:
        raise ValueError("Missing, duplicate or unexpected raw depth map "+suffix)
    return items[0]


def acquire(archive,info,dst,existing):
    def verify(f):
        if f.stat().st_size!=info.file_size:
            raise ValueError(f"Wrong size for {f}")
        h,crc=hashes(f)
        if crc!=info.CRC:
            raise ValueError(f"CRC mismatch for {f}")
        with f.open("rb") as raw:
            if (raw.readline().strip(),raw.readline().strip(),raw.readline().strip())!=(b"Pf",b"1600 1200",b"-1"):
                # Permit equivalent little-endian floating scale strings.
                raw.seek(0)
                if not (raw.readline().strip()==b"Pf" and raw.readline().split()==[b"1600",b"1200"]
                        and float(raw.readline().strip())==-1):
                    raise ValueError("Unexpected depth map header")
        return h
    source="existing_verified"
    if not dst.is_file():
        with NamedTemporaryFile(dir=dst.parent,delete=False) as output:
            temp=Path(output.name)
        try:
            if existing.is_file():
                try:
                    verify(existing)
                except (ValueError,OSError):
                    existing=None
            else:
                existing=None
            with (existing.open("rb") if existing else archive.open(info)) as data,temp.open("wb") as output:
                shutil.copyfileobj(data,output,length=1<<18)
            source="existing_asset" if existing else "selected_zip_member"
            digest=verify(temp);os.replace(temp,dst)
        finally:
            temp.unlink(missing_ok=True)
    else:
        digest=verify(dst)
    return dict(sha256=digest,bytes=info.file_size,crc32=info.CRC,entry=info.filename,source=source)


def fetch(args):
    requested=HELD if args.heldout_only else HELD+INPUTS
    with ExitStack() as stack:
        stream=None if args.zip_file else stack.enter_context(RangeReader(ARCHIVES["depth"]))
        archive=stack.enter_context(zipfile.ZipFile(args.zip_file or stream))
        central=[(i.filename,i.file_size,i.compress_size,i.CRC) for i in archive.infolist()]
        signature=hashlib.sha256(json.dumps(central,separators=(",",":")).encode()).hexdigest()
        for scan in args.scans:
            name=f"scan{scan}"; folder=args.out/name; folder.mkdir(parents=True,exist_ok=True)
            camera=args.assets/"data"/name/"cameras.npz"
            if sha(camera)!=HASHES[scan][0]:
                raise ValueError("Mismatched pinned camera calibration for "+name)
            manifest=folder/"truth.json"
            old=read_json(manifest) if manifest.exists() else {}
            if old and (old["cameras_sha256"]!=HASHES[scan][0] or old["zip_directory_sha256"]!=signature):
                raise ValueError("Existing manifest belongs to another archive")
            views={v["camera"]:v for v in old.get("views",[])}
            for cid in requested:
                info=selected_info(archive,scan,cid)
                dst=folder/f"depth_map_{cid:04d}.pfm"
                record=acquire(archive,info,dst,args.assets/"data/audit"/f"{name}_{cid}.pfm")
                if cid in views:
                    previous=views[cid]
                    if any(previous[key]!=record[key] for key in ("sha256","bytes","crc32","entry")):
                        raise ValueError("Changed verified PFM")
                    record["source"]=previous["source"]
                views[cid]=dict(camera=cid,pfm=dst.name,**record)
                atomic_json(manifest,dict(scan=scan,cameras_sha256=HASHES[scan][0],
                    archive=ARCHIVES["depth"],zip_directory_sha256=signature,
                    views=[views[i] for i in sorted(views)],held_out=[i for i in HELD if i in views],
                    all_heldout_available=all(i in views for i in HELD),
                    all_input_fronts_available=all(i in views for i in INPUTS),
                    goal="offline scoring of pre-existing frozen geometry"))
                print(name,cid,record["source"],record["sha256"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--scans",type=int,nargs="+",choices=SCANS,default=SCANS)
    p.add_argument("--zip-file",type=Path,help="Already verified local Depths_raw.zip, if available")
    p.add_argument("--heldout-only",action="store_true",help="Download four scoring views first")
    fetch(p.parse_args())


if __name__=="__main__":
    main()

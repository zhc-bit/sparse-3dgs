"""Fetch just the ten RGB frames and their two pinhole metadata files from GOF."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import urllib.request
import zipfile
import zlib
from r182_data import COUNTS, freeze, need, selected, sha

ROOTS = (Path("/UNICOMFS/sysu_xdliang_5/VRLab"),
         Path("/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab"))
REV = "0c977df91a2cf3a456ee4e84036893a9fd9979aa"
SOURCE = "ZehaoYu/gaussian-opacity-fields"
PATH = "/datasets/" + SOURCE + "/resolve/" + REV + "/TNT_GOF.zip"
SIZE = 8004621817
TAIL = 2097152
CHECK = "d90b678a4c608962a5487b52cc0a780469e65af6de91d209693d28d67bad7cee"


def pull(url, size, first, count):
    last = first + count - 1
    need(0 <= first <= last < size, "invalid range")
    for k in range(4):
        try:
            request = urllib.request.Request(url, headers={
                "Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"})
            with urllib.request.urlopen(request, timeout=90) as res:
                need(res.status == 206 and res.headers.get("Content-Range") ==
                     f"bytes {first}-{last}/{size}", "incorrect Content-Range")
                data = res.read(count + 1)
                need(len(data) == count, "incomplete response")
                return data
        except (OSError, EOFError, ValueError) as err:
            print("R182_RANGE_RETRY", first, count, k, type(err).__name__, flush=True)
            if k == 3:
                raise
            time.sleep(k+1)


def directory(tail, total, pin):
    need(hashlib.sha256(tail).hexdigest() == pin, "ZIP directory pin")
    with zipfile.ZipFile(io.BytesIO(tail)) as z:
        names = z.namelist()
        need(len(set(names)) == len(names), "ambiguous ZIP path")
        entries = {}
        for obj in z.infolist():
            obj.header_offset += total - len(tail)
            entries[obj.filename] = obj
        return entries


def fetch(url, total, obj, dst):
    need(dst.resolve() == dst, "unsafe file path")
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        need(dst.stat().st_size == obj.file_size, "inconsistent cached size " + str(dst))
        crc = 0
        with dst.open("rb") as fp:
            for block in iter(lambda: fp.read(1 << 20), b""):
                crc = zlib.crc32(block, crc)
        need(crc == obj.CRC, "different cached source " + str(dst))
    else:
        offset = obj.header_offset
        n = 30 + len(obj.filename.encode())
        hdr = pull(url, total, offset, n)
        magic, _, flags, method, _, _, crc, comp, full, nl, extra = struct.unpack("<4s5H3L2H", hdr[:30])
        need((magic, flags, method, crc, comp, full) ==
             (b"PK\x03\x04", 0, 8, obj.CRC, obj.compress_size, obj.file_size)
             and nl == n-30 and hdr[30:].decode() == obj.filename, "wrong ZIP local header")
        raw = pull(url, total, offset+n+extra, comp)
        data = zlib.decompress(raw, -15)
        need(len(data) == full and zlib.crc32(data) == crc, "bad ZIP payload")
        tmp = dst.with_name(dst.name + f".{os.getpid()}.tmp")
        with tmp.open("xb") as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        try:
            os.link(tmp, dst)
        finally:
            tmp.unlink()
    digest = sha(dst)
    print("R182_GOF", obj.filename, obj.file_size, digest, flush=True)
    return dict(name=obj.filename, size=obj.file_size, sha256=digest, crc32=obj.CRC)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("scene", choices=COUNTS)
    p.add_argument("--host", choices=["hf-mirror.com", "huggingface.co"], default="hf-mirror.com")
    args = p.parse_args()
    parent = Path(os.environ["R"])
    root = parent / "gof"
    need(root.resolve() == root and any(k in parent.parents for k in ROOTS), "R")
    dst = root / "tnt" / args.scene
    need(dst.resolve() == dst, "unsafe scene directory")
    url = "https://" + args.host + PATH
    entries = directory(pull(url, SIZE, SIZE-TAIL, TAIL), SIZE, CHECK)
    prefix = f"TNT_GOF/TrainingSet/{args.scene}/"
    images = sorted(n[len(prefix):] for n in entries
                    if n.startswith(prefix + "images/") and n.endswith(".jpg"))
    need(len(images) == COUNTS[args.scene], "incorrect scene size")
    sources = images[::len(images)//9]
    need(sources == ["images/" + name for name in selected(args.scene)], "input selection")
    files = ["sparse/0/cameras.bin", "sparse/0/images.bin"] + sources
    with ThreadPoolExecutor(3) as pool:
        records = list(pool.map(lambda s: fetch(url, SIZE, entries[prefix+s], dst/s), files))
    receipt = json.dumps(dict(source=PATH, records=records, central_sha256=CHECK), indent=2)
    manifest = dst / "source.json"
    if manifest.exists():
        need(not manifest.is_symlink() and manifest.read_text() == receipt, "source receipt changed")
    else:
        with manifest.open("x") as f:
            f.write(receipt)
    freeze(root, args.scene, SOURCE + "@" + REV)


if __name__ == "__main__":
    main()

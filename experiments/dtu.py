"""Server-side DTU subset acquisition. No network requests on import or in check mode."""
import argparse
import binascii
import hashlib
import io
from pathlib import Path
import re
import shutil
import time
from urllib.request import Request, urlopen
import zipfile

import numpy as np

from e1.io import read_json, sha, write_json


SCANS = (24, 37, 40, 106)
VIEWS = (22, 25, 28)
REVISION = "70ec15cd824556d17493e1c18e7e6c8b79f3ad94"
# LFS SHA256, in the order cameras.npz, then images 22, 25 and 28.
HASHES = {
    24: (
        "a2aca767d84999ea76e3c002de0e21fe189b9d28c43b211862a3e31339b72705",
        "1164f2428f75c9b2f7a7fdd1bc98cb5c6e453b107487a05cd7c9e2f6196f83ca",
        "a79a179d3a8967f7e5ab16f15c174530b68c62dd06b995dae0b2777012be8f1d",
        "e1a15de15dda31c8e33cb03cb4602ac67fb5e9d66df5d748791cb23abcd24fd0"),
    37: (
        "fbd4d03e10457cc36522f5a29d311ac50db867236bc4786c8c5a2a9c596c49ed",
        "b235a09362a2f5a50f5f419988e1a4504a5ae54bb301c3cbbd157dc64e6628c6",
        "a26b098eeba782883baa1428ce39a6ef6d6c21ba8d663d1454b73b42cfa8e04a",
        "43b8a01fcb1dce5dd9e07e208683588f4e80595a1544ed1da5829881630793e1"),
    40: (
        "af1ba75cbb137e5e9c83036a8db6da463365c6f54079ec31d8b8a162779fad78",
        "187a757ae431742390f54e39b99ac78060ec67a5b0ccc7d4e36f3bf0b2e55ae9",
        "26809ec775e93e3268d7b210fe63d921adbbc36f9d77f8c39604b6b6e03f82a0",
        "b039ec08024308957c88c766ed92db8dead262776a9f9ce7ea12e74f9bfebc95"),
    106: (
        "ffb03dda2653c6204e57d4c5a87aed044f465bd239d4a07a6f102d1fdb9b3331",
        "1f39352320b4bae238f3fa5dadfe441031c4a9de8771bfb3db48d9533cdf4a70",
        "82546783ce8173157598d9b9cac98a28a57174e08667797b65d1c2d40faac847",
        "cf089aba702c283876d536debfab9acc1f5f3dedc3e337014e77e01485e40fb9"),
    55: (
        "e545d725e1b0b4d8c7600edd4d008fd10624fa3f08e0ffec96cc81953f90d9bf",
        "d081a4d811995e551cebd6ac9d395280d712d1ba5e22a2586998e968ce001096",
        "36b2405b4d37f7e05f34caa325f80094242e763a9b7a7a2b87ac376e26e9bd5a",
        "5c2afc5f6e795d413c8fd30f9b3d6311cbe5ed17d0ca5b76055d46e0ca5c1136"),
    63: (
        "16e83ace8e81ebd88e99603fe822386e43cf673620f81c57e0f531624d6d6da5",
        "5bf3853421e9e2593931f76a8aa2f75ed588e0521f92cd85075d2038e52a9be2",
        "38d0ef97bc3b1f72c8c431b8d2eba11ac9cd9aca6dc1ac4103140be2d27830ec",
        "c3b509571a97b587563398858f8d9edc886a1a03362a614ec65e11f2227f92d0"),
    65: (
        "1885e958bea92908feedca4a83fe4e83b8eaa0fb7e23409ddb23b1dc045ffe58",
        "00ec73ed5ec011e89cbea613bf7a53f4e4b42ecd3589baab06b39263dbf92528",
        "1910b970d8b56b1b8cddad317b1aedd2c95d492dd2dcb5539c0086bae6a511ee",
        "0b4acb24d9aec3d486d5ef164636a446bfb7a1d3dbdd2b68588b5954baaa402c"),
    69: (
        "f671638953608c6bd94b9111032406d389a3c7229bcb730bfa824a116a6fa967",
        "b69bc5a12c884044bc545f864e7e31b5aea3511b1842dd3f4a0dac739c999369",
        "a2a6d37d6d100ed7c2e752293f4b089c139aa3d712796b7be152329fa9e369b7",
        "dc21a9f4ab7ed21278037e09eca0d1e2b06095af9ca5cefc1a5d2ceb0c5baf6a"),
    83: (
        "f57a896d48d428901edee27168fade86b6b59b611375214611b26e19f0484b8d",
        "993de8c26cf10b5af3f3a3a9122cf258f2e61d7b65051e0839208d30a49b6144",
        "d7939de456fc89c374663137197b97fec58fc59374e74ee0701c21cc55e28d0d",
        "0d6e7783950f2f697bf0c5d1acd9f715e61216938e192b07c2a0dff3fe1888fc"),
    97: (
        "3370b30147395b6cfa1bb877ac6d6c39e62d4894b34fe3819636b72da5d444f2",
        "27acb7b09937bf0ed2580c3ca5574674a4e9dd481f539c53c12e2acbf41b8f92",
        "103237f61217b726500233a7dc7163508a32cd58c89bc509ab35fb49f13cd85f",
        "ed85aa7622e2e09d49be132ac55edf2d10741483aa3fc9aa51ac881b4b7ff498"),
}
# From the central directory of DTU's official Points.zip. The compressed
# sizes differ on the mirror but the extracted sizes and CRCs must agree.
PLY_INFO = {24: (139567352, 0x8F697FE8), 37: (139488728, 0x13281295),
            40: (118039091, 0x839A7246), 106: (96193769, 0x6C7B109D),
            55: (88009421, 0x5064C034), 63: (123395000, 0x396F5180),
            65: (92130944, 0x436CD7B8), 69: (84916598, 0x81BB3185),
            83: (123033038, 0x9E258903), 97: (126103073, 0x28B75E5E)}
# Member CRCs in the primary full-resolution depth ZIP, camera 25.
DEPTH_CRC = {55: 0x547DB678, 63: 0x44637231, 65: 0x6DD1F1C4,
             69: 0x5C248E7C, 83: 0x996A2F76, 97: 0xB512AAE9}
ARCHIVES = {
    "points": "https://roboimagedata2.compute.dtu.dk/data/MVS/Points.zip",
    "mirror": "https://www.modelscope.cn/datasets/anlorsp/dtu-sample/resolve/master/dtu-sample.zip",
    "depth": ("https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/cascade-stereo/"
              "CasMVSNet/dtu_data/dtu_train_hr/Depths_raw.zip"),
}


def verify_inputs(root, scan, download=False, host="huggingface.co"):
    from e1.prepare import _projection, _read

    folder = root / "data" / f"scan{scan}"
    names = ["cameras.npz"] + [f"image/{i:06d}.png" for i in VIEWS]
    for name, digest in zip(names, HASHES[scan]):
        path = folder / name
        if download and not path.exists():
            url = (f"https://{host}/datasets/turandai/gaussian-surfels-dtu/"
                   f"resolve/{REVISION}/scan{scan}/{name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".downloading")
            with urlopen(url, timeout=90) as src, tmp.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            if sha(tmp) != digest:
                raise ValueError(f"unexpected SHA256 for {name}")
            tmp.replace(path)
        if sha(path) != digest:
            raise ValueError(f"input hash mismatch: {path}")
    views = []
    with np.load(folder / names[0], allow_pickle=False) as cams:
        for i, name in zip(VIEWS, names[1:]):
            image = _read(folder / name, 3)
            if image.shape != (1200, 1600, 3):
                raise ValueError("expected DTU full resolution")
            K, E, _ = _projection(cams[f"world_mat_{i}"])
            C = -E[:3, :3].T @ E[:3, 3]
            views.append(dict(index=i, shape=list(image.shape), K=K, C=C))
    return dict(views=views, input_sha256=HASHES[scan])


class RangeReader(io.RawIOBase):
    """Seekable read-only HTTPS stream for a ZIP64 central directory and selected members."""
    def __init__(self, url):
        self.url = url
        self.pos = self.base = 0
        self.buffer = b""
        with urlopen(Request(url, headers={"Range": "bytes=0-0"}), timeout=45) as r:
            match = re.fullmatch(r"bytes 0-0/(\d+)", r.headers.get("Content-Range", ""))
            if r.status != 206 or not match:
                raise OSError("archive does not support verified byte ranges")
            self.size = int(match[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        p = (0, self.pos, self.size)[whence] + offset
        if p < 0:
            raise OSError("negative seek")
        self.pos = p
        return p

    def read(self, n=-1):
        stop = self.size if n < 0 else min(self.size, self.pos + n)
        if stop <= self.pos:
            return b""
        if not self.base <= self.pos < stop <= self.base + len(self.buffer):
            first = min(self.pos, max(0, self.size - 524288))
            last = min(self.size, max(stop, first + 262144)) - 1
            if last - first > 64 * 1024**2:
                raise OSError("unexpectedly large ZIP read")
            headers = {"Range": f"bytes={first}-{last}", "Accept-Encoding": "identity"}
            for attempt in range(4):
                try:
                    with urlopen(Request(self.url, headers=headers), timeout=75) as src:
                        want = f"bytes {first}-{last}/{self.size}"
                        if src.status != 206 or src.headers.get("Content-Range") != want:
                            raise OSError("incorrect range response")
                        data = src.read()
                    if len(data) != last - first + 1:
                        raise OSError("short range read")
                    self.buffer, self.base = data, first
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
        data = self.buffer[self.pos - self.base:stop - self.base]
        self.pos = stop
        return data


def hashes(path):
    digest, crc = hashlib.sha256(), 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
            crc = binascii.crc32(chunk, crc)
    return digest.hexdigest(), crc


def verify_truth(path, scan):
    info = read_json(str(path) + ".json")
    digest, crc = hashes(path)
    if (info["sha256"], info["crc"], info["bytes"]) != (digest, crc, path.stat().st_size):
        raise ValueError(f"invalid extracted member: {path}")
    if path.suffix == ".ply":
        if (info["bytes"], crc) != PLY_INFO[scan]:
            raise ValueError("point cloud does not match the DTU Points archive")
    elif not re.search(fr"(^|/)scan{scan}/depth_map_0025[.]pfm$", info["entry"].replace(chr(92), "/")):
        raise ValueError("wrong depth scan or camera")
    elif scan in DEPTH_CRC and crc != DEPTH_CRC[scan]:
        raise ValueError("depth differs from the reference archive")
    return digest


def fetch_truth(root, scans, source):
    folder = root / "data" / "audit"
    folder.mkdir(parents=True, exist_ok=True)
    url = ARCHIVES[source]
    with RangeReader(url) as stream, zipfile.ZipFile(stream) as z:
        for scan in scans:
            depth = source == "depth"
            suffix = f"scan{scan}/depth_map_0025.pfm" if depth else f"stl{scan:03d}_total.ply"
            entries = [i for i in z.infolist()
                       if ("/" + i.filename.replace(chr(92), "/")).endswith("/" + suffix)]
            if len(entries) != 1:
                raise ValueError(f"expected one archive member for {suffix}")
            info = entries[0]
            if ((depth and (info.file_size != 7680016 or
                            info.CRC != DEPTH_CRC.get(scan, info.CRC))) or
                    (not depth and (info.file_size, info.CRC) != PLY_INFO[scan])):
                raise ValueError(f"unexpected member metadata: {suffix}")
            dst = folder / (f"scan{scan}_25.pfm" if depth else f"scan{scan}.ply")
            meta = Path(str(dst) + ".json")
            if not dst.exists():
                tmp = dst.with_suffix(dst.suffix + ".downloading")
                with z.open(info) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out, 4 << 20)
                if tmp.stat().st_size != info.file_size or hashes(tmp)[1] != info.CRC:
                    raise ValueError("incomplete ZIP member")
                tmp.replace(dst)
            if not meta.exists():
                digest, crc = hashes(dst)
                if crc != info.CRC or dst.stat().st_size != info.file_size:
                    raise ValueError(f"existing file differs from ZIP member: {dst}")
                write_json(meta, dict(url=url, entry=info.filename, crc=crc,
                                      bytes=info.file_size, sha256=digest))
            print(dst, verify_truth(dst, scan), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--scan", type=int, nargs="+", choices=HASHES, default=SCANS)
    p.add_argument("--action", choices=["check", "inputs", "truth"], default="check")
    p.add_argument("--host", choices=["huggingface.co", "hf-mirror.com", "hf-mirror.net"],
                   default="huggingface.co")
    p.add_argument("--points", choices=["points", "mirror"], default="points")
    args = p.parse_args()
    if args.action == "truth":
        for source in ("depth", args.points):
            fetch_truth(args.root, args.scan, source)
        return
    checked = args.root / "data" / "checked.json"
    records = read_json(checked) if checked.exists() else {}
    for scan in args.scan:
        row = verify_inputs(args.root, scan, args.action == "inputs", args.host)
        print(scan, "confirmed", VIEWS, flush=True)
        records[str(scan)] = row
    if args.action == "inputs":
        write_json(checked, records)


if __name__ == "__main__":
    main()

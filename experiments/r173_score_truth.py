"""R173+ DTU mesh GT. Fetch only pinned byte ranges or ingest per-scan ZIPs.

Usage after run.env:
  python -B r173_score_truth.py fetch 122 65 83 110 40
  python -B r173_score_truth.py check 122
  python -B r173_score_truth.py ingest 122 --from-dir "$V"

The mirror's uncompressed lengths and CRC32 were matched against DTU's own
Points.zip and SampleSet.zip central directories, then SHA256 was computed
on the unpacked members locally. No archive contents are executed.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import time
import zipfile
import zlib
from pathlib import Path
from urllib.request import Request, urlopen

MIRROR = "https://www.modelscope.cn/datasets/anlorsp/dtu-sample/resolve/master/dtu-sample.zip"
TOTAL = 13794843779
DEFAULT = [122, 65, 83, 110, 40]
# relative name: ZIP local header, deflated length, natural length, CRC32, SHA256
GT = {
    "ObsMask/ObsMask105_10.mat": (13785612743, 1882818, 2062791, 2824357507, "d29b754ea48d8dc0b9ead9e8396e18e26d86c4a88c15d2d100837fccc9ff0ceb"),
    "ObsMask/ObsMask106_10.mat": (13777446952, 746128, 827150, 1130824831, "523b513b06fe98cb0273ffd23334b6e4a95996b79c5a42829b38c1dd2ad51a85"),
    "ObsMask/ObsMask110_10.mat": (13771496660, 738591, 789824, 4262511839, "9e99c35566711c1aa9ed7aeb970a784f972354069030f0322ccd67e81070a4ed"),
    "ObsMask/ObsMask114_10.mat": (13757269130, 363875, 397865, 971860747, "61df76de2a26d19a73e31354aef2ed27ccb51d7ef0e8af1f3834cc55686f697e"),
    "ObsMask/ObsMask118_10.mat": (13745300657, 549988, 592743, 1768015245, "a2ff58c6f27aa6e800b172090865b444e692959fa9c013b3f63725c896872fb3"),
    "ObsMask/ObsMask122_10.mat": (13743258740, 829805, 899765, 1126187393, "9459187f316711c5179237c93c5cdb4156658f6cb19fec26cd800d5ad228d5e1"),
    "ObsMask/ObsMask24_10.mat": (13730713667, 1213299, 1352543, 3800386423, "dbe3cec174f53a93e94aa90405019a5275c6aa1d71fdf48be7852419a082d815"),
    "ObsMask/ObsMask37_10.mat": (13727575834, 1425353, 1557327, 36739691, "f9c156c446b6d6f2a5821768847d0bfaa0f3cc18df9ddca6a3d9ceb0af23b2b9"),
    "ObsMask/ObsMask40_10.mat": (13791637146, 1305509, 1415800, 502540716, "8925018daf8a80c3a81d447894198fca6c0857f978710af1440e9f8aee3a8489"),
    "ObsMask/ObsMask55_10.mat": (13688266413, 1067384, 1141604, 1626958557, "6b1a9dad344311db19233edde1b784456beb85be2dcf8db98fe499393d6d3be9"),
    "ObsMask/ObsMask63_10.mat": (13753257515, 1599328, 1843846, 1846464441, "37841dbe7b388efcf163d9a8d4b590ef210fc1d5d12104122f765e52d442c09a"),
    "ObsMask/ObsMask65_10.mat": (13787496097, 849832, 931873, 3892658659, "c0d881e48c793e83561aea850361c19d2901e35f3250d549f4a9d281d6312e31"),
    "ObsMask/ObsMask69_10.mat": (13749025236, 772884, 832275, 978146230, "036b2f190ab780c46013de50c61d6f1af545e0e30bed385ba354c269385fb164"),
    "ObsMask/ObsMask83_10.mat": (13720021921, 2052242, 2345217, 2308451183, "fb4673fdb68a8fdd1fcb1f80e7ea439a1117b0309bb1ed571980dfd8effc11c7"),
    "ObsMask/ObsMask97_10.mat": (13689333870, 1421112, 1627747, 3345123867, "9c5b83eec77cbc076b4e481c88386f17ee0779df229cda71ffa421905d9bd5a1"),
    "ObsMask/Plane105.mat": (13679668177, 163, 207, 4010433487, "ede1a4430238827441bcfc6f3462f0e4cb67fa5e28cdcb7b807c9eddb64f628e"),
    "ObsMask/Plane106.mat": (13681857359, 166, 207, 4003277331, "e9cc19ea6cc6fcadc7c432f60ac6bd04a69d13d1640551384511abf4d2b5c6ae"),
    "ObsMask/Plane110.mat": (13694015605, 165, 206, 3777937046, "4e38aa8f5ff01be28cceec9f02012b2a5abef5aff103098659814e05c05599ee"),
    "ObsMask/Plane114.mat": (13780502638, 165, 207, 630492178, "3b12aaa0aa323edee28999a087cf8a429f05de3d19588b64ce9ff80e26ebabdf"),
    "ObsMask/Plane118.mat": (13790384967, 163, 206, 3235862873, "e8a89867039f1c8db4c84d141bc86aa5780edc6dbe4fab4fbd4874c3a9d558d2"),
    "ObsMask/Plane122.mat": (13749025003, 164, 206, 847281382, "3d32a015e38db441f2207054c79672f161c972ced654091b1638df4efbcb7a96"),
    "ObsMask/Plane24.mat": (13788346002, 164, 207, 1608876741, "930b93699cae3c8dba4f5a9c683a39cbc8b94292b6c642fbaadb68f6de58f2ce"),
    "ObsMask/Plane37.mat": (13753257284, 163, 207, 4010433487, "ede1a4430238827441bcfc6f3462f0e4cb67fa5e28cdcb7b807c9eddb64f628e"),
    "ObsMask/Plane40.mat": (13774822706, 163, 207, 4010433487, "ede1a4430238827441bcfc6f3462f0e4cb67fa5e28cdcb7b807c9eddb64f628e"),
    "ObsMask/Plane55.mat": (13694015372, 165, 206, 3071104701, "73ecd180ea64563a48edf72a5e2f84981ea50bc1b2973ec17f6c33b6d879bdb3"),
    "ObsMask/Plane63.mat": (13757268899, 163, 206, 981390254, "63d2726fbb25c792fa3f2063e3815010e07e841f63fa3097f2f51ce03668c526"),
    "ObsMask/Plane65.mat": (13711375699, 164, 207, 1654568191, "51ff159600deb8850fc052b2c8f986438c5e2c9defaff7285da1ed157c98a7ec"),
    "ObsMask/Plane69.mat": (13681857594, 165, 206, 2481359069, "43e1649679df11844e102ebcbb6492ca4da1a84be0eba7478b03a03fcb1b70b4"),
    "ObsMask/Plane83.mat": (13774823401, 163, 207, 4010433487, "ede1a4430238827441bcfc6f3462f0e4cb67fa5e28cdcb7b807c9eddb64f628e"),
    "ObsMask/Plane97.mat": (13699875778, 164, 206, 1790829031, "0ab8a0f2e89a83aead975bf6dcc43c032bcae5ac9b1f079f0e94e5820747aafb"),
    "Points/stl/stl024_total.ply": (3542638416, 76939756, 139567352, 2406055912, "963f2893d40d72957acdeb0affcd8aaa888408b180f5a62b62af747554ba4665"),
    "Points/stl/stl037_total.ply": (7236912302, 73303249, 139488728, 321393301, "dcd290f8d6bee24b51fa6df7d0fa3cf017e2c46d9edea0897dc935af2cc56c55"),
    "Points/stl/stl040_total.ply": (5000307494, 65415316, 118039091, 2207937094, "6f63a55237acbb2e6edcc490628f53f17a43b5298039d6da86024ba3dbc8dc14"),
    "Points/stl/stl055_total.ply": (6206550811, 50313524, 88009421, 1348780084, "f7b673d2e4ee507c1ac69c3560e0af79b5b48f29e586952eb678b73ff5a0586b"),
    "Points/stl/stl063_total.ply": (7013559989, 63806275, 123395000, 963596672, "1ba89ca375eac1af0785a83e42325c8762ff8beada9ef5be38eb44a0eba60983"),
    "Points/stl/stl065_total.ply": (4744973404, 52519351, 92130944, 1131206584, "6187cc05a6f030d596604c3212886bd272891ffff90ef411e888aef84c5c0548"),
    "Points/stl/stl069_total.ply": (4151767725, 48352199, 84916598, 2176528773, "9c87a024486bff4d3b0ca2dca74e7a55b49c922257e9c9d00ac797e99156bd83"),
    "Points/stl/stl083_total.ply": (4621883518, 71125700, 123033038, 2653260035, "30b163232639c7e97dac1c182623f9d38f20e29614703f618021f683bdc0b33e"),
    "Points/stl/stl097_total.ply": (8808892891, 72954005, 126103073, 683105886, "8e0ea3549fcc581cdcecb69ec18a7039c3a133d4f1dc13359446414ffdfbb026"),
    "Points/stl/stl105_total.ply": (5202062628, 71703216, 123585242, 2694739647, "770acbf0c22d6c606382230d69d4959e5c13464a8889c5c9aedeba4a7743e12c"),
    "Points/stl/stl106_total.ply": (7077366340, 55086504, 96193769, 1820004509, "80dfb498c845cf7fa5b06712fdcad69bc5330913ef5b1d0afca484e3016f2fe7"),
    "Points/stl/stl110_total.ply": (9417964123, 34585614, 60952127, 64504120, "911290d594387cdd31cb40ec4a7a6b191292ee49228214fd0e55e1e325b6a297"),
    "Points/stl/stl114_total.ply": (6374615371, 48284868, 83446718, 2527122406, "6b58e359210501592a6094de17a7c7d1d70f4620e08b1d43e07a505808d706a9"),
    "Points/stl/stl118_total.ply": (4574318857, 47564585, 83342093, 3008898086, "c4183cf7cc08ba7b949da6c4c27d06e7cd6f853142cb7396089cf56ccbcacfe8"),
    "Points/stl/stl122_total.ply": (3619578248, 41930596, 73742567, 2738697435, "5000b8a6cb47eb028038e94c7a9a85a3ebb7045922d8f798d924a0c01b2c202a"),
}
BUNDLES = {
    122: "bc7b78566f05b25a9f09fc9d9e1aa512d82899f2c622e38cc4dae4e4f5e0d176",
    65: "619ae937f8ebaf56059122e14de3af5db568388d0551d8f8a6c84ef0ee909a7e",
    83: "c3282e188402b493f2f1b0aa0d3c4ece9124f3494b42457d95caefc0cbac8401",
    110: "b9b88d4ec55ffbdbbc6549b55f81e42536fd5fdd4228a8c14c0dcfcbb710db10",
    40: "33b14b640199f37fac949282545ad92aefeb9d886a499a6eb20af19925005fdd",
    24: "ea47e28d31bbc508c97bcb9ddcab7d21c7f3c48b90ffa8fdaf47a454c145b9ac",
    37: "eda85d1da762db50f7b0eff7288c18d5d96856096661cd579909a9dadc7b0397",
    55: "e5015ee5d5c5ebf0d4b46d41e6916b5d02e06df802f103c7d60668ec40688ba8",
    63: "83657defabe5a87f10c4c0d63ea8492a84f37e67ed088c1d91eeff6bb33d6900",
    69: "a43369c74833ae685b04024f02e571d6afddad9d7f30c06c830a7b80bb955c2f",
    97: "7c945263e126f32c49c55d4fbb45dfeec11cb08d647ccefd8cf94046970d25ce",
    105: "3922fc3e7edc244c2441d3ac9ac64f79bd15afb7dab70bb06d96f0ca28c2c137",
    106: "b4ecb03a1e965051e23ff2e17a2361a69948b44a7899c08a7cb6c5efafd7a38a",
    114: "ac23a99d392b74716cefb0ed3f85f90af8ab2d0de2eb548f3beaaeeace1f6fb7",
    118: "daf3ddf7551cea621cc6fbbc44c65d0762d67f9afc09aee175babd05d21b4895",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe(p, parent):
    require(p.is_absolute() and parent in p.parents and p.resolve() == p and not p.is_symlink(), p)
    return p


def roots():
    v, j = [Path(os.environ[k]) for k in ("V", "J")]
    require(v.name == "VRLab" and v.is_absolute() and v.resolve(strict=True) == v and
            Path("/XYAIFS00/HOME") in v.parents, "use the new VRLab allocation")
    require(j.parent == v and j.resolve(strict=True) == j, "job directory")
    for key in ("HOME", "TMPDIR", "XDG_CACHE_HOME", "CUDA_CACHE_PATH", "TORCH_EXTENSIONS_DIR"):
        safe(Path(os.environ[key]), j)
    safe(Path(__file__).absolute(), j)
    for child in ("logs", "tmp", "cache", "data", "out"):
        safe(j / child, j)
    return v, j


def names(n):
    paths = (f"ObsMask/ObsMask{n}_10.mat", f"ObsMask/Plane{n}.mat", f"Points/stl/stl{n:03d}_total.ply")
    require(all(s in GT for s in paths), f"unsupported scan {n}")
    return paths


def check(j, n):
    result = {}
    for s in names(n):
        p = safe(j / "data/dtu_mesh_eval" / s, j)
        require(p.is_file() and p.stat().st_size == GT[s][2] and digest(p) == GT[s][-1], p)
        result[s] = GT[s][-1]
    return result


def write_new(path, data):
    stage = path.with_name(path.name + ".part-" + str(time.time_ns()))
    with stage.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    require(not path.exists() and not path.is_symlink(), path)
    stage.rename(path)


def get_range(a, b):
    for attempt in range(4):
        try:
            req = Request(MIRROR, headers={"Range": f"bytes={a}-{b}", "Accept-Encoding": "identity"})
            with urlopen(req, timeout=60) as r:
                require(r.status == 206 and r.url.startswith("https://") and
                        r.headers.get("Content-Range") == f"bytes {a}-{b}/{TOTAL}", "bad byte range")
                data = r.read(b-a+2)
                require(len(data) == b-a+1, "truncated byte range")
                return data
        except (ValueError, OSError) as ex:
            print("RANGE_ERROR", a, b, attempt, type(ex).__name__, flush=True)
            if attempt == 3:
                raise RuntimeError(f"mirror failed at bytes {a}-{b}") from None
            time.sleep(2**attempt)


def fetch(j, s):
    # Persist verified-length chunks until final SHA verification for resumption.
    start, csize, length, crc, sha = GT[s]
    root = safe(j / "tmp" / ("dtugt-" + Path(s).name), j)
    root.mkdir(exist_ok=True)
    parts = []
    stop = start + csize + 512
    for pos in range(start, stop, 8 << 20):
        end = min(stop, pos + (8 << 20))-1
        part = safe(root / f"{pos}-{end}", j)
        if not part.exists():
            write_new(part, get_range(pos, end))
            print("CACHED", s, pos, end, flush=True)
        require(part.stat().st_size == end-pos+1, part)
        parts.append(part)
    raw = b"".join(p.read_bytes() for p in parts)
    require(raw[:4] == b"PK\x03\x04" and struct.unpack_from("<HH", raw, 6) == (0, 8), "wrong ZIP header")
    k, ext = struct.unpack_from("<HH", raw, 26)
    require(raw[30:30+k].decode() == "SampleSet/MVS Data/" + s and 30+k+ext <= 512, "wrong member")
    obj = zlib.decompressobj(-15)
    data = obj.decompress(raw[30+k+ext:30+k+ext+csize], length+1)
    require(obj.eof and not obj.unused_data and not obj.unconsumed_tail, "deflate stream incomplete")
    return data, parts


def prepare(j, n, src=None):
    wanted = names(n)
    if src is not None:
        require(digest(src) == BUNDLES[n], "input archive SHA256 mismatch")
        with zipfile.ZipFile(src) as z:
            require(sorted(z.namelist()) == sorted(wanted), "unexpected ZIP members")
            for s in wanted:
                require(z.getinfo(s).file_size == GT[s][2] and z.getinfo(s).CRC == GT[s][3], s)
    for s in wanted:
        p = safe(j / "data/dtu_mesh_eval" / s, j)
        if p.exists():
            require(p.is_file() and digest(p) == GT[s][-1], f"existing GT changed: {p}")
            continue
        require(shutil.disk_usage(j).free > (2 << 30), "disk space")
        p.parent.mkdir(exist_ok=True, parents=True)
        if src is None:
            data, parts = fetch(j, s)
        else:
            with zipfile.ZipFile(src) as z:
                data, parts = z.read(s), []
        _, _, size, crc, sha = GT[s]
        require(len(data) == size and zlib.crc32(data) == crc and hashlib.sha256(data).hexdigest() == sha, s)
        write_new(p, data)
        require(digest(p) == sha, "write verification")
        print("VERIFIED", p, sha, flush=True)
        for part in parts:
            safe(part, j).unlink()
    return check(j, n)


def main():
    import fcntl
    ap = argparse.ArgumentParser()
    ap.add_argument("operation", choices=("fetch", "check", "ingest"))
    ap.add_argument("scans", type=int, nargs="*", default=DEFAULT)
    ap.add_argument("--from-dir", type=Path)
    opt = ap.parse_args()
    v, j = roots()
    require((opt.operation == "ingest") == (opt.from_dir is not None), "ingest needs --from-dir")
    with safe(j/"logs/dtu-truth.lock", j).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for n in opt.scans:
            names(n)
            start = time.time()
            print("BEGIN", start, n, opt.operation, flush=True)
            src = None if opt.from_dir is None else safe(opt.from_dir / f"dtugt{n}.zip", v)
            truth = check(j, n) if opt.operation == "check" else prepare(j, n, src)
            row = dict(scan=n, start=start, end=time.time(), sha256=truth, task=opt.operation,
                       source=str(src) if src else MIRROR if opt.operation == "fetch" else "cache",
                       program=digest(Path(__file__)), root=str(j / "data/dtu_mesh_eval"))
            write_new(safe(j / f"logs/gt{n}-{time.time_ns()}.json", j),
                      json.dumps(row, sort_keys=True, indent=2).encode())
            print("GT_OK", n, truth, flush=True)


if __name__ == "__main__":
    main()

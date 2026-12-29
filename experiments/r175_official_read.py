"""Read-only audit of the author-run DP-GS DTU small-overlap MASt3R batch.

Run with python -Bu r175_official_read.py [--detail] [--strict].
No trainer, scheduler, evaluator, model code or CUDA library is imported.
Only reads existing logs and files; all new output is confined to a fresh
J/out/R175/official-audit/<timestamp>/ directory. No other run is scored
or combined. --strict requires all 15 author outputs and both batch exits.
"""
import argparse
import ast
from collections import Counter
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
from statistics import fmean, median
import time
import traceback

FILE = Path(__file__).absolute()
COMMIT = "dc1ce835ea3c6bb7887333c50df7a13497a45c09"
REF = "https://arxiv.org/html/2607.03765v1"
PAPER_CSV = "5ca8db7fc07bd302a79fb248975bcdd8c4e7cc702b38d2e5f28aff59b5995db1"
PAPER = {24:0.57, 37:1.71, 40:1.37, 55:0.71, 63:0.84, 65:1.11, 69:0.64, 83:1.04, 97:0.70, 105:0.74, 106:0.76, 110:0.65, 114:0.45, 118:0.66, 122:0.76}
ORDER = list(PAPER)
PRISTINE_EVAL = "904f2d3afd3673af46af1ee492c12636de4b4954556b246f06c2bd2e5f83e11b"
PINS = {
    "scripts/run_dtu_sparse_parallel.py": "e25f69283ff3c1e3d682bc91f890b9498a67abc4dd3692212f6c29c53110d67e",
    "train.py": "473bc983627b67783febeb0114dc1b5d9591abfd82c6c8eabfadf8e9b0a6e298",
    "render_and_mesh_extract.py": "b1cd9781be469d337ea160ebbc092b3edd8cd1d731ac15a574cff1c63db588a7",
    "scripts/dtu_eval/evaluate_single_scene.py": "b87b74679cd8c601e8f855f113f864ecf232b876464480ca2928edf255ae0227",
    "scripts/dtu_eval/eval.py": "dd7ebac8d34799e81afb72892db9d81cc736ec807630ed3598c9222a0a436596",
    "scripts/dtu_eval/render_utils.py": "7c13e8787bf87de8c4d9d94a0d4d0bd7852ebe3e2eb10ce7b8ac30c6664af4c9",
    "arguments/__init__.py": "b6617b6af001762297f9dc66eab3267c8346a260a84e606cef60424e189f0625",
    "scene/gaussian_model.py": "1fe6da761bedeb7a16f409a838a7692195891b2f617b532a21c7044f817f88a6",
    "scene/cameras.py": "221f3dcefff90c29b5e7da698603fef87c534c79df46b38480a330d0211b80e9",
    "scene/dataset_readers.py": "b307d6ab9b4c64b7316c35742bd034f57c7c527b4bf2ad415491581beb11673d",
    "scene/__init__.py": "65dc14670f2150e30147223d42a4b6c8277d762f6c56e2d52deb0f2f458e804a",
    "utils/mesh_utils.py": "8fbf9e7b372cf10328f7b40ca63dd757084a424fe50335e6ee7b63adea82f0fe",
    "utils/general_utils.py": "6bf010659a0118efb2248870a9f50114e0752571a9b9941be67a09e3e34d89c5",
    "gaussian_renderer/__init__.py": "972c1ea6eec31033e907f3f3bc38b47732d838efecc3187d5268ce2d8c1633eb",
    "submodules/diff-plane-rasterization/cuda_rasterizer/forward.cu": "f91ad5f48ee19221207dd9c91ff552d86ed04856953966295612169f15d018a7",
    "submodules/diff-plane-rasterization/diff_plane_rasterization/__init__.py": "a41eb7784070a8d124e0bf8111a72198643feea4e08a8a2495c344a2532c6c9a",
}
# Relative-path to SHA256 map, compact sorted JSON, then SHA256 per scene.
# The second digest covers the three GT files and is checked only after an author result exists.
DATA = {
    24: ("011dce86edf96111fd86be09e84cda13799cc0573dec3b015165865c808e2dd9", "acf623e5eb78497322887b04c54c1d9a355957b1806a0b5be821bab5e38fa48d"),
    37: ("8349a67b5bac8dcf8b8bcda3a668d01913365c25682901a815f336a7f3c10137", "cb148aa54c547b80beaab57932bc0b228a8510b2d2f4cd9cb260de374f7ee5df"),
    40: ("853e2f856d13bb784a9b02ffc25c0d7c273fa859be794b90cc2d6b24edeb4726", "3acabaa106f31dc171fb930e2c32e5d850334217a167a008f41847104ed02648"),
    55: ("082195fac921fef84e2fcb7522596a4b7093ae5d98060fffc86f8869d3b0b2db", "0bac32fb87c930160574c8bedb4b021d918c8b21e9a2f65b2391ada9521788f7"),
    63: ("f46dd5a9344312bd98e1cec04679851709537e5e90d407adace77aa857211a8e", "e6f2922d3714014aebf5a7d896d92ffb4ab9a0035aa0e6a82dc557810066b334"),
    65: ("4a6c207e92932a22121ded6343e2d2c9b7df9b41e219400a1cf1e09132dfd018", "ee97aa7e6ef7d7be203154d8f06436edc233dbeef9ca998cb6ba32758afc5ea8"),
    69: ("246e8c44daaece4308646b0acc31fe7b41747b63ec55409531c7bea3b5c37b2a", "c99ecca6dbd9611a0daccfea426b060c09a4bd0da4673f52b559ea5596aa1831"),
    83: ("37ba96f966c642b7fc9b83fe5e808162c055e15ddaa0a3e45182ec98630d864b", "c1a5d0f1568fc44a48d2cb467268680f6fcabf5357511b950ba3871ebd7e37db"),
    97: ("5dd67871627006cc7a3ca52b694b844dc5ca2aa06bd4a814d7b0ef992f0949ac", "f397acb8625e78b7da4161e9aed5b034388c394a96a13d021a925f755928790a"),
    105: ("cd8310c7abc9cea43384761a49448708d7ec9daf50c486bb33c1b9cf233ca9cb", "2e72f0442a7f11364fd8273ebf549694c1040bcac3f32d106c957e63518d1a78"),
    106: ("3acd909582cd279b4028ae77cec25e13243a1689627110e46803a9cf587faa8c", "8347f80bcbf926582d1bbecd94acad426091e771c688e6fd1138791a6f31d59f"),
    110: ("27ab0794e627ab45ac09203cc5667dfed14c0c72a9dd899d335b02ff27a9746c", "59753c25e830cfdd0b7db62244c4c429d45346ca1bf05e1580f4c399f8a2dcc6"),
    114: ("7035809d58e8142c46b8442e0e8c7adc314c660a601157855dba9a283919e7a1", "f22c521af97c3522c5671cc12ce6e7e34f9d24a1ec09dbd5377c4a810f27aacc"),
    118: ("993466c502a88030abbbdbcfb19dc3c73ab047a2154a895a59de7caec560add7", "9999e7b9cfe08dde8860158880f7daf5ab73874170af4ac6db67bb46419d27ad"),
    122: ("993c50d3281361674bd9f5f568e0420fcdaeba4ee2f86a0bba68251f61c0a944", "cfe35b75bb71902ab693019f58558ac012ee236c50938eb22c2f916afcb20fee"),
}

LOGS = ("train.log","train.rc","eval.log","eval.rc","session.log","entries.sha","pristine.sha","eval-final.diff")
CHILD = re.compile(r"(Optimizing|Rendering)\s+(\S*?output/DTU/scan(\d+)_mast3r_sfm_small_overlap)\b")
TRAIN = re.compile(r"CUDA_VISIBLE_DEVICES=(\d+)\s+python\s+(train|render_and_mesh_extract)\.py\s+([^\n\r]+)")
EVAL = re.compile(r"python scripts/dtu_eval/evaluate_single_scene\.py\s+([^\n\r]+)")
BAR = re.compile(r"Training progress:\s*[^\r\n]*?(\d+)/10000\s*\[([:\d]+)[^\]\r\n]*\]")
KEYS = {"Points","Loss","depth_prop","gt_normal","depth_smooth"}
FLOAT = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
NUMBERS = re.compile(r"^[ \t]*("+FLOAT+r")[ \t]+("+FLOAT+r")[ \t]+("+FLOAT+r")[ \t]*$", re.M)
FAIL = re.compile(r"Traceback \(most recent call last\)|Segmentation fault|(?:^|\s)Killed\b|"
                  r"out of memory|(?:^|\s)Aborted\b|No space left on device|command not found", re.I)


def need(ok, reason):
    if not ok:
        raise ValueError(str(reason))


def safe(root, p):
    need(root in p.parents and p.is_absolute() and p.resolve() == p and not p.is_symlink(), p)
    return p


def digest(b):
    return hashlib.sha256(b).hexdigest()


def hashed(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        st = os.fstat(f.fileno())
        for b in iter(lambda:f.read(4 << 20), b""):
            h.update(b)
    end = p.stat()
    need((st.st_size,st.st_mtime_ns,st.st_ino) == (end.st_size,end.st_mtime_ns,end.st_ino),
         "changed during read")
    return dict(path=str(p), bytes=st.st_size, mtime_ns=st.st_mtime_ns, sha256=h.hexdigest())


def checksum(p):
    return hashed(p)["sha256"]


def data_signature(records):
    return digest(json.dumps(records,sort_keys=True,separators=(",",":")).encode())


def scene_inputs(j, n):
    src = safe(j, j/f"data/small_overlap/scan{n}")
    files = {}
    for p in src.rglob("*"):
        need(not p.is_symlink(), p)
        if p.is_file():
            files[p.relative_to(src).as_posix()] = checksum(safe(src,p))
    h = data_signature(files)
    need(h == DATA[n][0], "release digest")
    return h, files["mast3r/points.ply"]


def gt_signature(j,n):
    d = safe(j,j/"data/dtu_mesh_eval")
    names = (f"ObsMask/ObsMask{n}_10.mat", f"ObsMask/Plane{n}.mat", f"Points/stl/stl{n:03d}_total.ply")
    h = data_signature({name:checksum(safe(d,d/name)) for name in names})
    need(h == DATA[n][1], "GT digest")
    return h


def logs(off):
    meta, text = {}, {}
    for name in LOGS:
        f = safe(off,off/"logs"/name)
        text[name] = ""
        if f.is_file():
            with f.open("rb") as stream:
                st = os.fstat(stream.fileno())
                b = stream.read(st.st_size)
            meta[name] = dict(path=str(f), bytes=len(b), sha256=digest(b), mtime_ns=st.st_mtime_ns)
            text[name] = b.decode("utf8",errors="replace").replace("\r","\n")
    # A missing RC file means no observed return, including after interruption.
    rc = {}
    for phase in ("train","eval"):
        val = text[phase+".rc"].strip()
        rc[phase] = int(val) if re.fullmatch(r"-?\d+",val) else None
    return meta, text, rc


def configured_eval(j, file):
    # Replace three permitted literal assignments in an in-memory comparison
    # buffer only. Require byte identity everywhere else including loop order.
    lines = file.read_bytes().decode("utf8").splitlines(keepends=True)
    expected = {"dataset_root":str(j/"data"),"DTU":str(j/"data/dtu_mesh_eval"),"sfm_type":"mast3r_sfm"}
    original = {"dataset_root":"DTU_DATA_ROOT","DTU":"Path_to_the_GT_DTU_point_clouds","sfm_type":'"colmap_sfm"'}
    found = {}
    for i,line in enumerate(lines):
        hit = re.match(r"^(dataset_root|DTU|sfm_type)\s*=",line)
        if not hit:
            continue
        key = hit[1]
        node, = ast.parse(line).body
        need(isinstance(node,ast.Assign) and len(node.targets)==1 and key not in found, key)
        value = ast.literal_eval(node.value)
        need(isinstance(value,str), key)
        found[key] = value.rstrip("/") if key!="sfm_type" else value
        lines[i] = f"{key} = {original[key]}\n"
    need(found == expected, ("evaluation settings",found))
    need(digest("".join(lines).encode()) == PRISTINE_EVAL, "other evaluation driver edits")
    return dict(sha256=checksum(file), settings=found, pristine=PRISTINE_EVAL)


def source_audit(j,off,src,log):
    out = dict(commit_reference=COMMIT, scripts={}, checksums={}, errors=[])
    for name,h in PINS.items():
        try:
            actual = checksum(safe(src,src/name))
            out["scripts"][name] = actual
            need(actual == h, "digest differs")
        except Exception as e:
            out["errors"].append(f"{name}: {e}")
    item = "scripts/run_dtu_eval.py"
    try:
        out["evaluation_entry"] = configured_eval(j,safe(src,src/item))
    except Exception as e:
        out["errors"].append(f"{item}: {e}")
    for name in ("entries.sha","pristine.sha"):
        verified = {}
        for row in log[name].splitlines():
            hit = re.fullmatch(r"([0-9a-fA-F]{64})\s+\*?(.+)",row)
            if not hit:
                continue
            supplied = Path(hit[2].strip())
            try:
                need(".." not in supplied.parts, "relative parent path")
                candidates = [supplied] if supplied.is_absolute() else [src/supplied,off/supplied,j/supplied]
                path = next(p for p in candidates if j in p.parents and safe(j,p).is_file())
                actual = checksum(path)
                if path == src/item and hit[1].lower() == PRISTINE_EVAL:
                    need("evaluation_entry" in out, "unsupported evaluation settings")
                    verified[str(path)] = dict(pristine=PRISTINE_EVAL, configured=actual)
                else:
                    need(actual == hit[1].lower(), "digest differs")
                    verified[str(path)] = actual
            except Exception as e:
                out["errors"].append(f"{name} {supplied}: {str(e) or 'missing'}")
        out["checksums"][name] = verified
        if not verified:
            out["errors"].append("empty or missing "+name)
    return out


def ply(p, kind):
    """Bounded binary PLY read. Inspect every numeric vertex attribute.

    DP-GS uses plyfile for the 10k field and Open3D for its native meshes.
    Their binary triangle lists have fixed arity 3, checked per face below.
    """
    import numpy as np
    types = {"uchar":"u1","uint8":"u1","char":"i1","int8":"i1","float":"f4","float32":"f4",
             "double":"f8","float64":"f8","int":"i4","int32":"i4","uint":"u4","uint32":"u4",
             "short":"i2","ushort":"u2","int16":"i2","uint16":"u2"}
    with p.open("rb") as f:
        start = os.fstat(f.fileno())
        need(f.readline(32).strip() == b"ply", "PLY signature")
        fmt, part, props, face, sizes = None, None, [], None, {}
        while f.tell() < 65536:
            line = f.readline(4096)
            need(line, "incomplete PLY header")
            words = line.decode("ascii").split()
            if not words or words[0] in ("comment","obj_info"):
                continue
            if words[0] == "end_header":
                break
            if words[0] == "format":
                fmt = words[1]
            elif words[0] == "element":
                part = words[1]
                need(part in ("vertex","face") and part not in sizes, "unexpected PLY element")
                sizes[part] = int(words[2])
            elif words[0] == "property" and part == "vertex":
                props.append((words[2],"<"+types[words[1]]))
            elif words[0] == "property" and part == "face":
                need(face is None and words[1] == "list" and words[4] in ("vertex_index","vertex_indices"),
                     "unexpected triangle property")
                face = np.dtype([("count","<"+types[words[2]]),("indices","<"+types[words[3]],(3,))])
            else:
                raise ValueError("unsupported PLY header")
        else:
            raise ValueError("oversized header")
        need(fmt=="binary_little_endian" and list(sizes)[0]=="vertex" and sizes["vertex"]>0, "empty or invalid PLY")
        dtype = np.dtype(props)
        names = set(dtype.names)
        need({"x","y","z"} <= names, "XYZ")
        v, t = sizes["vertex"], sizes.get("face",0)
        if kind == "field":
            required = {"x","y","z","nx","ny","nz","opacity"}
            for prefix,count in (("f_dc_",3),("f_rest_",24),("scale_",3),("rot_",4)):
                required.update(f"{prefix}{i}" for i in range(count))
            need(names == required and t == 0, "SH2 field layout")
        else:
            need(t > 0 and face is not None, "missing triangles")
        need(f.tell()+v*dtype.itemsize+(t*face.itemsize if t else 0) == start.st_size, "partial or unexpected PLY")
        verts = np.fromfile(f,dtype,count=v)
        need(len(verts) == v, "truncated vertex array")
        bad = np.zeros(v,dtype=bool)
        columns = {}
        for k in dtype.names:
            if verts[k].dtype.kind == "f":
                invalid = ~np.isfinite(verts[k])
                if invalid.any():
                    columns[k] = int(invalid.sum())
                    bad |= invalid
        repeated = 0
        for i in range(0,t,65536):
            size = min(65536,t-i)
            block = np.fromfile(f,face,count=size)
            need(len(block)==size and (block["count"]==3).all(), "triangle block")
            ix = block["indices"]
            need(ix.min()>=0 and ix.max()<v, "triangle index")
            a,b,c = ix.T
            repeated += int(((a==b)|(a==c)|(b==c)).sum())
    out = hashed(p)
    need(start.st_mtime_ns == out["mtime_ns"] and start.st_size == out["bytes"], "PLY changed during read")
    return dict(out,vertices=v,faces=t,bad=int(bad.sum()),columns=columns,
                first_bad_row_zero_based=int(np.argmax(bad)) if bad.any() else None,
                repeated_index_faces=repeated)


def model_name(n):
    return f"output/DTU/scan{n}_mast3r_sfm_small_overlap"


def path_equal(src, value, want):
    return (src/Path(value)).resolve() == want


def expected_command(j,src,n,phase,items):
    """Compare tokens only, never run a command from the logs."""
    data = j/"data/small_overlap"
    model = src/model_name(n)
    mesh = model/"train/ours_10000/fuse_post.ply"
    if phase == "train":
        expected = ["-s",data/f"scan{n}","-m",model,"--dataset_name","DTU","--resolution","2",
                    "--iterations","10000","--sfm_type","mast3r_sfm","--opacity_decay",
                    "--depth_smooth_weight","0.03","--depth_propagation_iters","10"]
    elif phase == "mesh":
        expected = ["--model_path",model,"--dataset_name","DTU","--skip_test","--skip_train",
                    "--num_cluster","4" if n in (37,55,63,97) else "1","--voxel_size","0.002"]
    else:
        expected = ["--input_mesh",mesh,"--scan_id",str(n),"--dataset_dir",data,
                    "--DTU",j/"data/dtu_mesh_eval","--data_type","small_overlap"]
    return len(items)==len(expected) and all(path_equal(src,y,x) if isinstance(x,Path) else x==y
                                             for x,y in zip(expected,items))


def log_index(j,src,log):
    train, ev = log["train.log"], log["eval.log"]
    commands = {phase:[] for phase in ("train","mesh","eval")}
    chunks, buffered = {}, []
    children = list(CHILD.finditer(train))
    for i, hit in enumerate(children):
        phase = "train" if hit[1]=="Optimizing" else "mesh"
        n = int(hit[3])
        stop = children[i+1].start() if i+1 < len(children) else len(train)
        segment = train[hit.start():stop]
        if phase == "train" and (i==0 or children[i-1][1]=="Rendering"):
            # With redirected stdout a child's progress (stderr) can be
            # flushed before Optimizing (stdout). This allocation is serial.
            # Only borrow progress lines since the preceding renderer.
            prefix = train[children[i-1].end() if i else 0:hit.start()]
            if "Training progress:" in prefix:
                bars = [h[0] for h in BAR.finditer(prefix)]
                if bars:
                    segment = "\n".join([*bars,segment])
                    buffered.append(n)
        chunks.setdefault((phase,n),[]).append(segment)
    unknown = []
    for pattern,text in ((TRAIN,train),(EVAL,ev)):
        for hit in pattern.finditer(text):
            phase = ("train" if hit[2]=="train" else "mesh") if pattern is TRAIN else "eval"
            line = hit[0].strip()
            scene = re.search(r"output/DTU/scan(\d+)_mast3r_sfm_small_overlap\b",line)
            if not scene or int(scene[1]) not in PAPER:
                unknown.append(line[:400])
                continue
            n = int(scene[1])
            try:
                good = expected_command(j,src,n,phase,shlex.split(hit[3] if pattern is TRAIN else hit[1]))
            except ValueError:
                good = False
            commands[phase].append(dict(scan=n,line=line,match=good))
    starts = list(map(int,re.findall(r"Starting job on GPU \d+ with scene (\d+)",train)))
    ends = list(map(int,re.findall(r"Finished job on GPU \d+ with scene (\d+)",train)))
    order = {k:[x["scan"] for x in vals] for k,vals in commands.items()}
    triples = [list(map(float,match.groups())) for match in NUMBERS.finditer(ev)]
    triples = [t for t in triples if all(math.isfinite(x) for x in t)]
    markers = list(map(int,re.findall(r"(?:^|\n)(?:\S*/)?output/DTU/scan(\d+)_mast3r_sfm_small_overlap/"
                                       r"train/ours_10000/fuse_post\.ply\s*\ncull mesh", ev)))
    errors = {phase:[line[:300] for line in body.splitlines() if FAIL.search(line)]
              for phase,body in (("train",train),("eval",ev))}
    return dict(commands=commands,order=order,starts=starts,ends=ends,markers=markers,
                progress_preceding_stdout=buffered,
                train_batch_end="All blocks have been processed." in train, errors=errors,
                unknown_commands=unknown, numeric_lines=triples), chunks


def progress(segment):
    last, highest, elapsed, samples = {}, -1, None, 0
    for hit in BAR.finditer(segment):
        pos = int(hit[1])
        if pos > 10000 or pos%10:
            continue
        highest = max(highest,pos)
        elapsed = 0
        for val in hit[2].split(":"):
            elapsed = 60*elapsed+int(val)
        if pos==10000:
            continue
        vals = dict(re.findall(r"(Loss|Points|depth_prop|gt_normal|depth_smooth)=([^,\]\s]+)",hit[0]))
        if set(vals)==KEYS and vals["Points"].isdigit():
            samples += 1
            last[pos+10] = vals
    # set_postfix precedes update(10). A previous redraw at the same n
    # is superseded. Do not assign the unconfirmed last row of a live log.
    if highest < 10000:
        last.pop(highest+10,None)
    initial = re.search(r"Number of points at initialisation\s*:\s*(\d+)",segment)
    bad = {}
    for i,row in last.items():
        for k,val in row.items():
            if val.lower().lstrip("+-") in ("nan","inf","infinity"):
                bad.setdefault(k,i)
    return dict(bar=max(highest,0),display_rows=len(last),raw_postfix_lines=samples,
                first_display_nonfinite=bad, last=last.get(10000),
                initial_points=int(initial[1]) if initial else None, tqdm_elapsed_seconds=elapsed,
                display_missing=[i for i in range(10,highest+1,10) if i not in last],
                training_end="Training complete." in segment,
                saved_10000="[ITER 10000] Saving Gaussians" in segment)


def configuration(j,src,n,model):
    p = safe(model,model/"cfg_args")
    node = ast.parse(p.read_text(),mode="eval").body
    need(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=="Namespace"
         and not node.args and all(a.arg for a in node.keywords), "cfg_args syntax")
    c = {a.arg:ast.literal_eval(a.value) for a in node.keywords}
    expected = dict(dataset_name="DTU",sfm_type="mast3r_sfm",iterations=10000,resolution=2,
                    depth_propagation_iters=10,depth_smooth_weight=.03,opacity_decay=True,
                    sh_degree=2,start_checkpoint=None,images="images")
    need(all(k in c and c[k]==v for k,v in expected.items()), "training settings")
    need(path_equal(src,c["model_path"],model) and path_equal(src,c["source_path"],j/f"data/small_overlap/scan{n}"),
         "training input or model path")
    return dict(hashed(p),settings={k:c[k] for k in (*expected,"source_path","model_path")})


def field_artifacts(j,src,n,model,prog):
    h, initial_sha = scene_inputs(j,n)
    first = hashed(safe(model,model/"input.ply"))
    need(first["sha256"] == initial_sha,"MASt3R initial cloud")
    with Path(first["path"]).open("rb") as f:
        hit = re.search(rb"element vertex (\d+)", f.read(4096))
    need(hit and (prog["initial_points"] is None or int(hit[1]) == prog["initial_points"]), "initial count")
    cams = safe(model,model/"cameras.json")
    names = [row["img_name"] for row in json.loads(cams.read_bytes())]
    need(sorted(map(int,names)) == [22,25,28], "camera set")
    cfg = configuration(j,src,n,model)
    field = ply(safe(model,model/"point_cloud/iteration_10000/point_cloud.ply"),"field")
    if prog["last"] is not None:
        need(int(prog["last"]["Points"]) == field["vertices"], "display vs final field count")
    return dict(input=h,initial=first,initial_vertices=int(hit[1]),configuration=cfg,field=field,
                cameras=names,cameras_sha256=checksum(cams),
                cfg_to_field_mtime_seconds=(field["mtime_ns"]-cfg["mtime_ns"])/1e9)


def mesh_artifacts(folder):
    raw = ply(safe(folder,folder/"fuse.ply"),"mesh")
    post = ply(safe(folder,folder/"fuse_post.ply"),"mesh")
    need(raw["bad"]==post["bad"]==0 and post["faces"]<=raw["faces"] and
         post["vertices"]<=raw["vertices"], "nonfinite or inconsistent native mesh")
    return dict(raw=raw,post=post,retained_faces=post["faces"]/raw["faces"],
                raw_to_post_mtime_seconds=(post["mtime_ns"]-raw["mtime_ns"])/1e9)


def existing_result(j,folder,n,index):
    # Read the existing native results.json only. No score, resampling,
    # mesh conversion, or distance computation is performed by this audit.
    f = safe(folder,folder/"results.json")
    proof = hashed(f)
    stats = json.loads(f.read_bytes())
    keys = ("mean_d2s","mean_s2d","overall")
    need(set(stats)==set(keys) and all(type(v) in (int,float) and math.isfinite(v) and 0<=v<20
                                       for v in stats.values()),"invalid author result")
    need(abs((stats["mean_d2s"]+stats["mean_s2d"])/2-stats["overall"]) < 1.e-10,"CD consistency")
    matching = [i for i,line in enumerate(index["numeric_lines"])
                if all(abs(stats[k]-v)<1.e-10 for k,v in zip(keys,line))]
    converted = ply(safe(folder,folder/"culled_mesh.ply"),"mesh")
    need(converted["bad"]==0, "nonfinite converted mesh")
    vis = {k:hashed(safe(folder,folder/f"vis_{n:03d}_{k}.ply")) for k in ("d2s","s2d")}
    need(all(x["bytes"]>0 for x in vis.values()),"empty visual evidence")
    return dict(result_file=proof,metrics=stats,printed_matches=matching,converted=converted,
                visualizations=vis,gt=gt_signature(j,n),gap_mm=stats["overall"]-PAPER[n])


def status(started, terminal, failed, artifact, defects):
    if not started:
        return "not_run"
    if failed:
        return "failed"
    if not artifact:
        return "failed" if terminal else "open"
    if defects:
        return "unverified" if terminal else "open"
    return "complete"


def inspect(j,src,n,index,chunks,rc):
    folder = safe(src,src/model_name(n))
    export = safe(folder,folder/"train/ours_10000")
    logs = {k:chunks.get((k,n),[]) for k in ("train","mesh")}
    cmds = {k:[c for c in commands if c["scan"]==n] for k,commands in index["commands"].items()}
    sections = {k:(parts[-1] if parts else "") for k,parts in logs.items()}
    p = progress(sections["train"])
    row = dict(scan=n,model=str(folder),paper_mm=PAPER[n],progress=p,commands=cmds,
               status={},issues={},observed={})
    i = ORDER.index(n)
    later_train = any(v in index["starts"] or ("train",v) in chunks for v in ORDER[i+1:])
    later_eval = any(v in index["order"]["eval"] or v in index["markers"] for v in ORDER[i+1:])
    train_closed = rc["train"] is not None or index["train_batch_end"] or n in index["ends"] or later_train
    term = dict(train=train_closed or bool(cmds["mesh"]) or bool(logs["mesh"]),
                mesh=train_closed,eval=rc["eval"] is not None or later_eval)
    target = dict(train=safe(folder,folder/"point_cloud/iteration_10000/point_cloud.ply"),
                  mesh=safe(folder,export/"fuse_post.ply"),eval=safe(folder,export/"results.json"))
    start = dict(train=n in index["starts"] or bool(logs["train"]) or (folder/"cfg_args").is_file(),
                 mesh=bool(logs["mesh"]) or (export/"fuse.ply").is_file(),
                 eval=n in index["markers"] or (export/"culled_mesh.ply").is_file())
    prior = None
    for phase in ("train","mesh","eval"):
        errors = []
        here = target[phase].is_file()
        started = bool(start[phase] or cmds[phase] or here)
        complete_marker = (p["training_end"] if phase=="train" else
                           ("mesh post processed saved at " in sections["mesh"] if phase=="mesh" else here))
        failed = False
        if started:
            if len(cmds[phase])!=1 or not cmds[phase][0]["match"]:
                errors.append("missing, repeated or incorrect command")
            if phase in logs and len(logs[phase])!=1:
                errors.append("missing or repeated child output")
            if prior and row["status"][prior]!="complete":
                errors.append(prior+" not verified")
            if not complete_marker:
                errors.append("no end marker")
                if phase in sections and FAIL.search(sections[phase]):
                    failed = True
                    errors.append("child error in log")
            if not here:
                errors.append("no "+target[phase].name)
            elif term[phase] or complete_marker:
                try:
                    if phase == "train":
                        row["training"] = field_artifacts(j,src,n,folder,p)
                        if not p["saved_10000"] or p["bar"] != 10000:
                            errors.append("missing final progress or save")
                    elif phase == "mesh":
                        row["geometry"] = mesh_artifacts(export)
                        if "training" in row and row["geometry"]["raw"]["mtime_ns"] < row["training"]["field"]["mtime_ns"]:
                            errors.append("mesh predates field")
                    else:
                        out = existing_result(j,export,n,index)
                        row["evaluation"] = out
                        if not out["printed_matches"]:
                            errors.append("score missing from evaluation stdout")
                        if "geometry" in row and out["converted"]["mtime_ns"] < row["geometry"]["post"]["mtime_ns"]:
                            errors.append("converted mesh predates native mesh")
                except Exception as ex:
                    errors.append(f"{type(ex).__name__}: {ex}")
                    failed = term[phase]
        row["observed"][phase] = dict(start=started,closed=term[phase],artifact=here,end_marker=complete_marker)
        row["status"][phase] = status(started,term[phase],failed,here,errors)
        if errors:
            row["issues"][phase] = errors
        prior = phase
    row["complete"] = all(k=="complete" for k in row["status"].values())
    return row


def stats(rows,full=False):
    if not rows:
        return None
    values = [r["evaluation"]["metrics"]["overall"] for r in rows]
    paper = [r["paper_mm"] for r in rows]
    gaps = [x-y for x,y in zip(values,paper)]
    obs = fmean(values)
    reference = .85 if full else fmean(paper)
    return dict(n=len(rows),scans=[r["scan"] for r in rows],mean_cd_mm=obs,median_cd_mm=median(values),
                mean_d2s_mm=fmean(r["evaluation"]["metrics"]["mean_d2s"] for r in rows),
                mean_s2d_mm=fmean(r["evaluation"]["metrics"]["mean_s2d"] for r in rows),
                paper_reference_mm=reference,paper_rows_mean_mm=fmean(paper),
                gap_to_reference_mm=obs-reference,pct_vs_reference=100*(obs/reference-1.),
                mean_paired_gap_mm=fmean(gaps),median_paired_gap_mm=median(gaps),
                mean_absolute_gap_mm=fmean(map(abs,gaps)),lower=sum(g<-.005 for g in gaps),
                within_005mm=sum(abs(g)<=.005 for g in gaps),higher=sum(g>.005 for g in gaps))


def summary(rows,src,idx,rc):
    stages = {k:dict(Counter(r["status"][k] for r in rows)) for k in ("train","mesh","eval")}
    fields = [r for r in rows if r["status"]["train"]=="complete"]
    valid = [r for r in rows if r["complete"]]
    bad = lambda r:r["training"]["field"]["bad"]
    checks = dict(source=not src["errors"],all_scenes=len(valid)==len(ORDER),
                  train_exit=rc["train"]==0,eval_exit=rc["eval"]==0,train_end=idx["train_batch_end"],
                  starts=idx["starts"]==ORDER,ends=idx["ends"]==ORDER,
                  commands=all(order==ORDER for order in idx["order"].values()) and not idx["unknown_commands"],
                  no_error_lines=not any(idx["errors"].values()),
                  eval_rows=len(idx["numeric_lines"])==len(ORDER) and
                            all(i in r["evaluation"]["printed_matches"] for i,r in enumerate(rows)
                                if r["complete"]))
    ready = all(checks.values())
    return dict(complete=ready,checks=checks,stages=stages,validated_scores=len(valid),
                all_15=stats(valid,True) if ready else None,
                finite_descriptive=stats([r for r in valid if not bad(r)]) if ready else None,
                nonfinite_descriptive=stats([r for r in valid if bad(r)]) if ready else None,
                field_count=len(fields),field_rows=sum(r["training"]["field"]["vertices"] for r in fields),
                nonfinite_rows=sum(map(bad,fields)),nonfinite_scans=[r["scan"] for r in fields if bad(r)],
                visible_nonfinite_scans=[r["scan"] for r in fields if r["progress"]["first_display_nonfinite"]],
                incomplete_progress=[r["scan"] for r in fields if r["progress"]["display_rows"]!=1000])


def flat(row):
    p = row["progress"]
    tr,geo,ev = (row.get(k,{}) for k in ("training","geometry","evaluation"))
    field = tr.get("field",{})
    raw,post = geo.get("raw",{}),geo.get("post",{})
    metrics = ev.get("metrics",{}) if row["complete"] else {}
    return dict(scan=row["scan"],**row["status"],bar=p["bar"],postfix=p["display_rows"],
                initial_points=p["initial_points"],tqdm_seconds=p["tqdm_elapsed_seconds"],
                first_display_nonfinite=min(p["first_display_nonfinite"].values(),default=None),
                field_rows=field.get("vertices"),bad_rows=field.get("bad"),
                bad_fraction=field["bad"]/field["vertices"] if field else None,
                raw_vertices=raw.get("vertices"),raw_faces=raw.get("faces"),
                post_vertices=post.get("vertices"),post_faces=post.get("faces"),
                author_d2s_mm=metrics.get("mean_d2s"),author_s2d_mm=metrics.get("mean_s2d"),
                author_CD_mm=metrics.get("overall"),paper_mm=row["paper_mm"],
                gap_mm=ev.get("gap_mm") if metrics else None,field_sha=field.get("sha256"),
                mesh_sha=post.get("sha256"),results_sha=ev.get("result_file",{}).get("sha256"))


def brief(rows, report, detail):
    tags = {"not_run":"-","open":"~","complete":"Y","failed":"F","unverified":"?"}
    def val(x,fmt=""):
        return format(x,fmt) if x is not None else "-"
    rc = report["batch_rc"]
    a = report["summary"]
    lines = [f"OFFICIAL  train.rc={rc['train']} eval.rc={rc['eval']} source={int(a['checks']['source'])}",
             "TME  Y verified  - not run  ~ open  F failed  ? unverified",
             "  n TME  step    bad/field       faces   CD mm     gap mm"]
    for row in rows:
        r = flat(row)
        state = "".join(tags[r[k]] for k in ("train","mesh","eval"))
        points = f"{r['bad_rows']}/{r['field_rows']}" if r["field_rows"] else "-"
        lines.append(f"{r['scan']:3} {state} {r['bar']:5} {points:>14} {val(r['post_faces']):>9} "
                     f"{val(r['author_CD_mm'],'.6f'):>9} {val(r['gap_mm'],'+.6f'):>10}")
        if detail and state!="---":
            lines.append(f"  init={val(r['initial_points'])} rows={r['postfix']} "
                         f"bar_s={val(r['tqdm_seconds'])} rawF={val(r['raw_faces'])}")
            if r["author_CD_mm"] is not None:
                lines.append(f"  d2s={r['author_d2s_mm']:.6f} s2d={r['author_s2d_mm']:.6f} paper={r['paper_mm']:.2f}")
            for phase, reasons in row["issues"].items():
                if row["status"].get(phase)!="open":
                    lines.append(f"  {phase} {' | '.join(reasons)}"[:76])
    lines.append(f"verified={a['validated_scores']}/15 bad={a['nonfinite_rows']}/{a['field_rows']}")
    lines.append("bad scans "+(",".join(map(str,a["nonfinite_scans"])) or "-"))
    if a["complete"]:
        m = a["all_15"]
        lines.append(f"ALL15 CD={m['mean_cd_mm']:.6f} paper=.85 gap={m['gap_to_reference_mm']:+.6f} mm")
        lines.append(f"printed mean={m['paper_rows_mean_mm']:.6f} paired gap={m['mean_paired_gap_mm']:+.6f}")
    else:
        lines.append("PREVIEW  no all-15 statistic")
        if detail:
            lines.append(("pending "+" ".join(k for k,v in a["checks"].items() if not v))[:76])
    for msg in report["source"]["errors"]:
        lines.append(("  SOURCE "+msg)[:76])
    return lines


def save_json(path,obj):
    with path.open("x",encoding="utf8") as f:
        json.dump(obj,f,indent=2,allow_nan=False,sort_keys=True)
        f.write("\n")


def audit(j,off,src,dest,detail=False):
    began = time.time()
    observed,text,rc = logs(off)
    facts = source_audit(j,off,src,text)
    idx,chunks = log_index(j,src,text)
    rows = []
    for n in ORDER:
        try:
            row = inspect(j,src,n,idx,chunks,rc)
        except Exception:
            row = dict(scan=n,paper_mm=PAPER[n],complete=False,progress=progress(""),
                       status={k:"unverified" for k in ("train","mesh","eval")},
                       issues=dict(audit=[traceback.format_exc()]))
        rows.append(row)
        save_json(dest/f"scan{n}.json",row)
    report = dict(program=checksum(FILE),start=began,end=time.time(),root=str(src),source=facts,logs=observed,
                  batch_rc=rc,log_index=idx,summary=summary(rows,facts,idx,rc),
                  paper=dict(table="Table 1, DTU small overlap, Ours # MASt3R",url=REF,printed=.85,
                             per_scene=PAPER,transcribed_csv_sha256=PAPER_CSV),
                  protocol="Direct author batch, native fuse_post, author evaluation without a fixed sampler seed.",
                  caveats=["Batch commands call os.system without testing child return values. Child RC is unknown.",
                           "Open indicates an attempted operation without closure. Process liveness is not inferred.",
                           "Progress values are displayed every ten steps, rounded. Loss means image_loss.",
                           "The progress clock excludes setup. File mtime differences are not process wall times.",
                           "Nonfinite rows describe the saved field. A finite mesh or score does not clear that label.",
                           "This is not the unified comparison protocol. No Pile comparison is performed."])
    save_json(dest/"report.json",report)
    table = [flat(r) for r in rows]
    with (dest/"scenes.csv").open("x",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = brief(rows,report,detail)
    with (dest/"brief.txt").open("x",encoding="utf8") as f:
        for line in lines:
            print(line,file=f)
            print(line,flush=True)
    save_json(dest/"manifest.json", {p.name:checksum(p) for p in dest.iterdir() if p.is_file()})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail",action="store_true")
    parser.add_argument("--strict",action="store_true")
    a = parser.parse_args()
    j = Path(os.environ["J"])
    need(j.parent.name=="VRLab" and Path("/XYAIFS00/HOME") in j.parents and j.resolve(strict=True)==j,
         "job root")
    off = safe(j,j/"official-mast3r")
    src = safe(off,off/"DP-GS")
    need(src.is_dir() and safe(off,off/"logs").is_dir(),"deployment")
    need(Path(os.environ.get("OFF",off))==off and Path(os.environ.get("SRC0",src))==src,"deployment paths")
    safe(j,FILE)
    os.environ.update(OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
    if hasattr(os,"sched_getaffinity"):
        os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[-1:])
    dest = safe(j,j/f"out/R175/official-audit/{time.time_ns()}")
    dest.mkdir(parents=True)
    print("AUDIT",dest,flush=True)
    report = audit(j,off,src,dest,a.detail)
    if report["source"]["errors"] or (a.strict and not report["summary"]["complete"]):
        raise SystemExit(1)


if __name__=="__main__":
    main()

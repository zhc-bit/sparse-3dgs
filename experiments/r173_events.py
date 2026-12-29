"""Read-only DP-GS loss audit, CPU and Python standard library only.

python -Bu r173_events.py --scans 65 110 --arms D0 D1 official --detail
python -Bu r173_events.py --arms official --strict

Only completed training runs are parsed. Read the full TensorBoard scalar
streams without a reservoir or restart filtering. Preserve simple_value bits
directly, including NaN payloads and signed zero. A nonfinite loss is a finding,
not an invalid file. Results use a fresh J/out/R173/events/<time_ns>/ folder.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time

FILE = Path(__file__).absolute()
ARMS = ("D0", "D1", "official")
SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
STEPS = 10000
TAGS = {b"train_loss_patches/l1_loss": "l1", b"train_loss_patches/total_loss": "total"}
KEYS = tuple(TAGS.values())
COMMIT = "dc1ce835ea3c6bb7887333c50df7a13497a45c09"
TRAIN = "473bc983627b67783febeb0114dc1b5d9591abfd82c6c8eabfadf8e9b0a6e298"
QUEUE = "aa18e25dd38f1c38f137eaabda793882bcf4b4cdfd8f3f327aff9b3b39b0a854"
CAP = "e0d4b31a21d8c17324545da67b21ae01d44b56e0c6b713432ad2e5416af4b3db"
MONITOR = "593a42ce246ef500b9deca7123d246f9c8055db5b2c806a760bf5a20b95fb164"
CHILD = re.compile(rb"(Optimizing|Rendering)\s+\S*?output/DTU/scan(\d+)_mast3r_sfm_small_overlap\b")


def need(ok, why):
    if not ok:
        raise ValueError(str(why))


def safe(root, p):
    need(p.is_absolute() and root in p.parents and not p.is_symlink() and p.resolve() == p, p)
    return p


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(p):
    """Reject files replaced or changed during the read."""
    need(p.is_file(), p)
    before = p.stat()
    data = p.read_bytes()
    after = p.stat()
    stamp = lambda x: (x.st_dev, x.st_ino, x.st_size, x.st_mtime_ns, x.st_ctime_ns)
    need(stamp(before) == stamp(after) and len(data) == before.st_size, ("changing", p))
    return data, dict(path=str(p), bytes=len(data), sha256=digest(data), mtime_ns=before.st_mtime_ns)


def save(p, obj):
    b = obj if isinstance(obj, bytes) else (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2)+"\n").encode()
    with p.open("xb") as f:
        f.write(b)
    return dict(file=p.name, bytes=len(b), sha256=digest(b))


def _crc_entry(n):
    for _ in range(8):
        n = (n >> 1) ^ (0x82F63B78 if n & 1 else 0)
    return n


TABLE = tuple(map(_crc_entry, range(256)))


def crc32c(buf):
    value = 0xffffffff
    for b in buf:
        value = TABLE[(value ^ b) & 255] ^ (value >> 8)
    return value ^ 0xffffffff


def masked(buf):
    x = crc32c(buf)
    return (((x >> 15) | (x << 17)) + 0xa282ead8) & 0xffffffff


def frames(raw):
    need(crc32c(b"123456789") == 0xe3069283, "CRC32C self test")
    pos = 0
    while pos < len(raw):
        need(len(raw) - pos >= 16, ("truncated frame", pos))
        size, header = struct.unpack_from("<QI", raw, pos)
        need(masked(raw[pos:pos+8]) == header, ("length CRC32C", pos))
        end = pos + 12 + size
        need(end + 4 <= len(raw), ("truncated data", pos))
        chunk = raw[pos+12:end]
        need(masked(chunk) == struct.unpack_from("<I", raw, end)[0], ("payload CRC32C", pos))
        yield chunk
        pos = end + 4


def varint(buf, pos):
    v = 0
    for shift in range(0, 70, 7):
        need(pos < len(buf), "short varint")
        b = buf[pos]
        pos += 1
        v |= (b & 127) << shift
        if b < 128:
            need(v < 1 << 64, "wide varint")
            return v, pos
    raise ValueError("unterminated varint")


def fields(buf):
    pos = 0
    while pos < len(buf):
        key, pos = varint(buf, pos)
        number, wire = key >> 3, key & 7
        need(0 < number < 1 << 29, "bad field number")
        if wire == 0:
            v, pos = varint(buf, pos)
        else:
            if wire == 2:
                size, pos = varint(buf, pos)
            elif wire in (1, 5):
                size = 8 if wire == 1 else 4
            else:
                raise ValueError(("unexpected protobuf wire type", wire))
            need(pos + size <= len(buf), "short protobuf field")
            v, pos = buf[pos:pos+size], pos + size
        yield number, wire, v


def scalars(event):
    # TensorFlow Event.step=2, Event.summary=5, Summary.value=1.
    # Summary.Value.tag=1, simple_value=2 (wire type 5, binary32).
    step = summary = None
    for f, wire, v in fields(event):
        if f == 2:
            need(wire == 0 and step is None, "ambiguous Event.step")
            step = v
        elif f == 5:
            need(wire == 2 and summary is None, "ambiguous Event.summary")
            summary = v
    if summary is None:
        return
    for f, wire, item in fields(summary):
        if f != 1:
            continue
        need(wire == 2, "Summary.value")
        tag = word = None
        other = False
        for k, wt, value in fields(item):
            if k == 1:
                need(wt == 2 and tag is None, "ambiguous tag")
                tag = value
            elif k == 2:
                need(wt == 5 and word is None, "ambiguous simple_value")
                word = value
            elif k in (3, 4, 5, 6, 8):
                other = True
        if tag in TAGS:
            need(step is not None and word is not None and not other,
                 ("expected torch SummaryWriter simple_value", tag, step))
            yield TAGS[tag], step, word


def kind(word):
    bits, = struct.unpack("<I", word)
    if bits & 0x7f800000 != 0x7f800000:
        return "finite"
    if bits & 0x007fffff:
        return "nan"
    return "-inf" if bits >> 31 else "+inf"


def point(word):
    k = kind(word)
    bits, = struct.unpack("<I", word)
    return dict(bits=f"{bits:08x}", kind=k, value=struct.unpack("<f", word)[0] if k == "finite" else k)


def nearby(steps, radius):
    return sorted({j for i in steps for j in range(max(i-radius, 1), min(i+radius, STEPS)+1)})


def rows(words, steps):
    return [dict(step=i, **{k: point(words[k][i-1]) for k in KEYS}) for i in steps]


def parse(blobs):
    out = {k: {} for k in KEYS}
    validation = {k: dict(samples=0, duplicates=[], outside=[], out_of_order=[]) for k in KEYS}
    last = dict.fromkeys(KEYS, 0)
    files = []
    for data, rec in blobs:
        nr = 0
        count = Counter()
        for frame in frames(data):
            nr += 1
            for k, i, v in scalars(frame):
                q = validation[k]
                q["samples"] += 1
                count[k] += 1
                if not 1 <= i <= STEPS:
                    q["outside"].append(i)
                elif i in out[k]:
                    q["duplicates"].append(i)
                else:
                    out[k][i] = v
                if i < last[k]:
                    q["out_of_order"].append(i)
                last[k] = i
        need(nr > 0, ("empty event file", rec["path"]))
        files.append(dict(**rec, frames=nr, tags=dict(count)))
    for k, q in validation.items():
        q.update(missing=[i for i in range(1, STEPS+1) if i not in out[k]], unique=len(out[k]))
    ok = all(q["unique"] == q["samples"] == STEPS and not q["out_of_order"] for q in validation.values())
    result = dict(validation=validation, files=files, valid=ok)
    return result, ({k: [out[k][i] for i in range(1, STEPS+1)] for k in KEYS} if ok else None)


def stats(words, radius):
    result, steps = {}, set()
    for k, data in words.items():
        bad = [dict(step=i, **point(x)) for i, x in enumerate(data, 1) if kind(x) != "finite"]
        steps.update(x["step"] for x in bad)
        result[k] = dict(sha256=digest(b"".join(data)), bad=bad,
                         counts=dict(Counter(x["kind"] for x in bad)), first=bad[0]["step"] if bad else None)
    return dict(series=result, bad_steps=sorted(steps), neighborhood=rows(words, nearby(steps, radius)))


def compare(left, right, radius):
    metrics = {}
    centers = set()
    for k in KEYS:
        a, b = left[k], right[k]
        diff = [i for i, (x, y) in enumerate(zip(a, b), 1) if x != y]
        finite = [i for i in diff if kind(a[i-1]) == kind(b[i-1]) == "finite"]
        bad = [i for i, (x, y) in enumerate(zip(a, b), 1) if kind(x) != "finite" or kind(y) != "finite"]
        mismatch = [i for i in bad if kind(a[i-1]) != kind(b[i-1])]
        centers.update(diff[:1] + finite[:1] + bad)
        metrics[k] = dict(first_bits=next(iter(diff), None), different_bits=len(diff),
                          first_finite_bits=next(iter(finite), None), different_finite_bits=len(finite),
                          first100=sum(i <= 100 for i in diff), bad_union=bad, kind_disagreement=mismatch,
                          same_bits_at_bad=[i for i in bad if a[i-1] == b[i-1]])
    steps = nearby(centers, radius)
    first = min((v["first_bits"] for v in metrics.values() if v["first_bits"]), default=None)
    return dict(first_bits=first, identical_prefix=STEPS if first is None else first-1, metrics=metrics,
                D0=rows(left, steps), other=rows(right, steps))


def monitor(j, path, words, radius):
    data, proof = snapshot(safe(j, path))
    steps, empty, drift, bad = [], [], [], []
    first = None
    for line in data.splitlines():
        row = json.loads(line)
        event = row["event"]
        if event == "empty_final":
            empty.append(row["step"])
        if event == "first_nonfinite" and first is None:
            first = row["step"]
        if event != "step":
            continue
        i, m = row["step"], row["metrics"]
        need(i == len(steps)+1 and i <= STEPS, "D1 monitor step order")
        loss = float(m["loss"])
        v = words["total"][i-1]
        if math.isfinite(loss):
            same = struct.pack("<f", loss) == v
        else:
            same = kind(v) == ("nan" if math.isnan(loss) else "+inf" if loss > 0 else "-inf")
            bad.append(i)
        if not same:
            drift.append(i)
        steps.append(dict(step=i, loss=m["loss"], denom=m.get("denom"), view=row.get("view"),
                          near=row.get("near"), depth=m.get("normal_guided_depth_loss"), bad=row.get("bad")))
    need(len(steps) == STEPS and event == "complete", "incomplete D1 monitor")
    centers = set(bad+empty+drift[:1]) | {i for i, v in enumerate(words["total"], 1) if kind(v) != "finite"}
    return dict(file=proof, first_nonfinite_any=first, empty=empty, total_bad=bad, total_disagreement=drift,
                nonfinite_comparison="class only, JSON can lose NaN payloads",
                neighborhood=[steps[i-1] for i in nearby(centers, radius)])


def queued(j, n, arm):
    root = safe(j, j/f"out/{arm}/scan{n}")
    done = safe(root, root/"complete.json")
    if not done.is_file():
        return dict(status="pending" if root.exists() else "absent"), None
    raw, proof = snapshot(done)
    state = json.loads(raw)
    wd = safe(root, Path(state["attempt"]))
    need(wd.parent == root and re.fullmatch("attempt-[0-9]+", wd.name), "queue path")
    status, current = snapshot(safe(wd, wd/"status.json"))
    need(state == json.loads(status) and state["scan"] == n and state["mode"] == arm
         and state["status"] == "exported_unscored" and state["queue"] == QUEUE
         and state["commit"] == COMMIT and state["train"]["rc"] == state["extract"]["rc"] == 0
         and state["monitor"] == (MONITOR if arm == "D1" else None), "queue receipt")
    model = safe(wd, wd/"model")
    field = safe(model, model/"point_cloud/iteration_10000/point_cloud.ply")
    need(state["field"]["path"] == str(field) and field.is_file() and field.stat().st_size, "final field")
    rec = dict(complete=proof, attempt=current, source=state["source"], field_bad=state["field"]["bad"])
    if arm == "D1":
        cap = safe(j, Path(state["r174"]["driver"]))
        need(state["r174"] == dict(driver=str(cap), sha256=CAP, role="capture", seed=0)
             and digest(cap.read_bytes()) == CAP and state["trace"]["steps"] == STEPS, "D1 capture")
        rec["capture"] = state["r174"]
        driver = [str(cap), "_worker"]
    else:
        need("r174" not in state, "D0 capture")
        driver = ["train.py"]
    cmd = state["train"]["command"]
    need(cmd[1:] == ["-u", "-B", *driver, "-s", str(j/f"data/small_overlap/scan{n}"), "-m", str(model),
                     "--dataset_name", "DTU", "--resolution", "2", "--iterations", "10000", "--sfm_type",
                     "mast3r_sfm", "--opacity_decay", "--depth_smooth_weight", "0.03",
                     "--depth_propagation_iters", "10"], "training command")
    return rec, model


def official_index(j):
    off = safe(j, j/"official-mast3r")
    log = safe(off, off/"logs/train.log")
    if not log.is_file():
        return {}
    need(digest(safe(off, off/"DP-GS/train.py").read_bytes()) == TRAIN, "official train.py")
    # This log can grow while later scans run. Hash exactly the captured prefix.
    with log.open("rb") as f:
        size = os.fstat(f.fileno()).st_size
        buf = f.read(size)
    need(len(buf) == size, "short official log")
    proof = dict(path=str(log), prefix_bytes=size, prefix_sha256=digest(buf))
    chunks, index = list(CHILD.finditer(buf)), {}
    for i, h in enumerate(chunks):
        if h[1] != b"Optimizing":
            continue
        n = int(h[2])
        segment = buf[h.start():chunks[i+1].start() if i+1 < len(chunks) else len(buf)]
        index.setdefault(n, []).append(dict(log=proof, start=h.start(), bytes=len(segment), sha256=digest(segment),
                                          closed=b"Training complete." in segment))
    return index


def official(j, n, index):
    model = safe(j, j/f"official-mast3r/DP-GS/output/DTU/scan{n}_mast3r_sfm_small_overlap")
    chunk = index.get(n, [])
    need(len(chunk) <= 1, "multiple official training attempts")
    if not chunk or not chunk[0]["closed"]:
        return dict(status="pending" if model.exists() or chunk else "absent"), None
    field = safe(model, model/"point_cloud/iteration_10000/point_cloud.ply")
    need(field.is_file() and field.stat().st_size, "official final field missing")
    return dict(training=chunk[0], field=str(field), train_sha256=TRAIN), model


def audit(j, n, arm, index, dest, radius):
    rec, model = official(j, n, index) if arm == "official" else queued(j, n, arm)
    if model is None:
        return rec, None
    rec.update(model=str(model), status="invalid")
    try:
        paths = sorted(safe(model, p) for p in model.glob("events.out.tfevents.*"))
        need(paths, "no TensorBoard event files")
        blobs = [snapshot(p) for p in paths]
        rec["files"] = [r for _, r in blobs]
        check, words = parse(blobs)
        rec.update(check)
        need(paths == sorted(model.glob("events.out.tfevents.*")), "changed event file set")
        if words is None:
            rec.update(error="each series must contain exactly one ordered sample at every step 1..10000")
            return rec, None
        rec.update(stats(words, radius))
        if arm == "D1":
            rec["monitor"] = monitor(j, model.parent/"events.jsonl", words, radius)
        rec["binary"] = save(dest/f"scan{n}-{arm}.f32le", b"".join(b"".join(words[k]) for k in KEYS))
        rec["status"] = "audited"
        return rec, words
    except Exception as exc:
        rec["error"] = repr(exc)
        return rec, None


def brief(n, r, detail):
    def fmt(seq):
        return ",".join(map(str, seq[:5])) + (f"...({len(seq)})" if len(seq) > 5 else "") if seq else "-"
    lines = []
    for arm, a in r["arms"].items():
        if a["status"] != "audited":
            if a["status"] == "invalid" or detail:
                lines.append(f'{n:3d} {arm} {a["status"]} {a.get("error","")[:150]}'.rstrip())
            continue
        bad = lambda k: fmt([f'{b["step"]}:{b["kind"]}' for b in a["series"][k]["bad"]])
        s = f'{n:3d} {arm} 2x10000 L={bad("l1")} T={bad("total")}'
        if arm == "D1":
            z = a["monitor"]
            s += f' empty={fmt(z["empty"])} JSONdiff={fmt(z["total_disagreement"])}'
        lines.append(s)
        if detail:
            for q in a["neighborhood"][:24]:
                lines.append(f'  {q["step"]:5d} L {q["l1"]["value"]} T {q["total"]["value"]} {q["total"]["bits"]}')
    for arm, v in r["comparisons"].items():
        u = v["metrics"]
        delta = lambda k: f'{u[k]["first_bits"] or "-"}/{u[k]["different_bits"]}'
        lines.append(f'  D0/{arm} first/count L={delta("l1")} T={delta("total")} TbadDiff={fmt(u["total"]["kind_disagreement"])}')
    return lines


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--root", type=Path, default=os.environ.get("J"), help="must match the exported J")
    a.add_argument("--scans", nargs="+", type=int, choices=SCANS, default=SCANS, help="subset to audit this invocation")
    a.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    a.add_argument("--radius", type=int, default=2, help="steps on either side of an anomaly, 0..20")
    a.add_argument("--detail", action="store_true", help="print neighborhoods and pending scenes")
    a.add_argument("--strict", action="store_true", help="require every requested arm to be complete")
    args = a.parse_args()
    j = args.root
    need(j is not None and str(j) == os.environ.get("J") and j.is_absolute() and j.parent.name == "VRLab"
         and j == j.resolve(strict=True) and safe(j, FILE) == FILE, "install inside J under VRLab and export J")
    need(len(set(args.arms)) == len(args.arms) and len(set(args.scans)) == len(args.scans)
         and 0 <= args.radius <= 20, "duplicate selection or invalid radius")
    dest = safe(j, j/f"out/R173/events/{time.time_ns()}")
    dest.mkdir(parents=True, exist_ok=False)
    print("EVENTS", dest, flush=True)
    index, err = {}, None
    if "official" in args.arms:
        try:
            index = official_index(j)
        except Exception as exc:
            err = repr(exc)
    report = dict(script=digest(FILE.read_bytes()), command=sys.argv, start=time.time(), root=str(j),
                  scans=args.scans, arms=args.arms, radius=args.radius, reports={}, totals=Counter(),
                  binary="little-endian float32, first 10000 l1_loss then 10000 total_loss, step 1 first",
                  tags=[k.decode() for k in TAGS], interpretation=[
                      "Raw TensorBoard simple_value, all TFRecord length and payload CRC32C checked.",
                      "Signed zero and distinct NaN payloads differ in the bit comparison.",
                      "The two recorded scalar traces do not establish equal cameras, gradients or training states.",
                      "Monitor empty sets and scalar nonfinites are associations only.",
                      "Official training closure does not establish successful extraction or evaluation."])
    with (dest/"brief.txt").open("x", encoding="utf8") as f:
        for n in args.scans:
            r, streams = dict(scan=n, arms={}, comparisons={}), {}
            for arm in args.arms:
                try:
                    if arm == "official" and err:
                        raise ValueError(err)
                    rec, words = audit(j, n, arm, index, dest, args.radius)
                except Exception as exc:
                    rec, words = dict(status="invalid", error=repr(exc)), None
                r["arms"][arm] = rec
                report["totals"][rec["status"]] += 1
                if words is not None:
                    streams[arm] = words
            for arm in ("D1", "official"):
                if "D0" in streams and arm in streams:
                    r["comparisons"][arm] = compare(streams["D0"], streams[arm], args.radius)
            report["reports"][n] = save(dest/f"scan{n}.json", r)
            for line in brief(n, r, args.detail):
                print(line, flush=True)
                print(line, file=f, flush=True)
    report.update(brief=digest((dest/"brief.txt").read_bytes()), end=time.time())
    save(dest/"index.json", report)
    t = report["totals"]
    print("COUNTS", dict(t), flush=True)
    if t["invalid"] or (args.strict and t["audited"] != len(args.scans)*len(args.arms)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()

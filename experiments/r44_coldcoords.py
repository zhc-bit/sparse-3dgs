"""Losslessly factor duplicate S2D visualizations across the four development scenes of R4 and R10.
Every byte of coordinates and unmodified PLY header is checked before sharing. Preserve the original colors.
"""
from . import r44_cold as C
import os,json,zipfile,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold-s2d-1"
BASE4=ROOT/"sparse-round4/audit-1119582/c4-surface"
BASE10=ROOT/"sparse-round10/job-1221425/10A/dtu"
LIST={24:(11,139567314),37:(10,139488690),40:(10,118039053),106:(14,96193731)}
H=lambda x:hashlib.sha256(x).hexdigest()
def entries(n):
    assert n in LIST
    case=f"scan{n}";f=f"vis_{n:03d}_s2d.ply"
    a=[BASE4/"i3-matched"/case/"official"/f]
    if n in (24,106):a.append(BASE4/"c4-adaptive"/case/"official"/f)
    if n==106:a.append(BASE4/"c4-patch"/case/"official"/f)
    a.extend(BASE4/"c5-prefix"/case/f"cd-{g}-{k}"/f for g in (["global","local"] if n==106 else ["global"]) for k in ["prefix","vanilla"])
    a.extend(BASE10/m/case/"output"/f for m in ("grey_mid","low","reflect_mid","ring","union","wide","wide_mid"))
    assert len(set(a))==len(a)==LIST[n][0]
    return [C.safe(q) for q in a]
def relatives(n):return [str(q.relative_to(ROOT)) for q in entries(n)]
def identity(p):
    q=("metrics.json","dtueval-trace.json","mesh-in-dtu-mm.ply")
    return {i:C.sha(C.safe(p.parent/i)) for i in q}
def read_parts(p,n):
    sig=C.signature(p);assert sig[2]==LIST[n][1]
    x=p.read_bytes()
    assert C.signature(p)==sig and len(x)==sig[2]
    a=x.index(b"end_header\n")+11;assert a==210
    head=x[:a];rows=head.splitlines()
    assert len(rows)==11 and rows[0:2]==[b"ply",b"format binary_little_endian 1.0"] and rows[-1]==b"end_header"
    assert rows[3].startswith(b"element vertex ") and len(x)==210+27*int(rows[3].split()[-1])
    assert rows[4:10]==[("property "+i).encode() for i in ("double x","double y","double z","uchar red","uchar green","uchar blue")]
    v=np.frombuffer(x,np.uint8,offset=a).reshape(-1,27)
    return head,v[:,:24].tobytes(),v[:,24:].tobytes(),dict(source=str(p.relative_to(ROOT)),sig=sig,raw=H(x),keep=identity(p))
def zipfile_for(n):return C.safe(HOME/f"scan{n}.zip")
def record_for(n):return C.safe(HOME/f"scan{n}.json")
def make(n):
    rec=record_for(n);dst=zipfile_for(n)
    if rec.exists():return
    if dst.exists():raise RuntimeError("unrecorded archive")
    items=[]
    def write(f):
        with zipfile.ZipFile(f,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
            for j,p in enumerate(entries(n)):
                a,x,c,m=read_parts(p,n)
                if j==0:
                    header=a;coords=x
                    z.writestr("head",header);z.writestr("xyz",coords)
                else:assert x==coords and a==header
                z.writestr(f"{j}.rgb",c);items.append(m)
    C.publish(dst,write)
    doc=dict(n=n,files=items,archive=C.sha(dst),size=C.signature(dst)[2],source=C.sha(Path(__file__)),helper=C.sha(Path(C.__file__)))
    C.publish(rec,lambda f:f.write((json.dumps(doc,sort_keys=True)+"\n").encode()))
def check(n,require,one=None,out=None):
    rec=record_for(n);dst=zipfile_for(n)
    C.signature(rec);sig=C.signature(dst)
    q=json.loads(rec.read_bytes())
    assert q["n"]==n and q["archive"]==C.sha(dst) and q["size"]==sig[2]<LIST[n][1]*2
    assert q["source"]==C.sha(Path(__file__)) and q["helper"]==C.sha(Path(C.__file__))
    assert relatives(n)==[r["source"] for r in q["files"]]
    loaded=0
    with zipfile.ZipFile(dst,"r") as z:
        assert z.namelist()==["head","xyz"]+[f"{i}.rgb" for i in range(LIST[n][0])]
        head=z.read("head");xyz=np.frombuffer(z.read("xyz"),np.uint8).reshape(-1,24)
        inter=np.empty((len(xyz),27),np.uint8);inter[:,:24]=xyz
        for j,m in enumerate(q["files"]):
            if one is not None and m["source"]!=one:continue
            p=C.safe(ROOT/m["source"]);assert identity(p)==m["keep"]
            inter[:,24:]=np.frombuffer(z.read(f"{j}.rgb"),np.uint8).reshape(-1,3)
            h=hashlib.sha256(head);h.update(inter);assert h.hexdigest()==m["raw"]
            assert len(head)+inter.size==m["sig"][2]==LIST[n][1]
            if require:assert p.exists() and C.signature(p)==m["sig"]
            if p.exists():assert C.signature(p)[2]==LIST[n][1] and C.sha(p)==m["raw"]
            if out is not None:
                assert one and not p.exists()
                out.write(head);out.write(memoryview(inter));os.fchmod(out.fileno(),m["sig"][4])
                os.utime(out.fileno(),ns=(m["sig"][3],m["sig"][3]))
            loaded+=1
    assert loaded==(1 if one else LIST[n][0]) and C.signature(dst)==sig and C.sha(dst)==q["archive"]
    print("S2D_CHECK",n,loaded,sig[2],sum(p.exists() for p in entries(n)),flush=True)
    return q
def pin():
    return H(json.dumps([(n,C.sha(record_for(n))) for n in LIST]).encode())
def main():
    assert __debug__ and ROOT in Path.cwd().resolve().parents and HOME.parent.resolve(strict=True)==HOME.parent
    cmd=argparse.ArgumentParser()
    cmd.add_argument("action",choices=("pack","verify","release","check","restore"))
    cmd.add_argument("--seal");cmd.add_argument("--one")
    a=cmd.parse_args()
    if a.action=="pack":HOME.mkdir(exist_ok=True)
    assert HOME.resolve(strict=True)==HOME and HOME.is_dir()
    assert sum(t*b for t,b in LIST.values())==5457230118 and sum(t for t,b in LIST.values())==45
    if a.action in ("release","check","restore"):assert a.seal==pin()
    if a.action=="restore":
        matches=[n for n in LIST if a.one in relatives(n)];assert len(matches)==1
        n=matches[0];p=C.safe(ROOT/a.one);assert not p.exists()
        C.publish(p,lambda f:check(n,False,a.one,f));check(n,False,a.one)
        return
    assert not a.one
    if a.action=="pack":
        for n in LIST:make(n)
    seal=pin()
    data=[check(n,a.action in ("pack","verify")) for n in LIST]
    total=sum(m["sig"][2] for d in data for m in d["files"])
    compressed=sum(d["size"] for d in data)
    assert total==5457230118 and compressed<total and pin()==seal
    if a.action=="release":
        assert seal==a.seal
        for doc in data:
            n=doc["n"];dst=zipfile_for(n)
            assert C.sha(dst)==doc["archive"] and pin()==a.seal
            for p,m in zip(entries(n),doc["files"]):
                assert m["source"]==str(p.relative_to(ROOT)) and m["keep"]==identity(p)
                if p.exists():
                    assert C.signature(p)==m["sig"] and C.sha(p)==m["raw"]
                    assert C.signature(p)==m["sig"]
                    p.unlink()
            assert not any(p.exists() for p in entries(n))
    print("S2D_RESULT",seal,total,compressed,total-compressed,a.action,flush=True)
if __name__=="__main__":main()

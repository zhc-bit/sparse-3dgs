"""44R AA. Keep Risk4 in place. Six historical R34 variants share a byte-identical geometry prefix.
Store each group as an independent uncompressed ZIP of already deflated byte strings. Recover the exact original NPZ.
"""
from . import r44_cold as C
import hashlib,json,os,sys,zipfile,io
from pathlib import Path
ROOT=C.ROOT
HOME=ROOT/"sparse-round44/job-18193332/reports/cold-34-parts-1"
BASE=ROOT/"sparse-round34/job-1494311"
NAMES=("Bound","Expected1","Expected4","Interval1","Interval4","Risk1")
BATCH={"W":[(f"34W{k}",n) for k in "DF" for n in (24,37,40,106)],"Y":[(f"34Y{k}",n) for k in "DF" for n in (55,63,65,69,83,97)]}
DIG=lambda b:hashlib.sha256(b).hexdigest()
SIZE={"34WD":2370854090,"34WF":2457871923,"34YD":3610967540,"34YF":3686869247}
def put(p,data):
    val=json.dumps(data,sort_keys=True,indent=2).encode()
    if not p.exists():C.publish(p,lambda f:f.write(val))
    assert C.safe(p).read_bytes()==val
def folder(tag,n):
    assert (tag,n) in BATCH["W"]+BATCH["Y"] and tag in SIZE
    p=BASE/tag/f"scan{n}"
    assert p.resolve(strict=True)==p and p.is_dir()
    return p
def aux(tag,n):
    return HOME/(tag+"-"+str(n)+".zip")
def baseline(src):
    p=C.safe(src/"sealed.json");m=json.loads(p.read_bytes())
    h=m["files"]["Risk4.npz"]
    assert C.sha(C.safe(src/"Risk4.npz"))==h
    return m["files"],dict(sealed=C.sha(p),risk=h)
def inventory(key):
    seq={};size={};total=0
    for tag,n in BATCH[key]:
        src=folder(tag,n)
        assert set(f.name for f in src.glob("*.npz"))=={k+".npz" for k in (*NAMES,"Risk4")}
        expected,info=baseline(src)
        size[tag]=size.get(tag,0)+(src/"Risk4.npz").stat().st_size
        group={};head=None
        for name in NAMES:
            f=name+".npz";p=src/f;stat=C.signature(p)
            assert 50000000<stat[2]<132000000
            stage=C.safe(src/(name+"-stage.json"))
            status=json.loads(stage.read_bytes())["state"]
            assert expected[f]==status["sha"] and status["nbytes"]==stat[2]
            assert expected.get(stage.name,C.sha(stage))==C.sha(stage)
            raw=p.read_bytes()
            assert DIG(raw)==expected[f] and C.signature(p)==stat
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                items=z.infolist()
                assert [t.filename for t in items[:4]]==["xyz.npy","quat.npy","scale.npy","reference.npy"]
                assert len(items)>=6 and items[4].filename=="axis.npy"
                off=items[4].header_offset
                assert off>15000000 and off<len(raw)
            if head is None:head=raw[:off]
            assert raw[:off]==head
            group[name]=dict(hash=expected[f],stamp=stat,stage=C.sha(stage),tail=DIG(raw[off:]))
            size[tag]+=len(raw);total+=len(raw)
        seq[aux(tag,n).name]=dict(tag=tag,scan=n,root=str(src.relative_to(ROOT)),prefix=DIG(head),length=len(head),guard=info,files=group)
    assert len(seq)==len(BATCH[key]) and all(t==SIZE[k] for k,t in size.items())
    return dict(parts=seq,total=total,batch=key,program=C.sha(Path(__file__)),codec=C.sha(Path(C.__file__)))
def whole(info,k):
    src=folder(info["tag"],info["scan"])
    assert k in NAMES and str(src.relative_to(ROOT))==info["root"]
    f=src/(k+".npz");r=info["files"][k]
    assert C.sha(C.safe(src/(k+"-stage.json")))==r["stage"]
    assert C.signature(f)==r["stamp"]
    raw=f.read_bytes()
    assert C.signature(f)==r["stamp"] and DIG(raw)==r["hash"]
    off=info["length"]
    assert DIG(raw[:off])==info["prefix"] and DIG(raw[off:])==r["tail"]
    return raw
def pack(key):
    data=inventory(key)
    file=HOME/("packed-"+key+".json")
    assert not file.exists()
    for name,info in data["parts"].items():
        d=aux(info["tag"],info["scan"]);assert name==d.name
        def writer(fp):
            with zipfile.ZipFile(fp,"w",compression=zipfile.ZIP_STORED,allowZip64=True) as z:
                for j,k in enumerate(NAMES):
                    raw=whole(info,k);a=info["length"]
                    if not j:z.writestr("geometry.prefix",raw[:a])
                    z.writestr(k+".tail",raw[a:])
        if not d.exists():C.publish(d,writer)
        info["packed"]=C.sha(d);info["bytes"]=C.signature(d)[2]
        assert info["bytes"]<sum(x["stamp"][2] for x in info["files"].values())
        print("AA_PACK",name,info["bytes"],flush=True)
    put(file,data);print("AA_MANIFEST",key,C.sha(file),data["total"],flush=True)
def read(key,pin):
    p=C.safe(HOME/("packed-"+key+".json"))
    assert C.sha(p)==pin and len(pin)==64
    data=json.loads(p.read_bytes())
    assert data["program"]==C.sha(Path(__file__)) and data["codec"]==C.sha(Path(C.__file__))
    assert data["batch"]==key and set(data["parts"])=={aux(t,n).name for t,n in BATCH[key]}
    return data
def audit(key,pin,mode,one=None):
    data=read(key,pin);count=orig=net=0
    for tag,n in BATCH[key]:
        src=folder(tag,n);dest=C.safe(aux(tag,n));info=data["parts"][dest.name]
        assert info["tag"]==tag and info["scan"]==n and info["root"]==str(src.relative_to(ROOT))
        assert set(info["files"])==set(NAMES)
        expected,guard=baseline(src);assert guard==info["guard"]
        sig=C.signature(dest)
        assert sig[2]==info["bytes"] and C.sha(dest)==info["packed"]
        net+=sig[2]
        with zipfile.ZipFile(dest) as z:
            assert z.namelist()==["geometry.prefix"]+[arm+".tail" for arm in NAMES]
            head=z.read("geometry.prefix")
            assert DIG(head)==info["prefix"] and len(head)==info["length"]
            for arm in NAMES:
                f=C.safe(src/(arm+".npz"));r=info["files"][arm]
                if mode=="restore" and str(f.relative_to(ROOT))!=one:continue
                tail=z.read(arm+".tail");raw=head+tail
                assert DIG(tail)==r["tail"] and DIG(raw)==r["hash"]==expected[f.name] and len(raw)==r["stamp"][2]
                assert C.sha(C.safe(src/(arm+"-stage.json")))==r["stage"]
                count+=1;orig+=len(raw)
                if mode=="verify":assert whole(info,arm)==raw
                if mode=="check" and f.exists():assert C.sha(f)==r["hash"]
                if mode=="restore":
                    if not f.exists():
                        def restore(out):
                            out.write(raw);out.flush()
                            os.fchmod(out.fileno(),r["stamp"][4])
                            os.utime(out.fileno(),ns=(r["stamp"][3],r["stamp"][3]))
                        C.publish(f,restore)
                    assert C.sha(f)==r["hash"]
                if mode=="release" and f.exists():
                    assert C.signature(dest)==sig and whole(info,arm)==raw
                    assert C.sha(C.safe(src/"sealed.json"))==info["guard"]["sealed"]
                    assert f.parent==src and f.name==arm+".npz" and C.signature(f)==r["stamp"]
                    f.unlink()
                if mode=="release":assert not f.exists()
        assert C.signature(dest)==sig and C.sha(dest)==info["packed"]
        print("AA_DONE",mode,tag,n,count,flush=True)
    if mode=="restore":assert count==1
    else:assert count==len(BATCH[key])*6 and orig==data["total"] and orig>net
    print("AA_VERIFIED",key,mode,count,orig,net,orig-net,pin,flush=True)
if __name__=="__main__":
    assert __debug__ and Path.cwd().resolve().is_relative_to(ROOT)
    mode,key,*args=sys.argv[1:]
    assert mode in ("pack","verify","release","check","restore") and key in BATCH
    assert HOME.resolve()==HOME and ROOT in HOME.parents
    HOME.mkdir(exist_ok=True)
    assert HOME.resolve(strict=True)==HOME
    if mode=="pack":
        assert not args
        pack(key)
    else:
        assert len(args)==1+int(mode=="restore")
        audit(key,args[0],mode,args[1] if mode=="restore" else None)

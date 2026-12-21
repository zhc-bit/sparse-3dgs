"""46P4. After the globally sealed predictions, replay unchanged K5 and DPS, then measure edits and residuals separately."""
from . import r46_dpreadout as X, r46_dpimages as F
from .r46_dpreadout import D,V,I,B,rec,SIX,IDS,Path,table,np,torch,gc,argparse,time,os,cv2,TAGS,METHODS,GROUP
from .r33_full import structure
import math
IMAGES={"55":"31b51da43ae0e3737f7dcde1cd60ceecb87f522e7d648e2eb31393117e3e014a","63":"403d203acf3bf335842311e996a49d5082c52fbdc465a31969c34acec62db476","65":"38ee6cd8740165953c4a2a5596d7b2a318eee73dee6d0567bc54b77d356feead","69":"9a17376ee3eccb7e17df397b5e3a4622cd35c60ac4778d59910552b665885535","83":"5dc0926838f398deaf63db7c2a6273233e7c45b8f470c843c9dc16575900aa8d","97":"b1c0af15b3a8c8165bb87e691d6dc3f3ef2abc49bb5b50b6850a62cc30e7e755"}
BINS=("joint","onlyK","onlyD","covered")
def locked(t,h):
    d=X.where(t,"lock");rec.match(d/"verified.json",h)
    q=rec.verify(d)["request"]
    assert q==dict(pins=q["pins"],**X.spec(t))==rec.read(d/"request.json")
    assert set(q["pins"])==set(map(str,SIX))
    for g,ns in GROUP.items():
        for n in ns:
            pins=q["pins"][str(n)];assert set(pins)==set(TAGS)
            for tag in TAGS:
                p=X.where(t,"pred",n,tag);rec.match(p/"verified.json",pins[tag])
                v=rec.verify(p)["request"];assert v["scan"]==n and v["model"]==tag and v["gpu"]==g and v["lock"]==X.H
    return q
def masks(t,n):
    values=[]
    for tag in TAGS:
        p=X.where(t,"pred",n,tag)
        with np.load(p/"empty.npz",allow_pickle=False) as f:
            b=f["bits"]
        assert b.shape==(25,240000) and b.dtype==np.uint8
        rows=table(p/"digest.csv");assert len(rows)==25 and all(I.sha(z)==r["mask"] for r,z in zip(rows,b))
        values.append({int(x["camera"]):z for x,z in zip(rows,b)})
    assert len(values[0])==25 and set(values[0])==set(values[1])
    return values
def original(n,tag):
    prev=D.home("paired1")/"images"/f"scan{n}"
    rec.match(prev/"verified.json",IMAGES[str(n)]);q=rec.verify(prev)["request"]
    assert q["lock"]==X.H
    if tag=="DPS":
        a=table(prev/"metrics.csv");b=table(prev/"replay.csv");k="DPP"
    else:
        p=I.K5/"build1/read"/f"scan{n}"
        rec.match(p/"verified.json",q["source"]);rec.verify(p)
        a=table(p/"metrics.csv");b=table(p/"hash.csv");k="K5"
    m={(int(i["camera"]),i["part"]):i for i in a if i["arm"]==k}
    h={int(i["camera"]):i for i in b if i["arm"]==k}
    assert len(m)==75 and len(h)==25
    return m,h
def cells(banks,i,z,tag,fg):
    def unpack(b):
        a=np.unpackbits(b[i],bitorder="little").reshape(1200,1600)
        return torch.as_tensor(a,device=fg.device,dtype=torch.bool)
    k,d=map(unpack,banks)
    assert torch.equal(z,k if tag=="K5" else d)
    areas=[k&d,k&~d,d&~k,~k&~d]
    idx=(2*(k.to(torch.int32)==0)+(d.to(torch.int32)==0)).int()
    assert all(torch.equal(idx==s,m) for s,m in enumerate(areas))
    ids=(idx+4*(~fg).int()).long().view(-1)
    counts=torch.bincount(ids,minlength=8)
    assert counts.sum()==1920000
    return ids,counts.cpu().tolist()
def calc(frame,truth,areas,ids,counts):
    err=(frame-truth).square().mean(-1).double()
    ss=structure(truth,frame)
    # Sum eight disjoint subsets with fixed reductions. No scatter-add over floating values.
    a=err.reshape(-1)
    result={};total=0.
    for r in range(8):
        name=("F_" if r<4 else "O_")+BINS[r%4]
        s=float(torch.where(ids==r,a,0.).sum());assert 0.<=s<=counts[r]+1.e-5
        result[name+"_n"]=counts[r];result[name+"_sse"]=s;total+=s
    assert abs(float(err.sum())-total)<1.e-7
    for part in ("whole","fg"):
        mask,windows=areas[part]
        n=int(mask.sum());val=float(err[mask].mean())
        assert 0.<val and n>0
        result[part+"_psnr"]=-10.*math.log10(val)
        result[part+"_ssim"]=float(ss[windows].double().mean())
        result[part+"_n"]=n;result[part+"_mse"]=val
    assert result["fg_n"]==sum(counts[:4])
    return result
@torch.no_grad()
def score(t,n,g,tag,h,q):
    b=D.locked("paired1",X.H)[str(n)]
    config=X.config(t,n,tag,g);pp=X.where(t,"pred",n,tag)
    rec.verify(pp,config);rows=table(pp/"digest.csv");banks=masks(t,n)
    base,hashes=original(n,tag)
    bank,_,_,proof=F.base(n,b["K5"])
    frames={i:(k,e,im,y,s) for i,k,e,im,y,s in bank}
    d=X.where(t,"score",n,tag)
    request=dict(scan=n,model=tag,tag=t,lock=h,pred=q["pins"][str(n)][tag],images=IMAGES[str(n)],
            truth=proof["truth"],script=rec.sha(Path(__file__)),ssim=rec.sha(Path(structure.__code__.co_filename)),regions=list(BINS))
    if not (d/"verified.json").exists():
        rec.put(d/"request.json",request);result=[];replayed=[];start=time.monotonic()
        for r,bits,x,z,values,k,e,raw in X.scene(config):
            i=r["camera"]
            assert rows[len(replayed)]=={u:str(v) for u,v in r.items()}
            assert all(hashes[i][a]==r[a] for a in ("alpha","rgb","z"))
            if tag=="K5":assert hashes[i]["id"]==r["id"]
            replayed.append(r)
            kk,ee,im,y,areas=frames[i]
            assert np.array_equal(kk,k) and np.array_equal(ee,e)
            ids,counts=cells(banks,i,z,tag,areas["fg"][0])
            assert np.array_equal(bits,banks[TAGS.index(tag)][i])
            fixed={}
            for key,c in values.items():
                target=X.apply(x,z,c)
                assert I.sha(target.cpu().numpy())==r["output_"+key]
                row=calc(target,im,areas,ids,counts)
                if key=="Black":
                    for part in ("whole","fg"):
                        ref=base[i,part]
                        for f in ("psnr","ssim","mse"):
                            assert abs(row[part+"_"+f]-float(ref[f]))<1.e-8,(n,i,part,f,ref[f],row[part+"_"+f])
                    fixed=row
                for area in ("F","O"):
                    for zone in ["covered","onlyD" if tag=="K5" else "onlyK"]:
                        col=area+"_"+zone+"_sse"
                        assert row[col]==fixed[col]
                result.append(dict(scan=n,camera=i,arm=tag,mode=key,empty=int(z.sum()),**row))
        assert len(rows)==len(replayed)==25 and len(result)==150
        rec.table(d/"replay.csv",replayed);rec.table(d/"metrics.csv",result)
        rec.seal(d,request,[d/u for u in ("request.json","metrics.csv","replay.csv")],seconds=time.monotonic()-start)
    rec.verify(d,request)
    print("FILL_SCORE",n,tag,rec.sha(d/"verified.json"),flush=True)
def test():
    dev="cuda"
    y,x=torch.meshgrid(torch.arange(1200,device=dev),torch.arange(1600,device=dev),indexing="ij")
    a=(x%3==0);b=(y%5==2);fg=((x+y)%2==0)
    bags=[{0:np.packbits(z.cpu().numpy().ravel(),bitorder="little")} for z in (a,b)]
    for tag,z in zip(TAGS,[a,b]):
        ids,counts=cells(bags,0,z,tag,fg)
        assert all(n>0 for n in counts)
        t=torch.stack([x.float()/1600.,y.float()/1200.,(x%5).float()/5.],dim=2)
        u=t*.6;u[z]=0.
        blank=torch.ones_like(fg)
        r=calc(u,t,dict(whole=(blank,blank[5:-5,5:-5]),fg=(fg,fg[5:-5,5:-5])),ids,counts)
        assert r["whole_n"]==1920000 and r["fg_n"]==960000
        assert abs(r["whole_mse"]-float(((t-u)**2).mean(-1).double().mean()))<1.e-12
        for name,q in zip(BINS,[a&b,a&~b,b&~a,~a&~b]):
            assert int(q.sum())==r["O_"+name+"_n"]+r["F_"+name+"_n"]
    print("FILL_SCORE_TEST",len(bags),8,rec.sha(Path(__file__)),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=["test","score"])
    p.add_argument("--model",choices=TAGS);p.add_argument("--tag",default="read1");p.add_argument("--gpu",choices=GROUP)
    p.add_argument("--pin");a=p.parse_args();assert __debug__;cv2.setNumThreads(1);torch.set_num_threads(2)
    if a.cmd=="test":test()
    else:
        assert os.environ["CUDA_VISIBLE_DEVICES"]==a.gpu
        X.init(a.model);q=locked(a.tag,a.pin)
        for n in GROUP[a.gpu]:score(a.tag,n,a.gpu,a.model,a.pin,q);gc.collect();torch.cuda.empty_cache()

"""46K5. Validate scene and timing comparisons against the prior compact reader."""
from . import r46_kviews as U,r46_kgeo as Mesh,r46_packlock as J
from .r46_kviews import D as P,G,rec,Path,table,mean,argparse,np
SEALS={"LOCK0":"f8b05dde2448cf2f1cfab085223b98cd4f5ad407fbd55bc5333e14deceb8a514","LOCK1":"d0ae87ac6de27cc0d0b600da7a6055eb8764f4f8fc668f9814f523759265d414","TIME0":"9c9aba694ccebfb5cff77f99ea8695a69925e79a9cf85625510b67f77d9d3295","TIME1":"d585be428744990899c3c1657079133e6cd262f50df2e335efdf4d4da9d4bb12"}
VIEWS={"55":"d5ee807c3161acac713e24ff39b6bdd18c94e93916a25dd56a624b69a4215118","63":"78769496b12dc5868326b08729b195214285b51a6477f727f60233fbf372a9a2","65":"09d4bb0a3b08a6516c30d21d85bc728158755bf6969a545b9febcab7989d7a35","69":"5f379e9727dc2e49b71b76719b863e165333f764a7fc7e8aaad38dd06d6ddb3c","83":"552631104cb094c6327587ea35c62301fe642ce3e441233208bd515bc6bb39e1","97":"386aff914d494482c07ef42e7df15434a2d527e134acf7f4f89c4d5de9ae72cc"}
PRIOR='93511ff1b8cc7399ad4572727f798d44d12a2fa3cb8051ce829a8100bd6a7234'
def geo(n,t,lock,obj):
    p=Mesh.root(t)/f'scan{n}/Native';q=rec.read(p/'ok.json')
    assert q['scan']==n and q['lock']==lock and q['key']=='Native'
    for f,h in q['files'].items():rec.match(p/f,h)
    assert rec.read(p/'lock.json',q['stamp'])['model']['source']==obj['files']['surface.ply']
    u=rec.read(p/'verified.json')['row']
    assert u['mesh']==obj['files']['surface.ply']['sha']
    v,=[x for x in rec.read(p/'region.json')['rows'] if x['zone']=='all']
    assert abs(float(v['cd'])-u['keep'])<1.e-8
    return v,rec.sha(p/'ok.json')
def select(z,n,**kw):
    y,=[x for x in z if int(x['scan'])==n and all(x[k]==str(v) for k,v in kw.items())]
    return y

def run(t):
    prior=J.root("pack1","report")/"all";rec.match(prior/"verified.json",PRIOR)
    old=rec.verify(prior)["request"]["source"];ref=table(prior/"compact.csv")
    quality=[];times=[];checks={};views=[];flat=[]
    for g in ("0","1"):
        j=SEALS["LOCK"+g];o=SEALS["TIME"+g]
        tm=P.root(t,"time")/g;rec.match(tm/"verified.json",o)
        v=rec.verify(tm)["request"]
        assert v["seal"]==j and v["tag"]==t and v["device"]==g and v["source"]==P.RUN
        assert v["code"]==rec.sha(Path(P.__file__))
        cur=P.locked(t,j);hist=J.locked("pack1",U.PINS[g])
        ot=J.root("pack1","time")/g;rec.match(ot/"verified.json",old[g]["time"])
        assert rec.verify(ot)["request"]["seal"]==U.PINS[g]==old[g]["compactLock"]
        tr=table(tm/"all.csv");assert len(tr)==18
        new=table(tm/"summary.csv");prev=table(ot/"summary.csv")
        for n in P.W.PART[g]:
            key=str(n);a=hist[key]["Native"];b=cur[key]["Native"];r=select(ref,n)
            assert a["source"]==b["source"] and a["hw"]==b["hw"] and b["gpu"]==a["gpu"]==g
            first=select(tr,n,cold=1,warm=0)
            assert first["measured"]==b["measured"] and first["field_sha"]==b["files"]["field.json"]["sha"]
            assert first["geometry"]==b["geometry"] and first["mesh"]==b["files"]["surface.ply"]["sha"]
            assert int(first["bytes"])==sum(b["files"][k]["bytes"] for k in P.D.PRODUCT)
            d=P.root(t,"read")/f"scan{n}";rec.match(d/"verified.json",VIEWS[key])
            q=rec.verify(d)["request"]
            assert q["scan"]==n and q["new"]==b and q["source"]==j and q["prior"]==old[g]["scans"][key]["views"]==U.HISTORY[key]
            u=table(d/"summary.csv");w=table(d/"metrics.csv")
            assert len(w)==150 and len({x["camera"] for x in w})==25
            grid,s=geo(n,t,j,b)
            model=dict(scan=n,gpu=g,bytes=int(first["bytes"]),first_s=float(first["field"]),cd=float(grid["cd"]),F1=float(grid["F1"]),F5=float(grid["F5"]))
            delta=dict(scan=n,gpu=g,cd=model["cd"]-float(r["cd"]))
            for col,label in (("psnr","fg_psnr"),("ssim","fg_ssim"),("whole_psnr","whole_psnr"),("whole_ssim","whole_ssim"),
                              ("L200","fg_L200"),("L5","fg_L5"),("miss","fg_miss_rate"),("hit5","fg_hit5"),("common_psnr","common_psnr")):
                part,k=label.split("_",1)
                for arm in ("J","K5"):
                    vals=[float(x[k]) for x in w if x["arm"]==arm and x["part"]==part]
                    v=float(select(u,n,arm=arm)[label])
                    assert len(vals)==25 and abs(mean(vals)-v)<1.e-7
                    if arm=="J":assert abs(float(r[col])-v)<1.e-6
                    else:model[col]=v;delta[col]=v-float(r[col])
            model["pass_all"]=int(abs(delta["L200"])<=.025 and abs(delta["psnr"])<=.01 and abs(delta["cd"])<=.005)
            assert all(np.isfinite(v) for k,v in delta.items() if k!="gpu")
            quality.append(model);flat.append(delta)
            checks[key]=dict(measured=b["measured"],grid=s,read=VIEWS[key])
            for z in sorted(int(x["camera"]) for x in w if x["arm"]=="K5" and x["part"]=="whole"):
                vals=dict(scan=n,camera=z)
                for part in ("whole","fg","common"):
                    for item in ("psnr","ssim","L200"):
                        metric=lambda arm:float(select(w,n,arm=arm,part=part,camera=z)[item])
                        vals[part+"_"+item]=metric("K5")-metric("J")
                views.append(vals)
            for mode in ("cold","resident"):
                row=dict(scan=n,gpu=g,mode=mode)
                p=select(new,n,mode=mode);q=select(prev,n,mode=mode)
                trials=[x for x in tr if int(x["scan"])==n and x["mode"]==mode]
                assert len(trials)==3
                for col in ("field","common","peak","sh_s","fit_s","depth_flow","weights","elapsed"):
                    z=float(p[col]);base=float(q[col]);assert abs(float(np.median([float(x[col]) for x in trials]))-z)<1.e-7
                    row[col]=z;row["prior_"+col]=base
                row.update({col:int(p[col]) for col in ("same_front","same_geo","same_mesh")})
                times.append(row)
    assert len(times)==12 and len(quality)==6 and len(views)==150
    dest=P.root(t,"report")/"all"
    req=dict(tag=t,pins=SEALS,previous=PRIOR,check=checks,limits=[.01,.025,.005],
         **G.protocol(__file__,P.__file__,Mesh.__file__,J.__file__,U.__file__))
    files=[]
    for name,rows in [("scores",quality),("delta",flat),("times",times),("paired",views)]:
        f=dest/(name+".csv");rec.table(f,rows);files.append(f)
    rec.seal(dest,req,files);rec.verify(dest,req)
    print("K5_REPORT",rec.sha(dest/"verified.json"),sum(x["pass_all"] for x in quality),flush=True)
if __name__=="__main__":
    assert __debug__;run("build1")

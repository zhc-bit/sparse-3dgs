"""45F24/44G46 scoring only. Preserve already sealed raw outputs. Namespace conflicting columns."""
from . import r44_realchoice as U
from .r44_realchoice import *
from unittest.mock import patch
PREVIOUS="cdb991ba25402d793a9fef50d810c3721cdbd619"
def review(t,k,h):
    assert rec.sha(Path(U.__file__))=="86cf1c57fc92806234d1829924de5892e5ca3cba8eef99c9bce319529f6dbac5" and h=="2074d76b91f935807d10814234cf92edfa9582dc2b5ee3c7488d826fa4456c63"
    def old(*args):
        cfg=config(*args);cfg["commit"]=PREVIOUS
        return cfg
    with patch.object(U,"config",old):return U.frozen(t,k,h)
def score(t,k,h):
    cfg,s,rows,logs=review(t,k,h)
    _,_,test,cam,_,_,_=W.prior(k[:-1],"band2",X.PINS[k])
    p=rec.checked(ROOT/t/"read2"/k);req=dict(**cfg,reader=rec.sha(Path(__file__)),lock=h,prediction=s,truth=rec.sha(test/"verified.json"))
    if not (p/"verified.json").exists():
        rec.put(p/"request.json",req);result=[];checks=[];interval=[]
        for info,x,z,low,a,it in data(k,cfg["f16"]):
            checks.extend(a);c,hw=cam[info["index"]]
            assert c["part"]==info["part"] and int(c["idx"])==info["camera"] and tuple(hw)==z.shape
            y=B.imgread(test/c["name"]).astype("f8")/255.;measure=L.region(z,low,y);edge=gradient(z,low,y)
            for r,b,d,aux in it:
                keep=aux["union"]
                row=dict(**info,**r)
                assert {f:str(q) for f,q in row.items()}==rows[len(result)]
                m=measure(b,None,d,False);m.pop("knownMAE")
                metric=edge(b)
                if row["method"]=="Jack":ref=metric["edge"]
                if row["method"] in NAMES[2:]:assert ref==metric["edge"]
                dot=power=0.
                if row["method"]=="Shrink":start=b.astype("f8");err0=m["zero"]
                if row["method"] in NAMES[3:]:
                    change=b.astype("f8")-start
                    power=float((change**2).sum()/3.);dot=float(((y[z]-start)*change).sum()/3.)
                    assert abs(err0-m["zero"]-2.*dot+power)<1.e-7
                err=((y[z]-b)**2).mean(-1)
                mapped=float(err[keep].sum());other=float(err[~keep].sum())
                if row["method"]=="Smooth":errS=err
                if row["method"]=="Best":errB=err
                if row["method"]=="Choose":
                    # A test-image upper reference, computed only after the four prediction locks.
                    v,pick,coef,gain=project(10.*(y[z]-aux["base"]),aux["basis"],aux["cell"],aux["size"])
                    oracle=np.clip(aux["base"]+.1*v,0.,1.).astype("f4")
                    p_oracle=float(measure(oracle,None,d,False)["psnr"])
                    oracleErr=((y[z]-oracle)**2).mean(-1)
                    share=(pick==aux["pick"])&(pick>=0)
                    for j,idx in enumerate((~aux["union"],aux["union"]&~aux["overlap"],aux["overlap"])):
                        if j<2:assert np.array_equal(errB[idx],err[idx]) and np.array_equal(errB[idx],oracleErr[idx])
                        interval.append(dict(**info,bin=j,n=int(idx.sum()),common=int(share.sum()),oracleBlocks=int((pick>=0).sum()),
                            totGain=float(gain.sum()),agreeGain=float(gain[share].sum()),best=errB[idx].sum(),video=errS[idx].sum(),
                            estimate=err[idx].sum(),oracle=oracleErr[idx].sum(),reference=p_oracle))
                assert abs(mapped+other-m["zero"])<1.e-6
                col={("metric_"+key if key in row else key):value for key,value in m.items()}
                assert not set(col)&set(row) and not set(metric)&(set(row)|set(col))
                result.append(dict(**row,**col,**metric,videoDot=dot,videoNorm=power,mapSSE=mapped,outSSE=other))
            print("F24_MEASURE",k,info["camera"],len(result),flush=True)
            del measure,y,edge
            gc.collect()
        assert len(result)==len(rows)==10*len(NAMES)
        assert [{key:str(v) for key,v in y.items()} for y in checks]==logs
        assert len(interval)==30;rec.table(p/"support.csv",interval)
        rec.table(p/"results.csv",result);rec.seal(p,req,[p/"request.json",p/"results.csv",p/"support.csv"])
    rec.verify(p,req);print("F24_SCORE",k,rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("score",))
    p.add_argument("tag");p.add_argument("key",nargs="?",choices=KEYS);p.add_argument("--pin")
    a=p.parse_args();assert a.tag.isalnum() and __debug__
    cv2.setNumThreads(1)
    if a.action=="lock":lock(a.tag)
    else:
        assert int(a.key[-1])==N
        if a.action=="pred":pred(a.tag,a.key,a.pin)
        else:score(a.tag,a.key,a.pin)

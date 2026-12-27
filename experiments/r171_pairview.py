"""Read-only, paired visibility decomposition after sealed 171 scores. No model selection.
Foreground with valid reference only for scoring, unmasked camera for the geometry panels.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import fmean
import os,sys,gc,math,csv
import numpy as np,torch,cv2
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path.insert(0,str(J/'src/f18358b701d27a0b2f1a68829bea9118d315583d'))
import r171_measure as M
from r171_measure import O,B,read,R,match,sha,SCANS
from experiments.r33_eval import depths
assert M.P=='fbeedf5e9b73e1d201dfe3dfb19402adef98df982ba8d1f787b19b261e17769a'
P=sha(Path(__file__))
OUT=J/'reports/171/visibility'/P[:12]
H,W=O.H,O.W
def cache(n,t,eng,bank,save):
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='paired171-') as p:
        file=Path(p)/'mesh.ply'
        B.unpack(t,n,file)
        u,i=O.readgeo(file)
    x=O.T(u);f=O.T(i,torch.int32);del u,i
    result={}
    for v,k,e,im,y,areas in bank:
        E=O.T(e);K=O.T(k)
        h=x@E[:3,:3].T+E[:3,3]
        pix=h@K.T
        pix[:,:2]/=pix[:,2:].clamp_min(.001)
        z,owner,back=O.raster(eng,pix,f,H,W)
        ref=y.double()
        on=areas['fg'][0]&(ref>0); hit=z.isfinite()
        dist=(depths(z)-ref).abs().clamp_max(200.)
        dist=torch.where(hit,dist,torch.full_like(dist,200.))
        result[v]=(hit[on],dist[on].float(),(back[on]>0))
        if v in O.DRAW:
            # Fixed colors: missing, <=1 mm, 1..5 mm, >5 mm. No texture.
            lut=torch.tensor([[250,250,250],[46,124,26],[213,156,72],[18,110,235],[143,42,149]],device='cuda',dtype=torch.uint8)
            cls=1+(dist>1).long()+(dist>5).long()
            cls[~hit]=4;cls[~on]=0
            rgb=O.arr(lut[cls])
            g=save/f'v{v}'/(t+'-error.png')
            ok,a=cv2.imencode('.png',rgb,[cv2.IMWRITE_PNG_COMPRESSION,5]);assert ok
            with R.produce(g) as fd:fd.write(a.tobytes())
    return result
def compare(ref,q):
    a,da,second=ref
    b,db,other=q
    eq=a&b
    lost=a&~b
    new=b&~a
    assert int(eq.sum()) and eq.numel()==int((eq|lost|new|(~a&~b)).sum())
    # Miss on both cancels. Count over all valid foreground rays.
    n=a.numel();delta=(db-da).double()
    def share(x):return 100.*x.double().mean()
    def part(x):return (delta*x).mean()
    def avg(x,d):return (d.double()*x).sum()/x.sum().clamp_min(1)
    keys=dict(lost=share(lost),new=share(new),both=share(eq),lost_good=share(lost&(da<=1.)),new_good=share(new&(db<=1.)),
      miss_a=share(~a),miss_b=share(~b),old=a.double().sum(),delta=delta.mean(),common=part(eq),holes=part(lost),recovery=part(new),
      shared_a=avg(eq,da),shared_b=avg(eq,db),multi=share(eq&second),single=share(eq&~second),
      d_multi=part(eq&second),d_single=part(eq&~second),gain1=share(eq&(da>1.)&(db<=1.)),loss1=share(eq&(da<=1.)&(db>1.)),
      loss5=share(eq&(da<=5.)&(db>5.)),gain5=share(eq&(da>5.)&(db<=5.)),d_L5=(db.clamp_max(5.)-da.clamp_max(5.)).double().mean())
    vals=torch.stack(tuple(keys.values())).cpu().tolist()
    r=dict(zip(keys,vals));r['rays']=n
    assert abs(r['common']+r['holes']+r['recovery']-r['delta'])<2.e-6
    assert abs(r['lost']-r['new']-r['miss_b']+r['miss_a'])<2.e-7
    return r
def run(slot):
    torch.set_num_threads(3);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    assert int(os.environ['CUDA_VISIBLE_DEVICES'])==slot and slot in (0,1)
    for n in SCANS[:4][slot::2]:
        B.safequota()
        d=OUT/f'scan{n}'
        rows=[];means=[]
        refs={t:M.verify(n,t) for t in B.TAGS}
        req=dict(program=P,version=M.P,mesh={t:r['mesh'] for t,r in refs.items()},n=n)
        if (d/'verified.json').exists():R.verify(d,req);continue
        bank,_=O.bank(n)
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='vis171-') as tmp:
            eng=O.engine(Path(tmp))
            base={}
            for t in B.TAGS:
                source=cache(n,t,eng,bank,d)
                if t in ('A','H'):base[t]=source
                for b in ([] if t=='A' else ['A']+(['H'] if t=='E' else [])):
                    z=[dict(n=n,tag=t,base=b,v=v,**compare(base[b][v],source[v])) for v in O.HOLD]
                    rows+=z
                    m=dict(n=n,tag=t,base=b,**{k:fmean(row[k] for row in z) for k in list(z[0])[4:]})
                    means.append(m)
                    assert abs(m['delta']-refs[t]['fg_L200']+refs[b]['fg_L200'])<1.e-4
                    assert abs(m['miss_b']-refs[t]['fg_miss_pct'])<.0001
                    print('ATTR171',n,t,b,*[round(m[k],6) for k in ('delta','common','holes','recovery','lost','new','gain1','loss1','lost_good','d_L5')],flush=True)
                del source
        del bank,base
        R.table(d/'cameras.csv',rows);R.table(d/'means.csv',means)
        imgs=[d/f'v{v}'/(t+'-error.png') for v in O.DRAW for t in B.TAGS]
        R.seal(d,req,imgs+[d/'cameras.csv',d/'means.csv']);R.verify(d,req)
        print('VISION171',n,sha(d/'verified.json'),flush=True)
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(int(sys.argv[1]))

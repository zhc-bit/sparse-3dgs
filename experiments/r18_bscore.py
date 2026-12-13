"""18B4. Score each frozen, reprojected action, keeping exact ray layers separate.
Fresh physical submesh per candidate, fixed parent. Audit the loose per-ray upper bound.
"""
from .r18_guard import full,get,geometry,compact
from .r18_matcheval import *
from .r18_bound import reduce_min
from .r8_blocks import hits
from .r17_arc import parent
from .r18_select import data as inputs18
from .r18_exact import SOURCES
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R18');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    m,rec,h=get(n,src);X,F0=full(n);assert rec['inputs']==parent(n)[0]
    test,y,weak,_,gt=rays(n);N=len(test);y=y.astype(float)
    ref,sha=cleanref(n,rec['inputs']);old=ref['x_pair_mix']
    regions0,meta=regions(n,d,test,y,weak,old)
    parts={k:to(v) for k,v in regions0.items()}
    truth=to(y);A=to(old);rows=[];scores={};limits=[];actions=[];checks=[]
    def score(name,mask):
        if mask.any():
            S=geometry(*compact(X,F0[mask]));z=cast(S,test)[0];del S
            z=np.where(np.isfinite(z),z,np.inf)
        else:z=np.full(N,np.inf)
        scores[name]=z
        return to(np.minimum(z,old))
    base=score('quad',m['quad'])
    for k,mask in m.items():
        u=base if k=='quad' else score(k,mask)
        v=summaries(n,k,u,truth,A,parts)
        e0=abs(base-truth);e1=abs(u-truth)
        v0=e0.clamp_max(200);v1=e1.clamp_max(200)
        q=dict(scan=n,arm=k,faces=int(mask.sum()),L=v[0]['L'],gain=v[0]['gain'],from_quad=float((v0-v1).mean()),
               relative=float(1-v1.mean()/v0.mean()),harm_quad=int(((e0<=20)&(e1>20)).sum()),
               rescue_quad=int(((e0>20)&(e1<=20)).sum()),damage=v[0]['hurt'],rescue=v[0]['rescue'],L5=float(e1.clamp_max(5).mean()),
               L20=float(e1.clamp_max(20).mean()),net5=v[0]['save5']-v[0]['hurt5'])
        actions.append(q);rows.extend(v)
        table(d/'paired.csv',rows);table(d/'actions.csv',actions)
        print('ACT',n,k,q['faces'],round(q['L'],7),round(q['relative']*100,4),q['damage'],q['rescue'],round(time.monotonic()-t,1),flush=True)
    for k,label in rec['final'].items():
        row=[x for x in actions if x['arm']==label][0]
        checks.append(dict(row,original=k))
    table(d/'safe.csv',checks)
    io.npz_atomic(d/'newdepth.npz',**scores)
    # Quantify which pixel-level protection tests have discarded recoverable targets.
    S=geometry(X,F0);rid,f,z=hits(S,test);raw=cast(S,test)[0];del S
    J=to(rid);Q=to(f);U=to(z);direct=reduce_min(J,U,N);e=to(np.where(np.isfinite(raw),raw,np.inf))
    assert not ((direct.isfinite()!=e.isfinite())|((direct-e).abs()>.1)).any()
    candidates={};off=0
    for s in SOURCES:
        M,area,(w,b,p,a1,a2),a=inputs18(n,s,'18B1')
        assert a['parent']==rec['inputs']
        good=(w['pre']==0)&(b['pre']==0)
        test0={'work_all':w['pre']==0,'native_all':b['pre']==0,'both_all':good,
              'either_all':(w['pre']==0)|(b['pre']==0),'vis_all':good&((w['hits']+b['hits'])>0),
              'wide20_all':(w['far']==0)&(b['far']==0),'strict_all':(w['shift']==0)&(b['shift']==0)}
        for k,mask in test0.items():candidates.setdefault(k,[]).append(mask)
        off+=len(area)
    assert off==len(F0)
    trial={k:torch.cat(v) for k,v in candidates.items()}
    for k in ['quad','combined','checked','pixel','allthree','strict','loose','plain']:
        trial[k]=to(m[rec['final'][k]])
    baseerr=abs(A-truth);can=U<=A[J];diff=abs(U-truth[J])
    for k,mask in trial.items():
        select=can&mask[Q]
        err=torch.minimum(baseerr,reduce_min(J[select],diff[select],N))
        benefit=baseerr.clamp_max(200)-err.clamp_max(200)
        for part,v in parts.items():
            L=err[v].clamp_max(200).mean()
            same=abs(base[v]-truth[v]).clamp_max(200).mean()
            limits.append(dict(scan=n,arm=k,part=part,m=int(v.sum()),L=float(L) if v.any() else None,
                 gain=float(benefit[v].sum()/N),relative=float(1-L/same) if v.any() and float(same)>0 else None))
    table(d/'bounds.csv',limits)
    io.put(d/'sealed.json',dict(scan=n,source=h,held=gt,checks=meta,reference=sha,code=io.sha(Path(__file__)),
       seconds=time.monotonic()-t,files={k:io.sha(d/k) for k in ['newdepth.npz','paired.csv','safe.csv','actions.csv','bounds.csv','knn-cost.json']}))
    print('DONE',n,len(scores),len(rows),len(limits),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='18B3');p.add_argument('--out',default='18B4')
    p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)

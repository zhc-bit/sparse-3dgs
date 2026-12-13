"""24C5. Reverse coverage of a scanner-derived missing set. Locked source hypotheses only.
All direction choices predate access to measured depth. Output contains aggregates only.
"""
from .r24_truth import *
from itertools import product
TESTED=tuple(f'{s}_{m}' for s in KINDS for m in ('hidden','reveal'))+ADDITIONS[:3]
def missing_set(n):
    obs,plane,cloud,refs,sig=s.loadref(n)
    info=dict(scan=n,scanner=len(cloud))
    ok=np.logical_and(*s.domain(cloud,obs,plane));inliers=cloud[ok]
    info['domain']=len(inliers)
    keep=[]
    for off in range(0,len(inliers),262144):
        x=inliers[off:off+262144]
        keep.append(x[visibility(x,refs)['robust']])
    hidden=np.vstack(keep)
    info['raw']=len(hidden)
    # Measured point, never a centroid between different surfaces.
    vox=np.floor(hidden).astype(np.int32)
    _,idx=np.unique(vox,axis=0,return_index=True)
    hidden=hidden[np.sort(idx)];info['voxels']=len(hidden)
    half=io.read(folder('R23')/'23A2M'/f'scan{n}'/'sealed.json')['bank']['half']
    mesh,S=s.tri(half);D=dist(S,hidden)
    missing=hidden[D>5.];far=D[D>5.]>10.
    info.update(missing=len(missing),far=int(far.sum()),parent=half['sha'])
    print('SET',info,flush=True)
    return info,missing,far,sig,obs,plane
def locations(n,src,v,key,masks,bank):
    kind='real' if key in ADDITIONS else key.split('_')[0]
    return bank[kind][masks[key].reshape(-1)]
def tests(n,v):
    a=read4(n,v,'real','24B2')
    def query(quad):
        z,conf,rgb,k,e=quad
        return form(z,k,e,rgb)[0][0].double().cpu().numpy()*1000.
    B={'real':query(a)}
    for k in ('null','wrong'):B[k]=query(read4(n,v,k,'24B2'))
    return B
def hits(points,X):
    if not len(points):return np.full(len(X),np.inf)
    return s.cKDTree(points,leafsize=16).query(X,distance_upper_bound=5.000001,workers=3)[0]
def assess(n,coverage,ch,far):
    decisions={(int(r['pair']),r['method']):int(r['choice']) for r in ch}
    reports=[];singles=[]
    for arm,sets in coverage.items():
        for radius in (2,5):
            available={v:q<=radius for v,q in sets.items()}
            val={v:int(q.sum()) for v,q in available.items()}
            combos=list(product(*PAIRS))
            paths={k:[tuple(decisions[j,k] for j in range(4))] for k in ('risk20','coverage','previous','parallax')}
            best=tuple(a if val[a]>=val[b] else b for a,b in PAIRS)
            overall=max(combos,key=lambda t:int(np.logical_or.reduce([available[j] for j in t]).sum()))
            paths.update(left=[combos[0]],right=[combos[-1]],uniform=combos,oracle_sum=[best],oracle_set=[overall],all=[TARGETS])
            for method,plans in paths.items():
                results=[]
                for plan in plans:
                    J=np.stack([available[v] for v in plan])
                    U=J.any(0)
                    results.append([J.sum(1).mean(),U.sum(),(U&far).sum(),(J.sum(0)>1).sum()])
                    singles.append(dict(scan=n,arm=arm,radius=radius,method=method,path='_'.join(map(str,plan)),
                       calls=len(plan),weighted=float(J.sum(1).mean()),unique=int(U.sum()),far=int((U&far).sum())))
                per,union,distant,overlap=np.mean(results,0)
                reports.append(dict(scan=n,arm=arm,radius=radius,method=method,plans=len(plans),calls=len(plans[0]),
                    missing=len(far),far_n=int(far.sum()),single=per,union=union,distant=distant,overlap=overlap,
                    single_pct=100.*per/len(far) if len(far) else None,
                    union_pct=100.*union/len(far) if len(far) else None,
                    far_pct=100.*distant/far.sum() if far.any() else None))
    return reports,singles
@torch.no_grad()
def run(n,out,prior):
    st=time.monotonic();precision();torch.set_num_threads(2)
    d=outdir(n,out);info,X,far,sig,obs,plane=missing_set(n)
    assert b24(n,'24C1')[1]['act']=='24B2'
    ch=rows(valid24(n,'24B1','choices.csv'));signals={k:{} for k in TESTED};table(d/'sets.csv',[info]);report=[]
    for v in TARGETS:
        bank=tests(n,v)
        with np.load(valid24(n,'24C1',f'masks{v}.npz')) as f:masks={k:f[k] for k in TESTED}
        for k in TESTED:
            P=locations(n,'24C1',v,k,masks,bank);score=hits(P,X);signals[k][v]=score
            inside=np.logical_and(*s.domain(P,obs,plane))
            q5=score<=5.;q2=score<=2.
            report.append(dict(scan=n,arm=k,cam=v,N=len(P),inside=int(inside.sum()),missing=len(X),far_n=int(far.sum()),
                recovered5=int(q5.sum()),recovered2=int(q2.sum()),far5=int((q5&far).sum()),far2=int((q2&far).sum())))
        table(d/'coverage.csv',report)
        io.put(d/'progress.json',dict(scan=n,cam=v,count=len(report),prior=prior))
        print('VIEW',n,v,len(report),round(time.monotonic()-st,2),flush=True)
    scores,plans=assess(n,signals,ch,far)
    table(d/'policies.csv',scores);table(d/'plans.csv',plans)
    files={f:io.sha(d/f) for f in ['sets.csv','coverage.csv','policies.csv','plans.csv']}
    io.put(d/'sealed.json',dict(scan=n,files=files,refs=sig,prior=prior,code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(report),len(scores),len(plans),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='24C5')
    p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    a=p.parse_args();prior={x:lock24(x) for x in ['24B1','24C1']}
    for n in a.scan:run(n,a.out,prior)


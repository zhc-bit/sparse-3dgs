"""18C3b. Evaluate immutable, matched fixed-topology vertex substitutions.
No reference labels are used to choose an update or write any new geometry.
"""
from .r18_match import *
from .r17_direct import evidence,cleanref,rays,score_groups,scene,cast
from .r15_support import loadref,domain,Engine,cKDTree
from .r17_arc import to
def masks(n,src):
    d=folder('R18')/src/f'scan{n}'
    q=io.read(d/'sealed.json');X,T,Y,_,h=get_assets(n)
    assert h==q['source'] and len(X)==q['point_count']
    with np.load(io.verified(d/'marks.npz',q['files']['marks.npz'])) as v:
        signals={k:np.unpackbits(v[k],count=len(X)).astype(bool) for k in q['bank']}
    for pct in BUDGET:
        assert len(set(signals[k+'_'+str(pct)].sum() for k in LABELS))==1
    return X,T,Y,signals,io.sha(d/'sealed.json')
def regions(n,d,R,y,weak,A):
    m,checks=score_groups(n,R,y,weak,A)
    obs,plane,cloud,_,sig=loadref(n)
    X=R[:,:3].astype(float)*1000.+R[:,3:].astype(float)*y[:,None]
    engine=Engine('cuda',d).fit(cloud)
    D=engine.kneighbors(X,1,True)[0][:,0]
    delta=float(abs(cKDTree(cloud).query(X[::101])[0]-D[::101]).max())
    assert delta<1.e-7
    target=np.logical_and(*domain(X,obs,plane))&(D<=5)
    full=dict(all=m['all'],weak=weak,object=target,visible=m['crop_visible']|m['new_visible'],occ=m['full_occ'],
        obj_occ=target&m['full_occ'],obj_visible=target&(m['crop_visible']|m['new_visible']),
        miss=~np.isfinite(A),early=A<y-20,late=(A>y+20)&np.isfinite(A),tight=abs(A-y)<=5)
    return full,dict(check=checks,reference=sig,nearest=delta)
def summaries(n,R,Z,Y,A,parts,early=None):
    old=abs(A-Y);x=abs(Z-Y);g=old.clamp_max(200)-x.clamp_max(200)
    scores=torch.stack([x.clamp_max(200),g,old.clamp_max(5)-x.clamp_max(5),old.clamp_max(20)-x.clamp_max(20),
        g.clamp_min(0),(-g).clamp_min(0),(old<=20)&(x>20),(old>20)&(x<=20),(old<=5)&(x>5),(old>5)&(x<=5),
        Z.isfinite()&~A.isfinite(),~Z.isfinite()&A.isfinite(),(Z+5<A)&A.isfinite(),(A+5<Z)&Z.isfinite()],1)
    info=[]
    for scope,sel in parts.items():
        m=int(sel.sum())
        b=scores[sel].sum(0).cpu().tolist()
        data=dict(scan=n,arm=R,part=scope,N=len(Y),m=m,L=b[0]/m if m else None,gain=b[1]/len(Y),
            gain5=b[2]/len(Y),gain20=b[3]/len(Y),positive=b[4]/len(Y),negative=b[5]/len(Y),
            hurt=int(b[6]),rescue=int(b[7]),hurt5=int(b[8]),save5=int(b[9]),filled=int(b[10]),lost=int(b[11]),
            early=int(b[12]),late=int(b[13]),H=b[6]/m if m else None)
        if early is not None:data.update(early)
        info.append(data)
    return info
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();root=folder('R18');d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    X,T,Y,m,source=masks(n,src)
    test,y,weak,_,gt=rays(n);N=len(test);y=y.astype(float)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix']
    regions0,meta=regions(n,d,test,y,weak,old)
    parts={k:to(v) for k,v in regions0.items()}
    train,z=evidence(n,io.sha(folder('R17')/'17B1'/d.name/'sealed.json'))
    z=np.where(np.isfinite(z),z,np.inf);combined=np.vstack([test,train])
    truth=to(y);A=to(old);rows=[];scores={};anchor=np.zeros(len(X),bool)
    for k,mask in [('parent',anchor),*m.items()]:
        x=X.copy();x[mask]=Y[mask];S=scene(x,T)
        a=cast(S,combined)[0];a=np.where(np.isfinite(a),a,np.inf);del S
        b=a[N:];prev=np.isfinite(z)
        tr=dict(count=int(mask.sum()),train5=int(((b+5<z)&prev).sum()),train20=int(((b+20<z)&prev).sum()),trainlost=int((prev&~np.isfinite(b)).sum()))
        q=summaries(n,k,to(a[:N]),truth,A,parts,tr)
        if k=='parent':
            assert np.all(np.isfinite(a[:N])==np.isfinite(old)) and not np.any(abs(a[:N][np.isfinite(old)]-old[np.isfinite(old)])>.1)
            assert not tr['train5'] and not tr['trainlost']
        rows.extend(q);scores[k]=a[:N]
        table(d/'paired.csv',rows)
        print('SCORE',n,k,round(q[0]['L'],6),q[0]['hurt'],q[0]['rescue'],tr['train5'],round(time.monotonic()-t,1),flush=True)
    io.npz_atomic(d/'hits.npz',**scores)
    io.put(d/'sealed.json',dict(scan=n,source=source,held=gt,checks=meta,old=sha,code=io.sha(Path(__file__)),
       seconds=time.monotonic()-t,files={k:io.sha(d/k) for k in ['hits.npz','paired.csv','knn-cost.json']}))
    print('DONE',n,len(scores),len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='18C3');p.add_argument('--out',default='18C3eval')
    p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)

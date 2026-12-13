"""19C1. Pre-freeze selection. Real-camera-only interval and stratified area controls."""
from .r19_phase import *
from .r19_project import COLUMNS
BUDGET_KEYS=['quad','combined','allthree']
CUT=1.e-5
def evidence(n,src,h,v,label):
    d=folder('R19')/src/f'scan{n}'
    a=io.read(d/'sealed.json');assert a['source']==h and a['columns']==COLUMNS
    full=[]
    for g in SCALES:
        for i in range(3):
            f=f'{label}_{g}_{i}.npz'
            with np.load(io.verified(d/f,a['files'][f])) as q:full.append(to(q['values']))
    Q=torch.stack(full)
    valid=(Q[:,:,7]==0.).all(0)
    A=Q[:,:,0]
    ratio=(Q[:,:,3]/A.clamp_min(.0001)).amax(0)
    upper=Q[:,:,3].amax(0)
    return dict(clean=valid,lo=Q[:,:,2].amax(0),hi=upper,ratio=ratio,gap=Q[:,:,1].amax(0),
                zero=Q[:,:,4].amax(0),naive=Q[:,:,9].amax(0),covered=(A-Q[:,:,1]).amax(0)),io.sha(d/'sealed.json')
def budget(A,mask,lib,cap,priority,tie):
    keep=np.zeros(len(A),bool)
    for i,limit in enumerate(cap):
        ids=np.flatnonzero(mask&(lib==i))
        perm=ids[np.lexsort((tie[ids],-priority[ids]))]
        total=np.cumsum(A[perm],dtype=np.float64)
        k=np.searchsorted(total,limit,side='right')
        keep[perm[:k]]=True
        rem=limit-(total[k-1] if k else 0.)
        for j in perm[k:]:
            if A[j]<=rem:
                keep[j]=True;rem-=A[j]
                if rem<1.e-6:break
        assert A[keep&(lib==i)].sum()<=limit+.0001
    return keep
def choose(n,par,v,c,f0,z):
    shape=len(v['F']);A=v['area'];L=v['lib']
    rng=np.random.default_rng(19137+n);tie=rng.permutation(shape)
    P={k:x.cpu().numpy() for k,x in z.items()}
    ok=P['clean'];center=c[4]==0;multi=f0[4]==0
    cont=ok&(P['hi']<=CUT)&center
    assert (center|~multi).all()
    crop=dict(raw=np.ones(shape,bool),center=center,phase=multi,cont=cont,meet=cont&multi,
           naive=ok&(P['naive']<=CUT)&center,ratio=ok&(P['ratio']<=.01)&center,zero=ok&(P['zero']<=CUT)&center)
    rows=[];output={};groups=[]
    trial={k:(v[k]&cont,v[k]&multi) for k in KEYS}
    for k in KEYS:
        seed=v[k];den=A[seed].sum()
        def add(method,take,cap=-1.):
            assert not (take&~seed).any()
            key=k+'_'+method;output[key]=np.packbits(take)
            size=A[take].sum()
            rows.append(dict(scan=n,parent=par,arm=key,root=k,rule=method,faces=int(take.sum()),area=float(size),base_area=float(den),
               retained=size/den,budget=cap,short=cap-size if cap>=0 else None,fine=int((take&(A<.1)).sum()),
               fail=int((take&~ok).sum()),center_bad=int((take&~center).sum()),phase_bad=int((take&~multi).sum()),
               cont_bad=int((take&~cont).sum()),possible=int((take&(P['hi']>CUT)&(P['lo']<=CUT)).sum()),
               mixed=int((take&(P['gap']>CUT)&(P['hi']>CUT)).sum()),no_project=int((take&(P['covered']<CUT)).sum()),
               risk=float(P['hi'][take].sum()),repair=float(P['gap'][take].sum()),
               lib0=float(A[take&(L==0)].sum()),lib1=float(A[take&(L==1)].sum()),lib2=float(A[take&(L==2)].sum())))
        for key,keep in crop.items():add(key,seed&keep)
        if k not in BUDGET_KEYS:continue
        cap=np.array([min(A[x&(L==i)].sum() for x in trial[k]) for i in range(3)])
        groups.append(dict(root=k,limits=cap.tolist()))
        support=c[3].astype(float)/np.maximum(c[0],1)
        # Identical tie order. The two constrained methods have enough feasible area by construction.
        for method,base,score in [('rand',center,np.zeros(shape)),('large',center,A),('small',center,-A),
                ('support',center,support),('matchphase',multi,np.zeros(shape)),('matchcont',cont,-P['hi'])]:
            flag=budget(A,seed&base,L,cap,score,tie)
            add(method,flag,float(cap.sum()))
    return output,groups,rows
@torch.no_grad()
def run(n,a,b,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,meta,h,c,f=controls(n,a)
    files={};rows=[];limits={}
    for k in PARENTS:
        z,s=evidence(n,b,h,v,k)
        masks,scope,r=choose(n,k,v,c[k],f[k],z)
        limits[k]=scope;rows.extend(r);table(d/'selection.csv',rows)
        save19(d,k+'.npz',files,**masks)
        print('SELECT',n,k,len(masks),[(x['arm'],x['faces'],x['phase_bad']) for x in r if x['rule']=='cont'],round(time.monotonic()-t,2),flush=True)
    files['selection.csv']=io.sha(d/'selection.csv')
    io.put(d/'sealed.json',dict(scan=n,inputs=h,source=s,cut=CUT,stage=a,limits=limits,parents=meta['parents'],
       files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
def masks19(n,stage):
    d=folder('R19')/stage/f'scan{n}';a=io.read(d/'sealed.json')
    v,q,h,_=read19(n,a['stage']);assert h==a['inputs'] and q['parents']==a['parents']
    keep={}
    for k in PARENTS:
        f=k+'.npz'
        with np.load(io.verified(d/f,a['files'][f])) as z:
            keep[k]={key:np.unpackbits(z[key],count=len(v['F'])).astype(bool) for key in z.files}
    return v,keep,a,io.sha(d/'sealed.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19C1');p.add_argument('--a',default='19A');p.add_argument('--b',default='19B')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.a,a.b,a.out)

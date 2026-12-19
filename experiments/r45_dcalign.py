"""R45C1. Source-only anchors and local completions. No evaluation data."""
from . import r45_mono as B,r45_weakgate as G
from .r45_mono import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse,sh,tensor,torch,gc
from scipy.spatial import cKDTree
import time
LOCK='5d56d55c7a546041182d1069d4e77fe908216cbf9587faa06d8f8e13924f816e'
def get(n):
    d=B.registry('mono1');rec.match(d/'verified.json',LOCK)
    reg=rec.verify(d)['request'];a=B.dest(n,'mono1');rec.match(a/'verified.json',reg['book'][str(n)])
    q=rec.verify(a)['request']
    assert q['model']['model']==B.S.REV and q['scan']==n
    X,part,h,pin=M.source(n);r=G.get(n)
    assert pin==q['task'] and [M.sha(y) for y in X.rgb]==q['photos']
    with np.load(a/'relative.npz',allow_pickle=False) as f:depth=f['y']
    return X,part,r,depth
def anchors(X,part,r,b):
    v=X.work[b];assert v.source==SOURCES[b]
    p=R.cpu(R.render(X.obj,v));z=p['z']
    assert z.shape==(504,672) and z.tobytes()==X.Z[b].tobytes()
    good,_,_=P.reliable(p,X.rgb[b]);idx=p['id']
    stable=good&(idx>=0)&part['stable2'][np.maximum(idx,0)]
    uv,orig=P.project(r['x'],v.k,v.e)
    u,vv=uv.T;assert (u>=1).all() and (u<670).all() and (vv>=1).all() and (vv<502).all()
    t,y=np.where(stable);pixels=np.stack([y,t],1)
    cover=cKDTree(uv).query(pixels)[0]>6.
    a=pixels[cover];d=z[a[:,1],a[:,0]].astype('f8')
    assert len(a)>1024 and np.all(d>.1) and np.isfinite(d).all()
    ds,I=cKDTree(a).query(uv,k=32)
    assert ds.min()>6.
    return dict(b=b,uv=uv,z=orig,pts=a,az=d,ds=ds,I=I,pre=len(pixels))
def bilinear(f,q):
    a,b=q.T;i=a.astype('i8');j=b.astype('i8');x=a-i;y=b-j
    return (1.-y)*((1.-x)*f[j,i]+x*f[j,i+1])+y*((1.-x)*f[j+1,i]+x*f[j+1,i+1])
def affine(x,z):
    # Fixed Huber threshold at 5 mm. Positive depth slope.
    w=np.ones(len(x));x=x.astype('f8')
    for _ in range(7):
        u=np.dot(w,x)/w.sum();v=np.dot(w,z)/w.sum();a=x-u
        slope=np.clip(np.dot(w*a,z-v)/max(np.dot(w,a*a),1.e-10),.001,8.)
        shift=v-slope*u
        e=slope*x+shift-z;w=.005/np.maximum(.005,abs(e))
    return slope,shift,float(np.mean(abs(e))*1000.)
def estimates(n,a,d,method):
    uv=a['uv'];idx=a['I'];ds=a['ds'];z=a['az'];pt=a['pts'];v,u=pt.T
    w=1./(1.+ds**2);w/=w.sum(1,keepdims=True)
    mean=lambda y:np.sum(w*y,1)
    local=mean(z[idx])
    A=np.concatenate([np.ones((len(uv),32,1)),(pt[idx]-uv[:,None])/10.],2)
    H=A.transpose(0,2,1)*w[:,None]
    plane=np.linalg.solve(H@A+np.diag([0.,.0001,.0001]),(H@z[idx][...,None]))[:,0,0]
    out=dict(K=a['z'],Local=local,Plane=plane);log=[]
    for sign in (0,1):
        stack=[]
        for j,f in enumerate(d):
            if sign:f=np.roll(f,168,axis=1)
            x=f[u,v];s,c,mae=affine(x,z)
            g=bilinear(f,uv)*s+c
            delta=z[idx]-(s*x[idx].astype('f8')+c)
            h=g+mean(delta)
            log.append(dict(scan=n,cam=SOURCES[a['b']],model=method,shift=168*sign,draw=j,slope=float(s),intercept=float(c),
                anchor_mae=mae,before=int(a['pre']),anchors=len(z),nearest=float(ds[:,0].min()),median=float(np.median(ds[:,0])),
                maxdist=float(ds[:,0].max()),mask=M.sha(pt),depth=M.sha(z)))
            stack.append(np.stack([g,h]))
        stack=np.stack(stack)
        name='Misalign' if sign else 'Mar'
        out[name+'Global'],out[name+'Local']=np.median(stack,0)
        if not sign:spread=np.std(stack[:,1],0)
    for k in list(out):
        if k!='K':out[k+'Q']=a['z']+np.clip(.25*(out[k]-a['z']),-.006,.006)
    assert all(np.isfinite(y).all() for y in out.values())
    return out,log,spread
def where(n,t):return path(n,t,'45C-fit')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45C-fit-lock'/t)
def write(n,t,r,a,d,method):
    out,logs,spread=estimates(n,a,d,method)
    rows=[]
    for i,cls in enumerate(r['label']):
        rows.append(dict(scan=n,task=i,cls=int(cls),noise=float(spread[i]),near=float(a['ds'][i,0]),**{k:float(x[i]) for k,x in out.items()}))
    return rows,logs
def run(n,t):
    st=R.now();d=where(n,t);X,part,r,depth=get(n)
    req=dict(scan=n,tag=t,source=G.LOCK,prior=LOCK,method='base',**meta(__file__,G.__file__,B.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    a=anchors(X,part,r,1);rows,logs=write(n,t,r,a,depth[1],'base')
    rec.table(d/'pred.csv',rows);rec.table(d/'fit.csv',logs)
    rec.seal(d,req,[d/x for x in ['request.json','pred.csv','fit.csv']],count=len(rows),seconds=R.now()-st)
    rec.verify(d,req);print('FIT',n,len(rows),len(a['az']),logs[0]['anchor_mae'],flush=True)
def seal(t):
    d=root(t);pins={};total=0
    for n in rec.DEV:
        a=where(n,t);q=rec.verify(a);s=q['request']
        assert s['prior']==LOCK and s['commit']==meta()['commit'] and s['scan']==n
        total+=q['count'];pins[str(n)]=rec.sha(a/'verified.json')
    assert total==2323
    req=dict(tag=t,book=pins,prior=LOCK,source=G.LOCK,**meta(__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d,req)
    print('FIT_LOCK',rec.sha(d/'verified.json'),total,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV);a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()

"""R36C. Post-lock independent scan support for surface centres (not the DTU mesh score)."""
from .r36_eval import frozen36
from .r36_state import *
from .r32_restore import referee
from .r6_dtu_nvrtc import Engine
from .r35_formal import dataset
from scipy.io import loadmat
from scipy.spatial import cKDTree
import hashlib

def load36(n,ns):
    import open3d as o
    d,q,h=past.receipt(n,trunk36(ns)+'DTU')
    parent=past.sealed(n,trunk36(ns)+'DTU','Risk4/verified.json')
    row=io.read(parent)['row'];assert row['scan']==n
    path=parent.parent/'output'
    trace=io.read(io.verified(scoped(path/'dtueval-trace.json'),row['trace_sha']))
    metric=io.read(io.verified(scoped(path/'metrics.json'),trace['metrics_sha256']))
    assert metric['inputs']==trace['inputs'] and trace['inputs']['seed']==23
    hs=metric['inputs']['truth'];ds=dataset(n)
    obs,plane,stl=[io.verified(scoped(f),hs[f.name]) for f in
        (ds/f'ObsMask/ObsMask{n}_10.mat',ds/f'ObsMask/Plane{n}.mat',ds/f'Points/stl/stl{n:03d}_total.ply')]
    a=loadmat(obs);P=loadmat(plane)['P'].reshape(4)
    b=np.asarray(o.io.read_point_cloud(str(stl)).points).copy()
    assert np.isfinite(b).all() and len(b)>1000
    valid=((P.reshape(1,4)*np.c_[b,np.ones(len(b))]).sum(-1)>0)
    return a,b,valid,dict(files=hs,trace=row['trace_sha'],ref=h)

def domain36(x,obs):
    bb=obs['BB'].astype(np.float32);mask=obs['ObsMask']
    inside=((x>=bb[:1]-60)&(x<bb[1:]+120)).all(-1)
    g=np.around((x-bb[:1])/obs['Res']).astype('i4')
    ok=((g>=0)&(g<np.array(mask.shape)[None])).all(1)&inside
    keep=np.zeros(len(x),bool);keep[ok]=mask[tuple(g[ok].T)].astype(bool)
    return inside,keep

def label36(n):
    ks,es=camera(n,SOURCES);z=[];hs={}
    for v in SOURCES:
        im,h=referee(n,v);z.append(T(im,torch.float64));hs[str(v)]=h
    def label(x):
        a=T(x,torch.float64);occ=torch.zeros(len(a),device='cuda',dtype=torch.int32)
        count=torch.zeros_like(occ);same=torch.zeros_like(occ)
        for k,e,dep in zip(ks,es,z):
            E=T(e,torch.float64);K=T(k,torch.float64)
            t=a@E[:3,:3].T+1000.*E[:3,3]
            uv=(t@K.T)[:,:2]/t[:,2:].clamp_min(.001)
            u,v=uv.floor().long().T;ok=(t[:,2]>0)&(u>=0)&(v>=0)&(u<1599)&(v<1199)
            i=u.clamp(0,1598);j=v.clamp(0,1198)
            patch=torch.stack([dep[j+dy,i+dx] for dy in (0,1) for dx in (0,1)])
            valid=ok&(patch.amin(0)>0);count+=valid
            occ+=valid&(t[:,2]>patch.amax(0)+5.)
            same+=valid&((patch-t[:,2]).abs().amax(0)<=5.)
        return cpu35(torch.stack([occ==3,count==3,same>0],1))
    return label,hs
def describe36(d,mask,weights):
    w=mask.astype(float)*weights;s=float(w.sum())
    avg=lambda a:float(w@a/s) if s>0 else None
    return dict(n=int((w>0).sum()),mass=s,mm=avg(d),clip=avg(np.minimum(d,20.)),
        p1=avg(d<=1),p2=avg(d<=2),p5=avg(d<=5),bad=avg(d>=20))
def digest36(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

@torch.no_grad()
def run36(n,ns,src,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    q,w,M,bank=frozen36(n,ns,src);arms=q['arms'][1:]
    if saved36(n,tag,lock,arms):return
    d=out36(n,tag);files={};eng=Engine('cuda',d)
    obs,stl,valid,inputs=load36(n,ns)
    label,hs=label36(n);gt=stl[valid];flags=label(gt)
    hidden=gt[flags[:,0]]
    assert len(hidden)>0
    def knn(x,y):return eng.fit(x).kneighbors(y,1,True)[0].ravel()
    xyz=cpu35(M['parent']['base'][0]).astype(float)*1000.
    xyz=xyz[domain36(xyz,obs)[0]]
    init=knn(xyz,hidden)
    roles=list(bank['layers']);xx={k:cpu35(bank['layers'][k][0]).astype(float)*1000. for k in roles}
    counts=[len(v) for v in xx.values()];allx=np.concatenate(list(xx.values()))
    dist=knn(stl,allx);per=dict(zip(roles,np.split(dist,np.cumsum(counts)[:-1])))
    rng=np.random.default_rng(360300+n)
    def independent(x,y,dist,number):
        sel=rng.choice(len(y),min(number,len(y)),replace=False)
        truth=cKDTree(x).query(y[sel],k=1,workers=2)[0]
        error=float(np.max(np.abs(truth-dist[sel])));assert error<1.e-8
        return dict(n=len(sel),error=error)
    test={'base':independent(xyz,hidden,init,256),'stl':independent(stl,allx,dist,256)}
    candidates={k:(domain36(v,obs),label(v)) for k,v in xx.items()}
    active=cpu35(bank['anno']['local']);ones=np.ones(len(active))
    census=[];support=[];memo={};seen={}
    info=dict(stl=len(stl),positive=len(gt),known=int(flags[:,1].sum()),blocked=len(hidden),
        base=len(xyz),near5=int((init<=5.).sum()),mean=float(init.mean()),median=float(np.median(init)))
    print('SCAN36',n,info,test,flush=True)
    for k in arms:
        role=bank['mode'][k];x=xx[role];(inside,mask),truth=candidates[role];a=per[role]
        blocked,known,also=truth.T
        weight=cpu35(bank['weight'][k]).astype(float)
        assert np.isfinite(weight).all() and weight.min()>=0.
        for part,m in (('all',mask),('changed',mask&active),('stable',mask&~active),('blocked',mask&blocked)):
            for selection,wt in [('all',ones),('weighted',weight),('live',(weight*.86>=1./255).astype(float)),('strong',(weight*.86>=.5).astype(float))]:
                r=m&(wt>0)
                census.append(dict(scan=n,arm=k,part=part,selection=selection,role=role,passed=int(q['accepted'][k]),total=len(a),
                  in_box=int(inside.sum()),in_obs=int(mask.sum()),in_support=int((known&r).sum()),occluded=int((blocked&r).sum()),
                  visible=int((also&r).sum()),**describe36(a,m,wt)))
        for selection,cut in [('live',1./255.),('strong',.5)]:
            keep=inside&(weight*.86>=cut);z=x[keep]
            key=digest36(z)
            if key not in memo:
                value=knn(z,hidden) if len(z) else np.full(len(hidden),np.inf)
                memo[key]=(value,digest36(value))
                if k in ('Near','Tangent') and len(z):test[k+'_'+selection]=independent(z,hidden,value,128)
            value,fp=memo[key];both=np.minimum(value,init)
            row=dict(scan=n,arm=k,role=role,passed=int(q['accepted'][k]),selection=selection,n=len(hidden),possible=len(z),
                before=float(init.mean()),after=float(both.mean()),cap_before=float(np.minimum(20.,init).mean()),
                cap_after=float(np.minimum(20.,both).mean()),better=int((value<init).sum()),key=key,result=fp)
            for i in [1,2,5]:
                row['new'+str(i)]=int(((init>i)&(value<=i)).sum());row['old'+str(i)]=int((init<=i).sum())
            support.append(row)
        print('SUPPORT36',n,k,support[-1]['possible'],support[-1]['new5'],census[-1]['p5'],flush=True)
        table(d/'coverage.csv',support);table(d/'precision.csv',census)
    archive(d,files,'evidence',**{'dist_'+k:v for k,v in per.items()},**{'cls_'+k:v[1] for k,v in candidates.items()},
            **{'inObs_'+k:v[0][1] for k,v in candidates.items()},changes=active)
    files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish36(n,tag,d,files,__file__,tic,lock=lock,arms=arms,src=src,type='support',checks=test,
        evidence=inputs,truth=hs,counts=info,base=digest36(init),queries=len(eng.calls))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze36([a.src],ns)
    for n in a.scan:run36(n,ns,a.src,a.out,lock)

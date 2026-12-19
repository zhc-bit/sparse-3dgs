"""45A3. Can direct, reciprocal image pairs supply physically separated checks?
Correlate original RGB pairs. No K-based prewarping. Geometry only filters afterwards.
"""
import argparse,gc,time,cv2,numpy as np,torch
from scipy.spatial import cKDTree
from . import r45_calibration as C2,r27_match as G
from .r45_calibration import A,P,R,rec,sh,SOURCES,PINS,state,triangulate,spread,routes
SPARSE={"24":"0d011768571cf9a4a5e786709ac76e52820a814cfa170b17b7e077c6fa061757","37":"fd28f81b863acc85c82acb7151f25c548d4afba3478bb0844ba3835a55e9520a","40":"572354128b32bb647e82d24d7d85fad064eda9582e1008d67cdef83c24d4af4e","106":"cad83cf2ae837592d757d39ed0497e377324500a45c07f56afbfcaee82c003c0"}
def direct(net,a,b):
    h,w=a.shape[:2];assert a.shape==b.shape==(1164,1552,3)
    def prep(x):
        rgb=torch.tensor(x,device='cuda',dtype=torch.float32).permute(2,0,1)[None].contiguous()/127.5-1.
        return torch.nn.functional.pad(rgb,(0,0,0,4),mode='replicate')
    f=net(prep(a),prep(b),num_flow_updates=12)[-1][0,:,:h,:w].permute(1,2,0)
    assert torch.isfinite(f).all()
    return sh.numpy(f).copy()
def directpair(net,a,b):
    f=direct(net,a,b);g=direct(net,b,a)
    h,w=f.shape[:2];j,i=np.mgrid[4:h-4:3,4:w-4:3]
    u=np.stack((i,j),axis=2).astype('f4')
    v=u+f[j,i]
    keep=(v[:,:,0]>=4)&(v[:,:,1]>=4)&(v[:,:,0]<w-4)&(v[:,:,1]<h-4)
    inv=cv2.remap(g,v,None,cv2.INTER_LINEAR)
    fb=np.linalg.norm(v+inv-u,axis=-1)
    valid=keep&(fb<=1.)
    def patches(x,y):
        img=cv2.cvtColor(x,cv2.COLOR_RGB2GRAY).astype('f4')
        patch=np.stack([cv2.remap(img,y+np.array([dx,dy],'f4'),None,cv2.INTER_LINEAR)[valid]
                     for dx in range(-3,4) for dy in range(-3,4)],axis=1)
        patch-=patch.mean(axis=1,keepdims=True);sigma=np.sqrt(np.mean(patch**2,axis=1))
        return sigma,patch/np.maximum(1.e-5,sigma[:,None])
    x,r=patches(a,u);y,s=patches(b,v)
    ncc=(r*s).mean(axis=1)
    mask=(x>=5)&(y>=5);good=mask&(ncc>=.8)
    return u[valid][good].astype('f8'),v[valid][good].astype('f8'),fb[valid][good],ncc[good],dict(
        tested=int(keep.size),inside=int(keep.sum()),mutual=int(valid.sum()),texture=int(mask.sum()))
def supported(x,mask):
    ok=np.flatnonzero(mask);support=np.zeros(len(x),'i4')
    if len(ok):support[ok]=cKDTree(x[ok]).query_ball_point(x[ok],.005,return_length=True)
    return support
@torch.no_grad()
def run(n,tag,net):
    start=time.monotonic();R.setup();torch.cuda.reset_peak_memory_stats()
    X,part,h,src=A.source(n)
    old=A.path(n,'routes1')
    rec.match(old/'verified.json',PINS[str(n)]);a=rec.verify(old)
    assert a['request']['source']==X.req and a['request']['task']==src
    with np.load(old/'poses.npz',allow_pickle=False) as f:orig=dict(f)
    prior=A.path(n,'triang1','45A-triangulation');rec.match(prior/'verified.json',SPARSE[str(n)]);pr=rec.verify(prior)
    assert pr['request']['parent']==PINS[str(n)]
    d=A.path(n,tag,'45A-dense')
    req=dict(scan=n,tag=tag,parent=PINS[str(n)],reference=25,controls=[22,28],cameras=list(SOURCES),
        detector='raft_large',raft=G.SHA,prior=SPARSE[str(n)],consistency_px=1.,stride=3,ncc=.8,window=7,contrast=5,support=3,radius=.005,error=1.,min_angle=3.,hidden_mm=8.,stable_mm=6.,
        isolation_mm=30.,generated=0,**A.meta(__file__,R.eq.__file__,G.__file__,C2.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    cv2.setRNGSeed(601)
    K,E,ims,_=R.eq.gettrip(n,'K')
    assert E.shape==(3,4,4) and np.array_equal(X.E,E)
    real=[v for v in X.actual if v.key.startswith('matched-')]
    assert tuple(v.source for v in real)==SOURCES
    assert all(np.array_equal(v.k,k) for v,k in zip(real,K))
    K=K.astype('f8');E=E.astype('f8')
    vis=[R.cpu(R.render(X.obj,v)) for v in real]
    rows=[];summary=[];points=[];arrays={};centres=orig['probes'][:,0];tree=cKDTree(centres)
    for ref in [1,0,2]:
        a,b=[j for j in range(3) if j!=ref]
        u,v,fb,ncc,counts=directpair(net,ims[a],ims[b])
        x,good,err,angle=triangulate(a,b,u,v,K,E)
        st=[state(x,q,K[i],E[i],part['stable2']) for i,q in enumerate(vis)]
        proj=st[ref];hidden=good&proj['behind'];front=hidden&proj['front']
        accepted=front&st[a]['same']&st[b]['same']
        away=tree.query(x)[0]>.030
        picks=spread(x,front&away,err)
        support=supported(x,accepted);selected=spread(x,accepted&away&(support>=3),err)
        C=selected[::2];T=selected[1::2]
        assert not set(C)&set(T)
        key=SOURCES[ref];label=f'r{key}_'
        record=dict(scan=n,ref=key,a=SOURCES[a],b=SOURCES[b],**counts,coherent=int((support>=3).sum()),
            pairs=len(x),good=int(good.sum()),hidden=int(hidden.sum()),stable=int(front.sum()),agreed=int(accepted.sum()),
            spaced=len(picks),isolated=len(selected),C=len(C),T=len(T))
        summary.append(record)
        for i in np.where(front)[0]:
            points.append(dict(scan=n,ref=key,point=int(i),error=float(err[i]),angle=float(angle[i]),
                margin=float(proj['margin'][i]),agreed=int(accepted[i]),away=int(away[i]),C=int(i in C),T=int(i in T)))
        k,cams,paths,tr,test=routes(n,ref,X,real[ref])
        if ref==1:
            np.testing.assert_array_equal(cams,orig['E']);np.testing.assert_array_equal(k,orig['K'])
        probe=np.concatenate([centres,x[selected]])
        exposed=np.zeros((12,16,len(probe)),bool)
        for i,route in enumerate(paths):
            for j,e in enumerate(cams[i]):
                uv,z=P.project(probe,k,e)
                image=R.render(X.obj,P.View('tri',k,e,576,1024,'explore',key))
                live,zz=A.sample(uv,z,dict(z=sh.numpy(image['z'])),128,768,576)
                exposed[i,j]=live&((zz<=.01)|(z-zz<=.005))
            flags=exposed[i];uvis=(flags[1:10].sum(0)>=2)&flags[10:].any(0)
            cal=uvis[24::2]&~flags[0,24::2];testvis=uvis[25::2]&~flags[0,25::2]
            pair=flags[:,24::2][:,cal].any(1)
            both=uvis[:24]&(flags[1:10,:24]&pair[1:10,None]).any(0)&(flags[10:,:24]&pair[10:,None]).any(0)
            rows.append(dict(scan=n,ref=key,route=i,prior=int(ref==1 and i in orig['selected']),
                visible=int(uvis[:24].sum()),calibration=int(cal.sum()),test=int(testvis.sum()),joint=int(both.sum())))
        if ref==1:assert np.array_equal(exposed[:,:,:24],orig['clear'][:,:,:,0])
        arrays.update({label+j:y for j,y in dict(x=x,good=good,err=err,angle=angle,mutual=fb,ncc=ncc,support=support,pointsA=u,
            pointsB=v,hidden=hidden,front=front,accepted=accepted,selected=selected,exposed=exposed,K=k,E=cams).items()})
        print('DENSE45',*record.values(),max(q['joint'] for q in rows[-12:]),flush=True)
    with rec.produce(d/'calibration.npz') as f:np.savez_compressed(f,**arrays)
    with np.load(d/'calibration.npz',allow_pickle=False) as f:assert all(np.array_equal(f[k],u) for k,u in arrays.items())
    rec.table(d/'summary.csv',summary);rec.table(d/'paths.csv',rows)
    files=[d/f for f in ('request.json','calibration.npz','paths.csv','summary.csv')]
    if points:rec.table(d/'points.csv',points);files.append(d/'points.csv')
    rec.seal(d,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('SEAL45A3',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--tag',required=True);a=p.parse_args();cv2.setNumThreads(1)
    R.setup();net=G.getnet()
    for n in a.scan:run(n,a.tag,net);gc.collect();torch.cuda.empty_cache()

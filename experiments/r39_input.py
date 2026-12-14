"""Calibrated reconstruction from three raw images and projections only.
Only the neutral, cycle-checked RAFT response contributes to the deployed update.
This module uses no reference depth, scene mask, pre-existing reconstruction or novel camera.
"""
from .r39_state import *
from .r32_front import setup,base,apply
from .r32_sources import _read
from .r32_probe import geometry32,axis,uvgrid,coords,readwarp,solve,inside,sample,recover,getnet,SHA
from .r32_motion import bounds32,reduce32,diffuse32
from itertools import permutations
def prepare39(trip,policy):
    K,E,names,hashes=trip
    assert len(names)==len(K)==len(E)==3
    photos=[];ks=[]
    for k,e,p in zip(K,E,names):
        rgb=_read(scoped(Path(p)),3) if isinstance(p,(str,Path)) else p
        h,w=rgb.shape[:2];assert (h,w)==(1200,1600) and rgb.dtype==np.uint8
        if policy=='raw':
            photos.append(rgb);ks.append(k);continue
        assert policy in ('matched','shared')
        # Use the projection precision and the centered inscribed aperture used by
        # the frozen posed baseline. No call to the baseline network or its output.
        P=(k@e[:3]).astype('f4')
        v=cv2.decomposeProjectionMatrix(P)[0];v=v/v[2,2]
        b=2*max(int(min(v[0,2],w-v[0,2])),int(min(v[1,2],h-v[1,2])))
        h0=int(round(b*h/w));assert b>0 and h0>0
        f=.5*(v[0,0]+v[1,1])
        g=v.copy();g[0,0]=g[1,1]=f;g[:2,2]=[b/2.,h0/2.]
        mp,mq=cv2.initUndistortRectifyMap(v,np.zeros(4),None,g,(b,h0),cv2.CV_32FC2)
        im=cv2.remap(rgb,mp,mq,cv2.INTER_LANCZOS4,borderMode=cv2.BORDER_REPLICATE)
        photos.append(im)
        # Rectified pinhole projection. Use the digital center at half resolution.
        ks.append(np.array([[float(f),0.,b/2.],[0.,float(f),h0/2.],[0.,0.,1.]]))
    assert len(set(q.shape for q in photos))==1
    if policy=='shared':
        # A calibration-only numerical control. Equal averaging, no predicted
        # support, no use of sparse reconstruction or reference cameras.
        scale=photos[0].shape[1]/512.
        focals=torch.tensor([a[0,0]/scale for a in ks],dtype=torch.float32,device='cpu')
        f=float(focals.mean().log().exp())*scale
        for a in ks:a[0,0]=a[1,1]=f
    return np.stack(ks),E,photos,hashes
def run_network39(model,api,trip,trace,hook=None):
    K,E,rgb,hs=trip;size=rgb[0].shape[:2]
    def run(ii,res):
        q=(K[ii],E[ii],[rgb[i] for i in ii],hs)
        a,t=apply(model,api,q,res,source_hw=size)
        inv=np.argsort(ii)
        r={k:a[k][inv] for k in ('K','E','rgb','z','conf')}
        trace.append(dict(order='-'.join(str(i) for i in ii),**t))
        if hook is not None:hook(r,ii,res)
        return r
    w=run([0,1,2],672);hi=run([0,1,2],1008)
    h,b=w['z'].shape[1:];grid=uvgrid(h,b)
    fine=torch.stack([sample(T(d),((grid@torch.linalg.inv(T(k)).T)@T(g).T)[...,:2])
        for d,k,g in zip(hi['z'],w['K'],hi['K'])])
    pairs={}
    for omit in range(3):
        pair=[i for i in range(3) if i!=omit]
        x=run(pair,672);y=run(pair[::-1],672)
        for loc,i in enumerate(pair):
            for cur in (x,y):assert np.array_equal(cur['rgb'][loc],w['rgb'][i])
            pairs[omit,i]=(T(x['z'][loc])+T(y['z'][loc]))*.5
    mids=torch.stack([torch.stack([pairs[j,i] for j in range(3) if j!=i]) for i in range(3)])
    z=T(w['z'])
    basis=(torch.cat([mids-z[:,None],(fine-z)[:,None]],1)*1000.).clamp(-15.9,15.9).contiguous()
    return w,basis
def neutral39(w,net):
    k,e,z,X=T(w['K']),T(w['E']),T(w['z']),T(w['rgb'])/255.
    h,b=z.shape[-2:];uv=uvgrid(h,b)[...,:2];bank={};rows=[];pairs={}
    for i,j in permutations(range(3),2):
        P=geometry32(k,e,i,j,z)
        q,valid=readwarp(net,X[i],X[j],coords(P,z[i],0),uv)
        center,u,v,t0=axis(P,z[i])
        y=((q-center)*u).sum(-1);d,ok=recover(P,z[i],y)
        _,err,possible0,possible=solve(P,q)
        aligned=valid&possible&(err<=.75)&ok&(t0>.1)
        bank[i,j]=(q,valid&bool(int(aligned.sum())>100),center,u,v,t0,y,d,ok)
    for i,j in permutations(range(3),2):
        q,valid,center,u,v,t0,y,d,ok=bank[i,j]
        back,other=bank[j,i][:2]
        fb=(sample(back,q)-uv).norm(dim=-1)
        epi=abs(((q-center)*v).sum(-1))
        spot=ok&valid&(t0>.1)&(epi<=.75)&(abs(y)<150.)
        cycle=spot&(sample(other.float(),q)>.999)&(fb<=1.)
        weight=(1.+(epi/.45).square()+(fb/.6).square()).reciprocal()
        pairs[i,j]=dict(zero=torch.where(ok,d,z[i]),neutral=cycle,cycle_score=weight,fb=fb)
        rows.append(dict(i=i,j=j,valid=int(valid.sum()),epipolar=int(spot.sum()),kept=int(cycle.sum()),
            epi=float(epi[cycle].mean()) if cycle.any() else None))
    return pairs,rows
def prepare_evidence39(w,pairs):
    fields,links,base,offset=reduce32(w,pairs,'zero')
    x=T(w['z'])*torch.exp(.001*diffuse32(w,fields,links,offset,cross=True))
    modes,summary=bounds32(w,pairs,fields,x)
    return dict(center=arr(x),delta=arr(fields['delta']),keep=arr(fields['keep']),low=arr(modes['joint'][0]),
        high=arr(modes['joint'][1])),summary
def pixels39(trip):
    return [hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in trip[2]]
@torch.no_grad()
def construct39(n,tag,api,model,net,policy):
    if saved39(n,tag,{},[policy]):return
    torch.manual_seed(601);np.random.seed(601);torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    d=out39(n,tag);files={};rows=[]
    trip=prepare39(raw(n,SOURCES),policy);a=time.monotonic()
    print('SOURCE39',n,trip[2][0].shape,trip[0][:,0,0].tolist(),flush=True)
    w,basis=run_network39(model,api,trip,rows);torch.cuda.synchronize();b=time.monotonic()
    table(d/'sensors.csv',rows)
    print('DA39',n,len(rows),float(T(w['z']).median()),round(b-a,2),flush=True)
    pairs,flow=neutral39(w,net);table(d/'matches.csv',flow);torch.cuda.synchronize();c=time.monotonic()
    evidence,summary=prepare_evidence39(w,pairs)
    torch.cuda.synchronize();t1=time.monotonic()
    assert torch.isfinite(basis).all() and len(flow)==6 and len(rows)==8
    print('ANCHOR39',n,summary,flush=True)
    archive(d,files,'evidence',**w,**evidence,ids=np.asarray(SOURCES),basis=arr(basis),sensor=trip[0])
    table(d/'cost.csv',[dict(scan=n,rectify=a-t,prior=b-a,raft=c-b,transport=t1-c,compute=t1-t,
        serialize=time.monotonic()-t1,main=8,pairs=6)])
    finish39(n,tag,d,files,__file__,t,arms=[policy],lock={},type='calibrated',policy=policy,
        ids=list(SOURCES),summary=summary,raw=trip[3],pixels=pixels39(trip),dimensions=list(trip[2][0].shape),
        K=trip[0].tolist(),raft=SHA,model=base.FILES,da3=base.UPSTREAM_SHA,video=0)
if __name__=='__main__':
    a,ns=args39(['policy']);torch.set_num_threads(2);cv2.setNumThreads(1)
    model,api,_=setup();net=getnet()
    for n in a.scan:construct39(n,a.out,api,model,net,a.policy)
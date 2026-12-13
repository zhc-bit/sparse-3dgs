"""29D4. Recover poses from persistent tracks on input rays, without path conditioning.
Run a second, masked pass. Test two distinct time steps and expose false positive poses
using forward renders under the identical target cameras. Camera commands only score results.
"""
from .r29_observe import *
from .r27_match import colorat,inside
from .r23_sweep import xy,sampler
from .r28_tracks import geom28
from .r25_tracks import picture

def lift2(x,p):return torch.stack([sampler(v,p.contiguous()) for v in x.unbind(-1)],-1)
def imagepack(imgs,holes):
    g=xy(512,512)/2.
    return torch.stack([torch.where((sampler(T(mask),g)>.001)[...,None],.5,colorat(T(im)/255.,g))
                    for im,mask in zip(imgs,holes)]).mul(2.).sub(1.).permute(0,3,1,2).contiguous()
def edges29(net,inp):
    # Index zero is always the real reference. The sixteen frames are indexed from one.
    ps=[(k-1,k) for k in range(1,17)]+[(k-2,k) for k in range(3,17)]
    flows={}
    for a in range(0,len(ps),3):
        bb=ps[a:a+3];edges=bb+[(j,i) for i,j in bb]
        l,r=zip(*edges)
        q=net(inp[list(l)],inp[list(r)],num_flow_updates=12)[-1].permute(0,2,3,1)
        assert torch.isfinite(q).all()
        for (i,j),f in zip(edges,q):flows[i,j]=f[::2,::2].contiguous()/2.
    return flows

def make_tracks(net,imgs,holes,Z,K,anchor):
    inp=imagepack(imgs,holes);flows=edges29(net,inp)
    grid=xy(256,256)[1::2,1::2].contiguous();N=len(grid)
    bad=[T(cv2.dilate(h.astype('u1'),np.ones((9,9),'u1'))) for h in holes]
    valid=(Z[1::2,1::2]>.15)&(Z[1::2,1::2]<2.5)&(bad[0][1::2,1::2]==0)
    R=torch.cat((grid,torch.ones_like(grid[...,:1])),dim=2)@T(np.linalg.inv(K).T@anchor[:3,:3])
    W=T(origin(anchor))+Z[1::2,1::2,None]*R
    result=[];paths=[]
    for stride in [1,2]:
        track=[(grid,valid)];path=[]
        for i in range(1,17):
            prev=i-stride if i>stride else i-1
            a,keep=track[prev]
            b=a+lift2(flows[prev,i],a)
            back=b+lift2(flows[i,prev],b)
            good=keep&inside(b,256,256,3)&((a-back).norm(dim=-1)<=.75)&(sampler(bad[i],b.contiguous())<.001)
            track.append((b,good))
            x,y=[v[good].double().contiguous().cpu().numpy() for v in (W,b)]
            E,stats=solve27(K,(x,y))
            path.append((E,stats))
        result.append(path)
        paths.append(np.stack([torch.cat((b,k[...,None].float()),-1).cpu().numpy() for b,k in track[1:]]))
    return result,np.stack(paths)

def synthetic29(n):
    r=ROUTES[n];P,V,J=sets(n)
    w,z,G,Q=seed_scene(n);D={j:(B,X,v) for j,B,X,v in tasks_d(n)}
    full=identity29(G,D,P[r[0]])
    with np.load(verified29(n,'29D0','inputs.npz')) as f:K=f['K'];cmd=f['E']
    for mode,M in zip(MODES,cmd):
        g=[render0(calibration(K,e,256,256),full) for e in M]
        imgs=np.stack([picture(y) for y in g]);z=g[0]['depth']
        yield 0,mode,imgs,imgs[0],K,M,dict(scene=digest(full),mode=mode,images=fingerprint(imgs)),z
def real29(n):
    sc=geom28(n)
    for seed,mode,imgs,ref,K,E,r in clips29(n):
        np.testing.assert_allclose(sc['K'][1],K,atol=.00001)
        np.testing.assert_allclose(sc['E'][1],E[0],atol=.00001)
        yield seed,mode,imgs,ref,K,E,r,sc['Z'][1]

def mask29(raw,K,X,base):
    holes=[];prior=[];last=base
    for j in range(16):
        a=raw[0][j][0];b=raw[1][j][0]
        if a is not None:last=a
        elif b is not None:last=b
        mask=roi(K,last,X)
        if b is not None:mask|=roi(K,b,X)
        holes.append(cv2.dilate(mask,np.ones((55,55),'u1'))>0)
        prior.append(int(a is not None)+int(b is not None))
    return holes,prior
def residual29(K,A,B,X):
    if A is None or B is None:return -1.
    x=project(K,A,X)[0];y=project(K,B,X)[0]
    return float(np.median(np.linalg.norm(x-y,axis=-1)))

@torch.no_grad()
def recover(n,out,net,synth):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks=tasks_d(n);X=np.concatenate([v[2] for v in tasks])
    focus=np.concatenate([v[2] for v in tasks if v[0] in ROUTES[n][1]])
    RH=[];K0=[];E0=[];M0=[];records=[];ledger=[];pics=[];audit=[];files={}
    for seed,mode,imgs,ref,K,cmd,receipt,z in (synthetic29 if synth else real29)(n):
        ledger.append(receipt);base=lens(n,25,1.,256)[1]
        np.testing.assert_allclose(cmd[0],base,atol=1.e-6)
        seq=[ref,*imgs]
        raw,_=make_tracks(net,seq,[np.zeros((256,256),bool)]*17,z,K,base)
        exclusion,prior=mask29(raw,K,X,base)
        h0=cv2.dilate(roi(K,base,X),np.ones((55,55),'u1'))>0
        traces,coords=make_tracks(net,seq,[h0]+exclusion,z,K,base)
        f0=f'tracks{seed}_{mode}.npz'
        io.npz_atomic(d/f0,target=coords[:,:,:,:,:2].astype('f'),live=coords[:,:,:,:,2].astype('u1'))
        files[f0]=io.sha(d/f0)
        for f,pic in enumerate(imgs):
            mask=exclusion[f];mats=[cmd[f]];ix=len(records)
            info=dict(scan=n,ix=ix,seed=seed,mode=mode,frame=f,pre=prior[f],excluded=int(mask.sum()),digest=fingerprint(pic))
            records.append(info)
            for level,paths in [('raw',raw),('protected',traces)]:
                dev=residual29(K,paths[0][f][0],paths[1][f][0],focus)
                for j,k in enumerate(['step','shortcut']):
                    A,u=paths[j][f]
                    miss=int(((roi(K,A,X)>0)&~mask).sum()) if A is not None else -1
                    v=dict(**info,fit=k,miss=miss,**u,**report29(K,base,cmd[f],A,focus),level=level,agreement=dev)
                    audit.append(v)
                    if level=='protected':
                        mats.append(A if A is not None else np.full((4,4),np.nan));RH.append(v)
            K0.append(K);E0.append(mats);M0.append(mask);pics.append(pic)
        for name,vals in [('pose',RH),('frames',records),('ledger',ledger),('audit',audit)]:table(d/(name+'.csv'),vals)
        io.npz_atomic(d/'camera.npz',K=np.stack(K0),E=np.array(E0),blocked=np.stack(M0),pic=np.stack(pics))
        io.put(d/'progress.json',dict(scan=n,mode=mode,count=len(records),seconds=time.monotonic()-t))
        print('TRACK',n,seed,mode,len(records),sum(x['admit'] for x in RH[-32:]),round(time.monotonic()-t,2),flush=True)
    assert len(RH)==2*len(records) and len(records)==(64 if synth else 128)
    for p in [*d.glob('*.csv'),d/'camera.npz']:files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,parent=b25(n,'25A2')[2],input=b29(n,'29D0')[2],synthetic=bool(synth),
          code=io.sha(Path(__file__)),model=SHA,frames=len(records),tasks=len(tasks),seconds=time.monotonic()-t))
    print('DONE',n,len(records),len(RH),flush=True)

from .r28_occvis import frame28d
@torch.no_grad()
def track_visibility(n,out,src):
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    K,U=specs(n);R,V,J=sets(n);route,focus,ends=ROUTES[n];r=R[route]
    F=readrows(verified29(n,src,'frames.csv'));P=readrows(verified29(n,src,'pose.csv'))
    with np.load(verified29(n,src,'camera.npz')) as f:M=f['E'];blocked=f['blocked'];pics=f['pic']
    full=identity29(G,tasks,r);bank={}
    for j,(B,X,v) in tasks.items():
        # All originally proposed additions receive an opportunity on this query.
        # Composite tasks are tested in their complete, jointly guarded context.
        chosen=j in ids(r)
        parent=leave_one(G,tasks,r,j) if chosen else G
        new=full if chosen else fuse([parent,B])
        bank[j]=(parent,new,B,X,v)
    rows=[];pairs=[];priority=[];scores=[];files={}
    for start in range(0,len(F),16):
        I=list(range(start,start+16));z=F[start];seed=int(z['seed']);mode=z['mode']
        assert all(F[i]['mode']==mode and int(F[i]['seed'])==seed and int(F[i]['frame'])==i-start for i in I)
        assert all(fingerprint(pics[i])==F[i]['digest'] for i in I)
        for m,kind in enumerate(['command','step','shortcut']):
            matches={}
            for i in I:
                E=M[i,m];ok=bool(np.isfinite(E).all());err=0.
                if m:
                    q=P[i*2+m-1];assert q['fit']==kind and int(q['ix'])==i and int(q['admit'])==ok
                    err=float(q['err'])
                if ok:cam=calibration(K,E,256,256);refs={}
                for j,(parent,new,B,X,v) in bank.items():
                    meta=dict(scan=n,seed=seed,mode=mode,kind=kind,task=j,main=int(j in focus),in_group=int(j in ids(r)))
                    if ok:
                        if id(parent) not in refs:refs[id(parent)]=render0(cam,parent)
                        a,h=frame28d(K,E,cam,refs[id(parent)],new,blocked[i],X,m)
                    else:a=None;h=dict(count=-1,width=-1.,miss=-1,covered=0,vis=0,color=-1)
                    x=dict(**meta,ix=i,frame=i-start,pose=int(ok),err=err,**h)
                    rows.append(x);matches[j,i]=(x,a)
            for j,(parent,new,B,X,v) in bank.items():
                meta=dict(scan=n,seed=seed,mode=mode,kind=kind,task=j,main=int(j in focus),in_group=int(j in ids(r)))
                options=[]
                for i,k in combinations(I,2):
                    l,a=matches[j,i];y,b=matches[j,k]
                    known=l['pose']*y['pose'];safe=l['covered']*y['covered']
                    threshold=max(1.,2.*np.hypot(l['err'],y['err'])) if known else -1.
                    u=dict(**meta,i=i,k=k,first=i-start,last=k-start,requested=int((i-start,k-start)==(10,15)),
                        pose=known,protected=safe,px=threshold,left=l['count'],right=y['count'],visible=0,shared=0,moving=0,
                        distinguish=0,area=0.,geometry=0,strong=0,depth=0)
                    if known and l['vis'] and y['vis']:
                        res=hidden_gate(a,b,X,threshold)
                        for key in ['visible','shared','moving','distinguish','area','geometry']:u[key]=res[key]
                        u['strong']=hidden_gate(a,b,X,max(4.,threshold))['geometry']
                        u['depth']=sep29([a,b],B,X,Q[int(v['cam'])][-1])['depth']
                    u['passpair']=safe*u['geometry']
                    pairs.append(u)
                    if u['passpair']:options.append(u)
                if options:
                    top=max(options,key=lambda x:(x['area'],x['distinguish'],min(x['left'],x['right']),-x['i'],-x['k']))
                    priority.append(top)
                    if m:
                        use=[top['i'],top['k']];gen=Q[int(v['cam'])][-1]
                        test=score_case(parent,B,X,gen,[(K,M[i,m]) for i in use],[pics[i] for i in use])
                        for a in decode(test):
                            # The selected opportunity alone cannot certify the depth of the scene.
                            scores.append(dict(**meta,i=use[0],k=use[1],**{('joint_mm' if k=='joint' else k):v0 for k,v0 in a.items()}))
                        f=f'profile{start}_{kind}_{j}.npz';io.npz_atomic(d/f,off=OFF,curves=test[0],points=test[1]);files[f]=io.sha(d/f)
        for name,q in [('frames',rows),('pairs',pairs),('selection',priority),('readout',scores)]:
            if q:table(d/(name+'.csv'),q)
        io.put(d/'progress.json',dict(scan=n,start=start,count=len(pairs),profiles=len(scores),seconds=time.monotonic()-t))
        print('ACTUAL',n,seed,mode,len(rows),len(pairs),len(priority),len(scores),round(time.monotonic()-t,2),flush=True)
    assert len(pairs)==(len(F)//16)*3*120*len(tasks) and len(rows)==len(F)*3*len(tasks)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,input=b29(n,src)[2],parent=b25(n,'25A2')[2],code=io.sha(Path(__file__)),
        frames=len(rows),pairs=len(pairs),selected=len(priority),profiles=len(scores),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(pairs),len(priority),len(scores),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=list(ROUTES),required=True)
    p.add_argument('--out',required=True);p.add_argument('--mode',required=True,choices=['ideal','real','visible']);p.add_argument('--src')
    a=p.parse_args();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    if a.mode!='visible':net=getnet()
    for n in a.scan:
        if a.mode!='visible':recover(n,a.out,net,a.mode=='ideal')
        else:track_visibility(n,a.out,a.src)

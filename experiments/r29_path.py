"""29A1. Construct a route bank by intervening on the entire 3D scene.
Uses input-derived alternatives and calibration. No images at the candidate cameras.
"""
from .r28_occpose import *
from .r25_options import crop
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree

def out29(n,stage):
    assert stage.isalnum()
    d=folder('R29')/stage/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b29(n,stage):return bundle23(n,stage,'R29')
def verified29(n,stage,f):
    d,u,h=b29(n,stage)
    return io.verified(d/f,u['files'][f])
def lock29(stage):
    sig={}
    for n in NS:
        d,u,h=b29(n,stage)
        for f,g in u['files'].items():io.verified(d/f,g)
        sig[str(n)]=h
    return sig

def origin(E):return -E[:3,3]@E[:3,:3]
def path29(n,u,v):
    K,E=lens(n,25,1.,256)
    p=[(q,*lens(n,q,1.,256)) for q in (u,v)]
    p.sort(key=lambda a:(np.linalg.norm(origin(a[2])-origin(E)),a[0]))
    cams=[E,p[0][-1],p[1][-1]];t=np.arange(16);keys=[0,10,15]
    R=Slerp(keys,Rotation.from_matrix(np.stack([e[:3,:3] for e in cams])))(t).as_matrix()
    C=np.stack([origin(e) for e in cams])
    X=np.stack([np.interp(t,keys,x) for x in C.T],1)
    M=np.tile(np.eye(4),(16,1,1));M[:,:3,:3]=R;M[:,:3,3]=-(R@X[:,:,None])[:,:,0]
    np.testing.assert_allclose(M[keys],cams,atol=1.e-6)
    cmd=M@np.linalg.inv(E);cmd[0]=np.eye(4)
    d=np.linalg.norm(np.diff(C,axis=0),axis=1)*1000.
    a=np.rad2deg(Rotation.from_matrix(R[1:]@R[:-1].transpose(0,2,1)).magnitude())
    return K,M,cmd,dict(a=int(p[0][0]),b=int(p[1][0]),length=float(d.sum()),baseline=float(d[-1]),
                         angle=float(a.sum()),turn=float(a.max()),kdev=max(float(abs(q[1]-K).max()) for q in p))
def square(M):
    if not M.any():return 0.
    return 2.*float(cv2.distanceTransform(np.pad(M.astype('u1'),1),cv2.DIST_L2,cv2.DIST_MASK_PRECISE).max())-1.
def guard29(n,j,G,parts,C):
    P=fuse([G,*parts]) if parts else G
    restore=crop(P,slice(0,len(G[0])))
    assert digest(restore)==digest(G)
    R=source_risk(n,j,C,P)
    for row,(v,c,r) in zip(R,C):
        o=render0(c,P);z=r['depth'];ok=(z>.01)&(r['alpha']>=.5)
        da=(r['alpha']-o['alpha']).abs()
        row.update(alpha_max=float(da.max()),alpha05=int((ok&(da>.05)).sum()))
    return bool(good_source(R) and max(x['alpha05'] for x in R)==0),R,digest(P),len(P[0])-len(G[0])

def vis29(K,E,c,base,full):
    r=render0(c,full)
    M,drgb,_=delta(base,r);m=M.cpu().numpy()
    return dict(K=K,E=E,M=m,z=r['depth'].cpu().numpy(),N=int(m.sum()),width=square(m),
                rgb=int((M&(drgb>5.)).sum()),event=0,score=0.)

@torch.no_grad()
def plan(n,out):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks=tasks_d(n);cells={j:B for j,B,X,r in tasks};src=b25(n,'25A2')
    sig=digest(G);assert sig==src[1]['parent']
    C=frame_sources(w,G);S=[];Tsk=[];H=[];P=[];A=[];files={};Bnk={};poses=[];cmds=[];J={}
    K,_=lens(n,25,1.,256)
    for v in TARGETS:
        _,E=lens(n,v,1.,256);cam=calibration(K,E,256,256)
        Bnk[v]=(E,cam,render0(cam,G))
    for j,B,X,r in tasks:
        with np.load(verified25(n,'25A2',r['source'])) as q:anchor=q['xyz']
        independent=True
        for h,(p,Y) in J.items():
            f=cKDTree(X).query(Y)[0];g=cKDTree(Y).query(X)[0]
            overlap=max(np.mean(f<=.005),np.mean(g<=.005))
            sep=float(np.linalg.norm(anchor-p)*1000.)
            independent&=bool(overlap<.5 and sep>=30.)
            H.append(dict(scan=n,first=h,second=j,mm=sep,overlap=overlap))
        J[j]=anchor,X
        assert independent
        safe,R,identity,count=guard29(n,j,G,[B],C);S+=R
        assert identity==r['action'] and safe
        full=fuse([G,B])
        Tsk.append(dict(scan=n,task=j,safe=int(safe),independent=int(independent),parent=sig,proposal=identity,restore=sig,
                         count=count,original=r['cam']))
        for v in TARGETS:
            e,c,o=Bnk[v]
            a=vis29(K,e,c,o,full)
            assert a['N']<65536
            Bnk[j,v]=a
    for i,(u,v) in enumerate(combinations(TARGETS,2)):
        L,M,cmd,q=path29(n,u,v);poses.append(M);cmds.append(cmd)
        assert np.allclose(L,K)
        a,b=q['a'],q['b']
        detail=[];usable=[]
        for j,B,X,r in tasks:
            first,last=Bnk[j,a],Bnk[j,b]
            g=hidden_gate(first,last,X,1.)
            tight=hidden_gate(first,last,X,4.)
            rec=dict(scan=n,route=i,a=a,b=b,task=j,wa=first['width'],wb=last['width'],
                     ra=first['rgb'],rb=last['rgb'],strong=tight['geometry'],**g)
            detail.append(rec)
            if g['geometry']:usable.append(j)
        # An action may pass in isolation but be hidden or conflict when composed.
        effective=usable.copy();nint=0
        if usable:
            safe,R,identity,amount=guard29(n,100+i,G,[cells[j] for j in usable],C);S+=R
            many=fuse([G]+[cells[j] for j in usable])
            total={x:vis29(K,*Bnk[x],many) for x in (a,b)}
            if len(usable)>1:
                for j in usable:
                    less=fuse([G]+[cells[k] for k in usable if k!=j])
                    vis={}
                    for x in [a,b]:
                        e,c,ref=Bnk[x]
                        vis[x]=vis29(K,e,c,render0(c,less),many)
                    res=hidden_gate(vis[a],vis[b],J[j][1],1.)
                    if not res['geometry']:effective.remove(j);nint+=1
            if not safe or nint:effective=[]
        else:safe=True;identity=sig;amount=0
        for y in detail:y['joint']=int(y['task'] in effective)
        A.extend(detail)
        P.append(dict(scan=n,route=i,**q,marginal=len(usable),actions=len(effective),lost=nint,add=amount,
                visible=sum(y['visible'] for y in detail),strong=sum(y['strong']*y['joint'] for y in detail),
                appearance=sum(min(y['ra'],y['rb']) for y in detail),coverage=sum(min(y['first'],y['second']) for y in detail),
                area=sum(y['joint']*np.log1p(y['area']) for y in detail),joint=int(safe),composite=identity,
                parent=sig,restore=sig,tasks=','.join(map(str,effective))))
        if (i+1)%7==0:
            table(d/'routes.csv',P);io.put(d/'progress.json',dict(scan=n,route=i,seconds=time.monotonic()-t))
            print('PATH',n,i+1,len(A),round(time.monotonic()-t,1),flush=True)
    assert digest(G)==sig
    rng=np.random.default_rng(290000+n)
    random=int(rng.integers(28));select=[]
    scores={'joint':lambda y:(y['actions'],y['area']),'cover':lambda y:(y['coverage'],),
          'visible':lambda y:(y['visible'],),'long':lambda y:(y['baseline'],),'short':lambda y:(-y['length'],),
          'rgb':lambda y:(y['appearance'],),'random':lambda y:(int(y['route']==random),)}
    for key,val in scores.items():
        pick=max(P,key=lambda y:(*val(y),-y['length'],-y['route']))
        select.append(dict(rule=key,**pick))
    for f,vals in [('options',Tsk),('overlap',H),('guard',S),('choices',select),('witness',A),('routes',P)]:
        if vals:table(d/(f+'.csv'),vals);files[f+'.csv']=io.sha(d/(f+'.csv'))
    io.npz_atomic(d/'camera.npz',E=np.stack(poses),command=np.stack(cmds),K=K)
    files['camera.npz']=io.sha(d/'camera.npz')
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),parent=sig,source=src[2],
            tasks=len(tasks),rows=len(A),seconds=time.monotonic()-t))
    print('DONE',n,len(tasks),select[0]['a'],select[0]['b'],select[0]['tasks'],round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:plan(n,a.out)

"""32C5. Choose virtual camera calls without any readings from those cameras.
Plans are sealed before running the geometric model. Multiple controls share identical queries.
"""
from .r32_policy import *
from .r32_native import matched
from .r32_front import apply as da_infer
from scipy.spatial.transform import Slerp,Rotation

def viewpoints(w):
    H,W=w['z'].shape[-2:]
    E=np.array(w['E'],float);K=np.array(w['K'],float);c=np.stack([center(e) for e in E])
    unit=float(np.linalg.norm(np.diff(c,axis=0),axis=1).mean())
    z=float(np.median(w['z'][1,H//4:3*H//4,W//4:3*W//4]))
    mid=E[1,:3,:3];pivot=c[1]+z*mid[2];norm=lambda v:v/np.linalg.norm(v)
    assert .001<unit<2. and z>.01
    A=[]
    for i,j in ((0,1),(1,2)):
        rot=Slerp([0,1],Rotation.from_matrix(E[[i,j],:3,:3]))
        for a in (.25,.75):
            r=rot(a).as_matrix();p=(1.-a)*c[i]+a*c[j]
            A.append(('between',(1.-a)*K[i]+a*K[j],r,p))
    for label,m,radius,phase in [('near',4,.45,45.),('far',8,1.15,0.)]:
        for i in range(m):
            a=np.deg2rad(phase+360.*i/m)
            p=c[1]+radius*unit*(mid[0]*np.cos(a)+mid[1]*np.sin(a))
            f=norm(pivot-p);u=norm(np.cross(mid[1],f));v=np.cross(f,u)
            A.append((label,K[1],np.stack([u,v,f]),p))
    R=[];L=[];S=[]
    for i,(kind,k,r,p) in enumerate(A):
        e=np.eye(4);e[:3,:3]=r;e[:3,3]=-r@p
        np.testing.assert_allclose(center(e),p,atol=1.e-7)
        np.testing.assert_allclose(r@r.T,np.eye(3),atol=1.e-6)
        assert np.linalg.det(r)>.99999
        dist=np.linalg.norm(c-p,axis=1);R.append(e);L.append(k)
        S.append(dict(view=i,band=kind,near_mm=float(dist.min()*1000.),base_mm=float(dist[1]*1000.),
                      unit=unit,pivot_z=z))
    assert len(R)==16
    return np.stack(L),np.stack(R),S
def input32(n,parent,arm):
    a,b,G=payload(n,parent,arm)
    w=dict(a,z=b['z'],rgb=np.rint(255*b['rgb']).clip(0,255).astype('u1'))
    return a,b,w,G
def strategies32(rows):
    def order(k,reverse=True):
        return [int(q['view']) for q in sorted(rows,key=lambda x:x[k],reverse=reverse)][:4]
    strategies=dict(benefit=order('score'),exposure=order('positive'),cover=order('empty'),valid=order('valid'),
        spread=order('rival'),gross=order('gross'),reverse=order('score',False),fixed=[8,10,12,14],
        interp=[0,1,2,3],near=[4,5,6,7])
    # The signed budget may choose zero, unlike the four-call controls.
    strategies['skip']=[i for i in strategies['benefit'] if rows[i]['score']>0]
    return strategies
def field32(n,source):
    model=get(n,source,'models')
    return {k:T(model['v0_'+k]) for k in ['pre','post']}
@torch.no_grad()
def plan32(n,tag,src,arm,policy):
    precise();t=time.monotonic();d=out(n,tag);f={};rows=[]
    q=receipt(n,src)[1];k=receipt(n,policy)[1]
    assert q['inputs']==k['base']
    a,b,w,G=input32(n,src,arm);A=build(a)
    h,b0=w['z'].shape[-2:]
    K,E,details=viewpoints(w);F0=field32(n,policy)
    archive(d,f,'cameras',K=K,E=E)
    for i,r in enumerate(details):
        p=project_field(G,K[i],E[i],h,b0)
        p['alt']=arr(draw(calibration(K[i],E[i],h,b0),*A)['depth'])
        idx,pre,stats=feat32(w,p,a['z'])
        reward=apply32(pre,F0['pre'])
        delta=signal32(reward[:,6:])
        archive(d,f,'cam'+str(i),**p,idx=arr(idx),pre=arr(pre))
        row=dict(scan=n,**r,**stats,score=float(delta.sum()),positive=float(delta.relu().sum()),
             gross=float(signal32(reward[:,3:6]).sum()),base=float(signal32(reward[:,:3]).sum()))
        rows.append(row)
        print('PLAN',n,i,r['band'],stats['empty'],len(idx),round(row['score'],2),flush=True)
        table(d/'plan.csv',rows)
    routes=strategies32(rows)
    assert all(len(set(v))==len(v)<=4 for v in routes.values())
    finish(n,tag,d,f,__file__,inputs=src,parent=receipt(n,src)[2],arm=arm,original=q['inputs'],policy=policy,
        model=receipt(n,policy)[2],routes=routes,seconds=time.monotonic()-t)
    print('DONE',n,routes,round(time.monotonic()-t,2),flush=True)
@torch.no_grad()
def ask32(n,tag,src,model,api,arms):
    precise();t=time.monotonic();d=out(n,tag);f={};rows=[]
    _,q,ref=receipt(n,src);initial=q['original'];s=receipt(n,initial)[1]
    box=s['box'];native=s.get('image_input')=='matcha_internal'
    trip=matched(n,SOURCES)[0] if native else raw(n,SOURCES,box)
    hw=(870,1160) if native else None
    w=get(n,initial,'full_std')
    names=arms or list(q['routes']);union=sorted(set(i for name in names for i in q['routes'][name]))
    for i in union:
        key='cam'+str(i);u=get(n,src,key)
        if len(u['idx'])==0:continue
        done=d/(key+'.json');fn=key+'.npz'
        if done.exists():
            y=io.read(done)
            assert y['plan']==ref and y['code']==io.sha(Path(__file__))
            io.verified(d/fn,y['sha']);f[fn]=y['sha'];r=y['row']
        else:
            raw0,meta=da_infer(model,api,trip,672,box,(u['K'],u['E'],u['resize']),source_hw=hw)
            np.testing.assert_array_equal(raw0['rgb'][:3],w['rgb'])
            np.testing.assert_allclose(raw0['K'][:3],w['K'],atol=.0005)
            archive(d,f,key,z=raw0['z'][-1:],conf=raw0['conf'][-1:],fit=raw0['fit'],raw_e=raw0['raw_e'])
            r=dict(scan=n,view=i,available=len(u['idx']),**meta)
            io.put(done,dict(plan=ref,code=io.sha(Path(__file__)),row=r,sha=f[fn]))
        rows.append(r);table(d/'calls.csv',rows);f[done.name]=io.sha(done)
        print('CALL',n,i,len(rows),round(time.monotonic()-t,1),flush=True)
    finish(n,tag,d,f,__file__,plan=src,parent=ref,requests=union,arms=names,views=[r['view'] for r in rows],
           seconds=time.monotonic()-t)
    print('DONE',n,len(rows),len(union),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arm',default='same');p.add_argument('--policy');p.add_argument('--routes',nargs='+')
    p.add_argument('--ask',action='store_true');a=p.parse_args()
    if a.ask:
        precise();model,api,_=setup()
        for n in a.scan:ask32(n,a.out,a.src,model,api,a.routes)
    else:
        assert a.policy
        for n in a.scan:plan32(n,a.out,a.src,a.arm,a.policy)

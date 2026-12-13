"""27H. Direct image-based localization, with and without triangulating source tracks.
Uses the original three photos, never a rendered view, as the matching bank.
"""
from .r27_domain import *

def realbank(w,z0):
    bank=[]
    for x,k,e,z in zip(w['rgb'],w['K'],w['E'],z0):
        assert tuple(x.shape)==(504,672,3)
        a=cv2.GaussianBlur(x,(5,5),.75)
        bank.append((T(a)/255.,T(k),T(e),z))
    return bank

def matched(net,bank,K,init,img,kind,X,scale=1):
    # Rectify the three sources into a common angular window.
    # The plain condition uses the same center crop without any pose information.
    s=256*scale;g=xy(s,s);u=g/scale;v=T(img)/255.
    masks=T(cv2.dilate(roi(K,init,X),np.ones((55,55),'u1'))>0)
    safe=sampler(masks,u.contiguous())<.01
    target=torch.where(safe[...,None],colorat(v,u),.5)
    refs=[];H=[];edges=[]
    for x,L,B,z in bank:
        if kind=='plain':
            r=256./1200.
            P=T([[r,0.,(.5-200)*r-.5],[0.,r,.5*r-.5],[0.,0.,1.]])@T(np.diag([1/.42,1/.42,1.]))
            M=torch.linalg.inv(P)
        else:
            M=induced(T(K),T(init),L,B,.85)
        H.append(M);p=mapxy(M,u)
        valid=inside(p,*z.shape)&safe
        edges.append(valid);refs.append(torch.where(valid[...,None],colorat(x,p),.5))
    batch=lambda seq:torch.stack(seq).mul(2.).sub(1.).permute(0,3,1,2).contiguous()
    A,B=batch([target]*3+refs),batch(refs+[target]*3)
    f=net(A,B,num_flow_updates=12)[-1].permute(0,2,3,1)
    assert torch.isfinite(f).all()
    V=[];iys,ixs=torch.meshgrid(torch.arange(1,256,3,device=g.device),torch.arange(1,256,3,device=g.device),indexing='ij')
    y=(iys*scale).flatten();x=(ixs*scale).flatten()
    p=g[y,x];uv=p/scale
    def sm(a,q):return sampler(a,q.reshape(1,-1,2).contiguous()).flatten()
    for j,(rgb,L,E,z) in enumerate(bank):
        q=p+f[j,y,x]
        err=(torch.stack([sm(a,q) for a in f[j+3].unbind(-1)],-1)+q-p).norm(dim=-1)/scale
        loc=mapxy(H[j],q/scale);Z=sm(z,loc)
        good=inside(q,s,s)&safe[y,x]&(sm(edges[j].float(),q)>.999)&(err<.75)&(Z>.15)
        u0=torch.cat((loc,torch.ones_like(loc[:,:1])),1)
        ray=u0@torch.linalg.inv(L).T@E[:3,:3]
        O=-E[:3,3]@E[:3,:3]
        V.append((ray,O,loc,good,Z,err))
    return uv,V

def points(bank,uv,V):
    # One 3D estimate per source ray and an alternative independent of its prior depth.
    rays,org,loc,ok,Z,err=[torch.stack(v).double() for v in zip(*V)]
    ok=ok.bool()
    xyz=org[:,None]+rays*Z[...,None]
    d=rays/rays.norm(dim=-1,keepdim=True)
    I=torch.eye(3,dtype=d.dtype,device=d.device)
    M=(I-d[...,None]*d[...,None,:])*ok[...,None,None]
    lhs=M.sum(0)+1.e-9*I
    rhs=(M@org[:,None,:,None]).sum(0)
    joint=torch.linalg.solve(lhs,rhs).squeeze(-1)
    hits=[]
    for i,(_,L,E,z) in enumerate(bank):
        U=(joint@E[:3,:3].double().T+E[:3,3].double())@L.double().T
        r=(U[:,:2]/U[:,2:].clamp_min(.001)-loc[i]).norm(dim=1)*256/504
        hits.append(ok[i]&(r<=.75)&(U[:,2]>.15)&(U[:,2]<2.5))
    hits=torch.stack(hits)
    centre=hits.sum(0)>=2
    # No source depth is used to triangulate. For the separate consistency
    # filter, require corroboration by at least one real prior.
    strong=centre&(((xyz-joint).norm(dim=2).lt(.025)&hits).sum(0)>=1)
    def cast(*L):return tuple(v.contiguous().cpu().numpy().astype(float) for v in L)
    groups={'pooled':cast(xyz[ok],uv[None].expand(3,-1,-1)[ok]),'multi':cast(joint[centre],uv[centre]),
            'corroborated':cast(joint[strong],uv[strong])}
    for j in range(3):groups['src'+str(j)]=cast(xyz[j,ok[j]],uv[ok[j]])
    return groups

def solve27(K,cloud):
    X,Y=cloud
    val=((Y[:,0].astype(int)//16+2*(Y[:,1].astype(int)//16))%3)==0
    fit=~val
    u=dict(points=len(Y),train=int(fit.sum()),check=int(val.sum()),inliers=0,valid=0,err=-1.,p90=-1.,admit=0,bins=0,rate=0.)
    if fit.sum()<96 or val.sum()<48:return None,u
    cv2.setRNGSeed(2710)
    ok,r,t,ix=cv2.solvePnPRansac(X[fit],Y[fit],K,None,iterationsCount=400,reprojectionError=1.5,confidence=.999,flags=cv2.SOLVEPNP_EPNP)
    if not ok or ix is None or len(ix)<64:return None,u
    ix=ix.ravel();u['inliers']=len(ix)
    r,t=cv2.solvePnPRefineLM(X[fit][ix],Y[fit][ix],K,None,r,t)
    A=np.eye(4);A[:3,:3]=cv2.Rodrigues(r)[0];A[:3,3]=t.ravel()
    p,z=project(K,A,X[val]);error=np.linalg.norm(p-Y[val],axis=1)
    valid=(z>.05)&(error<=1.5);bins=len(set(map(tuple,(Y[val][valid]//32).astype(int))))
    u.update(valid=int(valid.sum()),err=float(np.median(error)),p90=float(np.quantile(error,.9)),bins=bins,rate=float(valid.mean()),
           admit=int(valid.sum()>=48 and valid.mean()>=.60 and bins>=8))
    return (A if u['admit'] else None),u

def experiments(n,G,mode):
    if mode=='real':
        angles={v:lens(n,v,1.,256) for v in TARGETS}
        images={v:extra27(n,v) for v in TARGETS}
        swap={a:b for u,v in PAIRS for a,b in [(u,v),(v,u)]}
        for v in TARGETS:
            K,E=angles[v];j=swap[v];L,P=angles[j]
            remap=cv2.warpPerspective(images[j],K@np.linalg.inv(L),(256,256),flags=cv2.INTER_LINEAR)
            synth=picture(render0(calibration(K,E,256,256),G))
            for domain,img,target in [('photo',images[v],E),('synth',synth,E),('mismatch',remap,P)]:
                for side in [0,1]:
                    yield domain,v,0,'real',side,['minus','plus'][side],K,E,E,perturb(E,side),img,target,None
    else:
        ref=reference27(n)
        for seed in OLD:
            for motion in MOTION:
                q=registry(n,seed,motion);K,E=q['K'],q['E']
                for i in IDS4:
                    cmd=q['request'][i];plan=cmd@E
                    mini=cmd.copy();mini[:3,3]*=.12
                    frame=q['images'][i]
                    synth=picture(render0(calibration(K,plan,256,256),G))
                    fit0=q['actual'][i]@E if np.isfinite(q['error'][i]) else None
                    for domain,img,target,proxy in [('video',frame,None,fit0),('repeat',ref,E,None),('command',synth,plan,None)]:
                        for start,init in [('zero',E),('short',mini@E),('full',plan)]:
                            yield domain,25,seed,motion,i,start,K,E,plan,init,img,target,proxy
@torch.inference_mode()
def run(n,out,net,mode,scale,kinds):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2);t=time.monotonic()
    d=out27(n,out);w,z0,G,Q=seed_scene(n);bank=realbank(w,z0)
    src='27F1' if mode=='real' else '27F2'
    def ext(r):return (r['domain'],int(r['cam']),int(r['seed']),r['motion'],int(r['frame']),r['start'])
    checks={ext(x):x['image'] for x in rows(verified27(n,src,'recovery.csv')) if x['method']=='dense'}
    records=[];cameras=[];cache={}
    for step,(domain,v,seed,move,i,start,K,base,plan,init,img,target,proxy) in enumerate(experiments(n,G,mode)):
        key=domain,v,seed,move,i,start
        h=hashlib.sha256(img.tobytes()).hexdigest();assert h==checks[key]
        for align in kinds:
            ident=(h,align,hashlib.sha256(K.tobytes()).hexdigest(),None if align=='plain' else init.tobytes())
            if ident not in cache:
                pts=points(bank,*matched(net,bank,K,init,img,align,center27(K,init),scale))
                cache[ident]={k:solve27(K,b) for k,b in pts.items()}
            for name,(A,diag) in cache[ident].items():
                px,mm,deg=metric(K,target,A);pp,pm,pd=metric(K,proxy,A)
                look=metric(K,plan,A);shift=offset27(base,A);cmd=offset27(base,plan)
                records.append(dict(scan=n,domain=domain,cam=v,seed=seed,motion=move,frame=i,start=start,
                      align=align,method=name,idx=len(records),image=h,scale=scale,**diag,truth_px=px,truth_mm=mm,truth_deg=deg,
                      plan_px=look[0],plan_mm=look[1],proxy_px=pp,proxy_mm=pm,proxy_ok=int(proxy is not None),
                      command_x=cmd[0],motion_x=shift[0],motion_y=shift[1],motion_z=shift[2],spread=sep27(K,base,A)))
                cameras.append(A if A is not None else np.full((4,4),np.nan))
        if (step+1)%6==0:
            table(d/'recovery.csv',records);io.npz_atomic(d/'fitted.npz',camera=np.stack(cameras))
            io.put(d/'progress.json',dict(steps=step+1,count=len(records),unique=len(cache)))
            print('DIRECT',n,step+1,len(cache),len(records),round(time.monotonic()-t,1),flush=True)
    assert len(records)==len(checks)*6*len(kinds)
    files={f:io.sha(d/f) for f in ['recovery.csv','fitted.npz']}
    io.put(d/'sealed.json',dict(scan=n,files=files,mode=mode,total=len(records),unique=len(cache),model=SHA,
            checks=b27(n,src)[2],seconds=time.monotonic()-t,code=io.sha(Path(__file__)),scale=scale,kinds=kinds))
    print('DONE',n,mode,len(records),len(cache),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--mode',required=True,choices=['real','video']);p.add_argument('--scale',type=int,choices=[1,2],default=1)
    p.add_argument('--kinds',nargs='+',choices=['plain','plane'],default=['plain','plane'])
    a=p.parse_args();net=getnet()
    for n in a.scan:run(n,a.out,net,a.mode,a.scale,a.kinds)

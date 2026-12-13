"""29C1. Freeze full-frame two-camera depth profiles and independent multi-view support.
Only three input rays and development query photos. No reference depths or scores.
"""
from .r29_subsets import *
from .r27_layer import flowbank
from .r27_edges import line27,reciprocity
from .r27_match import inside
from .r23_sweep import transform,warp,xy,sampler
from .r25_tracks import picture

def measures(pair,data,scale,net):
    basis=[[0.,.70,.85,1.]]*2
    obs=flowbank(net,pair,data,basis,scale)
    out=[];g=xy(256,256)
    for j in (0,1):
        P=transform(*[T(a) for a in (*pair[j],*pair[1-j])],256,256)
        A=[]
        for f,r in zip(obs[j],obs[1-j]):
            q,m=f;z,e,s,v=line27(P,q);cycle=reciprocity(f,r,g)
            ok=m&v&(e<=.75)&(cycle<=1.)&(s>=.005)&torch.isfinite(z)
            A.append((q,z,e,s,cycle,ok))
        Q,Z,E,S,C,V=map(torch.stack,zip(*A))
        votes=(V[:,None]&V[None]&((Q[:,None]-Q[None]).norm(dim=-1)<=.8)).sum(1)
        strength=1./(1.+(E/.45)**2+(C/.60)**2)
        ix=(votes+.1*strength).argmax(0,keepdim=True)
        pick=lambda v:v.gather(0,ix)[0]
        count=pick(votes)
        z=pick(Z);valid=(count>=2)
        sigma=((pick(E)**2+pick(C)**2+.25**2).sqrt()/pick(S).clamp_min(.005)).clamp_max(500.)
        u,d=warp(P,torch.where(valid,z,1.))
        out.append(dict(direct=torch.where(V[0],Z[0]*1000.,0.),stable=torch.where(valid,z*1000.,0.),
               center=torch.where(V[2],Z[2]*1000.,0.),votes=count.to(torch.uint8),sigma=torch.where(valid,sigma,0.),
               uv=torch.where(valid[...,None],u,0.),opp=torch.where(valid,d*1000.,0.)))
    return out

def consensus(A):
    ok=A>0;inlier=ok[:,None]&ok[None]&((A[:,None]-A[None]).abs()<=5.)
    vote=inlier.sum(1);num,idx=vote.max(0)
    mu=A.gather(0,idx[None])[0]
    keep=ok&((A-mu[None]).abs()<=5.)
    median=torch.where(keep,A,torch.nan).nanmedian(0).values
    return torch.where(num>0,median,0.),num
def feasibility(w,z0,K,E,z):
    z=z*.001
    occ=torch.ones_like(z,dtype=torch.bool);seen=torch.zeros_like(occ);free=torch.zeros_like(occ);inside3=occ.clone()
    for L,F,Z in zip(w['K'],w['E'],z0):
        L=T(L);F=T(F);P=transform(T(K),T(E),L,F,256,256);u,d=warp(P,z)
        lo=-torch.nn.functional.max_pool2d(-Z[None,None],3,stride=1,padding=1)[0,0]
        hi=torch.nn.functional.max_pool2d(Z[None,None],3,stride=1,padding=1)[0,0]
        at=lambda x:sampler(x,u.contiguous())
        ok=inside(u,*Z.shape)&(d>.01)&(z>0)&(at(lo)>.01)
        inside3&=ok;occ&=ok&(d>at(hi)+.005)
        seen|=ok&((d-at(Z)).abs()<=.005)
        free|=ok&(d<at(lo)-.005)
    return dict(hidden=occ,seen=seen,free=free,inside3=inside3)
def savedict(d,f,files,**kwargs):
    io.npz_atomic(d/f,**{k:v.detach().cpu().numpy() if torch.is_tensor(v) else v for k,v in kwargs.items()})
    files[f]=io.sha(d/f)

@torch.no_grad()
def field(n,out,scale,net):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    photos={v:extra27(n,v) for v in TARGETS}
    cams={v:lens(n,v,1.,256) for v in TARGETS}
    refs={v:render0(calibration(*cams[v],256,256),G) for v in TARGETS}
    rows=[];views=[];files={};depth={}
    for i,(a,b) in enumerate(combinations(TARGETS,2)):
        P=measures([cams[a],cams[b]],[photos[a],photos[b]],scale,net)
        for h,(x,y) in zip(P,[(a,b),(b,a)]):
            depth[x,y]={s:h[s] for s in ['direct','center','stable']}
            savedict(d,f'pair{x}_{y}.npz',files,**h)
            valid=h['stable']>0
            rows.append(dict(scan=n,pair=i,first=x,last=y,scale=scale,direct=int((h['direct']>0).sum()),
               center=int((h['center']>0).sum()),stable=int(valid.sum()),sharp=int((valid&(h['sigma']<=5.)).sum()),
               full=int((h['votes']==4).sum()),hash1=fingerprint(photos[x]),hash2=fingerprint(photos[y])))
        if i%4==3:
            table(d/'pairs.csv',rows);io.put(d/'progress.json',dict(index=i,seconds=time.monotonic()-t,files=files))
            print('PAIR',n,i+1,len(rows),rows[-1]['stable'],round(time.monotonic()-t,2),flush=True)
    for x in TARGETS:
        K,E=cams[x];r=refs[x]
        before=torch.where(r['alpha']>=.5,r['depth']*1000.,0.)
        data=dict(before=before,color=picture(r),photo=photos[x],K=K,E=E)
        for k in ['direct','center','stable']:
            Z,c=consensus(torch.stack([depth[x,y][k] for y in TARGETS if x!=y]))
            feas=feasibility(w,z0,K,E,Z)
            data[k]=Z;data[k+'_count']=c.to(torch.uint8)
            for key,v in feas.items():data[k+'_'+key]=v
            for m in range(1,8):
                u=c>=m;D=feas
                views.append(dict(scan=n,cam=x,method=k,minviews=m,accepted=int(u.sum()),holes=int((u&(before<=0)).sum()),
                     diff5=int((u&(before>0)&((Z-before).abs()>5.)).sum()),**{a:int((u&v).sum()) for a,v in D.items()}))
        savedict(d,f'view{x}.npz',files,**data)
    table(d/'pairs.csv',rows);table(d/'summary.csv',views)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,parent=b25(n,'25A2')[2],input=b29(n,'29A2')[2],scale=scale,
          code=io.sha(Path(__file__)),model=SHA,pairs=len(rows),views=len(views),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(views),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--out',required=True);p.add_argument('--scale',type=int,choices=[1,2],required=True)
    a=p.parse_args();net=getnet()
    for n in a.scan:field(n,a.out,a.scale,net)

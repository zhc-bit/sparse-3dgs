"""35C1. Predict a controlled disocclusion experiment using TWO photographs only.

A fold is typed by its missing camera. This module can read precomputed two-view
poses, source RGB and geometry, camera calibration, and confidence from the
two-source render. No held pixels, reference depth or triplet network outputs.
"""
from .r35_state import (torch,np,io,Path,cv2,time,argparse,DEV,SOURCES,T,precise,
    freeze35,receipt35,finish35,saved35,archive,out35,table,Device)
from .r32_sources import get as read_pair,camera
from .r32_loo import build as field,rig
from .r33_order import incidence,KERNEL
from .r22_surfel import fuse,form,calibration,render,digest
H,W,D=504,672,24
NT=(H//D)*(W//D)
ORDER=['Joint','Cover','Depth','Count','Photo','Conf','Random']
CONFIG=('32A1','32B1')
def cpu35(x):return x.detach().cpu().numpy()
def take35(G,m):return tuple(x[m].contiguous() for x in G)
def uvw35(X,k,e):
    q=X@T(e)[:3,:3].T+T(e)[:3,3]
    v=q@T(k).T
    return v[:,:2]/v[:,2:].clamp_min(1.e-7),q[:,2]

def fold35(n,v):
    key=f'p{v}_'
    a=read_pair(n,CONFIG[0],key+'std')
    r=read_pair(n,CONFIG[0],key+'reverse')
    ids=[x for x in SOURCES if x!=v]
    assert len(ids)==2 and a['z'].shape==(2,H,W) and (a['z']>.2).all()
    assert list(a['ids'])==list(r['ids'])==ids
    for k in ('E','K','rgb'):np.testing.assert_array_equal(a[k],r[k])
    K,E=camera(n,ids)
    np.testing.assert_allclose(E,a['E'],rtol=0.,atol=1.e-6)
    q=receipt35(n,CONFIG[1])[1]
    assert not q['box'] and q['inputs']==CONFIG[0] and q['source']==receipt35(n,CONFIG[0])[2]
    conf=read_pair(n,CONFIG[1],key+'0_resize')['conf'][-1]
    assert conf.shape==(H,W) and np.isfinite(conf).all()
    target=rig(n,v,a,False)
    p=read_pair(n,CONFIG[1],key+'0')
    for k,t in zip(('K','E'),target[0]):np.testing.assert_allclose(p[k],t,rtol=0,atol=1.e-6)
    parent=field(a)
    assert digest(parent)==q['variants'][str(v)]['base']
    return a,r,parent,target,T(conf)

def depth_edge(z):
    y,x=torch.meshgrid(torch.arange(H,device='cuda'),torch.arange(W,device='cuda'),indexing='ij')
    p=y*W+x;idx=p.clone();found=torch.zeros_like(z,dtype=torch.bool)
    dst=torch.zeros_like(z,dtype=torch.int16)
    for length in range(1,13):
        for iy,ix in [(0,1),(0,-1),(1,0),(-1,0)]:
            v=y+iy*(length+2);u=x+ix*(length+2)
            far=z.roll((-iy*length,-ix*length),(0,1))
            shifted=lambda l:far.roll((-iy*l,-ix*l),(0,1))
            ok=(~found)&(v>=0)&(u>=0)&(v<H)&(u<W)&((far-z)>=.010)&((far-z)<=.120)
            ok&=((shifted(1)-far).abs()<=.004)&((shifted(2)-far).abs()<=.004)
            idx=torch.where(ok,p+(W*iy+ix)*length,idx)
            dst=torch.where(ok,length,dst);found|=ok
    return idx,dst,found

def depth_behind(X,w,margin=.005):
    valid=torch.ones(len(X),dtype=torch.bool,device='cuda')
    for k,e,a in zip(w['K'],w['E'],w['z']):
        uv,f=uvw35(X,k,e);u,v=uv.floor().long().T
        valid&=(f>.2)&(u>=0)&(v>=0)&(u<W-1)&(v<H-1)
        u=u.clamp(0,W-2);v=v.clamp(0,H-2)
        z=T(a);t=torch.stack([z[v+j,u+i] for j in (0,1) for i in (0,1)])
        valid&=(t.amin(0)>.2)&(t.amax(0)+margin<f)
    return valid

def propose35(w,r,seed):
    shapes=[[],[]];source=[];dist=[];sensitivity=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        z=T(w['z'][i]);p,hop,ok=depth_edge(z)
        depth=z.flatten()[p];color=(T(w['rgb'][i])/255.).view(-1,3)[p]
        for j,step in enumerate((0.,.015)):
            g,v=form(depth+step,k,e,color,flat=True,alpha=.86)
            assert v.all()
            shapes[j].append(take35(g,ok.flatten()))
        index=torch.where(ok.flatten())[0];dist.append(hop.flatten()[index])
        source.append(index+i*W*H)
        sensitivity.append(1000.*(T(r['z'][i])-z).abs().flatten()[p.flatten()[index]])
    near,far=[fuse(b) for b in shapes];count=len(near[0])
    keep=depth_behind(near[0],w)&depth_behind(far[0],w)
    ids=torch.where(keep)[0];cap=int(.05*2*W*H)
    if len(ids)>cap:
        use=np.random.default_rng(seed).choice(len(ids),cap,replace=False)
        ids=ids[T(np.sort(use),torch.long)]
    return take35(near,ids),take35(far,ids),dict(source=torch.cat(source)[ids],dist=torch.cat(dist)[ids],
        uncertainty=torch.cat(sensitivity)[ids]),dict(edge=count,behind=int(keep.sum()),proposed=len(ids))

BOUND=r"""
extern "C" __global__ void bound35(const int *ptr,const int *idx,const float *g,
 const float *opacity,int N,float *peak,float *total,int m){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=m)return;
 float T=1.f;
 for(int j=ptr[i];j<ptr[i+1];j++){
   int id=idx[j];float a=g[j]*opacity[id];
   if(a<1.f/255.f)continue;
   if(id<N)T*=1.f-a;
   else{
      float weight=T*a;
      atomicMax((int*)(peak+id-N),__float_as_int(weight));
      atomicAdd(total+id-N,weight);
   }
 }
}
"""
def limits35(engine,w,parent,layer):
    k0=len(layer[0]);x=parent[0].new_zeros(2,k0);mass=torch.zeros_like(x)
    if k0:
        allstate=fuse([parent,layer])
        for i,(k,e) in enumerate(zip(w['K'],w['E'])):
            p,a=incidence(engine,k,e,H,W,allstate,1)
            assert a['changed']<H*W*.001 and a['mean_c']<.0001
            engine('bound35',H*W,p['ptr'],p['ids'],p['g'],allstate[4].flatten(),len(parent[0]),x[i],mass[i],H*W)
            del p
    assert (mass>=0).all() and x.max().item()<=.8601 if k0 else True
    return x,mass

def observe35(G,k,e):
    o=render(calibration(k,e,H,W),*G);hit=(o['alpha']>=.5)&(o['depth']>.2)
    return torch.where(hit,o['depth']*1000.,0.),o['rgb'].clamp(0.,1.),o['alpha']

def forecast35(G,L,k,e):
    # Render candidate optical mass through the true sorted field using 0/1 emission.
    q=fuse([G,L]);c=torch.zeros_like(q[3]);c[len(G[0]):]=1.
    result=observe35(q,k,e)
    weight=render(calibration(k,e,H,W),*q[:3],c,q[4])['rgb'][...,0]
    assert weight.min()>=0. and weight.max()<1.0001
    return result,weight

def compare35(ref,obs):
    z,c,a=ref;q,u,b=obs;ok=z>0;keep=ok&(q>0);dz=(z-q).abs()
    return dict(old=int(ok.sum()),lost=int((ok&(q==0)).sum()),gained=int(((~ok)&(q>0)).sum()),
         shifted=int((keep&(dz>5.)).sum()),max_mm=float(torch.where(keep,dz,0.).max()),
         rgb=float((c-u).abs().mean()),peak_rgb=float((c-u).abs().amax()),da=float((a-b).abs().mean()))

def gate35(w,G,batch,reference=None):
    out=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        a=observe35(G,k,e) if reference is None else reference[i]
        b=observe35(batch,k,e)
        out.append(dict(src=int(w['ids'][i]),**compare35(a,b)))
    return out

def slot35(X,k,e):
    uv,dep=uvw35(X,k,e)
    u,v=uv.round().long().T
    ok=(u>=0)&(u<W)&(v>=0)&(v<H)&(dep>.2)
    return torch.where(ok,(v//D)*(W//D)+(u//D),-1)

def tile35(x):
    return x.reshape(H//D,D,W//D,D).sum((1,3)).flatten()
def delta35(a,b):
    return ((a-b).abs()/5.).clamp_max(1.)

def previews35(G,near,far,k,e):
    z,c,a=observe35(G,k,e)
    (q,u,s),m=forecast35(G,near,k,e)
    (b,t,h),f=forecast35(G,far,k,e)
    gap=delta35(q,b);paired=gap*torch.minimum(m,f)*(q>0)*(b>0)
    return dict(Joint=paired,Cover=((q>0)&(z==0)).float(),Depth=gap,Photo=(u-c).abs().mean(-1)),(z,c,q,u,b,t),m,f

@torch.no_grad()
def proposal35(n,tag,lock):
    precise();torch.cuda.reset_peak_memory_stats();tic=time.monotonic()
    if saved35(n,tag,lock,ORDER):return
    d=out35(n,tag);files={};summary=[];poses=[];guard=[];ranks=[];state={}
    eng=Device(d,KERNEL+BOUND,('collect','bound35'))
    for v in SOURCES:
        seed=351000+n*100+v
        w,r,G,target,conf=fold35(n,v)
        near,far,meta,count=propose35(w,r,seed)
        p,x=limits35(eng,w,G,near);q,y=limits35(eng,w,G,far)
        keep=(torch.maximum(p,q).amax(0)<=.01)
        archive(d,files,f'bound{v}',keep=cpu35(keep),near=cpu35(p),far=cpu35(q),
                near_sum=cpu35(x),far_sum=cpu35(y),**{k:cpu35(a) for k,a in meta.items()})
        zero=int(((x+y).sum(0)==0.).sum());near=take35(near,keep);far=take35(far,keep)
        k,e=target[0];index=slot35(near[0],k,e);slots=index[index>=0]
        count0=torch.bincount(slots,minlength=NT)
        assert count0.numel()==NT and int(count0.sum())==len(slots)
        eligible=torch.where(count0>0)[0];budget=min(16,len(eligible))
        anchor=dict(scan=n,omitted=v)
        for label,L in [('near',near),('far',far)]:
            for g in gate35(w,G,fuse([G,L])):guard.append(dict(**anchor,arm=label,**g))
        chosen={};scores={}
        for i,(k,e) in enumerate(target):
            values,_,m,f=previews35(G,near,far,k,e)
            poses.append(dict(**anchor,pose=i,near_mass=float(m.sum()),far_mass=float(f.sum()),
                      **{j:float(z.sum()) for j,z in values.items()}))
            if i:continue
            scores={j:tile35(z) for j,z in values.items()}
            scores.update(Count=count0.float(),Conf=tile35(conf)/(D*D),
                          Random=T(np.random.default_rng(seed+1).random(NT)))
            assert set(scores)==set(ORDER)
            for key in ORDER:
                t=scores[key];assert t.isfinite().all()
                ids=eligible[torch.argsort(t[eligible],descending=True,stable=True)[:budget]]
                chosen[key]=cpu35(ids)
                ranks.append(dict(**anchor,arm=key,K=budget,positive=int((t[eligible]>0).sum()),
                   sum=float(t[ids].sum()),cost=int(count0[ids].sum()),joint=float(scores['Joint'][ids].sum()),
                   cover=float(scores['Cover'][ids].sum()),index=' '.join(map(str,chosen[key]))))
        archive(d,files,f'score{v}',index=cpu35(index),**{k:cpu35(a) for k,a in scores.items()})
        blobs={label+str(j):cpu35(t) for label,X in [('near',near),('far',far)] for j,t in enumerate(X)}
        archive(d,files,f'query{v}',index=cpu35(index),**blobs,**chosen)
        state[str(v)]=dict(ids=w['ids'].tolist(),base=digest(G),near=digest(near),far=digest(far),seed=seed,
                poses=[dict(K=x.tolist(),E=y.tolist()) for x,y in target])
        rec=dict(**anchor,**count,zero=zero,bounded=int(keep.sum()),projected=len(slots),eligible=len(eligible),K=budget,
           joint=float(scores['Joint'].sum()),cover=int(scores['Cover'].sum()),depth=float(scores['Depth'].sum()))
        summary.append(rec);print('QUERY',rec,round(time.monotonic()-tic,1),flush=True)
        for f0,rows in [('summary',summary),('poses',poses),('guard',guard),('rank',ranks)]:
            table(d/(f0+'.csv'),rows)
    finish35(n,tag,d,files,__file__,tic,lock=lock,arms=ORDER,type='queries',fold=state,grid=[H,W,D])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--out',required=True)
    a=p.parse_args();lock=freeze35(CONFIG,DEV)
    for n in a.scan:proposal35(n,a.out,lock)

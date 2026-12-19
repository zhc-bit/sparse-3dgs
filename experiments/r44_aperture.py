"""Protected angular attenuation of independent layers. No evaluation images.
Compute a bound using only the frozen parent and query calibration. Compare
a global envelope, a directional envelope, and re-solving at readout time.
"""
import math
import numpy as np
import torch
from .r44_independent import P,R,O,L,rec,sh,cap,surf
from . import r36_parallax as par
LAWS=('CapFlat','CapCone','CapLive')
PROGRAM=cap.PROGRAM35+r"""
extern "C" __global__ void clip44(
 const int *ptr,const int *ids,const float *g,const float *a,
 const int *mask,float *out,int n,int N){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n||!mask[i])return;
 int p=ptr[i],end=ptr[i+1],limit=end;
 float t=1.f,ceiling=-1.f,h=0.f,c=0.f;
 for(int j=p;j<end;j++){
    int id=ids[j];float v=g[j]*a[id];if(v<1.f/255.f)v=0.f;
    if(id<N){
       float u=t*(1.f-v);
       if(t>.5f&&u<=.5f){ceiling=logf(2.f*t);limit=j;}
       t=u;
    }else{
       if(t>.5f)h-=log1pf(-v);
       c+=t*v;
    }
 }
 if(ceiling<0.f)ceiling=logf(2.f*t);
 float pot=fmaxf(0.f,ceiling-.0005f);
 float light=.01f-1.e-6f;
 if(h<=pot && c<=light)return;
 float z=h>pot?pot/h:1.f;
 float b=c>light?light/c:1.f;
 t=1.f;
 for(int j=p;j<end;j++){
    int id=ids[j];float v=g[j]*a[id];if(v<1.f/255.f)v=0.f;
    if(id<N){t*=1.f-v;continue;}
    if(v==0.f)continue;
    float k=fminf(j<limit?z:1.f,t*v>0.f?b:1.f);
    if(k<1.f)atomicMin((int*)(out+id-N),__float_as_int(k));
 }
}
"""
def engine(n,tag):
    return O.Device(R.location(n,tag,'44A-aperturedriver'),PROGRAM,('collect','budgets','levy35','clip44'))

def apply(dev,events,alpha,m,k,locked):
    y=alpha.new_ones(k)
    if k:
        x=locked.flatten().int().contiguous()
        assert events['ptr'].numel()==x.numel()+1 and m+k==alpha.numel()
        dev('clip44',x.numel(),events['ptr'],events['ids'],events['g'],alpha.flatten().contiguous(),x,y,x.numel(),m)
        assert ((y>=0.)&(y<=1.)).all()
    return y
@torch.no_grad()
def bound(dev,obj,stable,v,z,verify=False):
    if not len(z[0]):return z[0].new_ones(0)
    ref=R.render(obj,v);ix=ref['id'].long()
    mask=(ix>=0)&stable[ix]
    _,G=R.forward(obj,v)
    m=len(G[0]);k=len(z[0])
    Q=surf.fuse([G,z])
    assert Q[4].max()<=.86 and Q[3].min()>=0. and Q[3].max()<=1.
    events,met=O.incidence(dev,v.k,v.e,v.height,v.width,Q,1)
    assert met['changed']<.001*v.height*v.width and met['mean_c']<.0001
    u=apply(dev,events,Q[-1],m,k,mask)
    if verify:
        allpix=apply(dev,events,Q[-1],m,k,torch.ones_like(mask))
        w=u.new_ones(4,k)
        cap.bound35(dev,G,z,z,v.k,v.e,v.height,v.width,w)
        err=float((allpix-w[0]).abs().max())
        print('LEVY44',v.key,k,err,int((allpix<1).sum()),int((u<1).sum()),flush=True)
        assert err<1.e-5 and (u>=allpix).all()
    return u

def directions(x,centres):
    assert centres.shape==(24,3)
    r=x.double()[None]-centres.double()[:,None]
    return torch.nn.functional.normalize(r,dim=-1)

def widths(d):
    t=d.reshape(3,8,-1,3)
    dist=(t-t.roll(-1,dims=1)).norm(dim=-1).reshape(24,-1).sort(dim=0).values
    return (.5*(dist[11]+dist[12])).clamp_min(1.e-8)

def clip(x,c,centres,caps,law):
    assert caps.shape==(24,len(x))
    if law=='CapFlat':return caps.amin(0)
    assert law=='CapCone'
    if not len(x):return caps.new_empty(0)
    d=directions(x,centres)
    e=torch.nn.functional.normalize(x.double()-c.double(),dim=-1)
    u=((d-e[None]).norm(dim=-1)/widths(d)-.5).clamp(0.,1.)
    q=u*u*(3.-2.*u)
    return (caps.double()+(1.-caps.double())*q).amin(0).float()

def shrink(a,ix):
    if 'law' not in a:return {}
    r=dict(law=a['law'],centres=a['centres'],caps=a['caps'][:,ix].contiguous())
    if '_ctx' in a:r['_ctx']=a['_ctx']
    return r
def pack(a):
    if 'law' not in a:return {}
    return dict(law=np.array([LAWS.index(a['law'])],dtype='i8'),centres=sh.numpy(a['centres']),caps=sh.numpy(a['caps']))
def unpack(raw,dev,n):
    if 'law' not in raw:
        assert not {'centres','caps'}.intersection(raw)
        return {}
    law=int(raw['law'][0]);assert 0<=law<len(LAWS)
    c=torch.as_tensor(raw['centres'],device=dev);u=torch.as_tensor(raw['caps'],device=dev)
    assert c.dtype==torch.float64 and u.dtype==torch.float32
    assert c.shape==(24,3) and u.shape==(24,n) and torch.isfinite(c).all() and ((u>=0.)&(u<=1.)).all()
    return dict(law=LAWS[law],centres=c,caps=u)
def attach(a,obj,stable,dev):
    if a.get('law')=='CapLive':
        a['_ctx']=(dev,obj,torch.as_tensor(stable.copy(),device='cuda',dtype=torch.bool))
    return a
def solve(dev,X,stable,a,key):
    assert key in LAWS
    views=[v for v in X.virtual if v.role=='near']
    assert len(views)==24 and [v.source for v in views]==[j for j in P.VIEW for _ in range(8)]
    fixed=torch.as_tensor(stable.copy(),device='cuda',dtype=torch.bool)
    u=torch.stack([bound(dev,X.obj,fixed,v,a['layer'],verify=i==0) for i,v in enumerate(views)])
    a.update(law=key,centres=torch.stack([par.origin36(v.e) for v in views]),caps=u)
    attach(a,X.obj,stable,dev)
    if key=='CapCone':
        for c,w in zip(a['centres'],u):assert (clip(a['layer'][0],c,a['centres'],u,key)<=w).all()
    print('CAPS44',X.n,key,len(a['row']),int((u<1).any(0).sum()),int((u<1).sum()),float(u.double().mean()),flush=True)
    return a
def limit(a,v,u):
    if not len(u):return u
    law=a['law']
    if law=='CapLive':
        dev,obj,stable=a['_ctx']
        ceiling=bound(dev,obj,stable,v,a['layer'])
    else:ceiling=clip(a['layer'][0],par.origin36(v.e),a['centres'],a['caps'],law)
    return torch.minimum(u,ceiling)

def offset(X):
    C=np.stack([P.center(e) for e in X.E])
    D=np.linalg.norm(C[:,None]-C[None],axis=2).max()
    for i,(k,e,c,z) in enumerate(zip(X.K,X.E,C,X.Z)):
        m=e[:3,:3].astype(float);target=c+m[2]*np.median(z)
        for j in range(8):
            a=(j+.5)*np.pi/4.
            pos=c+.25*D*(m[0]*np.cos(a)+m[1]*np.sin(a))
            f=P.unit(target-pos);x=P.unit(np.cross(m[1],f));y=np.cross(f,x)
            ext=e.astype(float).copy();ext[:3,:3]=np.stack([x,y,f]);ext[:3,3]=-ext[:3,:3]@pos
            P.check_cam(k,ext)
            yield P.View(f'check-{P.VIEW[i]}-{j}',k,ext,504,672,'check',P.VIEW[i])

def oracle(ptr,ids,g,alpha,mask,m):
    """Independent scalar reference on small constructed rays."""
    result=np.ones(len(alpha)-m)
    for row,(left,right) in enumerate(zip(ptr,ptr[1:])):
        if not mask[row]:continue
        t=1.;ceiling=None;events=[]
        for j in range(left,right):
            i=int(ids[j]);v=float(g[j])*float(alpha[i])
            if v<1/255.:continue
            if i<m:
                if t>.5 and t*(1-v)<=.5:ceiling=math.log(2*t)
                t*=1-v
            else:events.append((i-m,-math.log1p(-v) if t>.5 else 0.,t*v))
        h=sum(y for _,y,_ in events);c=sum(y for _,_,y in events)
        b=max(0.,(ceiling if ceiling is not None else math.log(2*t))-.0005)
        for i,k,l in events:
            if k>0 and h>b:result[i]=min(result[i],b/h)
            if l>0 and c>.009999:result[i]=min(result[i],.009999/c)
    return result

def selftest(dev):
    rng=np.random.default_rng(44201)
    m,k=301,123;n=509
    ids=[];values=[];ptr=[0]
    for j in range(n):
        count=int(rng.integers(0,25))
        ids.extend(rng.choice(m+k,count,replace=False))
        values.extend(rng.uniform(.001,1.,count))
        ptr.append(len(ids))
    g=np.array(values,'f4');alpha=rng.uniform(.008,.86,m+k).astype('f4');alpha[m:]=.86
    def T(y,dtype):return torch.as_tensor(y,dtype=dtype,device='cuda')
    E=dict(ptr=T(ptr,torch.int32),ids=T(ids,torch.int32),g=T(g,torch.float32))
    checks=0
    for r in (0.,.05,.3,1.):
        mask=rng.random(n)<r
        pred=apply(dev,E,T(alpha,torch.float32),m,k,T(mask,torch.bool)).cpu().numpy()
        y=oracle(ptr,ids,g,alpha,mask,m)
        err=float(abs(pred-y).max())
        assert err<1.e-5,err
        checks+=n
    print('CLIP_TEST44',checks,k,flush=True)

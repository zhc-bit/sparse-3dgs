"""46K11. Ordered risk optimization with round-once, checked 64-bit reduction of each per-ray term."""
from . import r34_risk as Old,r46_gradprobe as G,r46_singlesh as J
from .r46_gradprobe import torch,k,rec,Path,patch,contextmanager
from math import cos,pi
import hashlib,math,os
operator=Old.operator
direct34=Old.direct34
LOSSES=Old.LOSSES
N=1016064
HEAD=r"""
__device__ void fixed40(float* buf,int id,float x){
  unsigned long long *sum=(unsigned long long*)buf;
  int* status=((int*)buf)+2*1016064;
  if(id<0||id>=1016064){atomicOr(status,1);return;}
  if(!isfinite(x)||fabsf(x)>1048576.f){atomicOr(status,2);return;}
  unsigned long long v=(unsigned long long)__float2ll_rn(ldexpf(x,40));
  unsigned long long p=atomicAdd(sum+id,v);
  if(((~(p^v))&((p+v)^p))>>63)atomicOr(status,4);
}
extern "C" __global__ void close40(const long long *s,float* g,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n)g[i]+=ldexpf(__ll2float_rn(s[i]),-40);
}
"""
def extend(code):
    assert code==Old.PROGRAM_W
    def copy(name):
        mark='extern "C" __global__ void '+name+"("
        assert code.count(mark)==1
        body=code[code.index(mark):].split("\n}\n")[0]+"\n}\n"
        return body.replace(mark,mark.replace(name,name+"q"))
    a=copy("solve");b=copy("direct34")
    assert a.count("atomicAdd(grad+i,v);")==1 and b.count("atomicAdd(grad+id,gx*g*weight);")==1
    a=a.replace("atomicAdd(grad+i,v);","fixed40(grad,i,v);")
    b=b.replace("atomicAdd(grad+id,gx*g*weight);","fixed40(grad,id,gx*g*weight);")
    return code+HEAD+a+b
class Reduce:
    def __init__(self,e):
        self.e=e;self.buf=torch.zeros(2*N+2,dtype=torch.int32,device="cuda")
        self.flags=self.buf[2*N:];self.calls=0
    def __call__(self,name,m,*args):
        if name=="solve" and args[-2]==0:pos=9
        elif name=="direct34" and args[-1]==1:pos=6
        else:return self.e(name,m,*args)
        q=list(args);g=q[pos];assert g.shape==(N,) and g.is_contiguous() and g.dtype==torch.float32
        self.buf[:2*N].zero_();q[pos]=self.buf
        self.e(name+"q",m,*q)
        self.e("close40",N,self.buf,g,N)
        self.calls+=1
    def valid(self):
        assert not bool(self.flags.any()),("accumulation error",self.flags.tolist())
def compare(e,bank,x0,r):
    assert x0.shape==(2,N) and len(bank)==9
    recs=[];meta=[]
    for i,q in enumerate(bank):
        a=torch.lerp(x0[0],x0[1],q["mix"]).clamp(0.,.86)
        meta.append(dict(index=i,**{z:G.digest(q[z]) for z in ("ptr","ids","lo","offset","hi","goal","coverage","factor","depth","mix")},picks=G.digest(q["picks"]["z"])))
        for stage in ("cover","risk"):
            def go(dev):
                u=torch.zeros_like(a)
                if stage=="cover":
                    operator(dev,q,"z",a,u,a,0.,2.,0)
                    v=operator(dev,q,"z",a,a,a,0.,2.,2)
                else:v=direct34(dev,q,2,a,u,4.,True)
                return u,v
            x,v=go(e);y,w=go(r);z,h=go(r)
            r.valid();assert torch.equal(w,h) and torch.equal(v,w) and torch.equal(y,z)
            entry=G.compare(0,"trial",stage,x,y,i);entry.update(view=i,objective=G.digest(w))
            recs.append(entry)
    assert r.calls==36 and len(recs)==18
    return meta,recs
def fit_w(n,e,bank,x0,arm,history,series):
    bound=arm=='Bound'
    mode=None if bound else LOSSES.index(arm[:-1])
    weight=8. if bound else float(arm[-1])
    def energy(x,grad):
        g=x-x0
        value=.5*g.square().sum()
        for q in bank:
            t=q['mix'];a=torch.lerp(x[0],x[1],t).clamp(0.,.86)
            r=operator(e,q,'z',a,a,a,8. if bound else 0.,2.,2)
            value+=.5*r[:,3].sum()
            u=torch.zeros_like(a)
            if grad:operator(e,q,'z',a,u,a,8. if bound else 0.,2.,0)
            if not bound:
                v=direct34(e,q,mode,a,u,weight,grad)
                value+=v[:,0].sum()
            if grad:
                g[0]+=(1.-t)*u;g[1]+=t*u
        return float(value/x0.numel()),g
    x=x0.clone();m=torch.zeros_like(x);v=m.clone()
    high=float('inf');best=x.clone();at=-1
    for step in range(49):
        b,g=energy(x,step<48)
        if series is not None:series.append(dict(step=step,g=G.digest(g),x=G.digest(x),loss=b))
        assert math.isfinite(b)
        if step==0:init=b
        if b<high:best=x.clone();high=b;at=step
        if step in (0,1,4,8,16,24,32,40,48):
            history.append(dict(scan=n,arm=arm,iteration=step,loss=b,initial=init,best=high,chosen=at,
                delta=float((x-x0).abs().mean()),low=float(x[0].mean()),high=float(x[1].mean())))
        if step==48:break
        m.mul_(.9).add_(g,alpha=.1)
        v.mul_(.999).addcmul_(g,g,value=.001)
        lr=.035*(.55+.45*cos(pi*step/47.))
        step_size=lr/(1.-.9**(step+1))
        x.addcdiv_(m,(v/(1.-.999**(step+1))).sqrt_().add_(1.e-8),value=-step_size).clamp_(0.,.86)
    assert high<=init and at>=0
    return best,dict(initial=init,loss=high,chosen_op=at,delta=float((best-x0).abs().mean()))

@contextmanager
def activate(trace=True):
    old=k.Device;results=[]
    def engine(d,code,names):
        return old(d,extend(code),(*names,"solveq","direct34q","close40"))
    def fit(n,e,bank,x0,arm,history):
        assert arm=="Risk4" and n==0
        r=Reduce(e);series=[] if trace else None
        if trace:
            meta,checks=compare(e,bank,x0,r)
            assert max(t["relative"] for t in checks)<=.00002,[(z["view"],z["key"],z["relative"]) for z in checks]
        start=r.calls
        x,h=fit_w(n,r,bank,x0,arm,history,series);r.valid()
        assert r.calls-start==48*9*2
        if trace:
            results.append(dict(bank=meta,checks=checks,series=series,final=G.digest(x),count=r.calls))
        return x,h
    with patch.object(k,"Device",engine),patch.object(J.F,"fit_w",fit):yield results

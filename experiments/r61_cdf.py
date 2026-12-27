"""61. Exact breakpoints of truncated absolute depth error along the detected
part of the optical CDF. Each caller must supply its own source-only targets.
The original pass determines whether a pixel is exported at all.
"""
from pathlib import Path
import torch
from r61_order import k,T,J,sha,O,KERNEL,replay,verify,source,readfield
from r59_extract import run
import sys
P=sha(Path(__file__).resolve())
CUM=r"""
extern "C" __global__ void seq(const int *ptr,const int *ids,const float *g,const float *x,
 double *f,int *row,int n){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double t=1.;
 for(int j=ptr[i];j<ptr[i+1];++j){
   row[j]=i;
   float v=x[ids[j]]*g[j];
   if(v>=1.f/255.f)t*=1.-(double)v;
   f[j]=1.-t;
 }
}
"""
def device():
    d=J/'cache'/('61events-'+P[:12]);d.mkdir(parents=True,exist_ok=True)
    return k.Device(d,O.KERNEL+KERNEL+CUM,('collect','onset','seq'))
def path(e,q,x,sort):
    z=q['depth'];a=q['ids'];g=q['factor'];ptr=q['ptr'];n=q['n']
    assert torch.isfinite(z).all() and (z>0).all() and len(z)==len(a) and len(a)==len(g)
    if sort:
        rid=torch.repeat_interleave(torch.arange(n,device=z.device),torch.diff(ptr).long(),output_size=z.numel())
        key=(rid<<32)+z.view(torch.int32).long()
        v=torch.argsort(key,stable=True)
        z=z[v];a=a[v];g=g[v]
        assert (rid==rid[v]).all()
        assert ((torch.diff(z)>=0)|(torch.diff(rid)>0)).all()
        del key,v,rid
    row=torch.empty_like(a,dtype=torch.int32)
    f=torch.empty_like(z,dtype=torch.float64)
    # Device checks 32-bit tensors. The kernel writes the same aligned 64-bit allocation through its double pointer.
    assert f.data_ptr()%8==0 and f.is_contiguous()
    e('seq',n,ptr,a,g,x,f.view(torch.int32),row,n)
    mass=torch.where(ptr[1:]>ptr[:-1],f[(ptr[1:]-1).clamp_min(0).long()],0.)
    # All eligible events, including the physically tiny tail skipped by
    # the colour renderer. The detector is unchanged and never resurrected.
    end=mass[row.long()]
    keep=(f>=.5)&(end>.5)
    r=row[keep].long();z=z[keep];f=f[keep];end=end[keep]
    # For repeated cumulative probabilities take the first attaining event.
    first=torch.cat((r.new_ones(1,dtype=torch.bool),r[1:]!=r[:-1]))
    ok=first|(f!=f.roll(1,0))
    r,z,f,end=r[ok],z[ok],f[ok],end[ok]
    b=(f-.5)/(end-.5)
    assert torch.isfinite(b).all() and (b>=0).all() and (b<=1).all()
    assert ((r[1:]>r[:-1])|(b[1:]>b[:-1])).all()
    assert (b[torch.cat((r[1:]!=r[:-1],r.new_ones(1,dtype=torch.bool)))]==1.).all()
    return r,z,b,mass
def jumps(seq,t,m,hit):
    r,z,b,mass=seq
    loss=(z.double()-t.double()[r]).abs().clamp_max(5.)
    valid=m&hit&(mass>.5)
    begin=torch.cat((r.new_ones(1,dtype=torch.bool),r[1:]!=r[:-1]))
    init=loss[begin&valid[r]].sum()
    ok=valid[r]&(b<1.)
    return b[ok],(loss.roll(-1,0)-loss)[ok],init,int(valid.sum())
def fit(listing):
    h=torch.cat([e[0] for e in listing]);d=torch.cat([e[1] for e in listing])
    base=sum(e[2] for e in listing);n=sum(e[3] for e in listing)
    assert n>0 and torch.isfinite(base)
    v=h.argsort(stable=True);a=h[v];c=d[v].cumsum(0)
    if not len(c):return 0.,float(base/n),float(base/n),n,0
    terminal=torch.cat((a[1:]!=a[:-1],a.new_ones(1,dtype=torch.bool)))
    best,idx=c.masked_fill(~terminal,float('inf')).min(0)
    i=int(idx)
    if best>=0:return 0.,float(base/n),float(base/n),n,len(c)
    a0=float(a[i]);a1=float(a[i+1]) if i+1<len(c) else 1.
    tau=(a0+a1)/2.
    if tau<=a0:tau=a1
    assert 0.<tau<=1.
    val=base+d[h<tau].sum()
    assert abs(float(val-(base+best)))<1.e-6
    return tau,float(base/n),float(val/n),n,len(c)
def choice(seq,frac,low):
    r,z,b,mass=seq
    hit=low>.01
    change=(b>=frac)&((r!=r.roll(1,0))|(b.roll(1,0)<frac))
    change[0]=b[0]>=frac
    rid=r[change]
    assert (torch.diff(rid)>0).all() and torch.equal(rid,torch.where(mass>.5)[0])
    out=low.clone();mm=z[change];y=(mm.double()/1000.).float()
    # Keep the exact frozen float for numerical ties.
    update=hit[rid]&((mm-low[rid]*1000.).abs()>=.0002)
    out[rid[update]]=y[update]
    assert torch.equal(out>.01,hit)
    return out

TAGS=['PlaneFit','OrderFit','PlaneHalf','OrderHalf','PlaneBase']
def method(w,u,b,trip,n,data,med):
    e=device();geo,base,info=readfield(n)
    assert torch.equal(base,T(med['z'])) and base.shape==(3,504,672)
    target=T(data['target']).reshape(3,-1);mask=T(data['mask']).bool().reshape(3,-1)
    assert torch.isfinite(target[mask]).all() and target[mask].median()>100
    rays=[]
    for i in range(3):
        q=source(w,geo,e,i);x,j,z=replay(e,q,geo)
        assert verify(z,base[i]).all()
        rays.append((q,x))
    grid={};diag={}
    for resort,prefix in [(True,'Plane'),(False,'Order')]:
        seq=[];parts=[]
        for i,(q,x) in enumerate(rays):
            a=path(e,q,x,resort)
            seq.append(a);parts.append(jumps(a,target[i],mask[i],base[i].flatten()>.01))
        fitting=[fit([v for j,v in enumerate(parts) if j!=i]) for i in range(3)]
        for name,val in [('Fit',None),('Half',.5),('Base',0.)]:
            rows=[];grids=[]
            for i,(a,f) in enumerate(zip(seq,fitting)):
                frac=f[0] if val is None else val
                orig=base[i].flatten();hit=orig>.01
                y=choice(a,frac,orig)
                if resort:
                    ref=choice(a,0.,orig)
                    assert ((y+.0000003)>=ref).all()
                active=mask[i]&hit
                raw=lambda p:float((p[active].double()*1000.-target[i,active]).abs().clamp_max(5.).mean())
                rows.append(dict(view=i,q=frac,fit=f,initial=raw(orig),evaluated=raw(y),examples=int(active.sum()),
                     fallback=int((hit&(a[-1]<=.5)).sum()),lower=int((y<orig).sum()),higher=int((y>orig).sum())))
                grids.append(y.view(504,672))
            yy=torch.stack(grids)
            if not resort and name=='Base':
                # The replayed FP32 detector has already matched all original depths.
                # If FP64 chooses a different event, require an optical tie:
                # FP64 CDF at or before the original onset straddles 0.5 to FP32 roundoff.
                bad=(yy!=base)
                print('MISMATCH',n,int(bad.sum()),float((yy-base).abs().max()),flush=True)
                for i,(q,x) in enumerate(rays):
                    take=torch.where(bad[i].flatten())[0]
                    if not len(take):continue
                    _,j,_=replay(e,q,geo)
                    assert len(take)<512
                    top=0.
                    for ix in take.tolist():
                        l=int(q['ptr'][ix]);v=int(j[ix]);assert v>=l
                        a=x[q['ids'][l:v+1].long()]*q['factor'][l:v+1]
                        a=a[a>=1./255.].double()
                        pre=(1.-a[:-1]).prod()
                        post=pre*(1.-a[-1])
                        gap=float(torch.minimum(abs(pre-.5),abs(post-.5)))
                        top=max(top,gap)
                        assert gap<max(1,len(a))*1.3e-7,(i,ix,gap)
                    print('TIE',n,i,len(take),top,flush=True)
                continue
            tag=prefix+name
            grid[tag]=k.arr(yy)
            delta=(yy.double()-base.double())*1000.
            diag[tag]=dict(rows=rows,abs=float(delta.abs().mean()),avg=float(delta.mean()),far=int((yy>base).sum()),
                near=int((yy<base).sum()),large=int((delta.abs()>2.5).sum()),peak=torch.cuda.max_memory_allocated())
            print('CALIBRATE',n,tag,[round(v['q'],6) for v in rows],round(float(delta.mean()),6),flush=True)
    return {t:grid[t] for t in TAGS},diag
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    run('R61B2',P,TAGS,method,'61limitB2',1850000000,'Leave one source loss out. Optical tail readout with ray order and tile order, relative to the original detection. Truncated L1 breakpoint solution.')

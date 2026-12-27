"""R63B. Measure U70 shape on all raw sensor pixels of a source patch.
Two matching-only branches. No score input or target image access.
"""
import torch,numpy as np,sys,gc,os
from pathlib import Path
from itertools import permutations
from torch.nn.functional import grid_sample
from experiments import r34_photo as G
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
P=sha(Path(__file__).resolve())
ROOT=J/'results/R63B'
def fetch(x,uv):
    h,b=x.shape
    norm=T([2./(b-1),2./(h-1)])
    q=(uv*norm-1.).reshape(1,-1,uv.shape[-2],2)
    return grid_sample(x[None,None],q,mode='bilinear',padding_mode='border',align_corners=True).reshape(uv.shape[:-1])
def photo(l,r,ok,good):
    q=ok.float()
    den=q.sum(-1);D=den.clamp_min(1.)
    a=(l*q).sum(-1)/D;b=(r*q).sum(-1)/D
    h=l-a[...,None];v=r-b[...,None]
    aa=(h*h*q).sum(-1)/D;bb=(v*v*q).sum(-1)/D
    cross=(h*v*q).sum(-1)/D
    cor=cross/torch.sqrt((aa+.000081)*(bb+.000081))
    score=1.-cor.clamp(-1.,1.)+.18*(a-b).abs().clamp_max(.3)
    return torch.where((den>=.55*l.shape[-1])&good,score,2.5)
def sweep(w,K,lum,z,i,j,width,method):
    h,b=z.shape[-2:];H,W=lum.shape[-2:]
    uv=G.uvgrid(h,b);work=T(w['K']);E=T(w['E'])
    axis=torch.arange(width,device=z.device)-width//2
    yy,xx=torch.meshgrid(axis,axis,indexing='ij')
    offsets=torch.stack([xx,yy,torch.zeros_like(xx)],-1).reshape(-1,3).float()
    perm=torch.argsort((xx+yy).reshape(-1)%2,stable=True)
    offsets=offsets[perm];m=(width*width+1)//2;centre=int(torch.where(perm==width*width//2)[0].item())
    assert offsets[centre].abs().sum()==0
    x=torch.linspace(-12,12,49,device=z.device)
    loc=uv@torch.linalg.inv(work[i]).T@K[i].T
    rel=torch.linalg.inv(K[i]).T@E[i,:3,:3]@E[j,:3,:3].T@K[j].T
    off=(-E[i,:3,3]@E[i,:3,:3]@E[j,:3,:3].T+E[j,:3,3])@K[j].T
    workmap=torch.linalg.inv(K[i]).T@work[i].T
    wd=T([W-2,H-2]);ws=T([b-1,h-1])
    output=[];worst=0.
    for ids in torch.arange(h*b,device=z.device).split(4096):
        patch=loc.view(-1,3)[ids,None,:]+offsets
        a=patch[...,:2];p=(patch@workmap)[...,:2]
        valid=(a>=1).all(-1)&(a<wd).all(-1)&(p>=0).all(-1)&(p<=ws).all(-1)
        anchor=z[i].flatten()[ids]
        dep=fetch(z[i],p)
        worst=max(worst,float((p[:,centre]-uv.view(-1,3)[ids,:2]).abs().max()))
        dep[:,centre]=anchor
        if method=='Flat':dep=anchor[:,None].expand_as(dep)
        left=fetch(lum[i],a);ray=patch@rel
        rows=[]
        for dt in x.split(13):
            d=dep+.001*dt[:,None,None]
            vec=ray*d[...,None]+off
            right=vec[...,:2]/vec[...,2:].clamp_min(.05)
            keep=(right>=1).all(-1)&(right<wd).all(-1)&(vec[...,2]>.15)&valid
            B0=fetch(lum[j],right);good=keep[:,:,centre]
            rows.append(torch.stack([photo(left[:,a:b],B0[:,:,a:b],keep[:,:,a:b],good) for a,b in [(0,m),(m,None)]]))
        output.append(torch.cat(rows,1))
    assert worst<.002
    a,r=torch.cat(output,2).view(2,len(x),h,b)
    x0,i0,_=G.choose(a,x);x1,_,_=G.choose(r,x)
    C=.5*(a+r);d,idx,v=G.choose(C,x)
    alt=torch.where(abs(x[:,None,None]-x[idx])>=2.,C,3.).amin(0)
    q,t=G.transfer(w['K'][i],w['E'][i],w['K'][j],w['E'][j],uv,z[i]+d*.001)
    visible=(q>=1.).all(-1)&(q<T([b-2,h-2])).all(-1)&(t>.15)
    gap=(t-G.sample(z[j],q))*1000.
    valid=visible&(abs(d)<11.9)&(v<.32)&(alt-v>.04)&(gap.abs()<15.)
    folded=valid&(abs(x0-x1)<=1.)&(G.gather(r,i0)<.38)
    return dict(q=q,t=t,d=d,one=x0,folded=folded,gap=gap,score=v,uniqueness=alt-v,ok=visible&(v<1.2),valid=valid),worst
def scene(n,method,reg):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    K=T(trip[0]);lum=(T(np.stack(trip[2]))/255.)@T([.299,.587,.114]);z=T(u['z'])
    dest=ROOT/method/f'scan{n}'
    req=dict(program=P,method=method,front=h,origin=PIN,scan=n,setup=reg)
    if (dest/'verified.json').is_file():R.verify(dest,req);return
    R.put(dest/'request.json',req)
    meta=[];meas={}
    for width in (17,11):
        bank={}
        for i,j in permutations(range(3),2):
            torch.cuda.reset_peak_memory_stats();tick=A.N.sync()
            a,worst=sweep(w,K,lum,z,i,j,width,method);dt=A.N.sync()-tick
            bank[i,j]=a
            meta.append(dict(scan=n,i=i,j=j,width=width,seconds=dt,peak=torch.cuda.max_memory_allocated(),
                error=worst,ready=int(a['valid'].sum()),folded=int(a['folded'].sum())))
            print('PAIR',method,n,width,i,j,meta[-1],flush=True)
        for r,(i,j) in enumerate(bank):
            G.cycle(z,bank,i,j);meta[-6+r]['cycle']=int(bank[i,j]['cycle'].sum())
        a=G.stack_33(w,bank);d=a['cycle'];m=a['cycle_valid']
        assert torch.isfinite(d).all() and d.abs().max()<=12. and torch.equal(d[~m],torch.zeros_like(d[~m]))
        meas['d'+str(width)]=k.arr(d);meas['m'+str(width)]=k.arr(m)
        print('MEASURE',method,n,width,int(m.sum()),flush=True)
    save(dest/'bank.npz',**meas);R.table(dest/'pair.csv',meta)
    R.seal(dest,req,B.allfiles(dest),hashes=B.sig(meas));R.verify(dest,req)
@torch.no_grad()
def run(method):
    assert __debug__ and method in ('Flat','Surface')
    log=J/'logs/63limitB.log'
    assert log.with_suffix('.rc').read_text().strip()=='0'
    assert int(log.read_text().split()[0])+650000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    spec=ROOT/method/'scheme.json'
    R.put(spec,dict(program=P,tag=method,scans=list(A.DEV),source=PIN,widths=[17,11],dt=49,seed=601))
    for n in A.DEV:
        scene(n,method,sha(spec));gc.collect();torch.cuda.empty_cache()
    q=spec.parent/'sealed.json'
    R.put(q,{str(n):sha(spec.parent/f'scan{n}/verified.json') for n in A.DEV})
    print('SEALED',method,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])

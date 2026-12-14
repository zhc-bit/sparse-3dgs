"""R40B. Post-hoc source chart deletion and equal-budget controls.
No diagnostic ray, label or pixel selection is fed to training.
"""
from .r40_swap import *
import torch.nn.functional as fn
def labels40(n):
    h,b=504,672;p=h*b
    g=np.random.default_rng(6200+n)
    src=np.repeat(np.arange(3),p).reshape(3,h,b)
    # One deletion at every address, balanced also in 24x24 image blocks.
    block=(src+np.repeat(np.repeat(g.integers(0,3,(1,h//24,b//24)),24,1),24,2))%3
    groups=dict(Source=src,Block=block,Random=g.permutation(src.ravel()))
    for k,x in groups.items():
        assert all(np.bincount(x.ravel())==p)
    return {k:T(x.reshape(-1),torch.long) for k,x in groups.items()}
def impacts40(n,v,part,name,which,mask,y,a,b):
    u=a[mask];r=b[mask];f=y[mask]
    c=(u>0)&(r>0);d=abs(u-r)
    gap=lambda x:torch.where(x>0,abs(x-f).clamp_max(200),200.)
    x,z=gap(u),gap(r)
    return dict(scan=n,camera=v,part=part,method=name,excluded=which,n=u.numel(),hit=int((u>0).sum()),
        joint=int(c.sum()),loss=int(((u>0)&(r<=0)).sum()),gain=int(((u<=0)&(r>0)).sum()),
        far=int((c&(d>20)).sum()),wide=int((c&(d>5)).sum()),before=float(x.sum()),after=float(z.sum()),
        old5=int((x<=5).sum()),new5=int((z<=5).sum()),harm=int(((x<=5)&(z>5)).sum()),fix=int(((z<=5)&(x>5)).sum()),
        severe=int(((x<=5)&(z>20)).sum()),rescue=int(((x>20)&(z<=5)).sum()))
def ranks40(n,v,z,a,other,y,mask,arms):
    # The common cohort fixes valid measured foreground and original hits.
    valid=mask&(y>0)&(z>0);ii=torch.where(valid.ravel())[0]
    gen=torch.Generator(device='cuda').manual_seed(n*500+v+42)
    ii=ii[torch.randperm(len(ii),device='cuda',generator=gen)]
    A=z.ravel()[ii];B=other.ravel()[ii];f=y.ravel()[ii]
    edge=lambda p:fn.max_pool2d(p[None,None],3,1,1)[0,0]
    score=dict(Alpha=-a.ravel()[ii],Edge=(edge(z)+edge(-z)).ravel()[ii],
        Uniform=torch.rand(len(ii),device='cuda',generator=gen))
    for name,d in arms.items():
        x=d.reshape(3,-1)[:,ii]
        diff=abs(x-A)
        score[name]=torch.where(x>0,diff.clamp_max(200),200.).mean(0)
        score[name+'Joint']=torch.where(x>0,diff.clamp_max(200),0.).sum(0)/(x>0).sum(0).clamp_min(1)
    err=abs(A-f);jump=(B<=0)|(abs(A-B)>20.)
    y0=torch.stack([err.clamp_max(200),err.clamp_max(5),err>5,err>20,jump,(err>20)&jump],0).double()
    rows=[]
    for k,p in score.items():
        order=torch.argsort(p,descending=True,stable=True)
        for perc in [1,5,10,25,100]:
            if perc==100 and k!='Uniform':continue
            sel=order[:max(1,len(ii)*perc//100)]
            a1=y0[:,sel].sum(1).tolist()
            rows.append(dict(scan=n,camera=v,method=k,pct=perc,n=len(sel),total=len(ii),
                **dict(zip(['abs200','abs5','bad5','bad20','jump','shared'],a1))))
    return rows
@torch.no_grad()
def run40b(n,tag,ns,lock):
    methods=['Source','Block','Random']
    if saved40(n,tag,lock,methods):return
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    d=out40(n,tag)
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,ns,root)
    refs,grids=check40(n,'KL',proof);extra,hashes=source40(n,grids['K'])
    src=root39(n,'K');data=get39(n,src+'Measure','Atlas')
    g=T(data['target']);m=T(data['mask'],torch.bool)
    X=field40(n,'K');M=unpack(X);L=unpack(field40(n,'L'));groups=labels40(n)
    held={k:[unpack(dict(X,axis=X['axis']*(a!=i)[:,None])) for i in range(3)] for k,a in groups.items()}
    assert set(held)==set(methods)
    rows=[];rank=[]
    for v,k,e,im,y,sets in extra+bank:
        H,W=y.shape
        base,alpha=original40(n,k,e,H,W,'K',M,v,refs,grids)
        other,_=original40(n,k,e,H,W,'L',L,v,refs,grids)
        alt={}
        for label,models in held.items():
            alt[label]=torch.stack([scaled(k,e,H,W,obj,1)[0] for obj in models]).double()*1000.
            for j,p in enumerate(alt[label]):
                if v in SOURCES:
                    i=SOURCES.index(v);key='self' if j==i else 'peer'
                    for name,mask,ref in [('measure',m[i],g[i]),('source',y>0,y),('active',m[i]&(y>0),y)]:
                        rows.append(impacts40(n,v,name,label,key,mask,ref,base,p))
                else:
                    rows.append(impacts40(n,v,'fg',label,str(j),sets['fg'][0]&(y>0),y,base,p))
        if v not in SOURCES:
            rank+=ranks40(n,v,base,alpha,other,y,sets['fg'][0],alt)
        if v in SOURCES or len(rank)%185==0:
            table(d/'erasure.csv',rows)
            if rank:table(d/'rank.csv',rank)
    assert len(rows)==306 and len(rank)==925
    table(d/'erasure.csv',rows);table(d/'rank.csv',rank)
    finish40(n,tag,d,{},__file__,t,arms=methods,lock=lock,manifest=hh,source=hashes,
             type='erasure',confirmed=50,replayed=6,deleted=504*672,video=0)
if __name__=='__main__':
    a,ns=args40();torch.set_num_threads(2)
    lock=freeze40(trip40(ns[0],'KL')+[root39(ns[0],'K')+'Measure'],ns)
    for n in a.scan:run40b(n,a.out,ns,lock)

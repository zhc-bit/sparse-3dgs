"""64A. Exact finite marginalization, preserving shared-camera dependence.
Read only three original photographs. Never opens a reference depth or a target.
"""
import torch,numpy as np,sys,gc
from pathlib import Path
from itertools import combinations,product
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import G,stereo,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R64A'
STATES=list(product([0.,-.25,.25],repeat=2))
def evaluate(w,K,im,z,i,j,base):
    bank={(i,j):[],(j,i):[]};tick=A.N.sync()
    for a,b in product(STATES,repeat=2):
        cal=K.clone();cal[i,:2,2]+=T(a);cal[j,:2,2]+=T(b)
        d={}
        for width in (7,5):
            edge={(l,r):G.sweep(0,w,cal,im,z,l,r,49,width) for l,r in bank}
            for l,r in edge:
                G.cycle(z,edge,l,r);q=edge[l,r]
                d.setdefault((l,r),[]).append((q['d'],q['cycle']))
                if width==7 and a==b==(0.,0.):
                    assert all(torch.equal(q[f],base[l,r][f]) for f in ('d','cycle'))
        for key in bank:bank[key].append(d[key])
        if len(bank[i,j])%9==0:print('PAIR',i,j,len(bank[i,j]),A.N.sync()-tick,flush=True)
    groups={}
    for key,g in bank.items():
        fields=[]
        for t,f in product(range(2),repeat=2):
            v=torch.stack([a[t][f] for a in g]).reshape(9,9,*z.shape[1:])
            fields.append(v.transpose(0,1).contiguous() if key[0]==j else v)
        groups[key]=fields
    return groups
def combine(a,b):
    x,y=a[0],b[0];l,r=a[1],b[1]
    m=(l|r)&~(l&r&((x-y).abs()>1.75))
    q=(x*l+y*r)/(l.float()+r.float()).clamp_min(1.)
    return torch.where(m,q,0.),m
def one(n,folder):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    req=dict(n=n,method=P,front=h,msa=PIN,size=729)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    base=stereo(w,K,im,z,b);old=baseline(n,w,K,im,u,z,b)['Fine']
    g={};times=[];start=A.N.sync()
    for i,j in combinations(range(3),2):
        tick=A.N.sync();g.update(evaluate(w,K,im,z,i,j,base))
        times.append(dict(i=i,j=j,seconds=A.N.sync()-tick,peak=torch.cuda.max_memory_allocated()))
    values=[];rows=[]
    for i in range(3):
        left,right=[g[i,j] for j in range(3) if j!=i]
        take=torch.zeros_like(z[i],dtype=torch.int32)
        x=torch.zeros_like(z[i],dtype=torch.float64);sq=x.clone()
        for a in range(9):
            for b1 in range(9):
                l=[t[a,b1] for t in left];r=[t[a] for t in right]
                d0,v0=combine(l[:2],r[:2]);d1,v1=combine(l[2:],r[2:])
                dx=torch.where(v0,d0,d1);m=v0|v1
                if a==b1==0:
                    assert torch.equal(dx[0],old['cycle'][i]) and torch.equal(m[0],old['cycle_valid'][i])
                take+=m.sum(0,dtype=torch.int32);x+=dx.double().sum(0);sq+=dx.double().square().sum(0)
        mean=x/take.clamp_min(1);var=sq/take.clamp_min(1)-mean.square()
        assert var.min()>-1.e-8 and take.max()<=729 and take.min()>=0 and mean.abs().max()<=12.00001
        nominal=old['cycle_valid'][i];assert (take[nominal]>=1).all()
        row=dict(scan=n,view=i,nominal=int(nominal.sum()),always=int((take==729).sum()),ever=int((take>0).sum()),
             count=float(take[nominal].double().mean()),std=float(var[nominal].clamp_min(0).sqrt().mean()),
             change=float((mean-old['cycle'][i]).abs()[nominal].mean()))
        rows.append(row);values.append((take.short(),mean.float(),var.clamp_min(0.).float()))
        print('MOMENTS',row,flush=True)
    packed={t:k.arr(torch.stack(a)) for t,a in zip(['count','mean','variance'],zip(*values))}
    packed['count']=np.stack([a[0].cpu().numpy() for a in values])
    save(folder/'moments.npz',**packed);R.table(folder/'times.csv',times);R.table(folder/'detail.csv',rows)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(packed),seconds=A.N.sync()-start);R.verify(folder,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/64limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+450000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:
        one(n,ROOT/f'scan{n}');gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])

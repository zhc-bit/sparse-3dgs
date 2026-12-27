"""66A. Paired source observations, without changing any raw image calibration."""
import torch,numpy as np,sys,gc
from pathlib import Path
from itertools import product
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r58_exchange import G,stereo,baseline
from experiments.r33_challenge import down
P=sha(Path(__file__).resolve())
ROOT=J/'results/R66A'
def measure(w,K,im,z,i,dx,dy):
    sub=dict(w);sub['K']=np.array(w['K'],copy=True)
    sub['K'][i,0,2]-=dx;sub['K'][i,1,2]-=dy
    shifted=z.clone();h,b=z.shape[1:];uv=G.uvgrid(h,b)
    loc=uv[...,:2]+T([dx,dy]);valid=(loc>=0.).all(-1)&(loc<=T([b-1,h-1])).all(-1)
    if dx or dy:
        shifted[i]=G.sample(z[i],loc.clamp_min(0.).minimum(T([b-1,h-1])))
    same=(abs(shifted[i]-z[i])<=.0025)&valid
    assert torch.isfinite(shifted).all() and shifted.min()>.01
    p=uv@torch.linalg.inv(T(sub['K'][i])).T@T(w['K'][i]).T
    assert float((p[...,:2]-loc).abs().max())<.001
    ans=[]
    for width in [7,5]:
        bank={}
        for j in range(3):
            if j==i:continue
            for a,c in [(i,j),(j,i)]:bank[a,c]=G.sweep(0,sub,K,im,shifted,a,c,49,width)
            G.cycle(shifted,bank,i,j)
        a=down(0,i,bank);ans.append((a['cycle'],a['cycle_valid']))
    (a,m),(b,r)=ans
    return torch.where(m,a,b),m|r,same
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,pin=PIN,origin=660100+n)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    old=baseline(n,w,K,im,u,z,b)['Fine'];bank={};meta=[]
    axis=[(i+.5)/8.-.5 for i in range(8)];pairs=list(product(axis,axis[4:]))
    assert len(set(pairs+[(-x,-y) for x,y in pairs]))==64
    rng=torch.Generator(device=z.device).manual_seed(660100+n)
    for i in range(3):
        a,m,e=measure(w,K,im,z,i,0.,0.)
        assert torch.equal(a,old['cycle'][i]) and torch.equal(m,old['cycle_valid'][i]) and e.all()
        regs=[];clock=A.N.sync()
        for ix,(x,y) in enumerate(pairs):
            hits=[]
            for dx,dy in [(x,y),(-x,-y)]:
                step,ok,same=measure(w,K,im,z,i,dx,dy)
                hits.append((step,ok&same,ok))
            regs.append(hits)
            if ix%4==3:print('PIXEL',n,i,ix,A.N.sync()-clock,flush=True)
        vals,good,raw=[torch.stack([torch.stack([a[j] for a in r]) for r in regs]) for j in range(3)]
        left,right=vals.unbind(1);u0,v0=good.unbind(1);ok=u0&v0&((left-right).abs()<=1.75)
        perm=torch.randperm(32,generator=rng,device=z.device)
        assert not torch.equal(perm,torch.arange(32,device=z.device))
        p=u0&v0[perm]&((left-right[perm]).abs()<=1.75)
        def check(d,mask):
            count=mask.int().sum(0)
            return ((d.double()*mask).sum(0)/count.clamp_min(1)).float(),count.int()
        fields={}
        fields['Plus'],fields['pairs']=check(left,ok)
        fields['Minus'],_=check(right,ok)
        fields['Symmetric']=.5*(fields['Plus']+fields['Minus'])
        fields['Singles'],fields['singles']=check(vals.flatten(0,1),good.flatten(0,1))
        fields['NoLayer'],fields['raw']=check(vals.flatten(0,1),raw.flatten(0,1))
        fields['Scramble'],fields['shuffled']=check(.5*(left+right[perm]),p)
        assert not ((fields['pairs']>0)&(fields['singles']==0)).any()
        for tag,x in fields.items():bank.setdefault(tag,[]).append(x)
        meta.append(dict(scan=n,view=i,seconds=A.N.sync()-clock,old=int(m.sum()),adds=int((~m&(fields['pairs']>0)).sum()),
            singles=int((~m&(fields['singles']>0)).sum()),raw=int((~m&(fields['raw']>0)).sum()),moved=int((perm!=torch.arange(32,device=z.device)).sum()),
            shuffled=int((~m&(fields['shuffled']>0)).sum())))
        print('PHASE',meta[-1],flush=True)
    packed={t:torch.stack(xs).cpu().numpy() for t,xs in bank.items()}
    save(folder/'readout.npz',**packed);R.table(folder/'cells.csv',meta)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(packed));R.verify(folder,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/66limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+600000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])

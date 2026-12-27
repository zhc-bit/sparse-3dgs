"""65B. Equal-count deletion estimates of how far a real constraint changes S.
No evaluation input. Preserve original PCG including its finite stopping error."""
from pathlib import Path
import torch,numpy as np,sys,gc
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r53_diffuse import solve
from r58_exchange import FINE,baseline
P=sha(Path(__file__).resolve())
ROOT=J/'results/R65B'
LOCK=['fcf9dd3fb6ef1bbfc27632c9d95b7192b643cd9610943efe8ec77dbc1d7816de','ce49f35dbf3e16b8503017e68a4ea68dc6e45adca6a51e2533b3b24297d96c62']
def cell_ids(z):
    cams,h,b=z.shape
    ids=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    return (ids//(h*b))*336+((ids//b)%h)*16//h*21+(ids%b)*21//b
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    path=J/'results/R64A';pin=read(path/(name+'.json'),LOCK[int(name=='odd')])[str(n)]
    f=path/f'scan{n}';R.match(f/'verified.json',pin);mom=load(f/'moments.npz')
    assert B.sig(mom)==R.verify(f)['hashes']
    folder=ROOT/f'scan{n}';req=dict(program=P,n=n,front=h,fine=FINE,origin=pin)
    if (folder/'verified.json').exists():R.verify(folder,req);return
    R.put(folder/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    z=T(u['z']);K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    old=baseline(n,w,K,im,u,z,b)['Fine']
    m=old['cycle_valid'];obs=old['cycle'];p=T(mom['count'])/729.
    full,tr=solve(w,u,obs,m);fp=J/f'results/R54C/scan{n}';s=read(fp/'sealed.json',read(fp.parent/'dev-sealed.json',FINE)[str(n)])
    assert torch.equal(z+.001*full,T(load(R.match(fp/'Fine-state.npz',s['tables']['Fine-state.npz']))['z']))
    cells=cell_ids(z);assert int(cells.min())==0 and int(cells.max())==1007
    ids=cells//336
    tags=['Unstable','Stable','Within','Dispersed']
    rng=torch.Generator(device=z.device).manual_seed(650200+n)
    pool=[torch.where((m&(ids==i)).flatten())[0] for i in range(3)]
    summary=[];clock=A.N.sync();pred={t:full.clone() for t in tags[:3]}
    for ix in range(1008):
        camera=ix//336;inside=cells==ix;own=inside&m
        pos=torch.where(own.flatten())[0];size=len(pos)
        if not size:continue
        num=(size+1)//2
        perm=lambda n:torch.randperm(n,generator=rng,device=z.device)
        pos=pos[perm(size)];q=p.flatten()[pos]
        selection=[pos[torch.argsort(q,descending=a,stable=True)[:num]] for a in [False,True]]
        selection+=[pos[:num],pool[camera][perm(len(pool[camera]))[:num]]]
        local=[]
        for tag,take in zip(tags,selection):
            removed=torch.zeros_like(m).contiguous();removed.view(-1)[take]=True
            assert int(removed.sum())==num and not (removed&~m).any() and not (removed&(ids!=camera)).any()
            if tag!='Dispersed':assert not (removed&~inside).any()
            counter,history=solve(w,u,obs,m&~removed)
            if tag!='Dispersed':pred[tag][inside]=counter[inside]
            delta=(counter-full).double().abs()
            total=lambda reg:float(torch.where(reg,delta,0.).sum())
            near=ids==camera
            change=total(near);direct=total(removed);other=total(near&m&~removed);absent=total(near&~m)
            assert abs(change-direct-other-absent)<1.e-6
            local.append(float(p[removed].double().mean()))
            summary.append(dict(scan=n,cell=ix,camera=camera,tag=tag,size=size,num=num,rate=local[-1],
                direct=direct,absent=absent,other=other,total=change,distant=total(~near),
                weaker=float((counter-obs).abs()[removed].mean()),prior=float((full-obs).abs()[removed].mean()),
                peak=float(delta[~near].max()),steps=history[-1]['iteration'],residual=history[-1]['residual']))
        assert local[0]<=local[2]+1.e-10 and local[2]<=local[1]+1.e-10
        if ix%32==0:print('PAIRED',n,ix,len(summary),A.N.sync()-clock,flush=True)
    assert len(summary)==4*int(torch.unique(cells[m]).numel())
    bank={t:k.arr(y) for t,y in pred.items()}
    save(folder/'block.npz',**bank);R.table(folder/'cells.csv',summary)
    R.seal(folder,req,B.allfiles(folder),hashes=B.sig(bank),seconds=A.N.sync()-clock,active=len(summary)//4)
    R.verify(folder,req);print('DONE',n,len(summary),flush=True)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/65limitB.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+350000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])

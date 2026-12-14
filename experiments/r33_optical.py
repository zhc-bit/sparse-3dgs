"""R33A. Physical intervention on opacity in overlapping surface charts.
Only the original triple and sealed reconstruction are loaded here.
"""
from .r32_fit import *
from . import r32_sources as prior
from itertools import permutations
import math

def home():return folder('R33')
def scene(n,tag):
    if tag.startswith('32'):return prior.scene(n,tag)
    assert n in SPLIT and tag.startswith('33') and tag.replace('_','').isalnum()
    d=home()/tag/f'scan{n}';assert d==scoped(d)
    return d
def out(n,tag):
    assert tag.startswith('33')
    d=scene(n,tag);d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def receipt(n,tag):
    d=scene(n,tag);f=d/'sealed.json';q=io.read(f)
    assert q['scan']==n and q['stage']==tag
    return d,q,io.sha(f)
def sealed(n,tag,name):
    d,q,h=receipt(n,tag)
    return io.verified(scoped(d/name),q['files'][name])
def get(n,tag,name):
    with np.load(sealed(n,tag,name+'.npz'),allow_pickle=False) as f:return {k:f[k] for k in f}
def finish(n,tag,d,files,code,**meta):
    assert tag.startswith('33') and d==scene(n,tag) and not (d/'sealed.json').exists()
    for f in d.glob('*.csv'):files[f.name]=io.sha(f)
    io.put(d/'sealed.json',dict(scan=n,stage=tag,files=files,code=io.sha(Path(code)),**meta))
def freeze(tag,ns):
    ns=list(ns);proof={str(n):receipt(n,tag)[2] for n in ns}
    if tag.startswith('33'):
        p=home()/tag/('lock-'+'-'.join(map(str,ns))+'.json')
        if p.exists():assert io.read(p)==proof
        else:io.put(p,proof)
    return proof

def source(n):
    return ('32A2','32C2','32C3All') if n in DEV else ('32DInput','32DField','32DSolve')
def overlap(w,z):
    _,h,b=z.shape;grid=uvgrid(h,b);k,e=w['K'],w['E']
    m=torch.ones_like(z)
    for i,j in permutations(range(3),2):
        q,t=transfer(k[i],e[i],k[j],e[j],grid,z[i])
        ok=(t>.01)&(q>=0).all(-1)&(q<=T([b-1,h-1])).all(-1)
        m[i]+=ok&(abs(sample(z[j],q)-t)<.003)
    return m
def optical(A,r):
    return -torch.expm1(torch.log1p(-A)*r)
def idmap(z):
    return torch.arange(3,device=z.device).repeat_interleave(z[0].numel())
def sliced(G,id,m):
    return tuple(u[m] for u in G),id[m]
ARMS='middle split shuffle global half tiny broad tile random quarter'.split()
def variants(n,G,z,N,arm):
    X,Q,S,C,A=G;ids=idmap(z)
    assert len(X)==len(ids)
    if arm in ('split','shuffle','global','half'):
        g=torch.Generator(device=z.device).manual_seed(3300+n)
        r=N.reciprocal().flatten(1)
        if arm=='shuffle':
            r=torch.stack([x[torch.randperm(x.numel(),device=x.device,generator=g)] for x in r])
        if arm=='global':r=r.mean(1,keepdim=True).expand_as(r)
        if arm=='half':r=torch.ones_like(r)*.5
        A=optical(A,r.reshape(-1,1))
    elif arm in ('tiny','broad'):S=S*(.7 if arm=='tiny' else 1.4)
    elif arm in ('tile','random','quarter'):
        _,h,b=z.shape;assert not h%2 and not b%2
        grid=uvgrid(h,b);m=((grid[...,0]%2==0)&(grid[...,1]%2==0))[None].expand(3,-1,-1).flatten()
        if arm=='random':
            g=torch.Generator(device=z.device).manual_seed(3300+n)
            m=torch.stack([x[torch.randperm(x.numel(),device=x.device,generator=g)] for x in m.reshape(3,-1)]).flatten()
        return sliced((X,Q,S*(1. if arm=='quarter' else 2.),C,A),ids,m)
    else:assert arm=='middle'
    return (X,Q,S,C,A),ids

def origin(cam,G,ids):
    o=render(cam,*G)
    a=render(cam,*G[:3],F.one_hot(ids,3).float(),G[4])
    err=float((a['rgb'].sum(-1)-o['alpha']).abs().max())
    assert err<2.e-5 and torch.equal(a['alpha'],o['alpha'])
    return o,a['rgb'],err
def replay33(w,G,ids,n,arm,loo=False):
    rows=[];pack=[];_,h,b=w['z'].shape
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        cam=calibration(k,e,h,b)
        t=T(w['rgb'][i])/255.;o,a,err=origin(cam,G,ids)
        pack.append(dict(z=arr(depth32(o)),rgb=byte(o['rgb']),alpha=arr(o['alpha'].half()),
                         share=arr(a.half())))
        for label in (('full','foreign','self') if loo else ('full',)):
            p=o if label=='full' else render(cam,*sliced(G,ids,ids!=i if label=='foreign' else ids==i)[0])
            z=depth32(p);mse=(t-p['rgb'].clamp(0,1)).square().mean()
            rows.append(dict(scan=n,arm=arm,source=SOURCES[i],test=label,hit=int((z>0).sum()),n=z.numel(),
             alpha=float(p['alpha'].mean()),self_mass=float(a[...,i].mean()),err=err,mse=float(mse),
             psnr=float(-10*torch.log10(mse)),dominant=int((a.argmax(-1)==i).sum())))
            if label!='full':
                pack[-1][label+'_z']=arr(z);pack[-1][label+'_rgb']=byte(p['rgb'])
    return rows,{k:np.stack([u[k] for u in pack]) for k in pack[0]}
def fetch33(n,src):
    a,b,G=payload(n,src,'middle')
    z=T(b['z']);N=overlap(a,z)
    return a,b,G,z,N
def recover(n,tag,k):
    d,q,h=receipt(n,tag)
    if q['type']!='optical':raise ValueError(q['type'])
    assert q['base']==receipt(n,q['parent'])[2]
    a,b,G,z,N=fetch33(n,q['parent'])
    m,ids=variants(n,G,z,N,k)
    assert digest(m)==q['states'][k]['digest']
    return a,m,ids
@torch.no_grad()
def run(n,tag,keys):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    inp,geo,src=source(n)
    d=out(n,tag);files={};states={};rows=[];rates=[]
    w,b,G,z,N=fetch33(n,src);assert tuple(w['ids'])==SOURCES
    coverage=[int((N==i).sum()) for i in (1,2,3)]
    archive(d,files,'multiplicity',N=arr(N.byte()))
    alpha=G[4][0];r=T([1.,2.,3.])
    assert (abs(1.-(1.-optical(alpha,r.reciprocal())).pow(r)-alpha)).max()<1.e-6
    print('N',n,coverage,flush=True)
    for k in keys:
        m,ids=variants(n,G,z,N,k)
        torch.cuda.synchronize();ti=time.monotonic()
        u,pack=replay33(w,m,ids,n,k,True)
        torch.cuda.synchronize();dt=time.monotonic()-ti
        archive(d,files,k,**pack);rows+=u
        states[k]=dict(digest=digest(m),count=len(ids))
        rates.append(dict(scan=n,arm=k,count=len(ids),alpha=float(m[4].mean()),width=float(m[2].mean()),
             optical=float(-torch.log1p(-m[4]).double().sum()),render_s=dt))
        table(d/'source.csv',rows);table(d/'rates.csv',rates)
        print('RUN',n,k,len(ids),round(np.mean([a['psnr'] for a in u if a['test']=='full']),4),round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='optical',parent=src,base=receipt(n,src)[2],arms=keys,states=states,
           coverage=coverage,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out,a.arms)
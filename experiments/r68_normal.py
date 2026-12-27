"""68A. Propagate the normal component of physical surface displacement.
All terms kept in the source camera except the edge penalty. Source only."""
from pathlib import Path
import sys,gc,numpy as np,torch
from experiments import r33_refit as F
from r53_build import A,B,J,R,k,T,sha,read,parent,load,save,PIN
from r53_diffuse import solve
from r58_exchange import G,FINE,baseline
P=sha(Path(__file__).resolve());ROOT=J/'results/R68A'
def coords(w,z,edges,n):
    cams=[];distance=[];b,h=z.shape[-2:];u=G.uvgrid(b,h)
    for i,x in enumerate(z):
        K=T(w['K'][i]);ray=u@torch.linalg.inv(K).T
        a=F.surf.derivative(x,1,.006)[...,None]*ray;a[...,0]+=x/K[0,0]
        b0=F.surf.derivative(x,0,.006)[...,None]*ray;b0[...,1]+=x/K[1,1]
        normal=torch.nn.functional.normalize(torch.cross(a,b0,dim=-1),dim=-1)
        c=(normal*ray).sum(-1).abs()
        assert (c>0.).all() and torch.isfinite(c).all()
        cams.append(c);distance.append(ray.norm(dim=-1))
    val=torch.stack(cams);gen=torch.Generator(device=z.device).manual_seed(680100+n)
    rnd=torch.stack([x.flatten()[torch.randperm(x.numel(),generator=gen,device=z.device)].view_as(x) for x in cams])
    diag=sum(q+q.roll(-1,j) for j,q in edges)
    norm=lambda t:(diag.double()*t.double().square()).sum((1,2),keepdim=True)
    def match(x):
        y=x*(norm(val)/norm(x)).sqrt().float()
        assert torch.allclose(norm(y),norm(val),rtol=1.e-6,atol=1.e-7)
        return y
    return dict(Normal=val,Rms=match(torch.ones_like(val)),Permuted=match(rnd),Ray=match(torch.stack(distance)),Disparity=match(1./z.square()))
def solver(c,edges):
    L=sum(q+q.roll(-1,j) for j,q in edges)*1.5
    def lap(a):
        y=torch.zeros_like(a)
        for j,q in edges:
            g=1.5*q*(a-a.roll(1,j));y+=g-g.roll(-1,j)
        return y
    def fit(obs,m):
        w=.004+m.float();rhs=m.float()*obs
        h=w+c.square()*L;op=lambda v:w*v+c*lap(c*v)
        tr=[];x,r=F.pcg(rhs,h,op,128,tr)
        if r>=.004:x,r=F.pcg(rhs,h,op,256,tr)
        assert torch.isfinite(x).all() and r<.004,r
        return x.clamp(-12.,12.),r,tr[-1][0]
    return fit
def one(n,name):
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h);z=T(u['z'])
    path=J/f'results/R65A/scan{n}';ref=read(path.parent/(name+'.json'))[str(n)]
    R.match(path/'verified.json',ref);vf=R.verify(path);raw=load(path/'block.npz')
    assert vf['hashes']==B.sig(raw)
    d=ROOT/f'scan{n}';req=dict(code=P,front=h,base=ref,scene=n,nominal=FINE)
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    obs=T(raw['obs']);m=T(raw['valid']).bool()
    edges=[(j,q) for j,q,_ in F.coeff32(T(w['rgb']).permute(0,3,1,2)/255.,z,1,False)]
    coords0=coords(w,z,edges,n);ix=torch.arange(z.numel(),device=z.device).reshape(z.shape)
    cells=ix//(504*672)*336+((ix//672)%504)*16//504*21+(ix%672)*21//672
    active=torch.unique(cells[m]).tolist()
    original=solver(torch.ones_like(z),edges)(obs,m)[0]
    err=float(abs(original-T(raw['nominal'])).max())
    assert err<.01,err
    for tag,c0 in coords0.items():
        out=d/tag
        if (out/'verified.json').exists():R.verify(out);continue
        clock=A.N.sync();fn=solver(c0,edges);full,res,steps=fn(obs,m)
        pred=full.clone();rows=[dict(cell=-1,residual=res,steps=steps)]
        for j,t in enumerate(active):
            cover=cells==t
            y,r,l=fn(obs,m&~cover)
            pred[cover]=y[cover]
            rows.append(dict(cell=t,residual=r,steps=l))
            if j%128==0:print('BLOCK',n,tag,j,len(active),A.N.sync()-clock,r,flush=True)
        vals=dict(full=k.arr(full),held=k.arr(pred))
        R.put(out/'request.json',dict(req,tag=tag))
        save(out/'result.npz',**vals);R.table(out/'steps.csv',rows)
        R.seal(out,dict(req,tag=tag),B.allfiles(out),scale=k.rawsha(k.arr(c0)),control_error=err,
               hashes=B.sig(vals),seconds=A.N.sync()-clock,avg=float(c0.mean()),min=float(c0.min()),max=float(c0.max()))
        R.verify(out);print('DONE',n,tag,len(active),A.N.sync()-clock,err,flush=True)
    R.put(d/'tags.json',{tag:sha(d/tag/'verified.json') for tag in coords0})
    R.seal(d,req,[d/'tags.json'],tags=list(coords0));R.verify(d,req)
@torch.no_grad()
def run(name):
    assert __debug__ and name in ['even','odd']
    path=J/'logs/68limitA.log';assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+450000000+560000000<=1024000000000
    read(A.ROOT/'dev-sealed.json',PIN);A.init();k.precise();k.reset39()
    ns=list(A.DEV)[int(name=='odd')::2]
    for n in ns:one(n,name);gc.collect();torch.cuda.empty_cache()
    q=ROOT/(name+'.json');R.put(q,{str(n):sha(ROOT/f'scan{n}/verified.json') for n in ns})
    print('SEALED',name,sha(q),flush=True)
if __name__=='__main__':run(sys.argv[1])

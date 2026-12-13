"""18C2. Re-index the reverse likelihood at a shared world-space hypothesis.
Input-only prediction. No test rays or measured depths. Parent triangulation is locked.
"""
from .r18_photo import *
from .r7_sweep import cross_model,project
from .r7_mesh import merge,grid_mesh,write_mesh,scoped
from .r11_move import blocks
from .r17_export import original,base
from .r9_direct import readmap
from .r6_weak_fast import table
ARMS='flat flatlarge tangent tangentlarge whole one joint reciprocal require shifted wide negative blend'.split()

def likelihood(d,tag,j,k):
    def load(rad,tilt):
        name=f'r{rad}_t{tilt}_{j}_{k}.npz'
        with np.load(io.verified(d/name,tag['files'][name])) as q:
            assert q['scores'].dtype==np.float32
            return torch.as_tensor(q['scores'],device='cuda')
    return {name:load(r,t) for r,t,name in [(4,0,'flat'),(8,0,'flatlarge'),(4,1,'tangent'),(8,1,'tangentlarge')]}

def mean(q):
    ok=(q[:,48]>-1.5).float()
    w=ok.sum(0)
    return torch.where(w[None]>0,(q*ok[:,None]).sum(0)/w.clamp_min(1.),-2.)
def transport(c,d,back,shift=0):
    H,W=c['direct'].shape;V=back.permute(1,2,0).contiguous()
    revmax=V.amax(2)
    q=cross_model(c,d);out=[];seen=[];gains=[]
    for dz in torch.arange(-48,49,device='cuda').float().split(6):
        u,v,h=project(q,c['direct'][None]+dz[:,None,None]*.00025)
        x=u.floor().long();y=v.floor().long()
        mass=torch.zeros_like(h);cost=torch.zeros_like(h);gain=torch.zeros_like(h)
        for dif in (0,1):
            for off in (0,1):
                i=x+dif;j=y+off
                weight=(1.-(u-i).abs()).clamp_min(0.)*(1.-(v-j).abs()).clamp_min(0.)
                valid=(i>=0)&(i<W)&(j>=0)&(j<H)&(h>.01)
                i=i.clamp(0,W-1);j=j.clamp(0,H-1)
                # Each neighbor has its own physical reference depth.
                rel=(h-d['direct'][j,i])*4000.+48
                ii=(i+shift)%W
                valid&=(rel>=0)&(rel<=96)&(V[j,ii,48]>-1.5)
                idx=rel.floor().long().clamp(0,95)
                frac=(rel-idx).clamp(0,1)
                val=torch.lerp(V[j,ii,idx],V[j,ii,idx+1],frac)
                w=valid.float()*weight
                mass+=w
                cost+=w*(val-revmax[j,ii]).clamp(-.40,0)
                gain+=w*(val-V[j,ii,48]).clamp(-.40,.40)
        support=mass>=.5
        out.append(torch.where(support,cost/mass.clamp_min(.5),-.04))
        gains.append(torch.where(support,gain/mass.clamp_min(.5),0.))
        seen.append(support)
    return torch.cat(out),torch.cat(gains),torch.cat(seen)
def best(a):
    val,idx=a.max(0);mid=a[48];k=idx.clamp(1,95)
    def sel(i):return a.gather(0,i[None])[0]
    l,r=sel(k-1),sel(k+1)
    refine=(.5*(r-l)/(2*val-r-l).clamp_min(1.e-6)).clamp(-.5,.5)
    delta=(k-48+refine)*.25
    return delta,(idx==k)&(val>.72)&(val>mid+.015),val,idx
def median(a,keep):
    u=torch.where(keep,a,0.)
    t=F.unfold(u[None,None],3,padding=1).reshape(9,*a.shape)
    return torch.where(keep,t.median(0).values,0.)
def pick(scores,gate=None):
    a,ok,v,j=best(scores)
    if gate is not None:ok&=gate.gather(0,j[None])[0]
    return median(a,ok)
def choose(j,M,curves):
    kk=[k for k in IDS if k!=j]
    out={label:pick(mean(torch.stack([curves[j,k][label] for k in kk]))) for label in curves[j,kk[0]]}
    f=lambda a,b:mean(torch.stack(list(curves[a,b].values())))
    q=torch.stack([f(j,k) for k in kk])
    avg=mean(q);out['whole']=pick(avg)
    a,b=[best(x) for x in q];sel=(b[2]*b[1]>a[2]*a[1])
    out['one']=median(torch.where(sel,b[0],a[0]),torch.where(sel,b[1],a[1]))
    aux=[]
    for i,k in enumerate(kk):
        back=f(k,j)
        cost,gain,seen=transport(M[j],M[k],back)
        wrong=transport(M[j],M[k],back,shift=37)[0]
        valid=q[i,48]>-1.5
        aux.append((cost,gain,seen&valid[None],wrong))
    cost,gain,seen,wrong=[torch.stack(x) for x in zip(*aux)]
    joint=mean(torch.where(q>-1.5,(q+.5*cost).clamp_min(-1.4),-2.))
    scrambled=mean(torch.where(q>-1.5,(q+.5*wrong).clamp_min(-1.4),-2.))
    vote=(seen&(gain>.002)&(cost>-.06)).any(0)
    out['joint']=pick(joint)
    out['reciprocal']=pick(avg,vote)
    out['require']=pick(joint,vote)
    out['shifted']=pick(scrambled)
    out['wide']=out['joint'].clamp(-6,6)
    out['negative']=-out['joint']
    out['blend']=.5*(out['joint'].clamp(-3,3)+out['one'].clamp(-3,3))
    assert set(out)==set(ARMS)
    return {k:(v.clamp(-3,3) if k!='wide' else v).cpu().numpy() for k,v in out.items()}

@torch.no_grad()
def run(n,out,source):
    t=time.monotonic();root=folder('R18');d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src=root/source/d.name;tag=io.read(src/'sealed.json')
    M,_,_,h=origin(n);assert tag['source']==h
    curves={(j,k):likelihood(src,tag,j,k) for j in IDS for k in IDS if j!=k}
    V=[];G=[];z=[];off=[];stats=[];files={}
    for j in IDS:
        v=readmap(n,j);V.append(v);G.append(grid_mesh(v,v['direct']))
        b0=folder('R11')/'11C2'/d.name;g=io.read(b0/'sealed.json')
        with np.load(io.verified(b0/f'v{j}.npz',g['files'][f'v{j}.npz'])) as a:z.append(a['pair_mix'])
        step=choose(j,M,curves);off.append(step)
        name=f'cam{j}.npz';io.npz_atomic(d/name,**step);files[name]=io.sha(d/name)
        for k,v0 in step.items():
            mask=abs(v0)>.05
            stats.append(dict(scan=n,arm=k,cam=j,moved=int(mask.sum()),positive=int((v0>.05).sum()),
                 neg=int((v0<-.05).sum()),depth=float(abs(v0).mean()),signed=float(v0.mean()),clip=int((abs(v0)>=2.999).sum())))
        print('MOVE',n,j,*[int((abs(step[k])>.05).sum()) for k in ['whole','joint','require','shifted']],round(time.monotonic()-t,2),flush=True)
    table(d/'move.csv',stats);files['move.csv']=io.sha(d/'move.csv')
    bank=base(n);X,F0=original(bank['x_pair_mix'])
    def core(delta=None):
        return [blocks(v,z0 if delta is None else z0.astype(float)+.001*w[delta].astype(float),g0) for v,g0,z0,w in zip(V,G,z,off)]
    ctrl,f=merge(core());nx=len(ctrl);nf=len(f)
    assert np.array_equal(ctrl,X[:nx]) and np.array_equal(f,F0[:nf]) and F0[nf:].min()>=nx
    tail=(X[nx:],F0[nf:]-nx)
    for k in ARMS:
        u,faces=merge(core(k));assert np.array_equal(f,faces)
        assert np.isfinite(u).all() and np.linalg.norm(u-ctrl,axis=1).max()<.009
        bank[k]=write_mesh(d/(k+'.ply'),[(u,f),tail])
        assert bank[k]['faces']==len(F0) and bank[k]['vertices']==len(X)
        io.put(d/'progress.json',bank)
        print('EXPORT',n,k,nx,round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=io.sha(src/'sealed.json'),parent=h,files=files,bank=bank,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(ARMS),round(time.monotonic()-t,1),flush=True)
def seal(out):
    r=folder('R18');dst=r/('6F'+out)/'frozen.json';assert not dst.exists()
    records={}
    for n in NS:
        name=f'scan{n}';d=r/out/name;q=io.read(d/'sealed.json');b=q['bank']
        assert q['scan']==n and all(b[k]==v for k,v in base(n).items())
        for f,h in q['files'].items():io.verified(d/f,h)
        for item in b.values():io.verified(scoped(item['path']),item['sha'])
        records[name]=b
        ctl=r/'controls'/name/'registered.json';old=io.read(folder('R6')/'controls'/name/'registered.json')
        if not ctl.exists():io.put(ctl,old)
        assert io.read(ctl)==old
    io.put(dst,records);print('SEALED',out,io.sha(dst),list(records[name]),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS)
    p.add_argument('--out',default='18C2');p.add_argument('--source',default='18C1R');p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:seal(a.out)
    else:
        for n in a.scan:run(n,a.out,a.source)

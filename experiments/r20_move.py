"""Round 20B. Common-support triple response ablations at fixed connectivity."""
from .r18_transport import *
ARMS='first second common all other sham revert joint indirect broad slope pooled reverse flat one'.split()
def triplet(src,tag,j,r=4,t=0):
    name=f'r{r}_t{t}_{j}.npz'
    with np.load(io.verified(src/name,tag['files'][name])) as q:
        return torch.as_tensor(q['scores'],device='cuda')
def choose(j,src,tag,record,rec):
    name=f'cam{j}.npz'
    with np.load(io.verified(record/name,rec['files'][name])) as v:
        out={k:torch.as_tensor(v[k],device='cuda') for k in ['flat','one']}
    z=triplet(src,tag,j);both=z[:2].mean(0);triple=z.mean(0);sham=z[2].roll(-37,2)
    wrong=torch.where((sham>-1.5)&(both>-1.5),(both*2+sham)/3,both)
    for k,v in zip(['first','second','common','all','other','sham'],[z[0],z[1],both,triple,z[2],wrong]):
        out[k]=pick(v)
    for k,prev in [('revert','common'),('joint','all'),('indirect','other')]:
        out[k]=torch.where(both[48]>-1.5,out[prev],out['flat'])
    broad=triplet(src,tag,j,8,0).mean(0);slope=triplet(src,tag,j,4,1).mean(0)
    pooled=mean(torch.stack([triple,broad,slope,triplet(src,tag,j,8,1).mean(0)]))
    for k,w in [('broad',broad),('slope',slope),('pooled',pooled)]:
        out[k]=torch.where(w[48]>-1.5,pick(w),out['flat'])
    out['reverse']=-out['joint']
    assert set(ARMS)==set(out)
    return {k:v.clamp(-3.,3.).cpu().numpy() for k,v in out.items()}
@torch.no_grad()
def run(n,out,source):
    t=time.monotonic();root=folder('R20');d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src=root/source/d.name;tag=io.read(src/'sealed.json')
    M,_,_,h=origin(n);assert tag['source']==h
    record=folder('R18')/'18C2'/d.name;rec=io.read(record/'sealed.json')
    V=[];G=[];z=[];off=[];stats=[];files={}
    for j in IDS:
        v=readmap(n,j);V.append(v);G.append(grid_mesh(v,v['direct']))
        b0=folder('R11')/'11C2'/d.name;g=io.read(b0/'sealed.json')
        with np.load(io.verified(b0/f'v{j}.npz',g['files'][f'v{j}.npz'])) as a:z.append(a['pair_mix'])
        step=choose(j,src,tag,record,rec);off.append(step)
        name=f'cam{j}.npz';io.npz_atomic(d/name,**step);files[name]=io.sha(d/name)
        for k,v0 in step.items():
            mask=abs(v0)>.05
            stats.append(dict(scan=n,arm=k,cam=j,moved=int(mask.sum()),positive=int((v0>.05).sum()),
                 neg=int((v0<-.05).sum()),depth=float(abs(v0).mean()),signed=float(v0.mean()),clip=int((abs(v0)>=2.999).sum())))
        print('MOVE',n,j,*[int((abs(step[k])>.05).sum()) for k in ['common','all','joint','other']],round(time.monotonic()-t,2),flush=True)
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
        if k in ['flat','one']:
            bank[k]=rec['bank'][k];Z,G0=original(bank[k])
            assert np.array_equal(u,Z[:nx]) and np.array_equal(G0,F0) and np.array_equal(Z[nx:],tail[0])
        else:bank[k]=write_mesh(d/(k+'.ply'),[(u,f),tail])
        assert bank[k]['faces']==len(F0) and bank[k]['vertices']==len(X)
        io.put(d/'progress.json',bank)
        print('EXPORT',n,k,nx,round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,source=io.sha(src/'sealed.json'),parent=h,history=io.sha(record/'sealed.json'),files=files,bank=bank,code=io.sha(Path(__file__)),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(ARMS),round(time.monotonic()-t,1),flush=True)
def seal(out):
    r=folder('R20');dst=r/('6F'+out)/'frozen.json';assert not dst.exists()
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
    p.add_argument('--out',default='20B');p.add_argument('--source',default='20A');p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:seal(a.out)
    else:
        for n in a.scan:run(n,a.out,a.source)

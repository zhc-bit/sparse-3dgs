"""24B6. Frozen paths for chart reconstruction and independent full DTU scoring."""
from .r24_eval import *
from .r7_mesh import grid_mesh,write_mesh
METHODS=('matched','response','direct','nullstep','simple','real4','wrong4')
def export(n,out,src):
    t=time.monotonic();precision();torch.set_num_threads(2);d=outdir(n,out)
    signs,q,h=endpoint(n,src);w,z=scene(n);bank={}
    for v in (-1,*TARGETS):
        p=valid24(n,src,'shared.npz' if v<0 else f'states{v}.npz')
        with np.load(p) as x:
            for key in (('std',) if v<0 else METHODS):
                Z=x[key];assert digest(build(w,T(Z)))==signs[v,key]['state']
                name='std' if v<0 else f'{key}{v}'
                blocks=[grid_mesh(dict(K=K,w2c=E),D) for K,E,D in zip(w['K'],w['E'],Z)]
                bank[name]=write_mesh(d/(name+'.ply'),blocks)
                if v<0:assert bank[name]['sha']==io.read(folder('R23')/'23A2M'/f'scan{n}'/'sealed.json')['bank']['half']['sha']
                print('MESH',n,name,bank[name]['faces'],round(time.monotonic()-t,2),flush=True)
        io.put(d/'progress.json',dict(scan=n,source=h,cam=v,bank=bank))
    io.put(d/'sealed.json',dict(scan=n,bank=bank,source=h,stage=src,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(bank),flush=True)

def seal(out):
    root=folder('R24');dst=root/('6F'+out)/'frozen.json'
    assert not dst.exists();pool={}
    for n in NS:
        k=f'scan{n}';d=root/out/k;q=io.read(d/'sealed.json')
        assert q['scan']==n and q['source']==io.sha(root/q['stage']/k/'sealed.json')
        bank=q['bank']
        for x in bank.values():io.verified(scoped(x['path']),x['sha'])
        if pool:assert set(bank)==set(next(iter(pool.values())))
        pool[k]=bank
        dst0=root/'controls'/k/'registered.json'
        old=io.read(folder('R6')/'controls'/k/'registered.json')
        if not dst0.exists():io.put(dst0,old)
        assert old==io.read(dst0)
    io.put(dst,pool)
    print('SEALED',out,io.sha(dst),list(bank),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',default='24B3');p.add_argument('--out',default='24B6')
    p.add_argument('--scan',nargs='+',type=int,choices=NS);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:seal(a.out)
    else:
        lock24(a.src)
        for n in a.scan:export(n,a.out,a.src)


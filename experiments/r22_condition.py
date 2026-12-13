"""Camera-coordinate, input-order and inference-budget ablations. No held-out data."""
from .r22_surfel import *
def views(n):
    base=charts(n,'full')
    pool=tuple(map(int,base['ids']));assert list(pool)==list(IDS)
    orders=list(permutations(pool));p=folder('R22')/'22A2'/f'scan{n}'
    meta=io.read(p/'sealed.json');assert meta['scan']==n
    def read(o,j,cond='common'):
        f=cond+'_'+'_'.join(map(str,o))+f'_a{j}.npz'
        with np.load(io.verified(p/f,meta['files'][f])) as v:
            np.testing.assert_array_equal(v['views'],pool)
            np.testing.assert_allclose(v['K'],base['K']);np.testing.assert_allclose(v['E'],base['E'])
            return v['depth'],v['confidence']
    A,C=map(np.stack,zip(*(read(pool,j) for j in pool)))
    N,D=map(np.stack,zip(*(read(o,o[0],'native') for o in orders)))
    M=np.stack([read(o,o[0])[0] for o in orders])
    L=np.stack([read(o,pool[0])[0] for o in orders[:3]])
    assert np.all(np.isfinite(A)&(A>0)) and np.all(np.isfinite(N)&(N>0))
    Z={'std':base['Z']['std']}
    for i,j in enumerate(pool):
        assert orders[2*i][0]==j
        Z['fix'+str(j)]=A[i]
        Z['nat'+str(j)]=N[i*2]
    Z.update(n3=np.median(N[::2],0),c3=np.median(A,0),c3mean=A.mean(0),
        c3conf=np.take_along_axis(A,C.argmax(0,keepdims=True),0)[0],tail3=np.median(L,0),
        sweep3=np.median(M[::2],0),n6=np.median(N,0),c6=np.median(M,0),c18=base['Z']['common'])
    np.testing.assert_array_equal(Z['n6'],base['Z']['med'])
    return dict(base,Z=Z),A,C,N,D
def freeze(n,out,w,extra,extras=None):
    t=time.monotonic();root=folder('R22');d=root/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    files={'full.npz':encode(d,'full',w)};states={}
    if extras:
        for name,arrays in extras.items():
            io.npz_atomic(d/name,**arrays);files[name]=io.sha(d/name)
    rgb=T(w['rgb'])/255.;K=w['K'];E=w['E'];ids=w['ids']
    rc=[calibration(k,e,*w['rgb'].shape[1:3]) for k,e in zip(K,E)]
    rows=[]
    for k,z in w['Z'].items():
        G=fuse([form(z[i],K[i],E[i],rgb[i])[0] for i in range(len(K))])
        states['full_'+k]=dict(state=digest(G),N=len(G[0]),z=k,foot=.66,flat=False)
        for j,v in enumerate(ids):
            rows.append(dict(scan=n,arm=k,view=int(v),**stats(render(rc[j],*G),rgb[j],T(z[j]))))
        table(d/'source.csv',rows)
        print('FREEZE',n,k,round(np.mean([a['psnr'] for a in rows[-3:]]),4),round(time.monotonic()-t,2),flush=True)
    files['source.csv']=io.sha(d/'source.csv')
    deps={a:io.sha(root/a/f'scan{n}'/'sealed.json') for a in ('22B1','22A2')}
    io.put(d/'sealed.json',dict(scan=n,files=files,states=states,prior=deps,details=extra,code=io.sha(Path(__file__)),
        surfel=io.sha(Path(__file__).with_name('r22_surfel.py')),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(states),len(rows),flush=True)
@torch.no_grad()
def run(n,out):
    w,A,C,N,D=views(n)
    costs={k:1 for k in w['Z']}
    costs.update(n3=3,c3=3,c3mean=3,c3conf=3,tail3=3,sweep3=3,n6=6,c6=6,c18=18)
    freeze(n,out,w,dict(cost=costs))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22B3');b=a.parse_args()
    for n in b.scan:run(n,b.out)

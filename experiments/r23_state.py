"""23: Common Gaussian and mesh endpoints, enforces full-precision projection."""
from .r23_sweep import *
from .r22_surfel import render,form,fuse,digest,encode,stats,calibration
def charts23(n,key,source):
    d,q,h=bundle23(n,source)
    with np.load(io.verified(d/(key+'.npz'),q['files'][key+'.npz'])) as v:
        return dict(ids=v['ids'],K=v['K'],E=v['E'],rgb=v['rgb'],Z={k[2:]:v[k] for k in v if k.startswith('z_')})
def output(n,out):
    assert out.isalnum()
    d=folder('R23')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def precision(full=True):
    torch.set_float32_matmul_precision('highest' if full else 'high')
    torch.backends.cuda.matmul.allow_tf32=not full
    assert torch.backends.cuda.matmul.allow_tf32!=full
@torch.no_grad()
def seal23(n,d,w,zc,context,extras=(),with_color=None):
    precision()
    from .r22_binding import reconstruct
    st=time.monotonic()
    assert 'std' in zc and len(zc)==len(set(zc))
    S={};files={f:io.sha(d/f) for f in extras}
    w=dict(w,Z={k:np.ascontiguousarray(z,dtype=np.float32) for k,z in zc.items()})
    files['full.npz']=encode(d,'full',w)
    rgb=T(w['rgb'])/255.;K=w['K'];E=w['E'];ids=w['ids'];assert list(ids)==list(IDS)
    Z=T(w['Z']['std']);rs=[calibration(k,e,H,W) for k,e in zip(K,E)]
    rows=[];cache={}
    for name,z in w['Z'].items():
        assert np.isfinite(z).all() and np.min(z)>.01 and z.shape==(3,H,W),name
        rule=dict(z=name,flat=False,foot=.66)
        if with_color and name in with_color:
            p=d/(name+'.npz');C=with_color[name]
            assert C.shape==tuple(rgb.shape) and np.isfinite(C).all() and C.min()>=0 and C.max()<=1
            io.npz_atomic(p,rgb=C.astype('f'));files[p.name]=io.sha(p)
            rule.update(mode='refresh',binding='std',hascolor=True,sha=files[p.name])
        G=reconstruct(w,rule,d,cache)
        S['full_'+name]=dict(rule,state=digest(G),N=len(G[0]))
        assert len(G[0])==3*H*W
        for j,v in enumerate(ids):
            a=stats(render(rs[j],*G),rgb[j],Z[j])
            rows.append(dict(scan=n,arm=name,view=int(v),**a))
        table(d/'source.csv',rows);io.put(d/'progress.json',S)
        print('STATE',n,name,round(np.mean([u['psnr'] for u in rows[-3:]]),5),round(time.monotonic()-st,2),flush=True)
        del G
    files['source.csv']=io.sha(d/'source.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,states=S,context=context,code=io.sha(Path(__file__)),
            surfel=io.sha(Path(__file__).with_name('r22_surfel.py')),precision=torch.get_float32_matmul_precision(),
            seconds=time.monotonic()-st))
    print('DONE',n,len(zc),flush=True)

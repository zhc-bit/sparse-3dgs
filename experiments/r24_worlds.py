"""24A1. Matched virtual exposures from the original three views only.
No path to the additional camera pool or to a label is opened in this module.
"""
from .r23_route import *
from .r23_pool import geometry
from .r23_attributes import opacity
from . import real_anchor_surface as io
EXTRA=('interior','appearance')
CONDITIONS=(*WORLDS,*EXTRA)
def outdir(n,name):
    assert name.isalnum()
    d=folder('R24')/name/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b24(n,stage):return bundle23(n,stage,'R24')
def valid24(n,stage,f):
    d,q,h=b24(n,stage)
    return io.verified(d/f,q['files'][f])
def lock24(stage):
    hashes={}
    for n in NS:
        d,q,h=b24(n,stage)
        for f,g in q['files'].items():io.verified(d/f,g)
        hashes[str(n)]=h
    return hashes
def bytes_rgb(o):
    return torch.round(o['rgb'].clamp(0,1)*255.).byte().contiguous()
def test_worlds(n):
    w,Z,K,E,a,z0,G,s,q,h=initial(n,'23A2')
    z,rec=surfaces(n,Z,z0,T(w['Z']['c3']),s,q)
    g={k:build(w,x) for k,x in z.items()}
    assert {k:digest(v) for k,v in g.items()}==bundle23(n,'23C1')[1]['states']
    # Mixed geometry at a smaller displacement never used as a basis for fitting a reader.
    z['interior']=.25*z['first']+.375*z['alternative']+.375*z0
    g['interior']=build(w,z['interior'])
    # Identical centers, rotations, colors and scales with changed opacity only.
    z['appearance']=z0;g['appearance']=opacity(G)
    assert all(torch.equal(u,v) for u,v in zip(g['appearance'][:4],G[:4]))
    return w,z,g,h
@torch.no_grad()
def run(n,out):
    st=time.monotonic();torch.set_num_threads(2);precision()
    d=outdir(n,out);w,z,G,h=test_worlds(n)
    files={};views=geometry(n);table(d/'poses.csv',views)
    g={k:digest(x) for k,x in G.items()}
    io.npz_atomic(d/'worlds.npz',K=w['K'],E=w['E'],ids=w['ids'],rgb=w['rgb'],**{k:v.cpu().numpy() for k,v in z.items()})
    records=[]
    for j,v in enumerate(TARGETS):
        K,E=calib(n,v);cam=calibration(K,E,H,W)
        params=dict(K=K,E=E,cam=np.array(v))
        out0=render(cam,*G['unchanged']);rgb0=bytes_rgb(out0)
        for k in CONDITIONS:
            y=render(cam,*G[k]);rgb=bytes_rgb(y)
            if k=='unchanged':assert torch.equal(rgb,rgb0)
            vis=(y['alpha']>=.5)&(y['depth']>.01)
            both=vis&(out0['alpha']>=.5)&(out0['depth']>.01)
            assert bool(torch.isfinite(rgb).all()) and int(both.sum())>10000
            for label,r in [('rgb',rgb),('alpha',y['alpha']),('depth',y['depth'])]:
                params[k+'_'+label]=r.cpu().numpy()
            change=(rgb.float()-rgb0.float()).abs().mean(-1)/255.
            dz=(y['depth']-out0['depth']).abs()*1000.
            records.append(dict(scan=n,cam=v,pair=j//2,world=k,valid=int(vis.sum()),both=int(both.sum()),mae=float(change.mean()),
                at5=int(((dz>5)&both).sum()),color=float(change[both].mean()),rgb=checksum(rgb),state=g[k]))
        f=f'query{v}.npz';io.npz_atomic(d/f,**params)
        files[f]=io.sha(d/f);table(d/'renders.csv',records)
        io.put(d/'progress.json',dict(base=h,files=files,states=g))
        print('QUERY',n,v,records[-5]['valid'],records[-3]['at5'],round(time.monotonic()-st,2),flush=True)
    for f in ('poses.csv','renders.csv','worlds.npz'):files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),prior=h,states=g,
        targets=list(TARGETS),seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(records),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='24A1')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.out)

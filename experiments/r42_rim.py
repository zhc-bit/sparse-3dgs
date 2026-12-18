"""Read-only controlled aperture ablation. Remove a fixed set of Gaussian IDs at draw time.
Each random comparison removes equal counts per source. Never feeds data back to fitting.
"""
import numpy as np, cv2, torch, argparse,sys
from pathlib import Path
from .r42_views import DEV,folder,io,table,scoped,precise,T,arr,target,ready,bank34,msha,Zones,ZONES,model,depths

def verify(n):
    mask=model.src(n,'Masked')
    with np.load(io.verified(mask/'source.npz',io.read(mask/'complete.json')['files']['source.npz'])) as z:
        keep=z['valid'].copy()
    assert keep.shape==(3,504,672) and keep.sum()==io.read(mask/'complete.json')['field']['count']
    main=model.load(n,'Native');key,obj,h,count=main
    assert count==keep.size
    d=model.src(n,key);r=io.read(d/'complete.json')
    with np.load(io.verified(d/'median.npz',r['files']['median.npz'])) as z:
        K,E=z['K'],z['E']
    xyz=arr(obj['xyz']).reshape(*keep.shape,3).astype('f8')
    y,x=np.indices(keep.shape[1:]);xy=np.stack([x,y],-1);errors=[]
    for points,k,e in zip(xyz,K,E):
        q=(points@e[:3,:3].T+e[:3,3])@k.T
        assert q[:,:,2].min()>.01
        errors.append(float(np.abs(q[:,:,:2]/q[:,:,2:]-xy).max()))
    assert max(errors)<.05,errors
    arms={key:main,'Masked':model.load(n,'Masked')}
    for seed in [None,23,41,601]:
        if seed:
            rng=np.random.default_rng(seed)
            use=np.stack([rng.permutation(a.flatten()).reshape(a.shape) for a in keep])
        else:use=keep
        arm='Rand'+str(seed) if seed else 'Inner'
        tag=T(use.flatten(),torch.bool)
        subset={k0:v[tag].contiguous() for k0,v in obj.items()}
        assert np.array_equal(use.sum((1,2)),keep.sum((1,2)))
        assert len(subset['xyz'])==int(keep.sum())
        arms[arm]=arm,subset,msha(tag),len(subset['xyz'])
    return arms,T(keep.flatten(),torch.bool),errors

@torch.no_grad()
def run(n):
    precise()
    d=folder('W')/f'results/42D/rim/scan{n}';d.mkdir(parents=True,exist_ok=True)
    arms,keep,projection=verify(n)
    root=target(DEV);assert ready(DEV)==io.read(root/'eligibility.json')
    bank,proof,_,hh=bank34(n,DEV,root)
    assert len(bank)==25
    geo=Zones(n)
    request=dict(code=io.sha(Path(__file__)),scan=n,sources=geo.hashes,proof=hh,
                 identity={key:v[2] for key,v in arms.items()},projection=projection)
    if (d/'verified.json').exists():
        q=io.read(d/'verified.json');assert q['request']==request
        for name,h in q['files'].items():io.verified(d/name,h)
        return
    io.put(d/'request.json',request)
    rows=[];fps=[]
    for v,k,e,im,y,sets in bank:
        valid=sets['fg'][0]&(y>0);truth=y[valid].double();rgb=im[valid]
        labels=geo.camera(k,e,y.double(),valid)%8
        zones=dict(omega=labels>=0,common=labels>=4,**{a:labels==j for j,a in enumerate(ZONES)})
        ref=None
        for key,p in arms.items():
            o=model.image(p,k,e)
            fp={field:msha(o[field]) for field in ('id','rgb','alpha','z')}
            fps.append(dict(scan=n,camera=v,arm=key,**fp))
            if key in ('Native','Masked'):
                rec=io.read(folder('W')/f'results/views42/scan{n}/{key}/v{v:02d}/verified.json')
                assert fp==rec['sha']
            idx=o['id'][valid];hit=idx>=0
            z=depths(o['z'][valid]);err=(z-truth).abs();bad=err>20
            if ref is None:
                assert key=='Native'
                ref=bad;owner=hit&~keep[idx.clamp_min(0).long()]
            sse=(o['rgb'][valid].clamp(0.,1.)-rgb).square().mean(1).double()
            values=dict(L200=err.clamp_max(200),miss=~hit,damage=bad&~ref,repair=ref&~bad,
                        rim=owner,damage_rim=bad&~ref&owner,sse=sse)
            for zone,m in zones.items():
                c=int(m.sum());total=len(m)
                row=dict(scan=n,camera=v,arm=key,zone=zone,n=c,omega=total)
                row.update({f:float(a[m].sum()) for f,a in values.items()})
                rows.append(row)
        if len(fps)%30==0:print('APERTURE',n,len(fps),flush=True)
    table(d/'raw.csv',rows);table(d/'hash.csv',fps)
    rates=[]
    for key in arms:
        for zone in zones:
            data=[a for a in rows if a['arm']==key and a['zone']==zone]
            assert len(data)==25
            r=dict(scan=n,arm=key,zone=zone)
            r.update({q:float(np.mean([a[q]/a['omega'] for a in data])) for q in ['n']+list(values)})
            rates.append(r)
            if zone=='omega':print('RIM42',n,key,*(round(r[f],7) for f in values),flush=True)
        a=rates[-len(zones)];others=rates[-len(ZONES):]
        for f in ['n']+list(values):assert abs(a[f]-sum(z[f] for z in others))<1.e-8
    table(d/'summary.csv',rates)
    io.put(d/'verified.json',dict(request=request,files={k0:io.sha(d/k0) for k0 in ['raw.csv','hash.csv','summary.csv']}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,choices=DEV,required=True,nargs='+')
    a=p.parse_args();assert __debug__;torch.set_num_threads(2);cv2.setNumThreads(1)
    for n in a.scan:run(n)

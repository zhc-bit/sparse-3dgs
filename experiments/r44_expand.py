"""G9-D. Held camera calibration only. Assess equal-location depth after a separate lock."""
from . import r44_route as D
from .r44_route import U,T,A,G,B,R,L,rk,rec,np,sh,torch,Path,gc,argparse,DEV
from scipy.ndimage import distance_transform_edt
ORDER=(1.5,2.,4.)
LOCK='80adda66dc02e224d98e5f1085e846394933c664f9cc615c6cb41c8fead25282'
def area(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-rim'/t)
def frozen():
    d=D.base('route1')/'sealed'
    rec.match(d/'verified.json',LOCK);q=rec.verify(d)['request']
    assert q['tag']=='route1' and tuple(q['cameras'])==D.IDS
    for k,h in q['code'].items():rec.match(Path(__file__).parent/k,h)
    return {(int(x['scan']),int(x['camera'])):x for x in A.table(d/'readout.csv')}
def expand(v,obj,mul,dev,empty):
    q=dict(obj,scale=obj['scale']*mul)
    f=R.render(q,v)
    take=(f['alpha']>0)&empty
    z=f['z'].clone();low=take&(f['id']<0)
    fail=0
    if low.any():
        cam,g=R.forward(q,v)
        sub=dict(f,id=torch.where(low,-1,0))
        match,mz,_,s,_,_=G.condition(v,dev,cam,g,sub)
        fail=s['fail'];z[match]=mz[match]
    rgb=(f['rgb'][empty]/f['alpha'][empty].clamp_min(1.e-8)[:,None]).clamp(0.,1.)
    assert torch.isfinite(z).all() and torch.isfinite(rgb).all()
    return f['alpha'][empty],z[empty],rgb,fail
def supports(v,obs,idx,d):
    valid=d>.01
    num=torch.zeros_like(d,dtype=torch.uint8);free=num.clone()
    p=idx[valid];pts=G.unproject(v,torch.div(p,v.width,rounding_mode='floor'),p%v.width,d[valid])
    s,f,_=G.support(pts,obs.K,obs.E,obs.Z)
    num[valid]=s.byte();free[valid]=f.byte()
    return num,free
def nearest(empty,z,rgb):
    mask=sh.numpy((z<=0.))
    assert (~mask).any()
    y,x=distance_transform_edt(mask,return_indices=True,return_distances=False)
    idx=(y*mask.shape[1]+x)[sh.numpy(empty)]
    idx=torch.as_tensor(idx,device=z.device,dtype=torch.long)
    assert (z.flatten()[idx]>0).all()
    return idx
def view(n,i,env,obs,dev,cert):
    meta,(k,m,alt,miss,black,route)=D.flow(n,i,env)
    assert {a:str(b) for a,b in meta.items()}==cert[n,i]
    v=env[-1][i];obj=env[3].X.obj
    empty=miss&(k['alpha']<=0.)
    idx=torch.where(empty.view(-1))[0]
    z=torch.where(route['R']>0,alt['z'],k['z'])
    rgb=torch.where((route['R']>0)[...,None],alt['rgb'],k['rgb']).clamp(0.,1.)
    assert (rgb[empty]==0.).all() and torch.equal(z>0.,~empty)
    nn=nearest(empty,z,rgb)
    a0=k['alpha'][empty].clone();stage=torch.zeros_like(a0,dtype=torch.uint8)
    mf=a0.clone();cf=rgb[empty].clone();fail=0
    for j,mul in enumerate(ORDER,1):
        alpha,depth,c,e=expand(v,obj,mul,dev,empty)
        act=(alpha>0.)&(stage==0)
        stage[act]=j;a0[act]=alpha[act];mf[act]=depth[act];cf[act]=c[act];fail+=e
    b=(route['B'][empty]>0)
    has=(stage>0)|b|(alpha>0.)
    j=idx[has];know=nn[has]
    votes,free=supports(v,obs,j,mf[has])
    out=dict(px=j.int(),nn=know.int(),zN=z.reshape(-1)[know],cN=rgb.reshape(-1,3)[know],
         zF=mf[has],cF=cf[has],stage=stage[has],opacity=a0[has],support=votes,free=free,
         zL=depth[has],cL=c[has],alphaL=alpha[has],new=b[has],zB=m['z'].reshape(-1)[j],cB=m['rgb'].reshape(-1,3)[j].clamp(0.,1.))
    assert torch.equal(out['new'],out['zB']>0.) and torch.equal(stage>0,a0>0.)
    assert torch.all((out['zF']<=.01)|(out['stage']>0))
    q=dict(scan=n,camera=i,empty=len(idx),expanded=int((stage>0).sum()),usable=int((mf>.01).sum()),
        large=int((alpha>0.).sum()),exact=int(b.sum()),tested=len(j),fail=fail,
        one=int(((votes>0)&(free==0)).sum()),two=int(((votes>1)&(free==0)).sum()))
    return {k:sh.numpy(x) for k,x in out.items()},q
@torch.no_grad()
def run(t):
    cert=frozen();pins={}
    for n in DEV:
        d=area(t)/f'scan{n}';st=R.now();torch.cuda.reset_peak_memory_stats()
        req=dict(tag=t,lock=LOCK,scan=n,levels=list(ORDER),**R.meta(__file__,G.__file__,D.__file__))
        if not (d/'verified.json').exists():
            state=D.init(n,'route1')
            obs=G.source(n,'dev')
            assert all(torch.equal(state[3].X.obj[k],v) for k,v in obs.obj.items())
            dev=G.O.Device(area(t)/'cuda'/f'scan{n}',G.KERNEL,('collect','confidence'))
            rec.put(d/'request.json',req);files=[d/'request.json'];rows=[]
            for i in D.IDS:
                a,r=view(n,i,state,obs,dev,cert);f=d/f'v{i:02d}.npz'
                rk.pack(f,**a);files.append(f);r['content']=L.digest(a)
                assert r['content']==L.digest(rk.arr(f));rows.append(r)
                if len(rows)%7==0:print('RIM_D',n,len(rows),sum(x['expanded'] for x in rows),flush=True)
            rec.table(d/'summary.csv',rows);files.append(d/'summary.csv')
            rec.seal(d,req,files,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated(),ptx=dev.sha)
            del state,dev,obs;gc.collect();torch.cuda.empty_cache()
        rec.verify(d,req);pins[str(n)]=rec.sha(d/'verified.json')
    d=area(t)/'sealed';req=dict(tag=t,lock=LOCK,pins=pins,**R.meta(__file__,G.__file__,D.__file__))
    rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json']);rec.verify(d)
    print('RIM_D_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag')
    a=p.parse_args();assert __debug__;R.setup();R.renderer.check_id();run(a.tag)

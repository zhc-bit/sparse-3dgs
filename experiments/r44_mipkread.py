"""43G6-M. Independent fixed-camera evaluation and coefficient audit of locked compact fields."""
from . import r44_mipkernel as T,r44_mipscore as B,r44_mipaxisread as U
from .r44_mipkernel import A,SC,K,rec,N,torch,sh,np,math,Path,Q,S0,C,Z,argparse
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import ExitStack
import statistics as st
def audit(geo,par,ref):
    # Compute a double-precision envelope on the unit sphere. This is independent
    # of the implementation errors of CUDA normalization and the raster sum.
    x=geo['xyz'];dc,bank,ind,src=par
    code=ind.long()>>24
    assert (code>=0).all() and (code<(1<<N)).all()
    offsets=ind.long()&0xffffff
    centers=src.double();groups=Z.groups(N)
    records=[];bench=[]
    for sl in Z.blocks(len(x)):
        pos=x[sl].double()
        d=torch.nn.functional.normalize(centers[None]-pos[:,None],dim=2)
        y=Z.design(d)
        b=y.new_zeros((len(pos),15,3))
        for k,ids in groups.items():
            if k in (0,255):continue
            sel=code[sl]==k
            idx=offsets[sl][sel,None]+torch.arange(len(ids)-1,device=x.device)[None]
            b[sel]=Z.basis(y[sel],ids)@bank[idx].double()
        before=ref['coeff'][sl].double()
        origin=ref['origin'][sl].double()
        true=ref['color'][sl].double()-(origin[:,:,None]*before).sum(1)
        off=(dc[sl].double()-true).abs()
        gap=b-before
        total=off+sum(torch.linalg.vector_norm(gap[:,i:j],dim=1) for i,j in ((0,3),(3,8),(8,15)))
        assert torch.isfinite(total).all()
        records.append(total.amax(1));bench.append(torch.stack([off.amax(),Z.bound(gap).amax()]))
    u=torch.cat(records);c,a=map(float,torch.stack(bench).amax(0))
    return dict(envelope=float(u.max()),avg=float(u.mean()),over=int((u>1.e-5).sum()),
        offset=c,angular=a,p999=float(torch.quantile(u,.999)))
def read_model(t,h):
    d=A.location(t);rec.match(d/'verified.json',h)
    v=rec.verify(d);q=v['request']
    assert all(q[k]==x for k,x in T.preset(t).items())
    spec=rec.read(d/'field.json');assert spec['views']==N and spec['order']==3
    assert spec['geometry']==q['geometry'] and spec['count']==N*S0.PIXELS and spec['sizes']==v['stats']
    for k,h0 in spec['files'].items():rec.match(d/k,h0)
    with np.load(d/'geometry.npz',allow_pickle=False) as f:geo=sh.tensors(dict(f))
    assert set(geo)==set(sh.GEOMETRY) and sh.geo_digest(geo)==q['geometry']
    args=C.stream(d/'angles.bin',spec['count'],q['geometry'])
    assert v['stats']['literal']==0
    draw=C.runner(C.load(),geo['xyz'],args)
    return geo,args,v,draw
def direct(geo,draw,k,E,h,w):
    c=torch.tensor(-E[:3,3]@E[:3,:3],dtype=torch.float32,device='cuda').contiguous()
    with ExitStack() as u:
        for mod,name in [(Z,'decode'),(sh,'design'),(sh,'fold'),(sh,'read')]:
            u.enter_context(patch.object(mod,name,T.forbidden))
        rgb=draw(c)
        data=dict(geo,color=rgb,origin=rgb.new_empty((len(rgb),0)),coeff=rgb.new_empty((len(rgb),0,3)))
        return rgb,sh.rays(data,k,E,h,w)
def psnr(x,y):
    e=x.astype('f8')*255.-y
    return 10.*math.log10(y.size*255.**2/math.fsum(np.einsum('ijk,ijk->i',e,e)))
@torch.no_grad()
def run(t,h,name):
    T.setup();dst=B.folder(SC,name)
    q=dict(inputs=N,lock=h,code=rec.sha(Path(__file__)),tag=t,scene=SC,prior=K['old'],label=name,baseline=K['colors'])
    if (dst/'verified.json').exists():
        rec.verify(dst,q);print('MIP_KERN_SCORE',N,rec.sha(dst/'verified.json'));return
    geo,params,v,draw=read_model(t,h);r=v['request'];n=len(geo['xyz'])
    p=A.parents();assert all(p[k]==r[k] for k in ('source','parent','geometry','pin'))
    unit=p['source']['unit'];old=B.folder(SC,'full1');rec.match(old/'verified.json',K['old'])
    meta=rec.verify(old)['request'];assert meta['pin']==K['pin'] and meta['unit']==unit and meta['test']==K['test']
    assert meta['colors']==K['colors'] and meta['match']==K['match'] and meta['scene']==SC
    init=A.location('rgb1')/'L3';ref=rec.verify(init)['fit']
    assert ref['step']==24 and ref['degree']==3 and ref['geometry']==r['geometry']
    baseline=sh.tensors(sh.read(init/ref['file']))
    assert all(torch.equal(geo[f],baseline[f]) for f in sh.GEOMETRY)
    analytic=audit(geo,params,baseline)
    print('MIP_ENVELOPE',N,analytic,flush=True)
    traces=U.table(A.location(t)/'trace.csv');before=U.table(init/'trace.csv')
    assert [int(x['step']) for x in traces]==[int(x['step']) for x in before]==list(S0.STEPS)
    drift=max(abs(float(a['obj'])-float(b['obj'])) for a,b in zip(traces,before))
    prior={(int(x['idx']),x['method']):x for x in U.table(old/'per-view.csv')}
    d,test=B.testviews(SimpleNamespace(scene=SC,pin=K['pin']));rec.match(d/'verified.json',K['test'])
    rec.put(dst/'request.json',q);files=[dst/'request.json'];rows=[]
    for j,(cam,hw) in enumerate(zip(test['views'],test['sizes'])):
        gt=B.imgread(d/cam['name']);h0,w=hw
        assert gt.shape==(h0,w,3)==(1039,1559,3)
        k,E=B.camera(cam,w,h0);ee=Q.invert_unit(E,unit)
        idx=cam['idx'];f=prior[idx,'SH3'];truth=B.sha(gt)
        assert f['ref_sha']==truth and f['name']==cam['name'] and int(f['index'])==j
        old_rgb=np.load(old/'frames'/f'{j:02d}-SH3.npy',allow_pickle=False)
        a=psnr(old_rgb,gt);assert abs(a-float(f['psnr']))<1.e-10 and B.sha(old_rgb)==f['image_sha']
        base=sh.rays(baseline,k,ee,h0,w)
        assert B.sha(sh.numpy(base['rgb'].clamp(0,1)))==f['image_sha'] and B.sha(sh.numpy(base['alpha']))==f['alpha_sha']
        col,frame=direct(geo,draw,k,ee,h0,w)
        c=torch.as_tensor(-ee[:3,3]@ee[:3,:3],dtype=torch.float32,device='cuda')
        col0=sh.raw(baseline,torch.nn.functional.normalize(c[None]-geo['xyz'],dim=1))
        assert torch.isfinite(col).all() and torch.isfinite(frame['rgb']).all()
        assert torch.equal(base['z'],frame['z']) and torch.equal(base['alpha'],frame['alpha'])
        new=sh.numpy(frame['rgb'].clamp(0,1));value=psnr(new,gt);err=np.abs(new-old_rgb)
        row=dict(index=j,idx=idx,section=cam['part'],name=cam['name'],orig=a,direct=value,delta=value-a,
            max_abs=float(err.max()),mae=float(err.mean(dtype='f8')),changed8=int((B.u8(new)!=B.u8(old_rgb)).sum()),
            radiance=float((col0-col).abs().max()),ref=truth,old=B.sha(old_rgb),rgb=B.sha(new),
            alpha=f['alpha_sha'],depth=B.sha(sh.numpy(base['z'])),samples=gt.size,
            sse=float(np.square(new.astype('f8')-gt.astype('f8')/255.).sum()))
        assert abs(-10.*math.log10(row['sse']/row['samples'])-value)<1.e-10
        rows.append(row)
        # Keep compressed byte previews and a digest of the original floating frame.
        ok,png=B.cv2.imencode('.png',B.u8(new)[...,::-1]);assert ok
        fn=dst/f'view{j:02d}.png'
        with rec.produce(fn) as f0:f0.write(png.tobytes())
        assert np.array_equal(B.imgread(fn),B.u8(new));files.append(fn)
    assert len(rows)==10
    result=dict(n=n,angle=v['stats']['size'],total=v['length'],gpuangle=C.nbytes(params),
        dense=n*192,small=n*48,common=n*(48+192),time=v['seconds'],increment=v['iteration_extra'],peak=v['peak'],
        orig=st.mean(x['orig'] for x in rows),direct=st.mean(x['direct'] for x in rows),
        maxd=max(abs(x['delta']) for x in rows),rgb=max(x['max_abs'] for x in rows),
        changed8=sum(x['changed8'] for x in rows),radiance=max(x['radiance'] for x in rows),
        trace=drift,history=(init/ref['file']).stat().st_size,**analytic)
    result['passed']=bool(result['maxd']<1.e-4 and result['rgb']<=2.e-5)
    rec.table(dst/'per-view.csv',rows);files.append(dst/'per-view.csv')
    rec.seal(dst,q,files,result=result);rec.verify(dst,q);print('MIP_KERN_SCORE',N,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='compact2');p.add_argument('--lock',required=True)
    p.add_argument('--name',default='compact2');a=p.parse_args();assert __debug__;run(a.tag,a.lock,a.name)

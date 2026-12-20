"""Reconstruct the R43C appearance problem using only a sealed 46H geometry.
Do not use novel cameras or measured geometry here. No timing substitution.
"""
from . import r46_oncelock as D,r46_rebuilt as Old,r46_color as A
from .r46_color import G,R,C,sh,k,rec,np,torch,cv2,Path,gc,argparse,patch
import csv
def training(n,t,a):
    file=lambda p:D.artifact(n,'Native',a,p)
    cfg=rec.read(file('complete.json'))
    name,trip,s=k.read_inputs(file('triplet.json'))
    assert name==f'scan{n}' and s['aperture']=='rectified' and all(p.shape==(1200,1600,3) for p in trip[2])
    src,_,q,h=G.files(n,'Native')
    assert cfg['identity']['inputs']==q['identity']['inputs']
    cam=rec.match(src.parent/'sensor.npz',q['files']['sensor.npz'])
    with np.load(cam,allow_pickle=False) as data:rgb=data['rgb']
    assert rgb.dtype==np.uint8 and rgb.shape==(3,504,672,3) and k.rawsha(rgb)==cfg['inputs']['rgb']==q['inputs']['rgb']
    with np.load(file('median.npz'),allow_pickle=False) as y:w=dict(K=y['K'],E=y['E'],z=y['z'],rgb=rgb)
    assert np.array_equal(trip[1],w['E'])
    a0=sh.read(file('field.npz'));assert sh.geo_digest(a0)==a['geometry']
    obj=sh.tensors(a0)
    c0=C.T(rgb).reshape(-1,3)/255.
    base=(obj['xyz'],obj['quat'],obj['scale'],c0,obj['axis'][:,1:].contiguous())
    mat=C.mix.make(base,obj['reference'],obj['axis'].T.contiguous(),c0)
    with patch.object(C.eq,'gettrip',lambda i,b:trip):views=C.images(n,'Native',w)
    problem=C.light.prepare_light(views,mat,'both')
    assert all(torch.equal(x['d'],y['d']) for x,y in zip(problem[0][:3],problem[0][3:]))
    proof=dict(sensor=q['files']['sensor.npz'],rgb=cfg['inputs']['rgb'],geometry=a['geometry'],triplet=a['files']['triplet.json']['sha'],
        same_estimate=cfg['inputs']==q['inputs'],front={k:int(q['inputs'][k]==v) for k,v in cfg['inputs'].items()})
    return a0,obj,c0,problem,w,proof
@torch.no_grad()
def run(n,t,h):
    begin=R.now();torch.cuda.reset_peak_memory_stats()
    a=D.locked(t,h)[str(n)]['Native'];d=D.root(t,'refit')/f'scan{n}'
    raw,obj,c0,S,w,pin=training(n,t,a)
    req=dict(scan=n,seal=h,base=a,train=pin,**A.spec(__file__,D.__file__,Old.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json'];counts=[];fit=[];source=[];diff=[]
    for key in ('SH3','SH1'):
        current={}
        def collect(step,photo,chosen,row,pairs,design):
            assert step==24 and sh.degree(photo)==int(key[-1])
            current.update(photo)
        data,s,diag=C.opt.run(key,S,c0,C.op,collect,C.light.prepare_preconditioner,steps=(24,))
        assert data[-1]['recovery_error']<5.e-4
        field=dict(obj,**current)
        if key=='SH3':
            for k0 in sh.COLOR:
                counts.append(dict(scan=n,array=k0,**Old.metric(raw[k0],sh.numpy(current[k0]))))
            for j,(ka,e) in enumerate(zip(w['K'],w['E'])):
                z=sh.rays(field,ka,e,504,672);z0=sh.rays(obj,ka,e,504,672)
                assert torch.equal(z['z'],z0['z']) and torch.equal(z['alpha'],z0['alpha'])
                diff.append(dict(scan=n,camera=j,**Old.metric(sh.numpy(z0['rgb']),sh.numpy(z['rgb']))))
        f=d/(key+'.npz')
        with rec.produce(f) as fd:meta=sh.encode(fd,field,True,a['geometry'])
        new=sh.read(f,raw);assert all(np.array_equal(new[k0],sh.numpy(x)) for k0,x in field.items())
        assert meta['count']==1016064
        if key=='SH3' and all(x['different']==0 for x in counts):
            # The prediction is already present in the locked parent. Keep a digest
            # rather than a second identical set of float payloads.
            rec.put(d/'SH3-identical.json',dict(hash=rec.sha(f),parent=a['files']['field.npz']['sha']))
            assert rec.checked(f).parent==d and d==d.resolve() and f.name=='SH3.npz'
            f.unlink();f=d/'SH3-identical.json'
        files.append(f);fit+=data;source+=[dict(arm=key,**r) for r in s]
        del new,field,current
    for key,tab in [('coeff',counts),('trace',fit),('source',source),('pixels',diff)]:
        p=d/(key+'.csv');rec.table(p,tab);files.append(p)
    rec.seal(d,req,files,seconds=R.now()-begin,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('CROSS46',n,max(r['max'] for r in counts),max(r['max'] for r in diff),flush=True)
def seal(t,h,g):
    models=D.locked(t,h);assert len(models)==3
    pins={}
    for n in D.W.PART[g]:
        d=D.root(t,'refit')/f'scan{n}';r=rec.verify(d);q=r['request']
        assert q['base']==models[str(n)]['Native'] and q['seal']==h and q['scan']==n
        assert 'SH1.npz' in r['files'] and (('SH3.npz' in r['files'])!=('SH3-identical.json' in r['files']))
        pins[str(n)]=rec.sha(d/'verified.json')
    d=D.root(t,'refit')/('card'+g)
    q=dict(source=h,device=g,scans=pins,**A.spec(__file__,D.__file__))
    rec.put(d/'request.json',q);rec.seal(d,q,[d/'request.json']);rec.verify(d,q)
    print('CROSS_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','seal'])
    p.add_argument('--tag',required=True);p.add_argument('--card',required=True,choices=D.W.PART);p.add_argument('--seal',required=True)
    a=p.parse_args();assert __debug__
    if a.mode=='seal':seal(a.tag,a.seal,a.card)
    else:
        R.setup();cv2.setNumThreads(1)
        for n in D.W.PART[a.card]:run(n,a.tag,a.seal);gc.collect();torch.cuda.empty_cache()

"""46J. Two *separate* fixed-geometry comparisons.
H: feed H's first dense field's geometry to the kernel solve.
J: independently solve dense SH3 on J's first direct deployment's geometry.
No camera outside the input triplet, no 3D measurement, no test-image access.
"""
from . import r46_packlock as P,r46_oncelock as H,r46_bundle as J,r46_color as A
from .r46_color import G,R,C,sh,k,rec,np,torch,cv2,Path,gc,argparse,patch
from .r46_bundle import K,Z
from statistics import mean
import csv
ORIGINAL='NativeH2'
def models(n,t,h,g,which):
    D=H if which=='H' else P
    tag=ORIGINAL if which=='H' else t
    assert n in D.W.PART[g]
    return D.locked(tag,h)[str(n)]['Native'],tag,D
def training(n,t,a,D):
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
    if D is H:
        a0=sh.read(file('field.npz'))
    else:
        a0,_=J.arrays(file('field.json').parent,a['files']['field.json']['sha'])
    assert sh.geo_digest(a0)==a['geometry']
    obj=sh.tensors(a0)
    c0=C.T(rgb).reshape(-1,3)/255.
    base=(obj['xyz'],obj['quat'],obj['scale'],c0,obj['axis'][:,1:].contiguous())
    mat=C.mix.make(base,obj['reference'],obj['axis'].T.contiguous(),c0)
    with patch.object(C.eq,'gettrip',lambda i,b:trip):views=C.images(n,'Native',w)
    problem=C.light.prepare_light(views,mat,'both')
    assert all(torch.equal(x['d'],y['d']) for x,y in zip(problem[0][:3],problem[0][3:]))
    proof=dict(sensor=q['files']['sensor.npz'],rgb=cfg['inputs']['rgb'],geometry=a['geometry'],triplet=a['files']['triplet.json']['sha'],
        same_estimate=cfg['inputs']==q['inputs'],front={k:int(q['inputs'][k]==v) for k,v in cfg['inputs'].items()})
    return a0,obj,c0,problem,w,proof,trip[0]

def place(n,t,which):
    assert which in ('H','J') and n in P.SIX
    d=P.root(t,'refit')/which
    return (d/'op2' if which=='H' else d)/f'scan{n}'
def unpack(d,pin):
    a=J.fetched(d,pin)
    with (d/'angles.bin').open('rb') as f:
        q,stat,c=Z.decode(f,a.geo['xyz'],a.manifest['geometry'])
    assert stat==a.manifest['stat'] and torch.equal(c,a.params[-1])
    return a,dict(a.geo,**q)
def envelope(x,y):
    # The SH3 reference uses an explicit origin. Evaluate the intercept in FP64.
    e=[];m=[];b=[]
    for sl in K.slices(len(x['color'])):
        origin=y['origin'][sl].double();a=y['coeff'][sl].double()
        bias=y['color'][sl].double()-(origin[:,:,None]*a).sum(1)
        dc=(x['color'][sl].double()-bias).abs()
        residual=x['coeff'][sl].double()-a
        ang=sum(torch.linalg.vector_norm(residual[:,i:j],dim=1) for i,j in ((0,3),(3,8),(8,15)))
        e.append((dc+ang).amax(1));m.append(dc.amax(1));b.append(ang.amax(1))
    t=torch.cat(e);assert torch.isfinite(t).all() and t.numel()==1016064
    return dict(worst=float(t.max()),over=int((t>1.e-5).sum()),mean=float(t.mean()),
       p99=float(torch.quantile(t,.99)),dc=float(torch.cat(m).max()),angular=float(torch.cat(b).max()))
@torch.no_grad()
def run(n,t,h,g,which):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    a,tag,D=models(n,t,h,g,which)
    raw,obj,c0,S,w,pin,fullK=training(n,tag,a,D)
    d=place(n,t,which);files=[d/'request.json']
    req=dict(tag=t,device=g,base=a,arm=which,scan=n,source=h,train=pin,
        **A.spec(__file__,D.__file__,J.__file__,K.__file__,Z.__file__,P.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    geo={k:obj[k] for k in sh.GEOMETRY}
    if which=='H':
        dense=obj
        with J.strict():
            center=J.centres(S,geo['xyz'])
            assert C.op is J.A.op
            payload,hist,obs,diag=K.solve(S,c0,C.op)
            state=J.package(d,geo,payload,center)
            assert state['geometry']==a['geometry']
            files+=[d/f for f in J.PRODUCT]
        compact,decoded=unpack(d,state['sha']);assert J.replay(compact,payload,center)
    else:
        saved={}
        def out(step,photo,chosen,row,source,design):
            assert step==24 and not saved and sh.degree(photo)==3
            saved.update(photo)
        hist,obs,diag=C.opt.run('SH3',S,c0,C.op,out,C.light.prepare_preconditioner,steps=(24,))
        dense=dict(geo,**saved);p=d/'SH3.npz'
        with rec.produce(p) as f:meta=sh.encode(f,dense,True,a['geometry'])
        files.append(p);reloaded=sh.read(p,raw)
        assert all(np.array_equal(reloaded[k],sh.numpy(v)) for k,v in dense.items())
        path=D.artifact(n,'Native',a,'field.json')
        compact,decoded=unpack(path.parent,a['files']['field.json']['sha'])
    assert all(torch.equal(geo[k],compact.geo[k]) for k in geo)
    assert len(hist)==6 and len(obs)==36 and hist[-1]['step']==24
    result=envelope(decoded,dense);pairs=[]
    for j,(ka,e) in enumerate(zip(w['K'],w['E'])):
        for a0,hw in ((ka,(504,672)),(fullK[j],(1200,1600))):
            z=sh.rays(dense,a0,e,*hw);u=J.rays(compact,a0,e,*hw)
            for key in ('z','alpha'):assert torch.equal(z[key],u[key])
            if hw[0]==504:assert np.array_equal(sh.numpy(u['z']),w['z'][j])
            pairs.append(dict(scan=n,camera=j,h=hw[0],rgb=float((z['rgb']-u['rgb']).abs().max()),
                depth=R.digest(sh.numpy(u['z'])),alpha=R.digest(sh.numpy(u['alpha']))))
    result.update(scan=n,arm=which,source_rgb=max(x['rgb'] for x in pairs),literal=compact.manifest['stat']['literal'])
    for name,data in [('summary',[result]),('sources',pairs)]:
        f=d/(name+'.csv');rec.table(f,data);files.append(f)
    # Store the two training summaries in one JSON since the probe schemas differ.
    rec.put(d/'fit.json',dict(trace=hist,observations=obs,diagnostic=diag))
    files.append(d/'fit.json')
    rec.seal(d,req,files,elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('PAIRED',which,n,result['over'],result['worst'],result['source_rgb'],flush=True)
def seal(t,h,g,which):
    pins={};full=[]
    for n in P.W.PART[g]:
        a,tag,D=models(n,t,h,g,which);d=place(n,t,which)
        q=rec.verify(d)['request']
        assert q['source']==h and q['base']==a and q['arm']==which and q['scan']==n
        for name,val in q['code'].items():rec.match(Path(__file__).parent/name,val)
        pins[str(n)]=rec.sha(d/'verified.json')
        with (d/'summary.csv').open() as f:x,=csv.DictReader(f)
        assert int(x['literal'])==0 and x['arm']==which;full.append(x)
    p=P.root(t,'refit')/which/('card'+g)
    req=dict(tag=t,device=g,arm=which,source=h,pins=pins,**A.spec(__file__,P.__file__,J.__file__))
    rec.table(p/'summary.csv',full);rec.seal(p,req,[p/'summary.csv']);rec.verify(p,req)
    print('PAIR_READY',which,g,rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['fit','seal'])
    p.add_argument('--basis',choices=['H','J'],required=True);p.add_argument('--card',choices=P.W.PART,required=True)
    p.add_argument('--tag',required=True);p.add_argument('--seal',required=True)
    a=p.parse_args();assert __debug__
    if a.step=='seal':seal(a.tag,a.seal,a.card,a.basis)
    else:
        R.setup();cv2.setNumThreads(1)
        for n in P.W.PART[a.card]:run(n,a.tag,a.seal,a.card,a.basis);gc.collect();torch.cuda.empty_cache()

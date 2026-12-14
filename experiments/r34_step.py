"""Matched-input factorial readout. Hold the emission initializer, count, rays and fitting budget fixed.
Targets come only from 34E sensor remeasurements. Fixed opacity controls never see these targets.
"""
from .r34_atlas import *
from .r34_joint import construct
from .r33_field import check_predictions
from .r33_adapt import coupled,reference_cam,mix_mats
from .r33_joint import create
from .r34_photo import source
from .r22_surfel import digest
import argparse
NAMES=('DA','Cross','Mid','Local','Field')
PLAN=[a+b for a in NAMES for b in ['Fix','Fit']]+['SmallFit','WideFit','Single','Reflect']
OTHER=['StereoFix','StereoFit']
def parents34(ns):
    prefix='34E' if ns==DEV else '34ET'
    return [prefix+k for k in ('Input','Field','Solve','Photo','Joint','Light')]
def saved34(n,tag,lock,keys):
    verify_stack(n,lock)
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag);assert q['lock']==lock and q['arms']==keys
        for p,v in q['files'].items():io.verified(scoped(d/p),v)
        return True
    return False
def mapped34(n,w,stereo):
    prior=get(n,stereo,'prior')
    assert prior['z'].shape==(3,576,768)
    assert receipt(n,stereo)[1]['photos']==receipt(n,source(n,'34E')[0])[1]['pixels']
    K=prior['K'];E=prior['E']
    np.testing.assert_allclose(E,w['E'],atol=.000003,rtol=0.)
    np.testing.assert_allclose(np.diag([672/768,504/576,1.])@K,w['K'],atol=.0005,rtol=.000002)
    grid=uvgrid(504,672).double()
    out=[]
    for k,t,a in zip(w['K'],K,range(3)):
        v=grid@torch.linalg.inv(T(k,torch.float64)).T@T(t,torch.float64).T
        z=v[...,:2].float()
        assert z.min()>=-.0001 and (z<=T([767.,575.])).all()
        out.append(torch.stack([sample(T(prior[key][a]),z) for key in ('z','confidence')]))
    data=torch.stack(out)
    assert torch.isfinite(data).all() and data[:,0].min()>.1
    return data[:,0],data[:,1]
def ladder(n,w,a,G,base,stereo):
    z={'DA':T(w['z']),'Cross':T(get(n,base[1],'cross')['z']),'Mid':T(a['z'])}
    q=receipt(n,base[4])[1]
    for label,k in [('Local','forward'),('Field','jointly')]:
        if k not in q['states']:continue
        v=T(get(n,base[4],k)['motion'])
        key=q['states'][k]['shape']
        H=create(w,a,G,v[0],v,key)
        assert digest(H[:3])==q['states'][k]['position']
        z[label]=T(a['z'])+.001*v[0]
    if stereo:z['Stereo']=mapped34(n,w,stereo)[0]
    return z
def stage34(n,keys,depth):
    for key in keys:
        if key in ('Reflect','Single','SmallFit','WideFit'):label='Field'
        else:label=key[:-3]
        mode='fixed' if key.endswith('Fix') else ('single' if key=='Single' else 'fit')
        scale={'SmallFit':.85,'WideFit':1.15}.get(key,1.)
        yield key,depth[label],label,mode,scale
def fitbranch(n,k,d,files,e,w,views,H,Y,mask,mode,source_color,trace,paint,checks,source_rows,exp):
    f=reference_cam(w,H);t=time.monotonic()
    bank=assemble(e,n,w,H,Y,mask,(1,-3,3));mix_mats(w,H,f,bank)
    default=mode in ('fixed','single')
    lo=.86 if mode=='single' else .24
    axis=coupled(e,n,bank,H,k,lo,.86,0. if default else 8.,0. if default else 2.,trace)
    M=make(H,f,axis,source_color)
    for q in bank:checks.append(check_predictions(e,q,w,query(q['cam'],M),k,n))
    ck=checks[-len(bank):]
    assert not sum(v['error']+v['invalid'] for v in ck)
    del bank
    t1=time.monotonic()
    c,b,o,at=radiance(n,k,prepare_light(views,M,'both'),source_color,24,.035,True,paint)
    rgb=light(M,c,b,o)
    torch.cuda.synchronize();t2=time.monotonic()
    rr,pack=replay_cam(w,rgb,idmap(T(w['z'])),n,k)
    source_rows.extend(rr)
    rec=verify_export(n,k,d,files,rgb,w,exp)
    info=dict(scan=n,arm=k,area=len(H[0]),low=float(axis[0].mean()),high=float(axis[1].mean()),
        seconds=t1-t,emit_s=t2-t1,chosen=at,psnr=float(np.mean([x['psnr'] for x in rr])),
        **{a:sum(v[a] for v in ck) for a in ('cert','actual','harm','error','invalid','hit','lost')})
    return rec,info,pack,axis
def compare34(n,base,k,axis,pack):
    ref={'MidFit':'recheck','LocalFit':'forward','FieldFit':'jointly','FieldFix':'noopt'}.get(k)
    if not ref or ref not in receipt(n,base[4])[1]['states']:return -1.,-1.,-1.
    x=get(n,base[4],ref)
    alpha=float((axis-T(x['axis'])).abs().max())
    depth=np.abs(pack['z']-x['z'])
    return alpha,float(depth.max()),float(depth.mean())
def emit34(d,rows,checks,trace,paint,source_rows,exp):
    for f,r in [('rates',rows),('checks',checks),('trace',trace),('color',paint),
                ('source',source_rows),('probe',exp)]:
        if r:table(d/(f+'.csv'),r)
def close34(n,tag,d,files,lock,keys,states,tests,t,rows,code,**kwargs):
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,code,type='packed',lock=lock,arms=keys,states=states,
        tests=tests,codec=io.sha(Path(pts.__file__)),violations=sum(v['error']+v['invalid'] for v in rows),
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),**kwargs)
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
@torch.no_grad()
def run(n,tag,base,keys,lock,stereo):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    if saved34(n,tag,lock,keys):return
    d=out(n,tag);files={};states={}
    _,w,a,G,p,m,goals,counts=construct(n,base[3],None)
    depth=ladder(n,w,a,G,base,stereo)
    views,hs=capture(n,w)
    assert hs==receipt(n,base[0])[1]['pixels']
    ident=dict(lock=lock,hs=hs,code=io.sha(Path(__file__)),keys=keys)
    rows=[];checks=[];trace=[];paint=[];source_rows=[];exp=[]
    e=Device(d,PROGRAM,('collect','pick','lines','solve'));tests=micro(e)
    c0=T(w['rgb']).reshape(-1,3)/255.
    print('TARGETS',n,counts,float((G[3]-c0).abs().mean()),flush=True)
    for k,z,label,mode,scale in stage34(n,keys,depth):
        t0=time.monotonic();fn=k+'-stage.json';path=d/fn
        if path.exists():
            r=io.read(path);assert r['identity']==ident
            io.verified(d/(k+'.npz'),r['state']['sha']);files[k+'.npz']=r['state']['sha']
        else:
            H=build(w,z);H=(*H[:2],H[2]*scale,*H[3:])
            assert torch.equal(c0,H[3]) and len(c0)==1016064
            Y,mask=goals['combined']
            if k=='Reflect':Y=2000.*z-Y
            tr=[];pa=[];ch=[];so=[];ex=[]
            rec,info,pack,axis=fitbranch(n,k,d,files,e,w,views,H,Y,mask,mode,c0,tr,pa,ch,so,ex)
            err,dr,ma=compare34(n,base,k,axis,pack)
            info.update(field=label,mode=mode,scale=scale,alpha_delta=err,zmax=dr,zmae=ma,
                shift_mm=1000*float((z-T(w['z'])).abs().mean()),geom=digest(H[:3]))
            r=dict(identity=ident,state=rec,rate=info,trace=tr,paint=pa,checks=ch,source_rows=so,exp=ex)
            io.put(path,r)
        files[fn]=io.sha(path);states[k]=r['state'];info=r['rate']
        rows.append(info);trace+=r['trace'];paint+=r['paint'];checks+=r['checks'];source_rows+=r['source_rows'];exp+=r['exp']
        emit34(d,rows,checks,trace,paint,source_rows,exp)
        print('LADDER',n,k,round(info['psnr'],4),info['actual'],info['harm'],info['zmae'],
              round(time.monotonic()-t0,2),round(time.monotonic()-t,2),flush=True)
    close34(n,tag,d,files,lock,keys,states,tests,t,rows,__file__,parents=base,stereo=stereo,pixels=hs)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--arms',nargs='+',choices=PLAN+OTHER,default=PLAN);p.add_argument('--out',required=True)
    p.add_argument('--stereo');a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns) and len(set(a.arms))==len(a.arms)
    base=parents34(ns);assert bool(set(a.arms)&set(OTHER))==bool(a.stereo)
    lock={s:freeze(s,ns) for s in base+([a.stereo] if a.stereo else [])}
    for n in a.scan:run(n,a.out,base,a.arms,lock,a.stereo)
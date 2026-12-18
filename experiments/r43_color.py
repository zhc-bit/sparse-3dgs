"""R43B-C source-only color fitting. A candidate is sealed before any scoring.
No RGB for held cameras, evaluation geometry, masks, previous losses or precision
maps are inputs. The only image inputs are the exact three training cameras at
two image resolutions. No Gaussian locations, shapes or opacity can change.
"""
import argparse,sys,time,os,math,gc,json,csv,hashlib
from pathlib import Path
from types import SimpleNamespace
import torch,numpy as np
from . import r43_record as rec,r43_points as sh,r43_linear as la,r43_equiv as eq,r43_fitter as opt
from . import r33_light as light,r33_adapt as mix,r33_model as optical,r34_points as old
from .r22_surfel import calibration,render
from .r32_motion import T,arr,precise

def signature():
    return rec.metadata(__file__,*[f.__file__ for f in (eq,sh,la,opt,light,mix,optical,old)])
def hash_tensor(x):
    return hashlib.sha256(sh.numpy(x).tobytes()).hexdigest()
def op(i,x,grad):
    G=optical.set_rgb(i['op'],x)
    return optical.adjoint(i['cam'],G,i['y'])[1] if grad else render(i['cam'],*G)['rgb']
def images(n,a,w):
    K,E,im,_=eq.gettrip(n,a)
    assert np.array_equal(w['E'],E)
    rgb=T(np.stack(im))/255.
    full=[(calibration(k,e,*rgb.shape[1:3]),x) for k,e,x in zip(arr(T(K)),E,rgb)]
    return dict(full=full,std=optical.cameras(w))

def root_for(n,a,arm,tag):
    return rec.path('43C-'+tag,n,a+'-'+arm)
def check_for(n,a,tag):
    return rec.path('43B-refit-'+tag,n,a)
def stopwatch():torch.cuda.synchronize();return time.monotonic()
def setup(n,a,alternate=None):
    start=stopwatch()
    path,q,h,K,E,median=eq.state(n,a);rgb=eq.lowres(n,a,q)
    c0=T(rgb).reshape(-1,3)/255.
    w=dict(K=K,E=E,z=median,rgb=rgb)
    filename=alternate or path/'field.npz'
    arr0=old.read(filename);obj=sh.tensors(arr0)
    assert len(obj['xyz'])==len(c0)
    G=(obj['xyz'],obj['quat'],obj['scale'],c0,obj['axis'][:,1:].contiguous())
    M=mix.make(G,obj['reference'],obj['axis'].T.contiguous(),c0)
    bank=images(n,a,w)
    loaded=stopwatch()-start;t=stopwatch()
    S=light.prepare_light(bank,M,'both')
    pairs=opt.source_mapping(S)
    v_seconds=stopwatch()-t
    h.update(geometry=sh.geo_digest(arr0),base_file=rec.sha(filename),
            source_c0=hash_tensor(c0),centers=hash_tensor(pairs[0]),opacity=hash_tensor(obj['axis']))
    assert all(torch.equal(a['d'],b['d']) for a,b in zip(S[0][:3],S[0][3:]))
    return SimpleNamespace(n=n,aperture=a,inputs=h,old=arr0,field=obj,c0=c0,s=S,pairs=pairs,
        path=filename,io_s=loaded,operator_s=v_seconds)
def photo(a):return {k:a[k] for k in sh.COLOR}
def base_proof(n,a):
    d=rec.path('43B-render',n,a)
    q=rec.verify(d)
    assert q['request']['arm']==a and q['request']['scan']==n
    return rec.sha(d/'verified.json')
def request(s,group,tag):
    return dict(scan=s.n,arm=s.aperture,method=group,tag=tag,inputs=s.inputs,
            source_cameras=list(rec.INPUTS),resolutions=['full','std'],seed=601,
            rule='all sources, per-image MSE, average over scales, regularize DC to the source lattice',
            gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),**signature())
@torch.no_grad()
def compare_sources(S,a,b):
    mx=0.;m=0.;bright=0.;pr=0.;ps=0.;maximum_point=0.
    for i in S[0]:
        x=sh.raw(a,i['d']);y=sh.raw(b,i['d'])
        maximum_point=max(maximum_point,float((x-y).abs().max()))
        r=op(i,x.clamp(0.,1.),False);u=op(i,y.clamp(0.,1.),False)
        e=(r-u).abs();mx=max(mx,float(e.max()));m+=float(e.double().mean())/6
        pr+=float((r-i['y']).square().mean())/6;ps+=float((u-i['y']).square().mean())/6
        bright+=float((e.amax(-1)>1./255.).double().mean())/6
    return dict(src_max=mx,src_mae=m,src_touch=bright,src_a=pr,src_b=ps,point_max=maximum_point,
        color=float((a['color']-b['color']).abs().max()),
        coeff=float((a['coeff']-b['coeff']).abs().max()) if sh.degree(a)==sh.degree(b)>0 else None)
def equivalent(s,tag):
    n,a=s.n,s.aperture
    d=check_for(n,a,tag)
    req=dict(**request(s,'refit',tag),render=base_proof(n,a))
    if (d/'verified.json').exists():
        v=rec.verify(d,req);assert v['passed'];print('REUSE43',n,a,'refit');return
    rec.put(d/'request.json',req)
    orig=[];snap={};reports=[];tr=[]
    cc,bb,origin,selected=light.radiance(n,'PriorCode',s.s,s.c0,24,.035,True,orig)
    reference=opt.basis(cc,bb,origin)
    for arm in ('Legacy','SH1'):
        def keep(t,x,y,r,pairs,arrs):
            snap[arm]=x,y,r
        hist,_,diag=opt.run(arm,s.s,s.c0,op,keep,light.prepare_preconditioner,steps=(24,))
        tr+=hist
    for key,p,q in [('archived_vs_rerun',s.field,reference),
                    ('legacy_vs_rerun',reference,snap['Legacy'][1]),('dual_vs_legacy_fixed24',snap['Legacy'][0],snap['SH1'][0])]:
        reports.append(dict(scan=n,arm=a,comparison=key,**compare_sources(s.s,p,q)))
    rel=abs(snap['Legacy'][2]['obj']-snap['SH1'][2]['obj'])/max(1.e-15,snap['Legacy'][2]['obj'])
    rel0=abs(orig[-1]['obj']-snap['Legacy'][2]['obj'])/max(1.e-15,orig[-1]['obj'])
    # A separate refit test: rendering frozen parameters already had to pass
    # a strict 1e-5 max error on the independent reader, including alpha/depth.
    passed=bool(rel<=1.e-4 and rel0<=1.e-4 and max(q['src_mae'] for q in reports[1:])<=1.e-5)
    for f,rows in [('reference.csv',orig),('compare.csv',reports),('optim.csv',tr)]:rec.table(d/f,rows)
    files=[d/f for f in ('request.json','reference.csv','compare.csv','optim.csv')]
    rec.seal(d,req,files,old_selected=selected,legacy=snap['Legacy'][2]['selected'],dual=snap['SH1'][2]['selected'],
        comparison=reports,rel_legacy=rel0,rel_dual=rel,passed=passed,peak=torch.cuda.max_memory_allocated())
    print('REFIT43',n,a,selected,rel0,rel,reports[1]['src_mae'],reports[2]['src_mae'],reports[2]['src_max'],passed,flush=True)
    assert passed,('refit',reports,rel,rel0)

def chain(n,a,tag):
    d=check_for(n,a,tag)
    r=rec.verify(d);q=r['request'];assert q['render']==base_proof(n,a) and r['passed']
    assert (q['scan'],q['arm'])==(n,a)
    return rec.sha(d/'verified.json')
def materialize(s,out,colors):
    field=dict(s.old,**colors)
    with rec.produce(out) as fd:meta=sh.encode(fd,field,True,s.inputs['geometry'])
    after=sh.read(out,s.old)
    assert all(np.array_equal(sh.numpy(colors[k]),after[k]) for k in sh.COLOR)
    return dict(sha=rec.sha(out),bytes=out.stat().st_size,schema=meta,relative=out.name)
def fit(s,arm,tag,proof_tag=None,steps=opt.STEPS):
    n,a=s.n,s.aperture
    d=root_for(n,a,arm,tag)
    L,lam=opt.ARMS[arm]
    req=dict(**request(s,arm,tag),degree=L,ridge=lam,reg=.035,steps=list(steps),proof=chain(n,a,proof_tag or tag))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE43',n,a,arm,tag);return
    rec.put(d/'request.json',req)
    torch.cuda.reset_peak_memory_stats();st=stopwatch();items={};files=[d/'request.json']
    def snapshot(t,current,best,row,pairs,design):
        name='step'+str(t)+'.npz'
        obj=materialize(s,d/name,current);files.append(d/name)
        chosen=row['selected']
        if arm=='Legacy' and chosen!=t and str(chosen) not in items:
            pname='early'+str(chosen)+'.npz'
            items[str(chosen)]=materialize(s,d/pname,best)
            files.append(d/pname)
        items[str(t)]=obj
        print('SAVED43',n,a,arm,t,chosen,round(row['obj'],9),round(row['full'],5),
            round(row['fit'],3),round(row['recovery_error'],8),obj['sha'][:12],flush=True)
    def notify(step):print('UPDATE43',n,a,arm,step,round(time.monotonic()-st,1),flush=True)
    trace,sources,diag=opt.run(arm,s.s,s.c0,op,snapshot,light.prepare_preconditioner,steps=steps,notify=notify)
    total=stopwatch()-st
    for name,rows in [('training.csv',trace),('sources.csv',sources),('solver.csv',[diag])]:
        rec.table(d/name,rows);files.append(d/name)
    rec.seal(d,req,files,snapshots=items,history=trace,diagnostics=diag,peak=torch.cuda.max_memory_allocated(),
        io=s.io_s,operator=s.operator_s,total=total,torch_reserved=torch.cuda.max_memory_reserved())
    rec.verify(d,req)
    print('FIT43',n,a,arm,len(items),round(total,4),torch.cuda.max_memory_allocated(),
        round(diag['mean_angular'],6),round(trace[-1]['full'],6),flush=True)

def fields(n,a,arm,t,tag,geometry):
    d=root_for(n,a,arm,tag)
    v=rec.verify(d)
    assert v['request']['inputs']['geometry']==sh.geo_digest(geometry)
    snap=v['snapshots'][str(t)]
    return sh.tensors(sh.read(d/snap['relative'],geometry)),v
def reference_sha(a):
    return {k:hash_tensor(a[k]) for k in sh.COLOR}
def mask_effect(s,ok):
    g=ok[:,None].expand(-1,3).float()
    area=[]
    for j,m in enumerate(s.s[0]):
        v=op(m,g,False)[...,0];a=op(m,torch.ones_like(g),False)[...,0]
        area.append(dict(source=rec.INPUTS[j%3],size='full' if j<3 else 'std',
            share=float(v.double().sum()/a.double().sum()),pixels=int((v>0.).sum())))
    return area

@torch.no_grad()
def crossover(s,fromL,t,tag,banktag):
    n,a=s.n,s.aperture;assert a=='K' and (fromL,t) in [(1,24),(3,24),(1,384),(3,384)]
    other=4-fromL;key=f'SH{fromL}to{other}-{t}'
    d=rec.path('43C-x-'+tag,n,key)
    src=root_for(n,a,'SH'+str(fromL),banktag)
    req=dict(**request(s,key,tag),donor=rec.sha(src/'verified.json'),step=t,target=other,source_degree=fromL,
        condition=100,minimum=.01,visible=3,donor_tag=banktag)
    if (d/'verified.json').exists():
        r=rec.verify(d,req);assert r['passed'];print('REUSE43',n,key);return
    rec.put(d/'request.json',req)
    st=stopwatch()
    original,v=fields(n,a,'SH'+str(fromL),t,banktag,s.old)
    directions,vis=s.pairs
    # Store weights for bitwise reproducibility. Recomputing the CUDA adjoint
    # can perturb last-place values. Source centers are determined by calibration.
    new,ok,err=la.cross(directions,vis,original,other)
    stats=compare_sources(s.s,original,new)
    active=int(ok.sum());assert active>0
    ratio=mask_effect(s,ok)
    passed=stats['src_max']<=1.e-5 and stats['point_max']<=1.e-5
    rec.table(d/'support.csv',ratio)
    with rec.produce(d/'recipe.npz') as fd:
        np.savez(fd,vis=sh.numpy(vis),eligible=np.packbits(sh.numpy(ok)))
    rec.seal(d,req,[d/'request.json',d/'support.csv',d/'recipe.npz'],seconds=stopwatch()-st,active=active,
       total=len(ok),input_error=float(err),checks=stats,output=reference_sha(new),passed=bool(passed))
    rec.verify(d,req)
    print('CROSS43',n,key,active,len(ok),round(np.mean([v['share'] for v in ratio]),6),
        stats['point_max'],stats['src_max'],passed,flush=True)
    assert passed,stats

def main():
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['refit','matrix','cross'])
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=rec.DEV)
    p.add_argument('--aperture',default='K',choices=['K','Native'])
    p.add_argument('--arms',nargs='+',default=['Legacy','SH0','SH1','SH2','SH3'],choices=list(opt.ARMS))
    p.add_argument('--steps',type=int,nargs='+',choices=opt.STEPS,default=list(opt.STEPS))
    p.add_argument('--tag',default='v1');p.add_argument('--proof');p.add_argument('--bank',default='v1')
    q=p.parse_args();assert q.tag.isalnum() and q.bank.isalnum()
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']==':4096:8'
    if q.action=='matrix' and q.aperture=='K':
        for n in rec.DEV:chain(n,'K',q.proof or q.tag)
    precise();torch.manual_seed(601);np.random.seed(601)
    with torch.no_grad():
        for n in q.scan:
            torch.cuda.reset_peak_memory_stats();s=setup(n,q.aperture)
            print('OPTICS43',n,s.aperture,round(s.io_s,3),round(s.operator_s,3),s.inputs['geometry'],flush=True)
            if q.action=='refit':equivalent(s,q.tag)
            elif q.action=='matrix':
                for x in q.arms:
                    fit(s,x,q.tag,q.proof,tuple(q.steps))
                    gc.collect();torch.cuda.empty_cache()
            else:
                for L in (1,3):
                    for t in (24,384):crossover(s,L,t,q.tag,q.bank)
            del s;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()

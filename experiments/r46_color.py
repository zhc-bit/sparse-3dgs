"""R46A2. Controlled SH1 versus SH3 on the 12 fixed R42E input sets."""
from . import r46_transfer as G,r43_color as C
from .r46_transfer import torch,R,sh,rec,k,F,meta,SIX,PARENTS,np,cv2,gc,argparse,Path,patch
SOLVERS=['SH1','SH3']
def place(n,arm,t,key):
    assert key in SOLVERS and arm in PARENTS
    return F.path(n,t,'46A-color'+arm)/key
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(46)/'results'/'46A-colorlock'/t)
def spec(*files):
    return G.protocol(__file__,*[v.__file__ for v in (C,C.eq,C.la,C.opt,C.light,C.mix,C.optical,C.old)],*files)
def setup(n,arm):
    src,med,q,chk=G.files(n,arm);x=G.parent(n,arm)
    if arm=='Native':
        f=rec.match(src.parent/'triplet.json',q['files']['triplet.json'])
        name,trip,s=k.read_inputs(f)
        assert s['aperture']=='rectified' and trip[2][0].shape==(1200,1600,3)
    else:name,trip,s=F.read(n)
    assert name==f'scan{n}'
    def eq(a,b):
        assert (a,b)==(n,arm)
        return src.parent,q,dict(x.req['parent']),x.K,x.E,x.Z
    with patch.object(C.eq,'state',eq),patch.object(C.eq,'lowres',lambda *a:x.rgb),patch.object(C.eq,'gettrip',lambda *a:trip):
        result=C.setup(n,arm)
    assert result.inputs['base_file']==q['field']['sha'] and result.inputs['geometry']==x.req['geometry']
    return result,s
def run(n,arm,t):
    print('COLOR_INPUT',n,arm,flush=True)
    start=R.now();state,signals=setup(n,arm)
    for key in SOLVERS:
        d=place(n,arm,t,key)
        req=dict(tag=t,scan=n,aperture=arm,arm=key,degree=int(key[-1]),signals=signals,inputs=state.inputs,
             reg=.035,step=24,previous=G.ROOT,**spec())
        if (d/'verified.json').exists():rec.verify(d,req);continue
        rec.put(d/'request.json',req);torch.cuda.reset_peak_memory_stats();item={}
        t0=R.now()
        def save(step,photo,chosen,row,pairs,design):
            assert step==24
            item.update(C.materialize(state,d/'color.npz',photo))
        trace,sources,diag=C.opt.run(key,state.s,state.c0,C.op,save,C.light.prepare_preconditioner,steps=(24,))
        assert trace[-1]['recovery_error']<.0005 and item['schema']['degree']==req['degree']
        for name,rows in [('trace',trace),('source',sources),('diagnostic',[diag])]:rec.table(d/(name+'.csv'),rows)
        rec.seal(d,req,[d/x for x in ('request.json','color.npz','source.csv','trace.csv','diagnostic.csv')],
            snapshot=item,setup=state.operator_s,elapsed=R.now()-t0,peak=torch.cuda.max_memory_allocated())
        rec.verify(d,req)
        print('COLOR46',n,arm,key,item['bytes'],float(trace[-1]['full']),round(R.now()-start,2),flush=True)
def seal(t):
    rows=[];pins={}
    for arm in PARENTS:
        scenes={};pins[arm]=scenes
        for n in SIX:
            previous=G.files(n,arm);base=sh.read(previous[0]);geometry=sh.geo_digest(base)
            sides={};scenes[str(n)]=sides
            for key in SOLVERS:
                p=place(n,arm,t,key)
                v=rec.verify(p);q=v['request'];assert q['commit']==meta()['commit'] and q['arm']==key
                assert q['inputs']['geometry']==geometry and q['inputs']['base_file']==previous[2]['field']['sha']
                b=sh.read(p/'color.npz',base)
                assert sh.degree(b)==q['degree'] and sh.geo_digest(b)==geometry
                v0=v['snapshot'];assert v0['sha']==v['files']['color.npz']
                sides[key]=dict(geometry=geometry,base=q['inputs']['base_file'],file=v0['sha'],receipt=rec.sha(p/'verified.json'))
                rows.append(dict(scan=n,aperture=arm,arm=key,bytes=v0['bytes'],elapsed=v['elapsed'],peak=v['peak'],**sides[key]))
            print('COLOR_SEALED',arm,n,flush=True)
    p=book(t);req=dict(tag=t,scenes=pins,previous=G.ROOT,**spec())
    rec.put(p/'request.json',req);rec.table(p/'summary.csv',rows);rec.seal(p,req,[p/'request.json',p/'summary.csv'])
    rec.verify(p,req);print('COLOR46_LOCK',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--scan',type=int,nargs='+',choices=SIX)
    ap.add_argument('--seal',action='store_true');a=ap.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan;R.setup()
        for arm in PARENTS:
            for n in a.scan:
                run(n,arm,a.tag);gc.collect();torch.cuda.empty_cache()

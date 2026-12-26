"""Fresh end-to-end construction. No scorer or target imports. Each task is independent."""
import r49_init as I
from r49_init import *
from contextlib import ExitStack
VERSION_B=sha(Path(__file__).resolve())
def rawtrip(n):
    if isinstance(n,int):
        name,trip,_=k.read_inputs(input_path(n)/'triplet.json')
        assert name=='scan'+str(n)
        return trip,{},None
    import r48_eth as T
    cfg,trip,*_=T.X.state(n)
    return trip,cfg,T
def profile(cfg,t):
    ctx=ExitStack()
    if t:
        ctx.enter_context(patch.object(t.U.A,'assemble',t.U.reduced))
        ctx.enter_context(patch.object(D,'identity',lambda:cfg['profile']))
    return ctx
def buildcell(trip,w,r,tag,out):
    start=N.sync()
    q=out/('move-'+tag);s=out/('snapshot-'+tag);d=out/tag
    proposal,mv=B.movement(w,q,r,tag)
    data,snap=B.snapshot(trip,w,proposal,s,dict(r,motion=sha(q/'verified.json')))
    cell=B.field(trip,w,data,d,dict(r,cell=tag,snapshot=sha(s/'verified.json')))
    assert B.sig(w)==r['w']
    cost=dict(tag=tag,move=mv['seconds'],measurement=snap['measure_s'],solver=snap['solve_s'],backend=cell['time']['mesh'],
        total=mv['seconds']+snap['seconds']+cell['time']['mesh'],peak=max(mv['peak'],cell['peak']),new=snap['counts']['extra'],
        conflict=snap['counts']['disagree'],direct=snap['direct'],elapsed=N.sync()-start)
    print('BUILT',r['scan'],tag,round(cost['total'],3),cost['direct'],flush=True)
    return cost
def one(n,group,root,src,h,tags):
    q=src/rel(n);out=root/rel(n)
    source=read(q/'sealed.json',h)
    req=dict(group=group,scan=n,source=h,program=VERSION_B,init=VERSION,backend=B.PROGRAM,pin=PIN,tags=tags,steps=[180,49,48,24],seed=601)
    if (out/'sealed.json').exists():
        seal=read(out/'sealed.json');assert req==seal['request']
        for tag in tags:R.match(out/tag/'verified.json',seal['cells'][tag]);R.verify(out/tag)
        return
    R.put(out/'request.json',req);trip,cfg,t=rawtrip(n)
    k.reset39();k.precise()
    w,p,f,*_=I.evidence(input_path(n));costs=[];cells={};traces={}
    for tag in tags:
        R.match(q/tag/'verified.json',source['cells'][tag])
        ww=loadcenter(w,f,q,tag)
        assert B.sig(ww)==read(q/tag/'verified.json')['hashes']
        if tag=='D7':checkd7(input_path(n),ww)
        r=dict(req,arm_input=source['cells'][tag],w=B.sig(ww),profile=cfg['profile'] if t else D.identity())
        with profile(cfg,t):cost=buildcell(trip,ww,r,tag,out)
        costs.append(cost)
        cells[tag]=sha(out/tag/'verified.json')
        traces[tag]=dict(movement=sha(out/('move-'+tag)/'verified.json'),measurement=sha(out/('snapshot-'+tag)/'verified.json'))
        gc.collect()
    if not (out/'time.csv').exists():R.table(out/'time.csv',costs)
    R.put(out/'sealed.json',dict(request=req,cells=cells,traces=traces,timing=sha(out/'time.csv')))
    print('SCENE',n,sha(out/'sealed.json'),flush=True)
def main(group,source='49A',dest='49C'):
    init()
    assert group in ('dev','six','eth') and source.isalnum() and dest.isalnum()
    src=J/'results'/source;root=J/'results'/dest
    cfg=read(src/(group+'.json'))
    lock=src/(group+'-sealed.json');p=read(lock)
    ns=cfg['seq'];tags=cfg['run_arms']
    assert set(map(str,ns))==set(p)
    if group!='eth':assert ns==list(sets[group])
    if source=='49A':assert cfg['program']==VERSION
    R.put(root/(group+'.json'),dict(source=sha(lock),cfg=sha(src/(group+'.json')),program=VERSION_B,group=group,arms=tags,seq=ns,profile=D.identity(),backend=B.PROGRAM))
    for n in ns:one(n,group,root,src,p[str(n)],tags);gc.collect()
    R.put(root/(group+'-sealed.json'),{str(n):sha(root/rel(n)/'sealed.json') for n in ns})
    print('LOCK',group,source,dest,sha(root/(group+'-sealed.json')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])

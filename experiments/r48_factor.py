"""48B source-only 2x2x2. One measurement per proposal. Rebuild geometry, opacity and colour per cell."""
from r48_front import *
from experiments import r46_singlesh as single
from contextlib import nullcontext
from statistics import mean
BASE=J/'results'/'48B'
PROGRAM=sha(Path(__file__).resolve())
SCHEDULE=('000','100','001','010','011','101','110','111')
def allfiles(d):return sorted(p for p in d.rglob('*') if p.is_file() and p.name!='verified.json' and not p.name.startswith('.'))
def inputs(n):
    src=folder(n);proof=check(src);w=load(src/'evidence.npz')
    assert proof['inputs']=={t:k.rawsha(w[t]) for t in proof['inputs']}
    name,trip,_=k.read_inputs(src/'triplet.json')
    assert name==f'scan{n}' and w['z'].size==1016064
    return trip,w,sha(src/'verified.json')
def req(n,sig):
    return dict(scan=n,input=sig,pin=PIN,profile=D.identity(),program=PROGRAM,steps=[180,49,48,24],seed=601,
               layout='i,v,u',terms='M=position proposal T=supervision S=solver write',extra_images=0)
def original(w):
    return dict(target=k.arr(k.T(w['z'])*torch.exp(k.T(w['delta'])*.001)*1000.),mask=k.arr(k.T(w['keep'],torch.bool)))
def sig(data):return {key:k.rawsha(np.asarray(x)) for key,x in data.items()}
def dist(z):
    a=np.abs(np.asarray(z)).reshape(-1)
    return dict(mean=float(a.mean()),p50=float(np.median(a)),p95=float(np.quantile(a,.95)),p99=float(np.quantile(a,.99)),max=float(a.max()))
def movement(w,d,identity,arm='signed',patcher=None):
    d.mkdir(parents=True,exist_ok=True)
    r=dict(identity,arm=arm)
    if (d/'verified.json').exists():
        v=R.verify(d,r);return load(d/'state.npz'),v
    start=N.sync();torch.cuda.reset_peak_memory_stats()
    with nullcontext() if patcher is None else patcher():
        a=k.movement(w,'K',d,r)
    sec=N.sync()-start;peak=torch.cuda.max_memory_allocated()
    with np.load(d/'Atlas/state.npz') as q:
        geo=q['geo'].size;paint=q['paint'].size
        assert np.all(q['delta']>=w['low']-1e-6) and np.all(q['delta']<=w['high']+1e-6)
        move=dist(q['delta'])
    save(d/'state.npz',**a)
    q=R.seal(d,r,allfiles(d),seconds=sec,peak=peak,geo=int(geo),paint=int(paint),move=move,z=k.rawsha(a['z']))
    print('MOTION',d.parent.name,arm,round(sec,3),geo,move['mean'],flush=True)
    return a,q
@torch.no_grad()
def snapshot(trip,w,a,d,identity):
    d.mkdir(parents=True,exist_ok=True);r=dict(identity,proposal=k.rawsha(a['z']))
    if (d/'verified.json').exists():return load(d/'update.npz'),R.verify(d,r)
    k.precise()
    t=N.sync();K0,E,img,_=trip;im=k.T(np.stack(img))/255.;z=k.T(a['z'])
    bank={};stack=rm.stack_33
    def capture(ww,pairs):
        bank.update(pairs)
        return stack(ww,pairs)
    with patch.object(rm,'stack_33',capture):
        p=k.measure39(0,w,k.T(K0),im,z)
    m=N.sync();tr=[]
    assert len(bank)==6
    new,y,mask,counts=k.refine39(0,w,a,p,tr);t1=N.sync();R.table(d/'solver.csv',tr)
    old=original(w);obs=1000.*z+p['cycle'];valid=p['cycle_valid']
    conflict=valid&k.T(old['mask'],torch.bool)&((obs-k.T(old['target'])).abs()>2.5)
    assert int(conflict.sum())==counts['disagree']
    assert torch.equal(mask,k.T(old['mask'],torch.bool)|valid)
    assert torch.equal(y,torch.where(valid&~conflict,obs,k.T(old['target'])))
    update=dict(z=k.arr(new),target=k.arr(y),mask=k.arr(mask))
    sm=dict(valid=k.arr(valid),d=k.arr(p['cycle']),conflict=k.arr(conflict))
    for (i,j),v in bank.items():
        for key in ('d','cycle','fb','folded','score','gap','uniqueness'):
            sm[f'e{i}{j}_{key}']=k.arr(v[key])
    save(d/'measurement.npz',**sm);save(d/'update.npz',**update)
    v=R.seal(d,r,allfiles(d),seconds=t1-t,measure_s=m-t,solve_s=t1-m,counts=counts,hashes=sig(update),
             motion=dist((update['z']-a['z'])*1000.),direct=int(valid.sum()))
    print('SNAP',d.parent.name,d.name,counts,round(t1-t,3),flush=True)
    return update,v
@torch.no_grad()
def field(trip,w,data,d,identity,custom=None):
    d.mkdir(parents=True,exist_ok=True)
    request=dict(identity,data=sig(data))
    if (d/'verified.json').exists():return R.verify(d,request)
    assert set(data)=={'z','target','mask'} and all(x.shape==(3,504,672) for x in data.values())
    k.reset39();k.precise();torch.cuda.reset_peak_memory_stats()
    t=N.sync();K0,E,img,_=trip;im=k.T(np.stack(img))/255.
    views=dict(full=[(k.calibration(c,e,*im.shape[1:3]),x) for c,e,x in zip(k.arr(k.T(K0)),E,im)],std=k.cameras(w))
    times={}
    def clock(tag):times[tag]=N.sync()-t
    with D.trajectory(clock),D.points(),nullcontext() if custom is None else custom():
        engine=k.Device(d,k.PROGRAM_W,('collect','pick','lines','solve','direct34'))
        tests=k.verify34(engine);files={}
        q=k.solve39(0,'field',w,data,engine,views,d,files)
        k.emit34(d,[q['rate']],q['checks'],q['trace'],q['paint'],q['source'],q['export'])
        assert q['state']['count']==1016064 and q['state']['degree']==3 and len(q['export'])==3
        clock('field');mesh=k.export(d,w);clock('mesh')
    assert mesh['vertices']>0 and mesh['sha']==sha(d/'surface.ply') and q['state']['sha']==sha(d/'field.json')
    assert read(d/'profile.json')==D.identity()
    def cpu(x):
        if isinstance(x,dict):return {a:cpu(b) for a,b in x.items()}
        if isinstance(x,(tuple,list)):return [cpu(a) for a in x]
        if isinstance(x,np.generic):return x.item()
        return x
    with np.load(d/'geometry.npz') as g:xyz=sig({x:g[x] for x in ('xyz','quat','scale')})
    v=R.seal(d,request,allfiles(d),time=times,peak=torch.cuda.max_memory_allocated(),field=q['state'],mesh=mesh,
        positions=xyz,geometry=cpu(q['rate']['geom']),tests=cpu(tests),raw_rate=cpu(q['rate']))
    print('CELL',d.parent.name,d.name,round(times['mesh'],3),mesh['vertices'],v['files']['surface.ply'][:16],flush=True)
    return v
def check_cells(cells):
    proof=[]
    for m in '01':
        for s in '01':
            x,y=[cells[m+t+s] for t in '01']
            assert x['request']['data']['z']==y['request']['data']['z'] and x['positions']==y['positions'] and x['geometry']==y['geometry']
            proof.append([m+'0'+s,m+'1'+s,'same xyz,quat,scale',x['positions']['xyz']])
        for t in '01':
            x,y=[cells[m+t+s]['request']['data'] for s in '01']
            for key in ('target','mask'):
                assert x[key]==y[key]
                proof.append([m+t+'0',m+t+'1','same '+key,x[key]])
    return proof
def run(n):
    d=BASE/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():
        old=read(d/'sealed.json')
        assert old['request']['program']==PROGRAM
        for tag,h in old['cells'].items():R.match(d/tag/'verified.json',h);R.verify(d/tag)
        return
    trip,w,pin=inputs(n);r=req(n,pin);R.put(d/'request.json',r)
    print('SCAN',n,pin,flush=True)
    original_t=original(w);prop={};cells={};motion={};snaps={};timing=[]
    def cell(tag):
        m,t,s=tag
        a=prop[m]
        x=update if s=='1' else a
        goal=update if t=='1' else original_t
        data=dict(z=x['z'],target=goal['target'],mask=goal['mask'])
        v=field(trip,w,data,d/tag,dict(r,cell=tag,snapshot=sha(d/('snapshot'+m)/'verified.json') if t+s!='00' else None))
        cells[tag]=v
        timing.append(dict(scan=n,tag=tag,move=motion[m],measure=snaps[m]['measure_s'] if t+s!='00' else 0.,
            solve=snaps[m]['solve_s'] if s=='1' else 0.,backend=v['time']['mesh'],peak=v['peak']))
    for m in '01':
        if m=='0':prop[m]=k.movement(w,'N',d,r);motion[m]=0.
        else:
            prop[m],mv=movement(w,d/'proposal',r)
            assert mv['geo']==3024
            motion[m]=mv['seconds']
        cell(m+'00')
    for m in '01':
        update,snaps[m]=snapshot(trip,w,prop[m],d/('snapshot'+m),dict(r,M=m))
        for ts in ('01','10','11'):cell(m+ts)
    assert tuple(cells)==SCHEDULE
    proof=check_cells(cells)
    R.table(d/'times.csv',timing)
    R.put(d/'sealed.json',dict(request=r,proof=proof,cells={tag:sha(d/tag/'verified.json') for tag in SCHEDULE},snapshots={m:sha(d/('snapshot'+m)/'verified.json') for m in '01'},proposal=sha(d/'proposal/verified.json'),timing=sha(d/'times.csv')))
    print('SCENE48B',n,sha(d/'sealed.json'),flush=True)
def main(group):
    init();assert group in ('dev','six');ns=sets[group]
    assert read(J/'reports'/('inputs-'+group+'.json'))=={str(n):sha(folder(n)/'verified.json') for n in ns}
    protocol=dict(program=PROGRAM,profile=D.identity(),scans=list(ns),cells=list(SCHEDULE),pin=PIN,front=sha(Path(sys.modules['r48_front'].__file__)),
                  evaluator=sha(Path(os.environ['SC'])),seed=23,threshold=sha(J/'reports/48A-repeat.json'))
    if group=='six':
        lock=read(BASE/'dev-sealed.json');assert read(BASE/'dev.json')['program']==PROGRAM and len(lock)==4
        protocol.update(dev=sha(BASE/'dev-sealed.json'))
    R.put(BASE/(group+'.json'),protocol)
    for n in ns:run(n);gc.collect()
    R.put(BASE/(group+'-sealed.json'),{str(n):sha(BASE/f'scan{n}/sealed.json') for n in ns})
    print('LOCK48B',group,sha(BASE/(group+'-sealed.json')),flush=True)
if __name__=='__main__':main(sys.argv[1])

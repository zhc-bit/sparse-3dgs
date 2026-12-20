"""44G3a. The same three actual photographs, two sampling lattices, both SH3.
All candidate signals are fixed before reading any target or evaluation camera.
"""
from . import r44_nativefield as F
from .r44_nativefield import R,L,P,sh,eq,rec,torch,np,SimpleNamespace,Path,DEV
import time,gc,csv,argparse
MATCH={"24":"310e5600013dadf49cead73baf0ccaf968bdc57b2c16c0c32f501f50d45d2a07","37":"d95d506eada383b08fc8f5afd985625a2fa72280cbb1b9c6dbe2539e8893b3e1","40":"8977ec40e815b262a5f964254055dd9bc4b8233cad5bda4d109d82fdad062a5e","106":"51a009b9e7557f5a4059b513ebdd53ef2131f59340fabb2fb0225798c25e1367"}
FULL='594a678c512fec2540d9adcd424c9608ea82d2e3e5fa6a305750dadc030f50e4'
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-lattices'/t)
def table(d):
    with d.open() as f:return list(csv.DictReader(f))
def matched(n):
    p=rec.path('43C-v1',n,'K-SH3')
    rec.match(p/'verified.json',MATCH[str(n)])
    v=rec.read(p/'verified.json');q=v['request']
    assert (q['scan'],q['arm'],q['method'],q['degree'])==(n,'K','SH3',3)
    assert q['source_cameras']==list(rec.INPUTS) and q['reg']==.035 and 24 in q['steps']
    d,check,h,kw,e,z=eq.state(n,'K')
    assert q['inputs']['geometry'] and q['inputs']['base_file']==h['field']
    parent=sh.read(rec.match(d/'field.npz',h['field']))
    assert q['inputs']['geometry']==sh.geo_digest(parent)
    photo=rec.match(p/'step24.npz',v['files']['step24.npz'])
    b=sh.read(photo,parent)
    assert sh.inspect(b)==(1016064,3) and sh.geo_digest(b)==q['inputs']['geometry']
    return b,e,dict(receipt=MATCH[str(n)],data=v['files']['step24.npz'],field=h['field'],geometry=sh.geo_digest(b))
def parents(n):
    X,w=F.restore(n,'full3',FULL)
    a,e,s=matched(n)
    np.testing.assert_allclose(e,X.E,atol=2.e-6,rtol=0.)
    return X,w,sh.tensors(a),s
def evidence(x,v,y,gt):
    k,e=v.k,v.e
    z=P.assess(x,k,e,y,gt);ok,_,_=P.reliable(y,gt)
    pts,_=P.project(x,k,e)
    uv=np.floor(pts+.5).astype('i8')
    at=ok[uv[:,1].clip(0,v.height-1),uv[:,0].clip(0,v.width-1)]
    f=z['kind']==P.FREE
    return dict(kind=z['kind'],stable=z['stable'],free=f&at,dz=z['dz'],residual=z['residual'])
def combine(s):
    return {k:np.stack([x[k] for x in s]) for k in s[0]}
def support(own,other):
    single=lambda a:a.sum(0).astype('u1')
    strong=single(own['stable']);seen=single(own['kind']==P.SAME)
    same=single(other['kind']==P.SAME)
    clash=own['free'].any(0)|other['free'].any(0)
    own_free=(own['kind']==P.FREE).any(0)
    occ=single(other['kind']==P.BEHIND)
    safe=~clash&~own_free
    err=np.where(own['kind']==P.SAME,own['residual'],0.).sum(0)/np.maximum(1,seen)
    assert (strong<=seen).all() and np.isfinite(err).all()
    return dict(seen=seen,strong=strong,safe=safe,own_free=own_free,cross_free=other['free'].any(0),
        same=same,verified=single(other['stable']),behind=occ,lack=single(other['kind']==P.MISS),
        residual=err.astype('f4'),weak=safe&(strong==1),dual=safe&(strong>=2))
def count(n,key,a):
    stable=a['dual'];solo=a['weak'];other=a['same']
    return dict(scan=n,arm=key,count=len(a['seen']),own2=int((a['strong']>=2).sum()),safe=int(a['safe'].sum()),
       clash=int(a['cross_free'].sum()),dual=int(stable.sum()),single=int(solo.sum()),common=int((stable&(other>0)).sum()),
       orphan=int((stable&(other==0)).sum()),orphan1=int((solo&(other==0)).sum()),
       unknown=int((stable&(other==0)&(a['lack']>0)).sum()),behind=int((stable&(other==0)&(a['behind']>0)).sum()))
def descriptors(n,tag,pin,src):
    return dict(scan=n,tag=tag,branch=pin,parent=FULL,photos=src,source=list(rec.INPUTS),
                profile=F.CONFIG,**R.meta(__file__,F.__file__))
@torch.no_grad()
def run(n,t):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    x,w,a,pin=parents(n);fields={'Full':x.obj,'Crop':a}
    k,e,photos,_=eq.gettrip(n,'Native')
    assert len(photos)==3 and np.array_equal(x.E,e)
    proof=[R.digest(y) for y in photos];d=root(t)/f'scan{n}';req=descriptors(n,t,pin,proof)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    pos={key:sh.numpy(b['xyz']) for key,b in fields.items()}
    gates={(i,j):[] for i in fields for j in fields}
    details=[]
    for i,vid in enumerate(rec.INPUTS):
        photo=photos[i];v=P.View('sensor',k[i],e[i],1200,1600,'source',vid)
        assert photo.shape==(1200,1600,3)
        for renderer,obj in fields.items():
            out=R.cpu(R.render(obj,v))
            for candidate in fields:
                obs=evidence(pos[candidate],v,out,photo)
                gates[candidate,renderer].append(obs)
                details.append(dict(scan=n,view=vid,candidate=candidate,renderer=renderer,
                    good=int(obs['stable'].sum()),free=int(obs['free'].sum()),same=int((obs['kind']==P.SAME).sum()),
                    image=R.digest(out['rgb']),median=R.digest(out['z']),ids=R.digest(out['id'])))
            del out;gc.collect()
    files=[d/'request.json'];summ=[];checks={};raw={}
    for name,other in [('Full','Crop'),('Crop','Full')]:
        own=combine(gates[name,name]);alt=combine(gates[name,other])
        raw[name]=support(own,alt)
        if name=='Full':raw[name]['legacy']=w['stable2']
        f=d/(name+'.npz')
        with rec.produce(f) as fp:np.savez_compressed(fp,**raw[name])
        with np.load(f,allow_pickle=False) as b:assert L.digest(dict(b))==L.digest(raw[name])
        checks[name]=L.digest(raw[name]);files.append(f)
        summ.append(count(n,name,raw[name]))
        print('LATTICE',n,name,summ[-1]['dual'],summ[-1]['orphan'],summ[-1]['unknown'],flush=True)
    for label,rows in [('points',summ),('projection',details)]:
        f=d/(label+'.csv');rec.table(f,rows);files.append(f)
    rec.seal(d,req,files,identity=checks,elapsed=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
def seal(t):
    pins={};stats=[]
    for n in DEV:
        p=root(t)/f'scan{n}';z=rec.verify(p);a=z['request']
        assert a['scan']==n and a['tag']==t and a['parent']==FULL and a['branch']['receipt']==MATCH[str(n)]
        assert a['profile']==F.CONFIG and len(a['photos'])==3 and len(table(p/'projection.csv'))==12
        for name in ('Full','Crop'):
            with np.load(p/(name+'.npz'),allow_pickle=False) as f:assert L.digest(dict(f))==z['identity'][name]
        pins[str(n)]=rec.sha(p/'verified.json');stats+=table(p/'points.csv')
    assert len(stats)==8
    d=root(t)/'sealed';q=dict(tag=t,scans=pins,parent=FULL,crop=MATCH,**R.meta(__file__,F.__file__))
    rec.table(d/'points.csv',stats);rec.seal(d,q,[d/'points.csv']);rec.verify(d,q)
    print('LATTICE_LOCK',rec.sha(d/'verified.json'),flush=True)
def load(n,t,h):
    p=root(t)/'sealed';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request'];assert q['parent']==FULL and q['crop']==MATCH
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    d=root(t)/f'scan{n}';rec.match(d/'verified.json',q['scans'][str(n)])
    z=rec.verify(d);x,w,a,pin=parents(n)
    assert z['request']['branch']==pin and z['request']['profile']==F.CONFIG
    u={}
    for name in ('Full','Crop'):
        with np.load(d/(name+'.npz'),allow_pickle=False) as f:u[name]=dict(f)
        assert L.digest(u[name])==z['identity'][name]
    assert np.array_equal(w['stable2'],u['Full']['legacy'])
    return x,a,u
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['test','fit','seal'])
    p.add_argument('--scan',nargs='+',type=int,choices=DEV,default=list(DEV));p.add_argument('--tag',default='pair1')
    a=p.parse_args();assert __debug__
    if a.step=='seal':seal(a.tag)
    elif a.step=='test':
        for n in a.scan:
            data,e,pin=matched(n)
            _,_,ee,_,_,_,_=F.field(n)
            np.testing.assert_allclose(e,ee,atol=2.e-6,rtol=0.)
            print('LATTICE_INPUT',n,pin['data'][:12],float(np.max(abs(e-ee))),flush=True)
    else:
        R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()

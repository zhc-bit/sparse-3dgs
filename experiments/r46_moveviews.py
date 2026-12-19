"""R46A. Replay the matched R42E parent and assess reloadable extra surfaces."""
from . import r46_moveseal as S,r46_score as A,r44_effects as effect
from .r46_moveseal import G,R,B,P,L,rec,sh,rk,SIX,PARENTS,ARMS,CAP,torch,np,argparse,meta
from .r46_score import V,Zones,io,cv2
from .r32_motion import arr
import time,gc,csv
FIG=(1,29,47)
def resources(n,arm,t,seal):
    # Call from inside G.scope(arm,t). All model metadata must match the book.
    scene=S.verify(arm,t,seal)['scenes'][str(n)]
    p=G.place(n,arm,t);rec.match(p/'verified.json',scene['source'])
    q,state,part=R.load_saved(p);base=R.gpu(state)
    assert q['request']['parent']['field']==scene['field'] and state.fingerprint==scene['parent']
    field,median,v,_=G.files(n,arm);assert v['mesh']['sha']==scene['mesh']
    with np.load(median,allow_pickle=False) as f:K,E,Z=[f[k] for k in ('K','E','z')]
    dev=B.aperture.engine(n,t+'Score');models={};ids={};rows=[]
    for key in ARMS:
        r=scene['branches'][key]
        d=B.outdir(n,t,CAP,key);rec.match(d/'verified.json',r['receipt']);a=rec.verify(d)
        assert a['identity']==r['identity'] and a['request']['parent']==scene['source']
        raw=rk.arr(rec.match(d/'layer.npz',r['asset']));assert L.digest(raw)==r['identity']
        obj=B.restore(raw);assert len(obj['row'])==r['count'];models[key]=obj
        B.aperture.attach(obj,base,part['stable2'],dev)
        ids[key]=B.table(len(base['xyz']),raw['row']).ids
        for i,(k,e,z) in enumerate(zip(K,E,Z)):
            view=P.View('work',k,e,504,672,'source',rec.INPUTS[i])
            image=live(base,view,obj,key)
            assert sh.numpy(image['z']).tobytes()==z.tobytes()
            rows.append(dict(scan=n,parent=arm,key=key,view=rec.INPUTS[i],mesh=scene['mesh'],median=scene['median'],depth=V.msha(image['z'])))
    return scene,base,models,ids,rows,K,E,Z
def live(parent,v,z,key):
    cam,g=R.forward(parent,v)
    u=B.weights(z,v,B.modes(key))['Local']
    return B.render(v,cam,B.combine(g,z,u))
def dst(arm,t,n,sub='views2'):
    assert n in SIX and arm in PARENTS and t.isalnum() and sub.isalnum()
    return rec.checked(rec.base(46)/'results'/('46A-'+sub)/arm/t/f'scan{n}')
def once(n,arm,key,d,req,v,ka,e,im,y,sets,labels,ref,base,z,ids):
    if (d/'verified.json').exists():
        r=rec.verify(d,req);assert r['view']==v;return r
    d.mkdir(parents=True,exist_ok=True)
    start=R.now();view=P.View('score',ka,e,1200,1600,'readout',-1)
    o=live(base,view,z,key);dt=R.now()-start
    dig={k:V.msha(o[k]) for k in ('z','alpha','rgb','id')}
    fg=sets['fg'][0];yes=fg&(y>0)
    metrics=V.measure(n,key,v,dt,o['rgb'],o['z'],o['alpha'],im,y,sets)
    regions,stat,pic=V.records(n,key,v,labels,o,ref,y,im,fg)
    for r in metrics:
        r['miss_rate']=r['miss']/r['n']
        if r['part']=='fg':r.update(stat)
    V.checkrows(metrics,regions)
    mask=lambda q:arr(q[yes])
    items=effect.transitions(arr(labels%8),mask(y),mask(ref['z']),mask(o['z']),mask(ref['id']),mask(o['id']),ids['uid'],ids['layer'])
    test=effect.reduce(items);m,=[r for r in metrics if r['part']=='fg']
    assert test['n']==m['n']
    for k in ('L5','L200','H5','H20'):
        metric=m[k]/m['n'] if k in ('H5','H20') else m[k]
        assert abs(metric-test[k])<1e-6,(n,key,v,k,m[k],test[k])
        if k in ('H5','H20'):assert m[k]==sum(q[k] for q in items)
    rows=[dict(scan=n,arm=arm,key=key,camera=v,zone=label,**q) for label,q in zip(V.ZONES,items)]
    files=V.archive(d,o,pic)
    if v in FIG:
        with rec.produce(d/'evidence.npz') as f:
            np.savez_compressed(f,z=arr(o['z']),alpha=arr(o['alpha']),error=pic,depthChanged=np.packbits(mask(ref['z'])!=mask(o['z'])),
                valid=np.packbits(arr(yes)),zone=arr(labels).astype('u1'))
        files['evidence.npz']=rec.sha(d/'evidence.npz')
    rec.put(d/'verified.json',dict(request=req,view=int(v),files=files,sha=dig,metrics=metrics,zones=regions,effects=rows))
    return rec.verify(d,req)
@torch.no_grad()
def score(n,arm,t,seal):
    d=dst(arm,t,n)
    s0=R.now();torch.cuda.reset_peak_memory_stats()
    scene,base,models,ids,links,_,_,_=resources(n,arm,t,seal)
    early=rec.base(42)/f'results/42E/views/scan{n}'/arm
    info=rec.read(early/'verified.json')
    assert info['views']==25
    old={int(r['view']):r for r in S.fetch(rec.match(early/'hash.csv',info['files']['hash.csv']))}
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    bank,proof,_,hh=V.bank34(n,SIX,rt);assert len(bank)==25 and set(old)==set(x[0] for x in bank)
    zones=Zones(n)
    req=dict(scan=n,aperture=arm,tag=t,seal=seal,parent=scene['field'],prior=rec.sha(early/'verified.json'),manifest=hh,
        sources=zones.hashes,figure=list(FIG),**G.protocol(__file__,S.__file__,V.__file__,A.__file__,effect.__file__))
    rec.put(d/'camera-evidence.json',dict(proof=proof,request=req));rec.table(d/'grid-link.csv',links)
    jobs={key:dict(**req,arm=key,model=scene['branches'][key]) for key in ARMS}
    records={key:[] for key in ARMS};audit=[]
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        valid=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),valid);common=V.add_domain(sets,labels,valid)
        a=P.View('score',k,e,1200,1600,'readout',-1)
        prev=R.render(base,a);h={u:V.msha(prev[u]) for u in ('z','rgb','alpha','id')}
        assert all(old[v][u]==q for u,q in h.items()),(n,arm,v,'parent',[(u,old[v][u]==q) for u,q in h.items()])
        audit.append(dict(scan=n,aperture=arm,view=v,**h))
        for key in ARMS:
            x=once(n,arm,key,d/key/f'v{v:02d}',jobs[key],v,k,e,im,y,common,labels,prev,base,models[key],ids[key])
            records[key].append(x)
        if (j+1)%5==0:print('TRANSFER_VIEWS',arm,n,j+1,round(R.now()-s0,3),flush=True)
    rec.table(d/'replay.csv',audit)
    files=[d/f for f in ('grid-link.csv','camera-evidence.json','replay.csv')]
    for key in ARMS:
        f=d/key
        if not (f/'verified.json').exists():V.finish(n,key,f,jobs[key],records[key])
        q=rec.verify(f,jobs[key]);assert q['views']==25
        rec.table(f/'changes.csv',[r for v in records[key] for r in v['effects']])
        files.extend([f/'verified.json',f/'changes.csv'])
    if not (d/'verified.json').exists():
        rec.seal(d,req,files,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-s0,count=len(ARMS)*25)
    rec.verify(d,req);print('READ46A',arm,n,rec.sha(d/'verified.json'),flush=True)
def main(fn):
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True)
    ap.add_argument('--scan',type=int,nargs='+',choices=SIX,required=True);ap.add_argument('--seal',required=True)
    ap.add_argument('--aperture',choices=PARENTS,required=True);a=ap.parse_args()
    R.setup();cv2.setNumThreads(1)
    with G.scope(a.aperture,a.tag):
        for n in a.scan:fn(n,a.aperture,a.tag,a.seal);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main(score)

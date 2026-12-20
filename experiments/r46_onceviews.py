"""46H fixed camera audit. All models are sealed before the readout."""
from . import r46_oncelock as D,r46_oncerefit as F,r46_default as K,r46_colorread as A
from .r46_colorread import R,G,rec,sh,k,SIX,np,torch,cv2,Path,argparse,gc,V,Zones,io,csv
from statistics import mean
ARMS=('Once','Refit','SH1','History')
def table(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def inputs(n,t,h,c,g):
    a=D.locked(t,h)[str(n)]['Native']
    p=D.root(t,'refit')/('card'+g);rec.match(p/'verified.json',c);q=rec.verify(p)['request']
    assert q['source']==h and q['device']==g
    for u,v in q['code'].items():rec.match(Path(__file__).parent/u,v)
    d=p.parent/f'scan{n}';rec.match(d/'verified.json',q['scans'][str(n)])
    v=rec.verify(d);assert v['request']['base']==a and v['request']['seal']==h
    raw=sh.read(D.artifact(n,'Native',a,'field.npz'));once=sh.tensors(raw)
    assert sh.geo_digest(raw)==a['geometry']
    single=sh.tensors(sh.read(d/'SH1.npz',raw))
    if 'SH3.npz' in v['files']:new=sh.tensors(sh.read(d/'SH3.npz',raw))
    else:
        assert rec.read(d/'SH3-identical.json')['parent']==a['files']['field.npz']['sha']
        assert all(int(x['different'])==0 for x in table(d/'coeff.csv'));new=once
    for k0 in sh.GEOMETRY:
        assert torch.equal(once[k0],new[k0]) and torch.equal(once[k0],single[k0])
    assert sh.degree(single)==1 and sh.degree(new)==sh.degree(once)==3
    history,orig=K.load(n);r=A.dst(n,K.NATIVE,K.COLOR)
    prior=rec.verify(r);assert prior['request']['lock']==K.COLOR_LOCK
    replay={int(x['view']):x for x in table(r/'replay.csv') if x['key']=='SH3'}
    assert len(replay)==25
    return dict(Once=once,Refit=new,SH1=single,History=history),a,orig,replay,prior['request']['manifest'],rec.sha(r/'verified.json')
@torch.no_grad()
def run(n,t,h,c,g):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    methods,a,old,witness,manifest,oldhash=inputs(n,t,h,c,g)
    dst=V.target(SIX);assert V.ready(SIX)==io.read(dst/'eligibility.json')
    bank,_,_,hh=V.bank34(n,SIX,dst);assert hh==manifest and len(bank)==25
    zones=Zones(n)
    req=dict(scan=n,tag=t,device=g,source=h,refit=c,model=a,historical=old,reference=oldhash,
          truth=hh,proof=zones.hashes,**G.protocol(__file__,D.__file__,F.__file__,K.__file__,A.__file__,V.__file__))
    d=D.root(t,'read')/f'scan{n}'
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    files=[d/'request.json'];pixels=[];metrics=[];proof=[];areas=[]
    for v,ka,e,im,y,sets in bank:
        good=sets['fg'][0]&(y>0);labels=zones.camera(ka,e,y.double(),good)
        masks=V.add_domain(sets,labels,good);camera=R.P.View('score',ka,e,1200,1600,'readout',-1)
        renders={};sig={}
        for name,obj in methods.items():
            t0=R.now();u=R.render(obj,camera);dt=R.now()-t0;renders[name]=u
            sig[name]={k:V.msha(u[k]) for k in ('rgb','id','z','alpha')}
            if name=='History':assert all(witness[v][k]==s for k,s in sig[name].items())
            elif name!='Once':assert all(sig[name][k]==sig['Once'][k] for k in ('z','alpha','id'))
            proof.append(dict(scan=n,camera=v,arm=name,**sig[name]))
            rows=V.measure(n,name,v,dt,u['rgb'],u['z'],u['alpha'],im,y,masks)
            assert len(rows)==3
            for r in rows:r.update(miss_rate=r['miss']/r['n'],hit5=r['within5']/r['n'])
            metrics+=rows
        once=renders['Once'];b=renders['Refit'];o=renders['History']
        to8=lambda x:(x.clamp(0.,1.)*255.).round().byte()
        err=(once['rgb']-b['rgb']).abs()
        pixels.append(dict(scan=n,camera=v,identical=int(sig['Refit']==sig['Once']),
             rgb_max=float(err.max()),rgb_mean=float(err.double().mean()),bytes_changed=int((to8(once['rgb'])!=to8(b['rgb'])).sum()),
             drift=int((o['id']!=once['id']).sum()),dz=float((o['z']-once['z']).abs().max())))
        areas+=V.records(n,'Once',v,labels,once,o,y,im,masks['fg'][0])[0]
        del renders,once,b,o,u
    assert len(metrics)==300 and len(pixels)==25 and len(proof)==100
    report=[]
    for part in ('fg','whole','common'):
        sets={a:[x for x in metrics if x['part']==part and x['arm']==a] for a in methods}
        assert all(len(v)==25 for v in sets.values())
        for i,b in enumerate(sets['Once']):
            for k,r in sets.items():
                z=r[i]
                assert all(z[x]==b[x] for x in ('camera','n','pixels','windows'))
                if k!='History':assert all(z[x]==b[x] for x in ('L200','L5','miss','within5'))
        for k,r in sets.items():
            x=dict(scan=n,part=part,arm=k)
            for field in ('L200','L5','psnr','ssim','hit5','miss_rate','mse'):
                x[field]=mean(z[field] for z in r)
                x['max_'+field]=max(abs(z[field]-u[field]) for z,u in zip(r,sets['Once']))
            report.append(x)
    for name,rows in [('summary',report),('pixels',pixels),('hash',proof),('metrics',metrics),('areas',areas)]:
        p=d/(name+'.csv');rec.table(p,rows);files.append(p)
    rec.seal(d,req,files,total=R.now()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('ONCE_VIEWS',n,sum(x['identical'] for x in pixels),max(x['rgb_max'] for x in pixels),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--card',choices=D.W.PART,required=True)
    p.add_argument('--seal',required=True);p.add_argument('--refit',required=True);q=p.parse_args()
    assert __debug__;R.setup();cv2.setNumThreads(1);R.renderer.check_id()
    with G.scope('Native','move1'):
        for n in D.W.PART[q.card]:run(n,q.tag,q.seal,q.refit,q.card);gc.collect();torch.cuda.empty_cache()

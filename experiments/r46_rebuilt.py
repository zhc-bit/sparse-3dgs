"""46D3. Lock all first cold-start products, and compare training inputs and fitted states.
This side of the lock cannot score novel cameras, scanner distances or quality metrics.
"""
from . import r46_timeaudit as audit
from .r46_timeaudit import G,rec,SIX,Path,LAB,BANK,np,time,argparse
import gc,os,csv
QUAL=G.ROOT
COHORT='Cohort46'
COMMIT='73eade53ffab6b0651e761ad892dd6963d85a3b4'
TABLE={'K':'Krebuild','Native':'Native','M0':'M0','M1':'M1'}
ARMS=tuple(TABLE)
MESH={'Krebuild':('K','surface.ply'),'Native':('Native','surface.ply'),
      'M0-grid':('M0','common.ply'),'M1-grid':('M1','common.ply'),
      'M0-official':('M0','official.ply'),'M1-official':('M1','official.ply')}
def root(tag,stage='state'):
    assert tag.isalnum() and stage in ('state','lock','read','geo','report','volume')
    return rec.checked(rec.base(46)/'results'/('46D-rebuilt-'+stage)/tag)
def trial(n,arm):
    assert n in SIX and arm in TABLE
    return rec.checked(LAB/f'{COHORT}-{n}-{arm}-c1')
def home(n,arm):return rec.checked(trial(n,arm)/'cold/products')
def product(n,arm):
    d=trial(n,arm);r=rec.read(d/'monitor.json');req=r['request']
    assert req['tag']==d.name and req['arm']==arm and req['scan']==n and req['cold']==1 and req['warm']==0
    assert req['commit']==COMMIT and r['exclusive'] and not r['errors'] and len(r['records'])==1
    receipt=r['receipts']
    a=rec.read(d/'cold/verified.json',receipt['cold/verified.json'])
    f=rec.read(d/'cold/retained.json',receipt['cold/retained.json'])
    assert f['measurement']==receipt['cold/verified.json'] and f['post']>=f['end']-1.e-5
    assert a['request']['repeat']==0 and a['request']['scan']==n and a['request']['arm']==arm
    z=f['products'];out=a['result'];k=arm in ('K','Native')
    assert z['field.npz' if k else 'model.ply']['sha']==out['model']
    assert z['surface.ply' if k else 'common.ply']['sha']==out['mesh']
    if k:
        assert len(z)==10 and z['volume.npz']['sha']==out['extension']['volume']['sha']
        assert z['overlay.json']['sha']==out['extension']['request']
    else:assert len(z) in (3,4) and z['official.ply']['sha']==out['native_mesh']
    assert f['bytes']==sum(x['size'] for x in z.values())
    for name,value in z.items():
        p=home(n,arm)/name
        assert p==p.resolve(strict=True) and Path(name).name==name and p.stat().st_size==value['size']
        assert receipt['cold/products/'+name]==value['sha']
    return dict(scan=n,arm=arm,prior=TABLE[arm],files=z,points=out['points'],bytes=f['bytes'],
         monitor=rec.sha(d/'monitor.json'),stored=receipt['cold/retained.json'],measured=f['measurement'])
def artifact(n,arm,entry,name):
    key=entry['files'][name]
    assert entry['scan']==n and entry['arm']==arm and name==Path(name).name
    p=rec.match(home(n,arm)/name,key['sha']);assert p.stat().st_size==key['size']
    return p
def metric(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and a.size
    assert np.isfinite(a).all() and np.isfinite(b).all()
    d=np.abs(a.astype('f8')-b.astype('f8'))
    return dict(entries=int(a.size),different=int((a!=b).sum()),mae=float(d.mean()),
       rms=float(np.sqrt((d*d).mean())),max=float(d.max()),old=audit.digest(a),new=audit.digest(b))
def compare(n,arm,entry):
    orig,med,old,oldhash=G.files(n,TABLE[arm])
    get=lambda f:artifact(n,arm,entry,f)
    new=rec.read(get('complete.json'))
    assert new['mode']==old['mode']=='K' and not new['video']
    info=dict(scan=n,arm=arm)
    vals=dict(**info,original=oldhash,run=entry['files']['complete.json']['sha'],exact_input=int(new['inputs']==old['inputs']))
    st=[];rays=[]
    for k in sorted(old['inputs']):
        assert k in new['inputs']
        vals['same_'+k]=int(old['inputs'][k]==new['inputs'][k])
    for src in (orig,get('field.npz')):
        q=G.k.points.read(src)
        assert len(q['xyz'])==3*504*672
        del q
    for f,m in (('field.npz','field.npz'),('Atlas/state.npz','state.npz'),('median.npz','median.npz')):
        src=rec.match(orig.parent/f,old['files'][f]);dest=get(m)
        assert new['files'][f]==entry['files'][m]['sha']
        with np.load(src,allow_pickle=False) as a,np.load(dest,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for k in sorted(a.files):
                x,y=a[k],b[k];stats=metric(x,y);st.append(dict(**info,file=f,array=k,**stats))
                if m=='field.npz' and k=='xyz':
                    assert x.shape==(1016064,3)
                    l=np.linalg.norm(x.astype('f8')-y.astype('f8'),axis=1)*1.e3
                    vals.update(moved=int((l>0).sum()),over1mm=int((l>1).sum()),mean_mm=float(l.mean()),
                         median_mm=float(np.median(l)),p95_mm=float(np.quantile(l,.95)),max_mm=float(l.max()))
                if m=='field.npz' and k=='origin':
                    # This is a fitted mean viewing direction used with the colour coefficients.
                    # It is not a camera centre, pixel ID, or immutable spatial origin.
                    assert x.shape==y.shape==(1016064,3)
                    vals['origin_mae']=stats['mae']
                    vals['max_norm_origin']=float(max(np.linalg.norm(x,axis=1).max(),np.linalg.norm(y,axis=1).max()))
                    assert vals['max_norm_origin']<1.001
                if m=='median.npz':
                    if k!='z':assert stats['different']==0
                    else:
                        assert x.shape==(3,504,672) and (x>=0.).all() and (y>=0.).all()
                        for cam,u,v in zip([22,25,28],x,y):
                            o=u>.01;r=v>.01;both=o&r
                            dz=abs(u[both].astype('f8')-v[both].astype('f8'))*1.e3
                            assert dz.size and o.sum()+np.sum(r&~o)-np.sum(o&~r)==r.sum()
                            rays.append(dict(**info,view=cam,old=int(o.sum()),new=int(r.sum()),both=int(both.sum()),
                                gained=int(np.sum(r&~o)),lost=int(np.sum(~r&o)),changed=int((u!=v).sum()),
                                different=int((dz>0.).sum()),over5=int((dz>5.).sum()),over20=int((dz>20.).sum()),
                                mae_mm=float(dz.mean()),p95_mm=float(np.quantile(dz,.95)),max_mm=float(dz.max())))
                del x,y
    assert len(rays)==3
    for k in ('solver.csv','color.csv'):
        assert rec.sha(get(k))==new['files'][k]
        vals['equal_'+k.split('.')[0]]=int(new['files'][k]==old['files'][k])
    overlay=rec.read(get('overlay.json'));assert overlay['request']['scan']==n
    assert overlay['files']['layer.npz']==entry['files']['layer.npz']['sha']
    obj=G.rk.arr(get('layer.npz'));assert G.L.digest(obj)==overlay['identity']
    count=len(obj['row']);assert count==overlay['summary'][0]['live']<=G.CAP
    vals.update(extra=count,vertices=int(new['mesh']['vertices']),old_vertices=int(old['mesh']['vertices']))
    assert 'mean_mm' in vals
    return vals,st,rays
def state(n,arm,tag,parents,books):
    t=time.monotonic();d=root(tag)/f'scan{n}'/arm
    entry=product(n,arm);key=TABLE[arm]
    req=dict(tag=tag,entry=entry,previous=QUAL,**G.protocol(__file__,audit.__file__))
    if (d/'verified.json').exists():
        rec.verify(d,req);return rec.sha(d/'verified.json')
    rec.put(d/'request.json',req)
    ref,pin=audit.obtain(n,arm,parents[str(n)])
    vals,_=audit.one(COHORT,n,arm,1,parents,books,ref,pin);v,=vals
    assert v['seal']==entry['monitor'] and v['run']==COMMIT and v['model_sha']==entry['files']['field.npz' if key in G.PARENTS else 'model.ply']['sha']
    rows={'timing':vals}
    if key in G.PARENTS:
        y,a,b=compare(n,arm,entry);rows.update(summary=[y],arrays=a,rays=b)
        assert y['extra']==v['live'] and y['vertices']==v['vertices']
        print('REBUILT_K',n,arm,y['exact_input'],round(y['mean_mm'],5),round(y['p95_mm'],5),
            sum(x['over5'] for x in b),y['extra'],v['delta_live'],flush=True)
    else:
        print('REBUILT_M',n,arm,v['initial'],v['sfm_changes'],v['model'],v['mesh'],v['official_exact'],flush=True)
    files=[d/'request.json']
    for name,a in rows.items():
        p=d/(name+'.csv');rec.table(p,a);files.append(p)
    rec.seal(d,req,files,seconds=time.monotonic()-t)
    rec.verify(d,req);return rec.sha(d/'verified.json')
def lock(t):
    primary={};inputs={};frozen=[]
    for n in SIX:
        group={};primary[str(n)]=group
        for arm in ARMS:
            d=root(t)/f'scan{n}'/arm;r=rec.verify(d);entry=r['request']['entry']
            assert entry==product(n,arm) and r['request']['previous']==QUAL
            assert r['request']['code']['r46_rebuilt.py']==rec.sha(Path(__file__).resolve())
            for f in entry['files']:artifact(n,arm,entry,f)
            inputs[str(n)+'-'+arm]=rec.sha(d/'verified.json')
            group[arm]=entry
            frozen.append(dict(scan=n,arm=arm,monitor=entry['monitor'],retained=entry['stored'],model=entry['points'],bytes=entry['bytes']))
    assert len({x['monitor'] for x in frozen})==len(frozen)==24
    dest=root(t,'lock');req=dict(tag=t,previous=QUAL,inputs=inputs,models=primary,**G.protocol(__file__,audit.__file__))
    rec.put(dest/'request.json',req);rec.table(dest/'models.csv',frozen)
    rec.seal(dest,req,[dest/'request.json',dest/'models.csv'])
    rec.verify(dest,req);print('D3_SEAL',rec.sha(dest/'verified.json'),flush=True)
def locked(t,h):
    d=root(t,'lock');rec.match(d/'verified.json',h);r=rec.verify(d)['request']
    assert r['previous']==QUAL and len(r['inputs'])==24 and set(r['models'])==set(map(str,SIX))
    assert r['code']['r46_rebuilt.py']==rec.sha(Path(__file__).resolve())
    return r['models']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=SIX);p.add_argument('--arms',nargs='+',choices=ARMS)
    p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:assert not a.arms and not a.scan;lock(a.tag)
    else:
        raw,books=audit.bank()
        for n in a.scan:
            for arm in a.arms:
                state(n,arm,a.tag,raw,books);gc.collect()

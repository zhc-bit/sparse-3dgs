"""46K5 separate predictions, first products and timing. No novel cameras here."""
from . import r46_kmonitor as W,r46_rowengine as D,r46_default as K
from .r46_rowengine import rec,sh,Path,np
import statistics as st,csv,argparse
SIX=W.SIX
RUN='14258018dc826a336e88c785137790626fc0b2d8'
MESH={'Native':('Native','surface.ply')}
def root(tag,stage):
    assert tag.isalnum() and stage in ('geo','lock','read','time','report','refit')
    return rec.checked(W.BASE/tag/stage)
def trial(t,n,i):return rec.checked(W.folder(t,n,i))
def asset(t,n,file):
    assert file in (*D.PRODUCT,'median.npz','surface.ply','profile.json','triplet.json','complete.json')
    return rec.checked(trial(t,n,1)/'cold/products'/file)
def entry(t,n):
    d=trial(t,n,1);r=W.recheck(d);q=r['request']
    assert q['commit']==RUN and q['scan']==n and q['cold']==1 and q['warm']==0 and n in W.PART[q['gpu']]
    a=rec.read(d/'cold/verified.json',r['receipts']['cold/verified.json'])
    b=rec.read(d/'cold/retained.json',r['receipts']['cold/retained.json'])
    req=a['request'];res=a['result']
    assert b['measurement']==r['receipts']['cold/verified.json'] and b['all'] and b['post']>=b['end']-1.e-5
    assert req['config']==res['profile']==D.identity() and req['repeat']==0 and req['arm']=='Native'
    assert req['scan']==n and req['source']==RUN and res['steps']==K.STEPS and res['degree']==3
    f=rec.read(asset(t,n,'complete.json'),res['base_complete'])
    assert f['identity']['arm']=='Native' and f['inputs']==res['source'] and f['video']==0
    assert rec.read(asset(t,n,'triplet.json'))['aperture']=='rectified'
    idx=rec.match(asset(t,n,'field.json'),res['model'])
    v,record=D.arrays(idx.parent,res['model'])
    assert record['count']==1016064 and record['stat']['literal']==0 and sh.geo_digest(v)==res['geometry']
    assert sum(asset(t,n,k).stat().st_size for k in D.PRODUCT)==res['model_bytes']
    assert all(rec.sha(asset(t,n,k))==b['products'][k]['sha'] for k in D.PRODUCT)
    assert res['model']==f['field']['sha'] and res['mesh']==f['mesh']['sha']
    rec.match(asset(t,n,'surface.ply'),res['mesh'])
    with np.load(asset(t,n,'median.npz'),allow_pickle=False) as data:
        assert data['z'].shape==(3,504,672) and data['K'].shape==(3,3,3) and data['E'].shape==(3,4,4)
    return dict(tag=t,scan=n,monitor=rec.sha(d/'monitor.json'),measured=b['measurement'],source=req['input'],
          files=b['products'],gpu=q['gpu'],geometry=res['geometry'],profile=req['config'],hw=q['hardware'])
def lock(t,g):
    scans=W.PART[g];models={str(n):dict(Native=entry(t,n)) for n in scans}
    p=root(t,'lock')/g
    assert len({v['Native']['hw'] for v in models.values()})==1
    req=dict(tag=t,device=g,models=models,source=RUN,default=K.profile(),
        code=rec.sha(Path(__file__)),watch=W.code())
    rec.put(p/'request.json',req);rec.seal(p,req,[p/'request.json']);rec.verify(p,req)
    print('DIRECT_LOCK',g,rec.sha(p/'verified.json'),flush=True)
def locked(t,h):
    a=[g for g in W.PART if (root(t,'lock')/g/'verified.json').is_file() and rec.sha(root(t,'lock')/g/'verified.json')==h]
    g,=a;q=rec.verify(root(t,'lock')/g)['request']
    assert q['tag']==t and q['device']==g and q['source']==RUN and q['watch']==W.code()
    assert q['default']==K.profile() and set(q['models'])==set(map(str,W.PART[g]))
    assert q['code']==rec.sha(Path(__file__))
    return q['models']
def artifact(n,arm,v,file):
    assert v['scan']==n and arm=='Native' and v['profile']==D.identity()
    p=asset(v['tag'],n,file)
    assert p.stat().st_size==v['files'][file]['bytes']
    return rec.match(p,v['files'][file]['sha'])
def time_rows(t,n,model):
    a=[]
    for i in (1,2,3):
        d=trial(t,n,i);v=W.recheck(d);q=v['request']
        assert q['commit']==RUN and q['cold']==i and q['scan']==n and q['tag']==t
        assert q['hardware']==model['hw'] and q['gpu']==model['gpu']
        for j in range(1+q['warm']):
            part='warm'+str(j) if j else 'cold';f=part+'/verified.json'
            z=rec.read(d/f,v['receipts'][f]);u=z['result'];r=z['request'];ev=z['events']
            assert u['profile']==model['profile'] and r['input']==model['source'] and r['repeat']==j
            if i==1:assert not j and v['receipts'][f]==model['measured']
            if not a:reference=u['source']
            keys=['weights','load_native','depth_flow','position','measure','remeasure','graph','extinction',
                  'geometry_checks','appearance_input','colour','field_verify','field','common','receipts']
            table={k:ev[k]['elapsed'] for k in keys}
            assert all(table[r0]>=table[l] for l,r0 in zip(keys,keys[1:]))
            assert u['grid_s']==table['common'] and z['elapsed']>=table['receipts']
            a.append(dict(scan=n,gpu=q['gpu'],cold=i,warm=j,mode='resident' if j else 'cold',seal=rec.sha(d/'monitor.json'),
                measured=v['receipts'][f],field_sha=u['model'],geometry=u['geometry'],same_geo=int(u['geometry']==model['geometry']),
                same_model=int(u['model']==model['files']['field.json']['sha']),same_front=int(reference==u['source']),
                mesh=u['mesh'],same_mesh=int(u['mesh']==model['files']['surface.ply']['sha']),points=u['points'],
                vertices=u['vertices'],bytes=u['model_bytes'],peak=u['peak_b']/1.e9,device_peak=v['peak']*1048576/1.e9,
                **table,elapsed=z['elapsed'],fit_s=table['colour']-table['appearance_input'],
                sh_s=table['field']-table['geometry_checks']))
    assert len(a)==6
    return a
def timing(t,g,h):
    a=locked(t,h);rows=[];summary=[]
    for n in W.PART[g]:
        z=time_rows(t,n,a[str(n)]['Native']);rows+=z
        for k in ('cold','resident'):
            v=[r for r in z if r['mode']==k];assert len(v)==3
            q=dict(scan=n,mode=k,first=v[0]['field'])
            for key in ('field','common','elapsed','peak','fit_s','sh_s','weights','depth_flow','colour'):
                q[key]=st.median(r[key] for r in v)
            for key in ('same_geo','same_model','same_front','same_mesh'):q[key]=sum(r[key] for r in v)
            q.update(min_s=min(r['field'] for r in v),max_s=max(r['field'] for r in v));summary.append(q)
    d=root(t,'time')/g;req=dict(tag=t,device=g,seal=h,source=RUN,code=rec.sha(Path(__file__)))
    rec.table(d/'all.csv',rows);rec.table(d/'summary.csv',summary)
    rec.seal(d,req,[d/'all.csv',d/'summary.csv']);rec.verify(d,req)
    print('DIRECT_TIME',g,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','time'])
    p.add_argument('--tag',required=True);p.add_argument('--card',required=True,choices=W.PART);p.add_argument('--seal')
    a=p.parse_args();assert __debug__
    if a.mode=='lock':lock(a.tag,a.card)
    else:timing(a.tag,a.card,a.seal)

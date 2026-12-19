"""Immutable four-scene source-only registry, with a reload audit and a link to
the certified K grid. No held-out image or reference shape is read here.
"""
import numpy as np, csv, argparse
from . import r44_backlayer as B,r44_rear as job,r44_submit as base
from .r44_backlayer import R,ind,L,rec,rk,sh
ARMS=tuple(q if q!='Matched' else 'Matched-'+m for q in B.MODES for m in B.modes(q))
def label(group,release):
    return group if group!='Matched' else 'Matched-'+release
def inspect(X,stable,src,tag,pool,budget,name,close,req):
    n=src['scan']
    p=ind.pathsaved(n,pool);d=B.outdir(n,tag,budget,name)
    q=rec.verify(d);a=q['request']
    assert a['name']==name and a['release']==list(B.modes(name))
    assert a['tag']==tag and a['pool']==pool and a['budget']==budget and a['scan']==n
    assert a['parent']==close and a['source']==src
    assert a['pool_sha']==rec.sha(p/'verified.json')
    assert a['limit']==8 and a['clearance_mm']==5
    assert q['parent_unchanged']==X.fingerprint and src['field']==X.fingerprint
    if name in B.aperture.LAWS or a['commit']=='1be3db543024db596827c8b6650010252760ed7e':
        # Batch B replays the same 36F4/37 ranking under the current train-only code.
        # Match every file against the inventory builder before opening the geometry.
        if name not in B.aperture.LAWS:
            assert a['name'] in ('Pivot','Plane') and a['order']=='Pivot'
            assert a['budget'] in (10160,50803) and a['code']==B.meta(job.__file__)['code']
        for filename,digest in a['code'].items():
            assert digest==req['code'][filename],filename
    else:
        # Previously sealed legacy training releases. Verify the exact original scripts.
        assert a['commit']=='badc070a16583d8bd62413e991049a8a65b2c2a1'
        rev=rec.base(44)/'src'/'badc070a1'
        assert rec.checked(rev/'source-commit.txt').read_text().strip()==a['commit']
        for filename,digest in a['code'].items():
            rec.match(rev/'experiments'/filename,digest)
            if filename not in ('r44_backlayer.py','r44_rear.py'):
                assert digest==req['code'][filename],filename
    raw=rk.arr(d/'layer.npz');proof=rk.arr(d/'proposal.npz');c=rk.arr(d/'contribution.npz')
    assert L.digest(raw)==q['identity']
    state=B.restore(raw,'cpu');i=raw['ix'];row=raw['row']
    if name in B.aperture.LAWS:
        assert state['law']==name and a['order']=='Pivot'
        assert raw['centres'].shape==(24,3) and raw['caps'].shape==(24,len(row))
    assert np.array_equal(c['row'],row) and len(np.unique(row))==len(row)
    assert len(i)<=len(proof['selection'])<=budget
    assert np.isin(i,proof['selection'][~proof['denied']]).all()
    assert np.array_equal(proof['selection_id'][np.searchsorted(proof['selection'],i)],row)
    assert np.array_equal(proof['safe_weight'][np.searchsorted(proof['safe_id'],row)],raw['base'])
    ids=B.table(len(X.ids['uid']),row).ids
    assert (ids['uid'][:len(X.ids['uid'])]==X.ids['uid']).all()
    expected=int(np.sum(stable));assert expected>0
    checks=base.rows(d)
    with (d/'virtual.csv').open(newline='') as f:virtual=list(csv.DictReader(f))
    assert len(virtual)==72*len(a['release']) and len(checks)==36*len(a['release'])
    assert len(q['summary'])==len(a['release'])
    summary=B.summary(n,name,B.modes(name),budget,proof['selection'],state,proof['denied'],
       [dict(**{k:float(x[k]) for k in ('stable','all_z','gained','lost','swapped','z','ids','hits',
           'all_alpha','all_rgb','rgb','alpha')},release=x['release'],role=x['role'],passed=x['passed']=='True') for x in checks],
       [dict(**{k:float(x[k]) for k in ('med_rays','new','lost','raised_new','raised_old','peak_sum','credit')},
             release=x['release'],view=x['view']) for x in virtual],c)
    assert len(q['summary'])==len(summary)
    for old,new in zip(q['summary'],summary):
        assert set(old)==set(new)
        for key,v in old.items():
            if isinstance(v,float):assert abs(new[key]-v)<1.e-8,(key,v,new[key])
            else:assert new[key]==v,(key,v,new[key])
    out={};alive=[]
    for item in summary:
        key=item['release'];col=label(name,key)
        valid=[w for w in checks if w['release']==key]
        assert len(set(w['view'] for w in valid))==36 and sum(w['role']=='source' for w in valid)==12
        assert all(w['passed']=='True' and not int(w['bad']) for w in valid)
        assert all(w['strict']==str(w['role']=='source') for w in valid)
        assert c['weights_'+key].shape==c['median_'+key].shape==(72,len(row))
        alive.append((c['weights_'+key]>0).any(0))
        assert np.isfinite(c['weights_'+key]).all()
        assert item['guard'] and item['live']<=len(row)
        out[col]=dict(name=name,release=key,receipt=rec.sha(d/'verified.json'),identity=q['identity'],
                      request=a['selection'],commit=a['commit'],kept=len(row),net=int(item['live']),
                      fit=q['init_seconds']+q['protected_seconds'],elapsed=q['seconds'],peak=q['peak'],measures=item)
    assert np.stack(alive).any(0).all()
    return out
def seal(a):
    assert a.tag.isalnum() and a.pool.isalnum() and a.edit.isalnum() and len(set(a.arms))==len(a.arms)
    parent=R.sub.book_read('anchor')
    assert parent['stamp']==ind.ORIGIN and parent['request']['arm']=='K'
    cols=[label(k,y) for k in a.arms for y in B.modes(k)]
    req=dict(tag=a.tag,edit=a.edit,pool=a.pool,book='anchor',key='Parent',seal=ind.ORIGIN,parent='run1',
        cap=a.budget,arms=cols,names=a.arms,scans=list(rec.DEV),**B.meta(__file__,job.__file__,base.__file__))
    dest=base.folder(a.tag);scenes={};table=[]
    for n in rec.DEV:
        h=R.location(n,'run1');v,s,part=R.load_saved(h);src=v['request']
        close=rec.sha(h/'verified.json');assert src['scan']==n
        assert src['lock']==ind.ORIGIN and src['prediction']=='Parent' and src['book']=='anchor'
        assert src['proof']==parent['scenes'][str(n)]['candidates']['Parent']['receipt']
        p=ind.pathsaved(n,a.pool);pool=rec.verify(p)
        assert pool['request']['parent']==close and all(pool['request']['source'][k]==x for k,x in src.items() if k in pool['request']['source'])
        source=pool['request']['source']
        assert {'scan','book','prediction','lock','stage','proof','parent','geometry','field','calibration'}==set(source)
        assert all(x==src[k] for k,x in source.items())
        _,q,inputs,K,E,z=R.eq.state(n,'K')
        assert inputs==source['parent']
        candidates={}
        for name in a.arms:
            candidates.update(inspect(s,part['stable2'],source,a.edit,a.pool,a.budget,name,close,req))
        for k,c in candidates.items():
            assert c['measures']['guard']==v['rays']
            table.append(dict(arm=k,receipt=c['receipt'],identity=c['identity'],**c['measures'],
                         fit=c['fit'],elapsed=c['elapsed'],peak=c['peak']))
            print('REGISTERREAR44',n,k,c['kept'],c['net'],c['receipt'],flush=True)
        scenes[str(n)]=dict(parent=dict(source=source,parent=close,pool=rec.sha(p/'verified.json')),base=s.fingerprint,
                            mesh=q['mesh']['sha'],median=inputs['median'],candidates=candidates)
    for k in cols:assert len(set(z['candidates'][k]['commit'] for z in scenes.values()))==1
    rec.put(dest/'inventory.json',dict(request=req,scenes=scenes))
    rec.table(dest/'edits.csv',table)
    rec.seal(dest,req,[dest/'inventory.json',dest/'edits.csv'])
    x=base.read(a.tag)
    assert x['scenes']==scenes
    print('BOOKREAR44',a.tag,len(table),x['stamp'],flush=True)
def load(book,n,key,dev='cuda'):
    sc=book['scenes'][str(n)];r=book['request'];j=sc['candidates'][key]
    d=B.outdir(n,r['edit'],r['cap'],j['name'])
    rec.match(d/'verified.json',j['receipt']);q=rec.verify(d)
    assert q['request']['source']==sc['parent']['source'] and q['identity']==j['identity']
    raw=rk.arr(d/'layer.npz');assert L.digest(raw)==q['identity']
    assert key==label(j['name'],j['release']) and q['request']['name']==j['name']
    return B.restore(raw,dev)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True);p.add_argument('--pool',required=True);p.add_argument('--edit',required=True)
    p.add_argument('--budget',type=int,choices=ind.SIZES,default=25401)
    p.add_argument('--arms',nargs='+',choices=B.MODES,required=True)
    seal(p.parse_args())

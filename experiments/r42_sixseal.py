"""R42E. Enumerate and seal every prediction and reference before scoring.
No reference depth, evaluation results or held-out imagery is read here.
Historical source/grid links are taken from hashed manifests only.
"""
import os,argparse,hashlib,json
from unittest.mock import patch
from pathlib import Path
from . import r42_sixjobs as batch,r42_sixfit as F,r42_sixinputs as S
from .r42_sixinputs import E,ROOT,SIX,io,save,verified,folder
from .r39_state import receipt39
HERE=Path(__file__)
REFERENCE=E/'references.json'
SEAL=E/'predictions.json'
def relative(f):
    assert f.is_file() and f.resolve(strict=True)==f and ROOT in f.parents
    return str(f.relative_to(ROOT))
def artifact(f,h):
    verified(f,h)
    return dict(path=relative(f),sha=h,bytes=f.stat().st_size)
def resolve(q):
    p=ROOT/q['path'];assert relative(p)==q['path'] and p.stat().st_size==q['bytes']
    return verified(p,q['sha'])
def booksha(book):
    return hashlib.sha256(json.dumps(book,sort_keys=True,ensure_ascii=True,allow_nan=False).encode()).hexdigest()
def history(n):
    t=S.locked(n);p=S.independent(n)
    src=io.read(verified(p/'complete.json',t['independent']))
    assert src['field']['sha']==src['files']['field.npz']==t['K_rerun']
    assert src['mesh']['sha']==src['files']['surface.ply']
    assert src['field']['count']==1016064 and src['video']==0 and src['mode']=='K'
    a,kt,hk=receipt39(n,'39KT')
    b,ke,he=receipt39(n,'39KET')
    c,kf,hf=receipt39(n,'39KFT')
    assert ke['src']=='39KT' and kf['src']=='39KET' and kf['seed']==23
    assert ke['lock']['39KT'][str(n)]==hk and kf['lock']['39KET'][str(n)]==he
    assert kt['files']['Atlas.npz']==t['K']==kt['states']['Atlas']['sha']
    assert kf['bank']['Atlas']['sha']==kf['files']['Atlas.ply']
    old=S.historical_m(n);model=old/'models/native'
    m=io.read(verified(model/'round2-refine.json',t['M0request']))
    assert m['fingerprint']['charts']==t['prior']
    assert m['artifacts']==S.off.artifact_paths('refine',model)
    verified(model/'cfg_args',t['M0cfg'])
    verified(old/'native/charts_data.npz',t['prior'])
    verified(old/'native/round2-sfm.json',t['sfm'])
    return dict(t=io.sha(S.config(n)/'check.json'),scan=n,triplet=t['triplet'],aperture=t['aperture'],
        manifests=dict(kt=hk,ke=he,kf=hf,repeat=t['independent'],historical=t['M0request']),
        cameras=artifact(p/'median.npz',src['files']['median.npz']),
        fields=dict(K=artifact(S.historic_k(n),t['K']),Krebuild=artifact(p/'field.npz',t['K_rerun']),
            Historical=artifact(model/'point_cloud/iteration_7000/point_cloud.ply',t['M0'])),
        meshes={'K':artifact(c/'Atlas.ply',kf['files']['Atlas.ply']),
            'Krebuild':artifact(p/'surface.ply',src['mesh']['sha']),
            'Historical-official':artifact(F.official_file(n,'Historical'),t['M0mesh'])})
def references():
    batch.registration()
    scenes={}
    for n in SIX:
        item=history(n);scenes[str(n)]=item
        print('REF42E',n,*[x['sha'][:12] for x in item['fields'].values()],
              item['meshes']['K']['sha'][:12],flush=True)
    ref=dict(protocol=batch.LOCK,seen=list(SIX),scenes=scenes)
    print('REFS42E',len(scenes),save(REFERENCE,ref),flush=True)
    return ref
def receipt(n,act,arm,gpu):
    d=E/'logs'/f'scan{n}'/(act+('-'+arm if arm else ''))
    q=io.read(d/'verified.json');v=q['request'];a=d/q['attempt']
    assert v['lock']==batch.LOCK and v['fit']==io.sha(Path(F.__file__))
    assert v['device']==gpu and v['scene']==n
    result=io.read(verified(a/'result.json',q['result']))
    assert result['status']==0 and result['samples']>0
    for f,h in result['logs'].items():verified(a/f,h)
    assert q['files']==batch.receipts(n,act,arm)
    return artifact(d/'verified.json',io.sha(d/'verified.json'))
def scene(n,ref):
    gpu,=[g for g,ns in F.PLACEMENT.items() if n in ns]
    assert ref['scan']==n and ref['t']==io.sha(S.config(n)/'check.json')
    with patch.dict(os.environ,CUDA_VISIBLE_DEVICES=gpu):
        t,p,pair=F.replay(n)
    logs={}
    for act,arms in [('native',[None]),('prior',['M0','M1']),('compare',[None]),('train',['M1','M0']),('grid',[None])]:
        for arm in arms:logs[act+('-'+arm if arm else '')]=receipt(n,act,arm,gpu)
    fields=dict(ref['fields']);meshes=dict(ref['meshes']);details={}
    d=S.native(n);v=S.verify_files(d)
    assert v['name']==f'scan{n}' and v['mode']=='K' and v['video']==0 and v['field']['count']==1016064
    assert v['identity']['inputs']['parent']==t['triplet'] and v['identity']['arm']=='Native'
    assert v['field']['sha']==v['files']['field.npz'] and v['mesh']['sha']==v['files']['surface.ply']
    fields['Native']=artifact(d/'field.npz',v['field']['sha'])
    meshes['Native']=artifact(d/'surface.ply',v['mesh']['sha'])
    details['Native']=artifact(d/'complete.json',io.sha(d/'complete.json'))
    w=p/'audit';z=io.read(w/'source-mesh.json')
    assert set(z['meshes'])=={x+'-'+k for x in ('M0','M1') for k in ('prior','chart')}
    for key,m in z['meshes'].items():meshes[key]=artifact(w/(key+'.ply'),m['sha'])
    for name,k in [('common.csv','common'),('depth-closure.csv','closure')]:
        details[name]=artifact(w/name,z[k])
    old=F.use_old(n);details['alias']=artifact(p/'historical.json',io.sha(p/'historical.json'))
    for key in ('M0','M1'):
        details[key+'-alignment']=artifact(p/key/'alignment.json',z['source'][key])
        if key=='M0' and old:
            fields[key]=fields['Historical'];meshes[key+'-official']=meshes['Historical-official']
            continue
        md=p/'models'/key;fd=p/'final_meshes'/key
        for folder0,stage in [(md,'refine'),(fd,'mesh')]:
            rec=io.read(folder0/'r42-done.json')
            verified(folder0/('round2-'+stage+'.json'),rec['receipt'])
            assert rec['scan']==n and rec['arm']==key and rec['stage']==stage
            assert rec['inputs']['protocol']==batch.LOCK and rec['inputs']['device']==gpu
            assert rec['inputs']['chart']==io.sha(p/key/'charts_data.npz')
            assert rec['inputs']['pair']==[z['source'][x] for x in ('M0','M1')]
            assert rec['artifacts']==S.off.artifact_paths(stage,folder0)
            assert rec['vertices']>0 and len(rec['artifacts'])==1
            filename,digest=next(iter(rec['artifacts'].items()))
            value=artifact(folder0/filename,digest)
            if stage=='refine':
                fields[key]=value
                details[key+'-cfg']=artifact(md/'cfg_args',io.sha(md/'cfg_args'))
            else:
                assert rec['inputs']['model']==io.sha(md/'r42-done.json')
                meshes[key+'-official']=value
            details[key+'-'+stage]=artifact(folder0/'r42-done.json',io.sha(folder0/'r42-done.json'))
    for k in ('M0','M1','Historical'):
        g=F.grid_path(n,k);r=io.read(g/'mesh.json')
        assert r['model']==fields[k]['sha'] and r['official']==meshes[k+'-official']['sha']
        assert r['coordinates']==ref['cameras']['sha'] and r['vertices']>0 and r['count']>0
        verified(g/'median.npz',r['depth'])
        details[k+'-grid']=artifact(g/'mesh.json',io.sha(g/'mesh.json'))
        meshes[k+'-grid']=artifact(g/'surface.ply',r['sha'])
    assert len(meshes)==13 and len(fields)==6 and len(logs)==7
    assert (fields['M0']==fields['Historical'])==old and fields['M1']['path']!=fields['M0']['path']
    assert all(E in resolve(fields[key]).parents for key in ('M1','Native'))
    return dict(scan=n,alias=old,models=fields,meshes=meshes,details=details,logs=logs)
def make():
    ref=references()
    predictions={}
    for n in SIX:
        r=scene(n,ref['scenes'][str(n)]);predictions[str(n)]=r
        print('VERIFY42E',n,r['alias'],r['models']['Native']['sha'][:12],
            r['models']['M1']['sha'][:12],len(r['logs']),len(r['meshes']),flush=True)
    assert len(predictions)==6
    z=dict(code=io.sha(HERE),protocol=batch.LOCK,inputs=F.LOCK,refs=io.sha(REFERENCE),
        purpose='seen evaluation only, no feedback',scenes=predictions,signals=booksha(predictions))
    print('SEAL42E',len(predictions)*2,save(SEAL,z),flush=True)
def read(h):
    q=io.read(verified(SEAL,h))
    assert q['code']==io.sha(HERE) and q['protocol']==batch.LOCK and q['inputs']==F.LOCK
    assert q['signals']==booksha(q['scenes']) and set(q['scenes'])==set(map(str,SIX))
    verified(E/'fit-protocol.json',batch.LOCK);verified(E/'transfer-inputs.json',F.LOCK);verified(REFERENCE,q['refs'])
    for n in SIX:
        r=q['scenes'][str(n)]
        assert len(r['logs'])==7 and len(r['models'])==6 and len(r['meshes'])==13
        assert r['scan']==n and r['models']['Native']['bytes']>0 and r['models']['M1']['bytes']>0
    return q
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['references','seal'])
    args=p.parse_args()
    if args.action=='references':references()
    else:make()

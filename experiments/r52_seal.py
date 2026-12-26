"""Final R52 global gate. No target pixels, masks or benchmark scores.
Only a subsequent process can open targets. Separate original, grid, centered and historical rows.
"""
from r52_products import *
import numpy as np
PLAN=sha(Path(__file__))
ETH=B/'ETH3D'
PAST='DP46Q'
def record(p,h,src=None):
    match(p,h)
    return dict(path=str(p.relative_to(K.ROOT)),sha=h,bytes=p.stat().st_size,receipt=src)
def historical(n):
    import open3d as o
    assert n in SIX
    d=K.AUTH/f'receipt/scan{n}'
    q=read(d/'evaluated.json')
    src=K.AUTH/f'output/DTU/scan{n}_mast3r_sfm_small_overlap/train/ours_10000/culled_mesh.ply'
    assert q['plan']==K.QHASH
    # Preserve the full R46Q provenance. Only read the original world-mesh checksum and shape.
    s=q['world'];match(src,s['sha'])
    dst=SOURCE/f'scan{n}'/PAST
    req=dict(scan=n,prior=K.QHASH,world=s['sha'],receipt=sha(d/'evaluated.json'),role='historical R46Q native1, not a new result or a timing measurement',scale=.001)
    target=dst/'world.ply'
    if not (dst/'verified.json').exists():
        R.put(dst/'request.json',req)
        a=o.io.read_triangle_mesh(str(src));x=np.asarray(a.vertices).copy()
        assert s['vertices']==len(x) and s['faces']==len(a.triangles) and np.isfinite(x).all()
        a.scale(.001,center=(0.,0.,0.))
        if not target.exists():assert o.io.write_triangle_mesh(str(target),a)
        y=o.io.read_triangle_mesh(str(target))
        delta=float(abs(np.asarray(y.vertices)*1000.-x).max())
        assert delta<1.e-8 and np.array_equal(np.asarray(a.triangles),np.asarray(y.triangles))
        R.seal(dst,req,[target,dst/'request.json'],max_error_mm=delta)
    v=R.verify(dst,req)
    print('PRIOR_WORLD52',n,v['max_error_mm'],v['files']['world.ply'],flush=True)
    return record(target,v['files']['world.ply'],sha(dst/'verified.json'))
def earlier():
    keys={str(n):historical(n) for n in SIX}
    R.put(SOURCE/'prior.json',keys)
def dataset(n,items,factors,prior):
    fields={};meshes={}
    def k5(name,r=1):
        tag=name if r==1 else name+'-r'+str(r)
        row=items[name,n,r];a,d=kpath(name,n,r)
        match(d.parent/'verified.json',row['receipt'])
        match(d/'median.npz',row['grid'])
        fields[tag]=record(d/'field.json',row['model'],row['receipt'])
        meshes[tag]=record(d/'surface.ply',row['mesh'],row['receipt'])
    k5('K5');k5('K5Center')
    for r in (2,3):k5('K5',r)
    if n in L.COMPARE:
        for method,label in [('MAtCha','M0grid'),('MAtChaDA3','M1grid')]:
            row=items[method,n,1];b,pc,m,v,_=ma(method,n)
            fields[method]=record(pc,row['model'],row['receipt'])
            meshes[method]=record(m,row['mesh'],row['receipt'])
            meshes[label]=record(b/'common.ply',row['grid'],row['receipt'])
        row=items['DPGS',n,1];_,pc,_,s,_=dp(n)
        fields['DPGS']=record(pc,row['model'],row['receipt'])
        out=SOURCE/f'scan{n}';ap=out/'aperture';g=out/'DPnative'
        c=R.verify(ap);v=R.verify(g)
        assert c['request']['center']==fields['K5Center']['sha'] and c['request']['dp']==row['model']
        assert v['request']['source']==row['mesh'] and c['summary']['K5Center']['sha']==meshes['K5Center']['sha']
        meshes['DPGS']=record(g/'world.ply',v['files']['world.ply'],sha(g/'verified.json'))
        for tag in ('DPgrid','K5sil','DPsil'):
            meshes[tag]=record(ap/(tag+'.ply'),c['summary'][tag]['sha'],sha(ap/'verified.json'))
    if n in SIX:
        item=prior[str(n)]
        match(K.ROOT/item['path'],item['sha'])
        meshes[PAST]=item
    for tag,x in factors['rows'][str(n)].items():
        d=J/x['path'];v=read(d/'verified.json',x['receipt'])
        assert v['request']['scan']==n and x['mesh']==v['files']['surface.ply'] and x['field']==v['files']['field.json']
        meshes[tag]=record(d/'surface.ply',x['mesh'],x['receipt'])
        fields[tag]=record(d/'field.json',x['field'],x['receipt'])
    print('GATE_DTU',n,len(meshes),len(fields),flush=True)
    return dict(meshes=meshes,fields=fields)
def checketh():
    keys=read(ETH/'sealed.json')
    assert set(keys)==set(Z.NAMES)
    rows={}
    for s in Z.NAMES:
        d=ETH/s
        proof=read(d/'sealed.json',keys[s])
        req=proof['request']
        assert req['scene']==s and req['names'][:3]==Z.CAM['manifest'][s]['source']
        assert req['calibration']==Z.Q['cameras'] and req['lock']==L.verify()
        assert set(proof['cells'])==set(Z.ETH)
        pack={}
        for t,h in proof['cells'].items():
            v=R.verify(d/t);match(d/t/'verified.json',h)
            assert v['request']['unit']==req['unit'] and v['field']['count']==1016064
            pack[t]=dict(mesh=v['files']['surface.ply'],field=v['files']['field.json'],proof=h)
        rows[s]=dict(models=pack,seal=keys[s],unit=req['unit'])
    return rows
def freeze():
    t=PAPER/'timing/full';z=R.verify(t);assert z['total']==66 and z['request']['scope']==L.verify()
    rows=read(t/'timing.json')
    items={(r['method'],r['scan'],r['repeat']):r for r in rows}
    assert len(items)==66
    factors=read(F.ROOT/'sealed.json')
    assert factors['plan']==F.verify() and sum(len(v) for v in factors['rows'].values())==165
    prior=read(SOURCE/'prior.json');assert set(prior)==set(map(str,SIX))
    dtu={str(n):dataset(n,items,factors,prior) for n in ALL}
    ext=checketh()
    counts=[sum(len(v[k]) for v in dtu.values()) for k in ('meshes','fields')]
    assert counts==[247,231] and sum(len(v['models']) for v in ext.values())==18,counts
    doc=dict(lock=LOCK,scope=L.verify(),program=PLAN,protocol=Z.ensure(),factor=sha(F.ROOT/'sealed.json'),timing=sha(t/'verified.json'),
             counts=counts,dtu=dtu,history=sha(SOURCE/'prior.json'),eth=ext,eth_parent=sha(ETH/'sealed.json'),
             note='Primary first-run K5, paired centered sensitivity and two matched controls only. Six separate historical DP meshes. Remaining control and timing cells withdrawn by scope. No imputation or model selection.')
    R.put(FINAL,doc)
    p=sha(FINAL);R.put(B/'closed.json',dict(gate=p,lock=LOCK))
    print('GATE52',p,counts,len(ext),flush=True)
@lru_cache(None)
def gate():
    q=read(B/'closed.json');assert q['lock']==LOCK
    d=read(FINAL,q['gate'])
    assert d['lock']==LOCK and d['program']==PLAN and d['scope']==L.verify() and d['protocol']==Z.ensure() and d['counts']==[247,231]
    match(ETH/'sealed.json',d['eth_parent'])
    match(F.ROOT/'sealed.json',d['factor'])
    return d,q['gate']
def get(n,tag,key='meshes'):
    rec=gate()[0]['dtu'][str(n)][key][tag]
    p=match(K.ROOT/rec['path'],rec['sha'])
    assert p.stat().st_size==rec['bytes']
    return p,rec
if __name__=='__main__':
    assert sys.argv[1] in ('prior','seal')
    if sys.argv[1]=='prior':earlier()
    else:freeze();gate()

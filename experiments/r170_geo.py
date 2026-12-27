"""R170 common-mask/no-mask geometry readout with locked seed-23 metric.
A scoring adapter only. All generated grids are byte-verifiable from signed depth planes.
"""
from pathlib import Path
import os,sys,gc,math,csv,hashlib
from tempfile import TemporaryDirectory
from unittest.mock import patch
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path.insert(0,str(J/'src/ff316bf4b490b0aa71bfd837cf4927278cd17b0b'))
import r170_read as C
from r170_read import PC,BASE,D,SCANS,R,read,sha,match,np,Z,PRED,OLD
assert C.P=='2d49147d07481fcc1551c0a4b3af5937c4eb9df952bb54448644347dc9ce1330'
P=sha(Path(__file__).resolve())
CENTER='f8786bec3ca607b3ce1029b33597da70d9cc779cb7165d71b0e500aa186e4a3b'
G=BASE/'geo'
FIELDS=('keep','d2s_keep','s2d_keep','F1','F5','cap20')
HIST='a0670206418cdc87592bac1ab2e0aacb2bae4a7c44f79cdd03501653c37068db'
def view(n):
    a=read(BASE/'all.json')
    assert a['program']==C.P and a['plan']==C.DPPLAN and a['gate']==sha(D/'sealed.json')
    b=a['rows'][str(n)];p=BASE/f'pred/scan{n}'
    match(p/'verified.json',b['pred'])
    s=R.verify(p)
    assert s['request']['program']==C.P and s['request']['scan']==n and (s['invalid']==0)==b['valid']
    return p,s,b
def pc(n):
    p=PC/f'scan{n}';q=read(p/'done.json',read(PC/'all.json')[str(n)])
    assert q['program']==CENTER
    s=read(p/'sealed.json',q['pred'])
    assert s['request']['program']==CENTER and s['request']['scan']==n
    match(p/'median.npz',s['files']['median.npz'])
    match(p/'joint.csv',q['score'])
    row,=csv.DictReader((p/'joint.csv').open())
    assert row['scan']==str(n) and row['mesh']==s['record']['mesh']
    return p,s,q
def build(n,t,src):
    p,s,b=view(n)
    a=dict(scan=n,tag=t,program=P,source=b['pred'],plan=C.DPPLAN,seed=23)
    if t=='DPGS':
        with R.produce(src) as out:out.write(Z.decode_ply((p/'world.kply').read_bytes()))
        cell=s['cells'][t];match(src,cell['sha'])
        return dict(a,cell=cell)
    with np.load(p/'plane.npz',allow_pickle=False) as f:
        mask=f['mask'];ks=f['K'];es=f['E']
        if t in ('DPgrid','DPsil'):
            assert s['invalid']==0
            z=f['z']
        else:
            assert t in ('K5sil','PileSil')
            if t=='K5sil':
                item=PRED[str(n)]['fields']['K5Center']
                q=match(R.ROOT/item['path'],item['sha']).parent
                match(q/'median.npz',s['request']['k5planes'])
            else:
                q,mdl,record=pc(n);a.update(pc=record['pred'])
            with np.load(q/'median.npz',allow_pickle=False) as d:
                delta=float(np.max(np.abs(d['K']-ks)));dpose=float(np.max(np.abs(d['E']-es)))
                assert delta<=.0005 and dpose<=1.e-7,(n,delta,dpose)
                z=d['z']
                a['max_delta']=[delta,dpose]
                if t=='PileSil':
                    base=C.grid(src.with_name('unmasked.ply'),d['K'],d['E'],z)
                    assert base['sha']==mdl['record']['mesh']
                    a['unmasked']=base
                ks=d['K'];es=d['E']
    cell=C.grid(src,ks,es,np.where(mask,z,0) if t!='DPgrid' else z)
    if t!='PileSil':assert cell==s['cells'][t]
    return dict(a,cell=cell)
def score(n,t,src,h,req):
    import r48_eval as H
    E=H.A.E
    root=G/t
    target=root/f'summary/scan{n}'
    if (target/'verified.json').exists():
        v=R.verify(target,req)
        return read(target/'row.json')
    meta=dict(scan=n,mesh=req['cell']['sha'])
    H.A.route(root,{n:(meta,src.parent)},h)
    def pick(i,q):
        assert i==n and q==h
        return meta,src.parent
    def mesh(i,q,arm):
        assert i==n and q==h and arm=='K5'
        return match(src,meta['mesh'])
    with patch.object(E,'prediction',pick),patch.object(E,'query',mesh):
        row=H.measured(root,n,h)
    d=root/f'fixed23/scan{n}/K5';q=read(d/'output/metrics.json')
    assert row['scan']==n and row['mesh']==meta['mesh']==q['inputs']['mesh'] and q['inputs']['seed']==23
    assert row['trace_sha']==sha(d/'output/dtueval-trace.json') and all(math.isfinite(row[k]) for k in FIELDS)
    assert 0<=row['F1']<=row['F5']<=100 and abs(row['keep']-.5*(row['d2s_keep']+row['s2d_keep']))<1e-9
    r=dict(tag=t,proof=str(d.relative_to(J)),proof_sha=sha(d/'proof.json'),pred=h,
           **{k:v for k,v in row.items() if k not in ('arm','source')})
    audit={}
    if n in OLD and t!='PileSil':
        f=match(J/'reports/52/geometry/all.csv',HIST)
        old,=[a for a in csv.DictReader(f.open()) if int(a['scan'])==n and a['tag']==t]
        assert old['mesh']==r['mesh']==PRED[str(n)]['meshes'][t]['sha']
        audit={k:r[k]-float(old[k]) for k in FIELDS}
        print('HIST_METRIC170',n,t,audit,flush=True)
    R.put(target/'row.json',r)
    R.seal(target,req,[target/'row.json',target/'prediction.json'],history=audit)
    print('GEO170',t,n,*['%.7f'%r[k] for k in FIELDS],flush=True)
    return r
def main(i):
    import torch
    assert i in (0,1) and i==int(os.environ['CUDA_VISIBLE_DEVICES'])
    torch.set_num_threads(2);C.cv2.setNumThreads(1)
    todo=[('DPGS',SCANS),('DPgrid',SCANS),('DPsil',SCANS[::2])] if not i else [('PileSil',SCANS),('K5sil',SCANS),('DPsil',SCANS[1::2])]
    for t,ns in todo:
        done={}
        for n in ns:
            p,s,b=view(n)
            if t in ('DPgrid','DPsil') and not b['valid']:
                done[str(n)]='invalid';continue
            dest=G/t/f'summary/scan{n}'
            if (dest/'verified.json').exists():
                v=R.verify(dest);req=v['request']
                assert req['program']==P and req['source']==b['pred'] and req['scan']==n and req['tag']==t
            else:
                C.guard()
                with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='r170-geometry-') as tmp:
                    src=Path(tmp)/'surface.ply'
                    req=build(n,t,src)
                    R.put(dest/'prediction.json',req)
                    row=score(n,t,src,sha(dest/'prediction.json'),req)
                    R.verify(dest,req)
                gc.collect();torch.cuda.empty_cache()
            done[str(n)]=sha(dest/'verified.json')
        f=G/t/f'side{i}.json'
        R.put(f,done)
        print('GEOGROUP170',i,t,len(done),sha(f),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))

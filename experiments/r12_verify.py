"""12C2, reuse all existing projection tests on the frozen four-pixel strip parent.
Do not match physical actions by index across different surface parents.
"""
from .r11_probe import evaluate
from .r11_pair import test_joint,GATES
from .r12_seams import item,topology,end_table,chunks,SIZES
from pathlib import Path
from types import SimpleNamespace
import argparse,collections,itertools,time,os
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from . import r6_candidate_volume as v
from . import real_anchor_surface as io
from .r7_mesh import folder,NS,IDS,write_mesh
from .r12_seams import inputs,prior10,tri
from .r9_front import legacy

def load(n,run):
    views,obs,box,maps,source=inputs(n)
    base=folder('R12')/'12C1'/f'scan{n}';seal=io.read(base/'sealed.json')
    assert seal['evidence']==v.clean(source)
    ref=prior10(n,'10B',['flat_short'])['flat_short'];assert ref==seal['parent']
    m,S=tri(ref)
    path=folder('R6')/'6DEv2'/'volume'/f'scan{n}'/f'scan{n}'/'identity.json'
    p=io.read(path);ckpt=io.verified(folder('R4')/'replay-optimizer'/f'scan{n}'/'chkpnt7000.pth',p['checkpoint_sha256'])
    assert p['evidence_sha256']==source['intervals'] and p['inputs_sha256']==source['frames']
    a=SimpleNamespace(threads=2,r3=folder('R3'),r4=folder('R4'),evidence=folder('R4')/'metrics/anchor-intervals',
        official=folder('R2')/'src'/'MAtCha-official',out=run)
    G=v.Gaussian(a,ckpt,views,obs,n)
    assert G.library==p['working_prefix_library_sha'] and G.native_audit['max_prefix_replay_error']<=5.e-6
    book=v.b3.collect_anchors(S,views,obs,2)
    print('GAUSSIANS',n,len(G.centers),G.zero['protected'],G.native_audit,flush=True)
    raw,_,_=legacy(n)
    frames=[]
    for j,c in enumerate(IDS):
        for side,cam in ((256,views[c]),(512,maps[c]),(1200,dict(K=raw['K'][j],w2c=raw['extrinsics'][j]))):
            uv=np.indices((side,side),dtype=np.int32)[::-1].reshape(2,-1).T
            rays=io.raw_rays(cam,uv)
            z=io.cast(S,rays,2)[0].reshape(side,side)
            frames.append((c,side,cam,z))
    return SimpleNamespace(base=base,seal=seal,views=views,obs=obs,box=box,G=G,book=book,threads=2,maps=maps,
        scene=S,verts=np.asarray(m.vertices),faces=np.asarray(m.triangles),mesh=m,frames=frames,ckpt=p['checkpoint_sha256'])
def solve(n):
    t=time.monotonic()
    d=folder('R12')/'12C2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d)
    ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short'];lab=end_table(n,ref,s.mesh,s.maps)
    universe=io.read(io.verified(s.base/'census.json',s.seal['census']))
    existing={}
    keys={(w,int(k[0])):k for w,L in SIZES for k in chunks(lab,w)}
    rows=[];audit={}
    tasks=[x for x in universe if x['root_fraction']==1. and x['box_fraction']==1.]
    v.write(d/'planned.json',dict(census=s.seal['census'],ids=[q['ix'] for q in tasks],gates=GATES,previous=existing))
    print('PLAN',n,len(tasks),len(existing),flush=True)
    for task in tasks:
        ix=task['ix'];w,L=task['w'],task['L']
        p=d/f'task{ix}';p.mkdir(exist_ok=True)
        k=keys[w,task['first']];assert int(k[-1])==task['end']
        a=item(lab,k,L,s.verts,s.maps)
        assert a['root']==w and a['c']==task['camera'] and a['i']==task['direction']
        a['faces']=topology(w,L,a['i'])
        np.testing.assert_allclose(a['E'].mean((0,1)),task['center'],atol=1.e-10)
        ps={};checks={};h={}
        for mode in ('E','B'):
            pp=p/mode
            rec=evaluate(s,task,a[mode],a['faces'],a['ids'],mode,pp)
            h[mode]=io.sha(pp/'audit.json');ps[mode]=pp;checks[mode]=rec
        joint=test_joint(s,task,a,p,ps,checks,v.route(s.views,task['camera']))
        v.write(p/'joint.json',dict(task=task,checks=h,**joint));audit[str(ix)]=io.sha(p/'joint.json')
        row=dict(ix=ix,c=task['camera'],center=task['center'],reused=existing.get(ix),guard=[bool(checks[q]['isolated']) for q in ('E','B')],
          ideal=[len(checks[q]['ideal']) for q in ('E','B')],ready=[checks[q]['screen_pass'] for q in ('E','B')],
          fail=[checks[q]['failures'] for q in ('E','B')],cert=joint['certificate'],gates=joint['gates'],motion=joint['median'])
        rows.append(row)
        if row['cert'] or len(rows)%10==0:print('PAIR',n,len(rows),ix,row['guard'],row['ideal'],row['gates'],round(row['motion'],3),flush=True)
    v.write(d/'sealed.json',dict(scan=n,source=io.sha(s.base/'sealed.json'),files=audit,rows=rows,code=io.sha(Path(__file__)),
       method='flat_short',plan=io.sha(d/'planned.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(all(q['guard']) for q in rows),sum(all(q['ideal']) for q in rows),sum(q['cert'] for q in rows),time.monotonic()-t)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    for n in a.parse_args().scan:solve(n)


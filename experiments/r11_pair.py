"""11D3. Evaluate explicit common-frame geometry instead of intersecting independently selected routes."""
import time,itertools,collections,argparse
from pathlib import Path
import torch
import numpy as np
from . import r6_candidate_volume as v,real_anchor_surface as io
from .r7_mesh import NS,IDS,folder
from .r11_probe import load,whole,evaluate,surfels
from .r11_seams import end_table,item,topology,chunks,SIZES,prior10
GATES=(0.,.5,1.,2.,4.)
def replay(s,path,edit):
    cc=v.camera.calibrated_camera(path,s.G.torch,256,256)
    s.G.reset();old=s.G.one(cc)['z']
    zz=[]
    for action in edit:
        s.G.swap(action)
        try:zz.append(s.G.one(cc)['z'])
        finally:s.G.reset()
    return old,zz
def pack(s,cam,objects,xyz,edit):
    views=[v.visibility(s,q,cam,x) for q,x in zip(objects,xyz)]
    area=[p[2] for p in views];n=min(area)
    if n<64:return None,area
    old,depths=replay(s,cam,edit)
    masks=[];uv=[]
    for (p,m,_),a,x in zip(views,depths,xyz):
        z=v.project(cam['w2c'],cam['K'],x)[1];ij=np.rint(p).astype(int)
        valid=v.inside(ij)&m
        u,w=ij[valid].T
        ok=np.zeros(len(x),bool)
        ok[valid]=(abs(a[w,u]-z[valid])<=.005)&(~np.isfinite(old[w,u])|(old[w,u]-a[w,u]>.005))
        masks.append(ok);uv.append(p)
    return dict(uv=np.stack(uv),m=masks[0]&masks[1],camera=cam),area
def spread(indices,A,B,xyz):
    if len(indices)<3:return False
    for x in xyz:
        z=x[indices];z=z-z.mean(0)
        if np.linalg.matrix_rank(z,tol=.0005)<2:return False
    for pair in (A,B):
        for uv in pair[:,indices]:
            if len(np.unique(np.rint(uv).astype(int),axis=0))<3:return False
    return True
def compare(a,b,xyz):
    A=a['uv'];B=b['uv'];motion=B-A
    valid=a['m']&b['m']&(np.linalg.norm(motion,axis=2)>=4).all(0)
    diff=np.linalg.norm(motion[1]-motion[0],axis=1)
    for k,x in enumerate(xyz):
        p,ang,pos=v.triangulate(a['camera'],b['camera'],A[k],B[k])
        valid&=pos&(ang>=1.)&(np.linalg.norm(p-x,axis=1)<.005)
    best=[]
    for threshold in GATES:
        ids=np.flatnonzero(valid&(diff>=threshold))
        best.append(len(ids) if spread(ids,A,B,xyz) else 0)
    return dict(common=int(valid.sum()),max_motion=float(diff[valid].max(initial=0.)),
        median_motion=float(np.median(diff[valid])) if valid.any() else 0.,counts=best)
def routes(s,task,xyz,objects,edits,paths):
    result={}
    for name,path in paths:
        evidence=[];areas=[]
        for j,cam in enumerate(path):
            a,n=pack(s,cam,objects,xyz,edits);areas.append(n)
            if a is not None:evidence.append((j+1,a))
        pairs=[]
        for (i,a),(j,b) in itertools.combinations(evidence,2):
            pairs.append(dict(frames=[i,j],**compare(a,b,xyz)))
        best=max(pairs,key=lambda x:(tuple(x['counts'][::-1]),x['median_motion'])) if pairs else None
        result[name]=dict(areas=areas,best=best,pairs=pairs)
    return result
def test_joint(s,task,a,folder0,ps,checks,paths):
    survey={};trials={};groups=[]
    good=[key for key in ('E','B') if checks[key]['isolated'] and checks[key]['ideal']]
    if len(good)==2:
        xyz=[a[key].reshape(-1,3) for key in good]
        objects=[io.mesh_scene(io.verified(ps[key]/'patch.ply',checks[key]['patch']),2)[1] for key in good]
        edits=[]
        for k in good:
            with np.load(io.verified(ps[k]/'delta.npz',checks[k]['gaussian']['delta_sha256'])) as z:
                edits.append({name:z[name] for name in z.files})
        survey=routes(s,task,xyz,objects,edits,paths)
        groups=[key for key,q in survey.items() if q['best'] and q['best']['counts'][0]>0]
        if groups:
            for mode in good:
                if 'full' in checks[mode]:trials[mode]=checks[mode]['full']
                else:trials[mode]=whole(s,a[mode],a['faces'],a['ids'],mode,folder0/mode)
    certificate=bool(groups) and all(t['passes'] for t in trials.values())
    # Count each threshold over all pairs, without demanding that it maximizes stricter ones.
    values=[max([0]+[p['counts'][j] for q in survey.values() for p in q['pairs']]) for j in range(len(GATES))]
    near=max([0]+[p['median_motion'] for q in survey.values() for p in q['pairs'] if p['counts'][0]])
    return dict(survey=survey,exported=trials,paired=groups,certificate=certificate,gates=values,median=near)

def solve(n):
    t=time.monotonic()
    d=folder('R11')/'11D3'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d)
    old=folder('R11')/'11D2'/f'scan{n}';prior=io.read(old/'sealed.json')
    assert prior['source']==io.sha(s.base/'sealed.json')
    ref=prior10(n,'10B',['direct','flat']);lab=end_table(n,ref,s.mesh,s.maps)
    universe=io.read(io.verified(s.base/'census.json',s.seal['census']))
    existing={q['ix']:i for i,q in enumerate(s.seal['picked'])}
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
        if ix in existing:
            pos=existing[ix];fn=f'slot{pos}.npz'
            with np.load(io.verified(s.base/fn,s.seal['files'][fn])) as z:
                for key in ('E','B','faces'):np.testing.assert_array_equal(a[key],z[key])
                np.testing.assert_array_equal(a['ids'],z['edges'])
        for mode in ('E','B'):
            if ix in existing:
                pp=old/f'slot{existing[ix]}'/mode
                rec=io.read(io.verified(pp/'audit.json',prior['files'][str((pp/'audit.json').relative_to(old))]))
                assert rec['task']==task
            else:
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
       previous=io.sha(old/'sealed.json'),plan=io.sha(d/'planned.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(all(q['guard']) for q in rows),sum(all(q['ideal']) for q in rows),sum(q['cert'] for q in rows),time.monotonic()-t)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    for n in a.parse_args().scan:solve(n)


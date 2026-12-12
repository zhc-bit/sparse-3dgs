"""11C2. Redistribute camera-ray vertices on frozen faces using only three input views."""
import time,argparse
from pathlib import Path
import numpy as np
import torch
from .r11_move import prepare,blocks,parent11
from .r10_joint import post
from .r7_mesh import NS,IDS,folder,scoped,grid_mesh,write_mesh
from . import real_anchor_surface as io
from .r9_connect import prior9
TESTS='work_mean raw_mean raw_one raw_both raw_wide raw_dense reverse oldfree opp_joint naked pure_only g_only old_avg prior_mix pair_mix both_mix'.split()
FULL='raw_mean raw_one raw_both raw_wide old_avg prior_mix pair_mix both_mix'.split()
def prior11(n,st,keys):
    reg=io.read(folder('R11')/('6F'+st)/'frozen.json')[f'scan{n}']
    for name in keys:io.verified(scoped(reg[name]['path']),reg[name]['sha'])
    return {k:reg[k] for k in keys}
def bankC(n):
    b=parent11(n)
    b.update(prior11(n,'11B',['f_joint','r_joint','f_other','xf_joint','xf_other']))
    b.update(prior9(n,['joint'],'9B2'))
    return b
def responses(n,j):
    root=folder('R11')/'11C1'/f'scan{n}'
    reg=io.read(root/'sealed.json')
    assert reg['scan']==n and reg['source']==io.sha(folder('R9')/'9A'/f'scan{n}'/'sealed.json')
    def read(name):
        key=f'{name}-{j}.npz'
        with np.load(io.verified(root/key,reg['files'][key])) as q:
            return {k:q[k] for k in ('raw','one','mean','both','ready','agree')}
    return read('work'),read('raw')
def trial(n,j,v):
    D=v['direct'];m=D>.01
    w,r=responses(n,j)
    p=folder('R9')/'9B2'/f'scan{n}'
    with np.load(io.verified(p/f'v{j}.npz',io.read(p/'sealed.json')['files'][str(j)])) as q:
        free=q['joint']
    def shifted(off,limit=3.):
        return np.where(m,D+np.clip(off,-limit,limit)*.001,D)
    def other(k):
        q=v[k]
        return np.where((q>.01)&m&(abs(D-q)<=.005),.5*(D+q),D)
    neo=dict(work_mean=shifted(w['mean']),raw_mean=shifted(r['mean']),raw_one=shifted(r['one']),
             raw_both=shifted(r['both']),raw_wide=shifted(r['mean'],6.),raw_dense=shifted(r['raw']),
             reverse=shifted(-r['mean']),oldfree=np.where((free>.01)&m,free,D),
             opp_joint=np.where(m,2*D-v['joint'],D),naked=np.where(m&(v['fuse']>.01),D+np.clip(v['fuse']-D,-.003,.003),D),
             pure_only=other('pure'),g_only=other('g'),old_avg=.5*(v['other']+v['joint']))
    # Replacement, fallback and simple convex average are independent controls.
    neo.update(prior_mix=.5*(neo['raw_mean']+neo['old_avg']),
               pair_mix=np.where(abs(r['mean'])>.05,neo['raw_mean'],neo['old_avg']),
               both_mix=np.where(abs(r['both'])>.05,neo['raw_both'],neo['old_avg']))
    assert set(neo)==set(TESTS)
    for k,x in neo.items():
        assert np.all(np.isfinite(x)) and (x[m]>.01).all()
        if k!='oldfree':assert abs(x-D).max()<=.00601
    return neo
def run(n):
    t=time.monotonic();d=folder('R11')/'11C2'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=bankC(n);V=prepare(n)
    base=[grid_mesh(v,v['direct']) for v in V]
    tail=post(b['cross_flat'],b['direct'])
    changes={};hashes={}
    for j,v in zip(IDS,V):
        new=trial(n,j,v);v.update(new)
        f=d/f'v{j}.npz';io.npz_atomic(f,**new);hashes[f.name]=io.sha(f)
    for key in TESTS:
        src=[blocks(v,v[key],old) for v,old in zip(V,base)]
        changes[key]=[int((abs(v[key]-v['direct'])>.00005).sum()) for v in V]
        b[key]=write_mesh(d/(key+'.ply'),src)
        assert b[key]['faces']==b['direct']['faces']
        if key in FULL:
            b['x_'+key]=write_mesh(d/('x_'+key+'.ply'),src+[tail])
            assert b['x_'+key]['faces']==b['cross_flat']['faces']
        print(n,key,changes[key],flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,changes=changes,files=hashes,code=io.sha(Path(__file__)),
       source=io.sha(folder('R11')/'11C1'/f'scan{n}'/'sealed.json'),seconds=time.monotonic()-t,
       device=torch.cuda.get_device_name(),peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['build']);a.add_argument('--scan',type=int,required=True,choices=NS)
    run(a.parse_args().scan)


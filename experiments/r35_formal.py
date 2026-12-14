"""35B. One unchanged pinned DTU scoring path, with input identities and untruncated distances.
Allow transfer scenes only after their reconstructions and their stage list have been frozen.
"""
from .r34_photo import *
from .r35_state import room35 as scene,receipt35 as receipt,sealed35 as sealed,out35 as out,freeze35,finish35
def home():return folder("R35")
from . import r10_eval as ev,r7_audit as audit
from .r6_dtu_nvrtc import Engine
from unittest.mock import patch
import sys,subprocess
def dataset(n):
    return scoped(folder('R3')/'data/dtu_mesh_eval' if n in DEV else folder('R2')/'eval-dtu')
def historical(n):
    p=(folder('R3')/'e2' if n in DEV else folder('R2')/'e2/e2')/f'scan{n}'
    k='shared_native' if n in DEV else 'native'
    file=scoped(p/'final_meshes'/k/'tetra_mesh_binary_search_7.ply')
    m=p/'models'/k
    c=scoped(m/'cfg_args');b=scoped(m/'point_cloud/iteration_7000/point_cloud.ply')
    assert 'sh_degree=3' in c.read_text() and 'white_background=False' in c.read_text()
    sha=io.sha(file)
    if n in TRANSFER:
        x=io.read(folder('R2')/f'metrics/native-scan{n}/metrics.json')['inputs']
        assert x['mesh']==sha and x['scan']==n and x['seed']==23
    return dict(path=str(file),sha=sha,ckpt=io.sha(b),config=io.sha(c),name=k,steps=7000)
def keypath(n,src,key):
    if key=='matcha':return historical(n)
    q=receipt(n,src)[1];bank=q.get('bank',{})
    v=bank[key] if key in bank else q['states'][key]['mesh']
    io.verified(scoped(v['path']),v['sha'])
    return v
def score(n,m,path,seed):
    a=argparse.Namespace(scan=n,mesh=scoped(m),dataset=dataset(n),out=scoped(path),workers=2,seed=seed,
        reference=None,validated_by=folder('R10')/'evalcheck/25da7d0/scan24',
        eval_script=folder('R2')/'src/dtu-eval/eval.py')
    assert home() in a.out.parents and a.mesh!=a.out and a.dataset not in a.out.parents
    with ev.stability.writer(a.out):ev.score(a)
class DS:
    # Restrict the single dataset lookup in r7_audit.risk without changing any calculation.
    def __init__(self,n):self.n=n
    def __truediv__(self,child):
        assert child=='data/dtu_mesh_eval'
        return dataset(self.n)
def check(n,k,mesh,d,seed):
    a=d/k;a.mkdir(exist_ok=True,parents=True);p=a/'output'
    m=io.verified(scoped(mesh['path']),mesh['sha']);t=time.monotonic()
    if (a/'trace.json').exists():
        g=io.read(a/'trace.json');assert g['mesh']==mesh and g['seed']==seed
    if not (a/'score.rc').exists():
        cmd=[sys.executable,'-B','-u','-m','experiments.r35_formal','--one','--scan',str(n),
             '--mesh',str(m),'--out',str(p),'--seed',str(seed)]
        io.put(a/'trace.json',dict(command=cmd,mesh=mesh,seed=seed))
        with (a/'score.log').open('ab') as log:job=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        (a/'score.rc').write_text(str(job.returncode)+'\n')
    if int((a/'score.rc').read_text())!=0:
        print((a/'score.log').read_text()[-1300:],flush=True);raise RuntimeError(a)
    if not (a/'verified.json').exists():
        with patch.object(audit,'folder',lambda key:DS(n) if key=='R3' else folder(key)):
            audit.risk(n,k,p,a,Engine('cuda',a))
    return verify(n,k,mesh,d,seed)
def verify(n,k,mesh,d,seed):
    a=d/k;p=a/'output';v=io.read(a/'verified.json');r=v['row']
    assert v['analysis']==io.sha(Path(audit.__file__))
    t=io.read(io.verified(p/'dtueval-trace.json',r['trace_sha']))
    io.verified(p/'metrics.json',t['metrics_sha256'])
    assert t['inputs']['mesh']==r['mesh']==mesh['sha']
    assert t['inputs']['seed']==seed and t['inputs']['scan']==r['scan']==n and r['arm']==k
    return r
def evaluate(n,stage,src,keys,lock,seed):
    if (scene(n,stage)/'sealed.json').exists():
        q=receipt(n,stage)[1];assert q['lock']==lock and q['arms']==keys and q['seed']==seed
        sealed(n,stage,'formal.csv');return
    assert lock[str(n)]==receipt(n,src)[2]
    d=out(n,stage);files={};rows=[];bank={};known={};t=time.monotonic()
    for k in keys:
        meta=keypath(n,src,k);bank[k]=meta;h=meta['sha'];a=time.monotonic()
        if h not in known:
            r=check(n,k,meta,d,seed);known[h]=k
        else:r=verify(n,known[h],meta,d,seed)
        name=known[h];file=name+'/verified.json';files[file]=io.sha(d/file)
        x={b:r[b] for b in 'keep mean cap20 cap50 F1 F2 F5 F10 d2s_keep s2d_keep d2s_mean s2d_mean d2s_bad s2d_bad'.split()}
        row=dict(scan=n,arm=k,canonical=name,mesh=h,seed=seed,verified=files[file],**x)
        rows.append(row);table(d/'formal.csv',rows)
        print('DTU',n,k,name,*[round(x[b],6) for b in ('keep','mean','cap20','F1','F5')],round(time.monotonic()-a,1),flush=True)
    finish35(n,stage,d,files,__file__,t,inputs=src,lock=lock,seed=seed,arms=keys,bank=bank,
           runs=len(known),rows=len(rows))
    print('DONE',n,len(rows),len(known),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--src');p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+')
    p.add_argument('--one',action='store_true');p.add_argument('--mesh');p.add_argument('--seed',type=int,default=23)
    a=p.parse_args()
    if a.one:
        assert len(a.scan)==1;score(a.scan[0],a.mesh,a.out,a.seed)
    else:
        ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
        assert set(a.scan)<=set(ns) and len(set(a.arms))==len(a.arms)
        assert all(k.replace('_','').isalnum() for k in a.arms)
        lock=freeze35([a.src],ns)[a.src]
        for n in a.scan:evaluate(n,a.out,a.src,a.arms,lock,a.seed)


"""Independent 51D process start to verified field/mesh, not for exact color comparisons.
Use the archived R46 H and K programs; only paths and single-card order change.
"""
import os,time,sys,json,subprocess,argparse
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
from experiments import r46_fifteen as K,r46_oncewatch as H,r46_kmonitor as U
from experiments.r46_fifteen import sha,read
J=Path(os.environ['J'])
assert J.resolve()==J and K.ROOT in J.parents and K.GPU=='0' and __debug__
PIN='2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39'
assert sha(K.PLAN)==PIN and read(K.PLAN)['files']==U.code()
SCRIPT=Path(__file__).resolve()
OUT=J/'results/51D-cold';K.BASE=J;K.PART={'0':K.SIX}
def configure(tag):
    w=H if tag=='Explicit' else U
    assert tag in ('Explicit','Compact')
    w.BASE=OUT/tag;w.PART=K.PART
    return w
def worker(tag,n,key,start):
    if tag=='Explicit':from experiments import r46_once as Z
    else:from experiments import r46_kclock as Z
    w=configure(tag);K.setup(n)
    d=w.folder(tag,n,1)
    assert d.name==key and d.resolve()==d and d.is_dir() and not (d/'cold').exists()
    Z.BASE=w.BASE;Z.LOG=d
    orig=Z.C.folder
    def route(k,*a,**kw):return K.IN if k=='R41' else orig(k,*a,**kw)
    a=argparse.Namespace(tag=key,scan=n,start=start,arm='Native',front=False,warm=0)
    with ExitStack() as ctx:
        for module in (Z.C,Z.cal,Z.native):ctx.enter_context(patch.object(module,'DEV',K.SIX))
        for module in (Z.C,Z.cal):ctx.enter_context(patch.object(module,'folder',route))
        for key,v in [('LAB',w.BASE),('SCRIPT',Z.HERE),('ktime',Z.measured),('stamp',Z.record)]:
            ctx.enter_context(patch.object(Z.C,key,v))
        Z.C.run(a)
    Z.rec.put(d/'identity.json',Z.verify())
def run_one(tag,n):
    w=configure(tag);w.BASE.mkdir(exist_ok=True,parents=True);K.setup(n)
    pop=subprocess.Popen
    def execute(cmd,*args,**kw):
        if isinstance(cmd,list) and len(cmd)>4 and cmd[4] in ('experiments.r46_once','experiments.r46_kclock'):
            assert cmd[1:4]==['-B','-u','-m'] and cmd[7:10]==['--warm','0','--start']
            cmd=cmd[:3]+[str(SCRIPT),'worker',tag,str(n),cmd[6],cmd[-1]]
        return pop(cmd,*args,**kw)
    with patch.object(subprocess,'Popen',execute):w.run(tag,n,1)
    d=w.folder(tag,n,1);result=w.recheck(d);r=read(d/'cold/verified.json')
    assert r['request']['input']==sha(K.SRC/f'scan{n}.json') and r['request']['weights']==read(K.PLAN)['weights']
    out=dict(tag=tag,n=n,proof=sha(d/'monitor.json'),seconds=r['elapsed'],events={k:v['elapsed'] for k,v in r['events'].items()},
             bytes=r['result']['model_bytes'],mesh=r['result']['mesh_bytes'],peak=r['result']['peak_b'],peak_sample=result['peak'],hardware=result['request']['hardware'])
    print('COLD51',tag,n,*[round(out['events'][t],4) for t in ['weights','depth_flow','geometry_checks','colour','field','common']],round(r['elapsed'],4),out['bytes'],flush=True)
    return out
def main():
    order=[(t,n) for i,n in enumerate(K.SIX) for t in (['Explicit','Compact'] if i%2==0 else ['Compact','Explicit'])]
    req=dict(order=[list(q) for q in order],source=PIN,launcher=sha(SCRIPT),exp=H.code(),packed=U.code(),
        devices=[0],seed=601,mode='cold start one per scan and arm, each has fresh geometry. Timing only; no model selection.')
    q=OUT/'protocol.json';OUT.mkdir(exist_ok=True,parents=True)
    if not q.exists():K.put(q,req)
    assert read(q)==req
    rows=[run_one(*pair) for pair in order]
    for tag in ('Explicit','Compact'):
        subset=[r for r in rows if r['tag']==tag];assert len(subset)==6
        vals=[[r['events'][k] for k in ['weights','depth_flow','geometry_checks','colour','field','common']]+[r['seconds'],r['bytes'],r['peak']] for r in subset]
        print('MEAN51',tag,*[round(sum(v)/len(v),6) for v in zip(*vals)],flush=True)
    p=OUT/'verified.json';data=dict(plan=sha(q),runs=rows)
    if not p.exists():K.put(p,data)
    assert read(p)==data;print('LOCK51D',sha(p),flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    else:worker(sys.argv[2],int(sys.argv[3]),sys.argv[4],float(sys.argv[5]))

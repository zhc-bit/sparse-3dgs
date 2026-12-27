"""R170A. Extend first-trial R52 author DP-GS coverage, without altering any author code.
Check all releases first. Existing R52 rows 55 and 63 are reused after a complete receipt audit.
Existing R46Q trained models are not used. No metric or held camera input to this program.
"""
from pathlib import Path
import os,sys,contextlib,inspect,hashlib,subprocess,time,shutil
from unittest.mock import patch
J=Path(os.environ['J'])
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
assert __debug__ and J==V/'sparse-round48/job-26122025' and J.resolve()==J
sys.path[:0]=[os.environ['SRC52'],os.environ['DP52']]
import r52_dpsource as U,r52_dp as T
q=T.q;sha=q.sha;read=T.read
P=sha(Path(__file__))
SLOT=os.environ['CUDA_VISIBLE_DEVICES']
assert SLOT in ('0','1') and os.environ.get('PYTHONHASHSEED') is None
OLD=T.HOME
ROOT=J/'results/R170DP'
PRE={55:'75ebb9aaa346c22637a349d28c1f3555e98d663ae3901ec13bbd5662c22cf3aa',63:'cd960a0e4f37feebe6fef196482e3cbc20e0e6fcc8f03a67c060cff17eaa57fe'}
SIX=tuple(q.SIX)
L=[65,69,83,97,24,105,37,110,40,114,106,118,122]
ALL=list(PRE)+L
assert len(set(ALL))==len(ALL)==15 and set(ALL)==set(SIX+U.EXTRA)
assert sha(Path(U.__file__))=='07b34cc77cb955c6cac811b786643d9a794008545ec1d07b8aa77469725e4878'
assert sha(Path(T.__file__))=='674037341e95ef7659a84d8aeef8d5b02f975d6f0e9333091647659cf905f842'
assert sha(Path(q.__file__))=='397dba8633c3f195a4d0c2cec5387d55730c26bbace6e9677cc762d4047ee0ca'
assert sha(T.LOCK)==U.PIN and q.DP==Path.cwd()==q.DP.resolve()
assert Path(sys.prefix)==q.QA/'runtime' and Path(shutil.which('python')).resolve()==Path(sys.executable).resolve()
assert Path(os.environ['TMPDIR']).resolve().is_relative_to(J)
def verified_extra(n):
    x=U.verify(n);d=read(U.ROOT/f'verified/scan{n}.json')
    assert d['inputs']==x and d['manifest']==U.H and d['scan']==n
    return x
def copy_function(f,changes):
    s=inspect.getsource(f)
    for a,b,k in changes:
        assert s.count(a)==k,(a,s.count(a))
        s=s.replace(a,b)
    g={};exec(compile(s,'R170.device-and-scan-router','exec'),f.__globals__,g)
    return g[f.__name__]
# Only extend the auditor's input whitelist, device assignment and expected
# cluster count for scene 37. q.commands still reconstructs and checks the author CLI.
extra_cmd=copy_function(q.commands,[('(55,63,97)','(37,55,63,97)',1)])
setup=copy_function(T.setup,[("['CUDA_VISIBLE_DEVICES']=='0'",f"['CUDA_VISIBLE_DEVICES']=='{SLOT}'",1),
          ("q.commands(n,tag,'0')",f"q.commands(n,tag,'{SLOT}')",1)])
probe=copy_function(T.dev,[("'-i','0'",f"'-i','{SLOT}'",2)])
def measure(d):
    assert d.resolve()==d and V in d.parents
    return sum(t.stat().st_blocks*512 for t in d.rglob('*') if t.is_file())
@contextlib.contextmanager
def route(n):
    assert n in ALL
    with contextlib.ExitStack() as ctx:
        for obj,key,val in [(T,'HOME',OLD if n in PRE else ROOT),(T,'setup',setup),(T,'dev',probe)]:ctx.enter_context(patch.object(obj,key,val))
        if n in U.EXTRA:
            for key,val in [('SIX',U.EXTRA),('DATA',U.ROOT/'small_overlap'),('inputs',verified_extra),('commands',extra_cmd)]:
                ctx.enter_context(patch.object(q,key,val))
        yield
def check(n):
    req,s,m,y,d,_=T.setup(n,1)
    assert req['source']=='dc1ce835ea3c6bb7887333c50df7a13497a45c09'
    assert req['release']==q.inputs(n)
    assert {f.name for f in (s/'images').glob('*.png')}=={'0022.png','0025.png','0028.png'}
    assert req['extraction'][req['extraction'].index('--num_cluster')+1]==str(4 if n in (37,55,63,97) else 1)
    for f in [m,y,d,s]:assert V in f.parents and f.resolve()==f
    if n in U.EXTRA:
        x=read(OLD/f'extra-request/scan{n}.json')['meta']
        assert x['release']==req['release'] and x['code']==req['code']
        for k in ['training','extraction']:
            assert [v.replace(str(OLD),str(ROOT)) for v in x[k]]==req[k]
    return req,m,d
def verify(n):
    a,m,d=check(n);f=d/'sealed.json'
    if n in PRE:assert sha(f)==PRE[n]
    v=read(f);u=d/'request.json'
    assert v['req']==sha(u) and read(u)==a
    for root,items in [(m,v['files']),(d,v['logs'])]:
        for k,h in items.items():
            p=root/k
            assert root in p.parents and p.resolve()==p and sha(p)==h
    assert v['train']['rc']==v['mesh']['rc']==0 and v['post']['faces']>0
    assert v['model']==sha(m/'point_cloud/iteration_10000/point_cloud.ply')
    assert v['post']['sha']==sha(m/'train/ours_10000/fuse_post.ply')
    print('BASE170',n,v['nonfinite'],v['log_faults'],v['count'],v['post']['vertices'],v['started_to_mesh'],sha(f),flush=True)
    return sha(f)
def plan():
    rows={}
    for n in ALL:
        with route(n):
            req,m,d=check(n)
            if n in PRE:verify(n)
            rows[str(n)]=dict(request=req,prior=PRE.get(n),model=str(m.relative_to(V)),receipt=str(d.relative_to(V)))
            print('INPUT170',n,len(req['release']),flush=True)
    with patch.object(T,'HOME',ROOT):
        T.put(ROOT/'plan.json',dict(program=P,selection=U.PIN,author=q.CODE,rows=rows,split=[L[::2],L[1::2]]))
    print('DPPLAN',sha(ROOT/'plan.json'),flush=True)
def budget():
    f=J/'logs/170duA.log'
    assert f.with_suffix('.rc').read_text().strip()=='0' and (J/'logs/169PackA.rc').read_text().strip()=='0'
    b=int(f.read_text().split()[0])
    used=measure(ROOT)
    bound=b+used+2*245000000+230000000
    print('BUDGET170',b,used,bound,flush=True)
    assert bound<1024000000000
def main():
    if sys.argv[1]=='check':return plan()
    spec=read(ROOT/'plan.json')
    assert spec['program']==P and spec['split']==[L[::2],L[1::2]]
    if sys.argv[1]=='audit':
        items={}
        for n in ALL:
            with route(n):items[str(n)]=verify(n)
        with patch.object(T,'HOME',ROOT):
            T.put(ROOT/'sealed.json',dict(scans=items,plan=sha(ROOT/'plan.json'),program=P))
        print('ALL170',sha(ROOT/'sealed.json'),flush=True);return
    assert sys.argv[1]=='run'
    todo=L[int(SLOT)::2]
    if len(sys.argv)>2:
        batch=list(map(int,sys.argv[2:]))
        assert set(batch)<=set(todo) and len(set(batch))==len(batch)
        todo=batch
    for n in todo:
        with route(n):
            a,m,d=check(n)
            assert n not in PRE and a==spec['rows'][str(n)]['request'] and ROOT in d.parents
            if not (d/'sealed.json').is_file():
                budget()
                T.main(n,1,'build')
            verify(n)
    print('SIDE170',SLOT,todo,flush=True)
if __name__=='__main__':main()

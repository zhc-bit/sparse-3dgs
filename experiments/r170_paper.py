"""Author scoring for the explicit R170 paper comparison, CPU only.
Single call per scene in a fresh scratch directory. Inputs, published values and outputs are pinned.
Author eval.py uses default_rng() without a seed. Do not pick or average repetitions.
"""
import os,sys,time,csv,json,math,shutil,subprocess,hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import fmean,median
J=Path(os.environ['J']);V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
assert __debug__ and J==V/'sparse-round48/job-26122025' and J.resolve()==J
sys.path.insert(0,str(Path(os.environ['EV'])/'experiments'))
import r43_record as R,r46_dpauthor as Q
from r43_record import read,match,sha
P=sha(Path(__file__))
PLAN='2ca4ce0bbb32ef1ac9dee6fe3ed43f115e1f53869d9a6504bd789f532bd6a7a3'
D=J/'results/R170DP';SPEC=read(D/'plan.json',PLAN)
OUT=J/'reports/replications/dtu3/170/author-paper'/P[:12]
ROOT2=V/'sparse-round2/job-911430/eval-dtu'
ROOT3=V/'sparse-round32/job-13132146/resume1494311/refdev/data/dtu_mesh_eval'
ROOT5=V/'sparse-round47/job-18193332/truth/dtu_mesh_eval'
HIST={55,63}
PAPER={24:0.57,37:1.71,40:1.37,55:0.71,63:0.84,65:1.11,69:0.64,83:1.04,97:0.7,105:0.74,106:0.76,110:0.65,114:0.45,118:0.66,122:0.76}
FULL=0.85
REF='https://arxiv.org/html/2607.03765v1'
assert set(map(str,PAPER))==set(SPEC['rows']) and len(PAPER)==15 and abs(fmean(PAPER.values())-0.8473333333333333)<1e-10
assert Path.cwd()==Q.DP==Q.DP.resolve() and Path(sys.prefix)==Q.QA/'runtime'
assert Path(shutil.which('python')).resolve()==Path(sys.executable).resolve() and Path(os.environ['TMPDIR']).resolve()==J/'tmp'
SCRIPTS=Q.source()
def source(n):
    u=SPEC['rows'][str(n)]
    path=Q.DATA if n in Q.SIX else J/'data/52/author/small_overlap'
    base=ROOT2 if n in Q.SIX else ROOT3 if n in (24,37,40,106) else ROOT5
    a=J/f'results/R169B/Wide/scan{n}'
    gt=a/f'score/fixed23/scan{n}/K5'
    proof=read(gt/'proof.json',read(a/'done.json')['geo'])
    truth=read(gt/'request.json',proof['request'])['truth']
    assert set(truth)=={f'ObsMask/ObsMask{n}_10.mat',f'ObsMask/Plane{n}.mat',f'Points/stl/stl{n:03d}_total.ply'}
    for k,h in truth.items():match(base/k,h)
    for k,(b,h,c) in u['request']['release'].items():assert match(path.parent/k,h).stat().st_size==b
    assert u['request']['code']==SCRIPTS and u['request']['source']==Q.CODE
    return path,base,truth
def paths(n):
    u=SPEC['rows'][str(n)];base=(J/'results/52/build/DPGS' if n in HIST else D)/'r1'
    d=base/f'receipt/scan{n}';m=base/f'output/DTU/scan{n}_mast3r_sfm_small_overlap'
    assert d==V/u['receipt'] and m==V/u['model']
    return u,d,m
def result(n):
    d=OUT/f'scan{n}'
    a=R.verify(d)
    t=a['request'];q=read(d/'results.json')
    u,r,m=paths(n)
    sign=read(r/'sealed.json',t['receipt'])
    assert t['program']==P and t['plan']==PLAN and t['mesh']==sign['post']['sha']
    assert t['source']==u['request']['source']==Q.CODE
    assert sign['nonfinite']==t['invalid'] and sign['count']==t['count']
    assert q==a['metrics']
    if (D/'sealed.json').is_file():assert t['receipt']==read(D/'sealed.json')['scans'][str(n)]
    return q,t,a
def score(n):
    path,gt,truth=source(n)
    u,d,m=paths(n)
    folder=OUT/f'scan{n}'
    if (folder/'verified.json').is_file():return result(n)[0]
    h=sha(d/'sealed.json')
    if n in HIST:assert h==u['prior']
    s=read(d/'sealed.json',h);assert read(d/'request.json',s['req'])==u['request']
    original=match(m/'train/ours_10000/fuse_post.ply',s['post']['sha'])
    assert s['train']['rc']==s['mesh']['rc']==0
    assert original.stat().st_size<200000000
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix=f'author-cd-{n}-') as tmp:
        p=Path(tmp);f=p/'fuse_post.ply'
        shutil.copyfile(original,f);match(f,s['post']['sha'])
        cmd=['python','scripts/dtu_eval/evaluate_single_scene.py','--input_mesh',str(f),'--scan_id',str(n),
            '--dataset_dir',str(path),'--DTU',str(gt),'--data_type','small_overlap']
        for v in (p,Q.DP,path,gt):assert V in v.parents and v.resolve()==v and ' ' not in str(v)
        req=dict(program=P,plan=PLAN,source=Q.CODE,cmd=cmd,scan=n,mesh=s['post']['sha'],receipt=h,truth=truth,
          scripts=SCRIPTS,invalid=s['nonfinite'],count=s['count'],official=REF,published=PAPER[n],line='DTU table 1 Ours # (MASt3R)')
        R.put(folder/'request.json',req)
        start=time.monotonic()
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',TMPDIR=str(p),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2')
        log=folder/'evaluate.log'
        print('STARTPAPER',n,h,flush=True)
        with log.open('xb') as w:
            r=subprocess.run(cmd,cwd=Q.DP,env=env,stdin=subprocess.DEVNULL,stdout=w,stderr=subprocess.STDOUT)
        end=time.monotonic()
        R.put(folder/'exit.json',dict(rc=r.returncode,log=sha(log),wall=end-start))
        assert r.returncode==0 and 'Traceback (most recent call last)' not in log.read_text(errors='replace')
        match(f,req['mesh']);match(original,req['mesh'])
        q=read(p/'results.json');assert set(q)=={'mean_d2s','mean_s2d','overall'}
        assert all(math.isfinite(x) and 0<=x<=20 for x in q.values())
        assert abs(.5*(q['mean_d2s']+q['mean_s2d'])-q['overall'])<1.e-10
        with R.produce(folder/'results.json') as out:out.write((p/'results.json').read_bytes())
        mesh=p/'culled_mesh.ply'
        from plyfile import PlyData
        import numpy as np
        ply=PlyData.read(str(mesh))
        vert=ply['vertex'].data
        assert len(vert)>0 and len(ply['face'].data)>0 and all(np.isfinite(vert[k]).all() for k in vert.dtype.names)
        temps={x.name:[x.stat().st_size,sha(x)] for x in p.glob('*.ply')}
        assert set(temps)=={'culled_mesh.ply','fuse_post.ply',f'vis_{n:03d}_d2s.ply',f'vis_{n:03d}_s2d.ply'}
        R.seal(folder,req,[folder/z for z in ('request.json','exit.json','evaluate.log','results.json')],metrics=q,artifacts=temps,wall=end-start)
        result(n)
        print('PAPER170',n,'%.7f'%q['overall'],PAPER[n],'%.7f'%(q['overall']-PAPER[n]),s['nonfinite'],round(end-start,2),flush=True)
    return q
def table():
    rows=[];proof={}
    for n in PAPER:
        q,t,v=result(n);y=q['overall']
        rows.append(dict(n=n,CD='%.8f'%y,A='%.8f'%q['mean_d2s'],C='%.8f'%q['mean_s2d'],paper='%.2f'%PAPER[n],gap='%.8f'%(y-PAPER[n]),bad=t['invalid'],count=t['count'],s=round(v['wall'],3)))
        proof[str(n)]=sha(OUT/f'scan{n}/verified.json')
    R.table(OUT/'replication.csv',rows)
    stats=[]
    for key,ns in [('all',list(PAPER)),('finite',[a['n'] for a in rows if not a['bad']]),('nonfinite',[a['n'] for a in rows if a['bad']]),('six',list(Q.SIX))]:
        if not ns:continue
        y=[result(n)[0]['overall'] for n in ns];x=[PAPER[n] for n in ns]
        delta=[a-b for a,b in zip(y,x)]
        paper=FULL if key=='all' else fmean(x)
        row=dict(scope=key,n=len(ns),ours=fmean(y),paper=paper,printed_mean=fmean(x),delta=fmean(y)-paper,
          pct=100.*(fmean(y)/paper-1.),gap=fmean(delta),med=median(delta),mae=fmean(map(abs,delta)),
          low=sum(v<-.005 for v in delta),within=sum(abs(v)<=.005 for v in delta),high=sum(v>.005 for v in delta))
        stats.append(row);print('DIFF170',key,*[round(v,7) for v in list(row.values())[1:]],flush=True)
    R.table(OUT/'summary.csv',stats)
    R.seal(OUT,dict(program=P,plan=PLAN,author=Q.CODE,source=REF,proof=proof),[OUT/'replication.csv',OUT/'summary.csv'])
    R.verify(OUT);print('PAPER_VERIFIED',sha(OUT/'verified.json'),flush=True)
def run():
    if sys.argv[1]=='check':
        for n in PAPER:print('CHECKPAPER',n,source(n)[1],flush=True)
        return
    assert sys.argv[1]=='measure'
    rest=list(PAPER)
    while rest:
        ready=[n for n in rest if paths(n)[1].joinpath('sealed.json').is_file()]
        if not ready:
            for slot in (0,1):
                stop=J/f'logs/170Train{slot}A.rc'
                if stop.exists() and stop.read_text().strip()!='0':raise RuntimeError(('author run interrupted',stop))
            time.sleep(7);continue
        for n in ready:score(n);rest.remove(n)
    table()
if __name__=='__main__':run()

"""51D exclusive fixed-geometry benchmark: times restart at construction of the
same pixel operator and include 24 steps, real serialization, readback and one
source render; also time 25 fixed camera renders. Not full K5 cold time.
"""
from r51_light import *
import r51_light as L
from tempfile import TemporaryDirectory
from statistics import mean
import subprocess
VERSION2=sha(Path(__file__).resolve())
ROOT=J/'reports/51D-bench'
def checkgpu():
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    print('GPU',os.getpid(),text.strip().replace('\n','/'),flush=True)
    # Some containers expose host rather than namespace PIDs. A single active
    # context on the sole visible card and our device allocation are required.
    assert torch.cuda.device_count()==1 and torch.cuda.memory_allocated()>0 and len(text.strip().splitlines())<=1
    return text
def measure(n,rep,tag,geo,mat,views,c0,fullK,w,d,bank):
    gc.collect();torch.cuda.empty_cache()
    lib=M.Rows.load()
    torch.cuda.reset_peak_memory_stats();t=sync()
    S,storage=M.cache(views,mat,lib);cc=M.centres(S,geo['xyz']);t1=sync()
    if tag=='direct':
        with M.strict():payload,h,y,u=K.solve(S,c0,M.op)
        it=u['prep']+u['iterate']+u['pack']
    else:
        x,h,y,u=dense(tag,S,c0,M.op,geo)
        it=u['prep']+u['iters_s']
    t2=sync();del S
    if tag=='direct':
        with M.strict():
            state=M.package(d,geo,payload,cc);obj=M.fetched(d,state['sha']);assert M.replay(obj,payload,cc)
        size=state['nbytes'];angular=state['angular']
        def render(view):
            with M.strict():return eng.render(Q.uniform(obj.geo,obj.run(Q.center(view))),view)
    else:
        f=d/'field.npz'
        with R.produce(f) as fp:sh.encode(fp,x)
        obj=sh.tensors(sh.read(f))
        assert all(torch.equal(obj[v],x[v]) for v in x)
        size=f.stat().st_size;angular=sum(x[k0].numel()*4 for k0 in sh.COLOR)
        def render(view):return eng.render(obj,view)
    check=render(eng.P.View('score',fullK[0],w['E'][0],1200,1600,'readout',-1));t3=sync()
    fixed={i:V.msha(check[i]) for i in ('z','id','alpha')}
    imgs=[eng.P.View('score',K0,e,1200,1600,'readout',-1) for v,K0,e,*_ in bank]
    assert len(imgs)==25
    for v in imgs[:3]:render(v)
    t4=sync()
    for v in imgs:render(v)
    t5=sync()
    row=dict(scan=n,rep=rep,tag=tag,cache=t1-t,fit=t2-t1,fit_noprobe=it,export=t3-t2,through=t3-t,render25=t5-t4,
           fps=25./(t5-t4),file=size,appearance=angular,peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),op=storage,
           error=h[-1]['obj'],**fixed)
    print('SPEED',n,rep,tag,*[round(row[k],4) for k in ('through','fit','export','fps')],size,row['peak'],flush=True)
    return row
@torch.no_grad()
def main():
    eng.setup();k.precise();k.reset39();torch.set_num_threads(2)
    pin,pack=E.records(J/'results/48B','six',['111'])
    methods=['SH0','SH1','SH3','direct'];ns=list(sets['six']);allrows=[];proof={}
    for i,n in enumerate(ns):
        a,p=pack['111'][n];d=ROOT/f'scan{n}'
        req=dict(n=n,method=methods,source=pin,model=a,rep=3,program=VERSION2,build=L.VERSION,protocol='Rows both scales, 24 steps, resident libraries, serialize/reload one complete deployment, includes probes. No prefilled operators.')
        if not (d/'verified.json').exists():
            w,src,obj,c0,mat,views,fullK=prepare(n,a,p);bank,_=E.A.E.bank(n);rows=[]
            M.Rows.load();M.U.load();gpu=[checkgpu()]
            for r in range(3):
                seq=np.roll(methods,(r+i)%len(methods)).tolist()
                if (r+i)%2:seq.reverse()
                for tag in seq:
                    q=d/f'{r}-{tag}.json'
                    if not q.exists():
                        with TemporaryDirectory(dir=J/'tmp',prefix='bench51D-') as tmp:
                            row=measure(n,r,tag,obj.geo,mat,views,c0,fullK,w,Path(tmp),bank)
                        R.put(q,dict(request=req,row=row))
                    result=read(q);assert result['request']==req;rows.append(result['row'])
                gpu.append(checkgpu())
            for key in ('z','id','alpha'):assert len({x[key] for x in rows})==1
            R.table(d/'cost.csv',rows);R.seal(d,req,B.allfiles(d),gpu=gpu)
            del bank,mat,views,w,obj,c0
        R.verify(d,req);proof[str(n)]=sha(d/'verified.json')
        import csv
        with (d/'cost.csv').open() as f:allrows+=list(csv.DictReader(f))
    R.table(ROOT/'raw.csv',allrows)
    for tag in methods:
        l=[x for x in allrows if x['tag']==tag];assert len(l)==18
        print('BENCH51',tag,*[round(mean(float(x[k0]) for x in l),6) for k0 in ('through','fit','fit_noprobe','export','fps','file','appearance','peak')],flush=True)
    R.seal(ROOT,dict(scenes=proof,program=VERSION2),[ROOT/'raw.csv']);R.verify(ROOT)
    print('BENCHPIN',sha(ROOT/'verified.json'))
if __name__=='__main__':main()

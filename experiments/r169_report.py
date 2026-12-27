"""R169 audit and grouped paired estimates. Does not change the scored predictions."""
import os,sys,csv,time,math,statistics,hashlib
from pathlib import Path
from experiments import r43_record as R
import numpy as np
J=Path(os.environ['J'])
assert J.resolve()==J==R.ROOT/'sparse-round48/job-26122025'
def library(fn,commit,pin):
    p=J/'src'/commit
    R.match(p/fn,pin)
    sys.path.insert(0,str(p))
library('r169_archive.py','85aed87753b87457989cad9a706496b758b38ae9','4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3')
from r169_archive import decode_ply
library('r168_compare.py','8721660f8b2c738122b6b60ed3fd5009e09f32b1','4ec6d7ab62468bddf136713fdcdede4b5098dbce764433f64950858627f60f90')
import r168_compare as C
S=J/'results/R169B'
BUILD='ccc9048a8648632696ba2e47a45076f188ef9b2d2a8ca854d23e30ebcb0f0f6a'
P=R.sha(Path(__file__))
D=J/'reports/169'/P[:12]
TAGS=['NoCal','NoProp','Wide','Full','Zero']
A=C.SCANS
R.match(C.D/'verified.json','28495aa3213c7d9ff62881730d260ee8b0d556905779b7a2e0928b2636f78fa3')
G=R.read(C.D/'verified.json')
M=C.index(C.D/'long.csv',G['tables']['long'],'Pile')
assert R.read(S/'plan.json')==dict(program=BUILD,scans=A,tags=TAGS,source=C.PIN)
def scene(t,n,pin):
    d=S/t/f'scan{n}'
    q=R.read(d/'done.json',pin);assert q['program']==BUILD
    z=R.read(d/'sealed.json',q['pred'])
    for k,h in z['files'].items():R.match(d/k,h)
    mesh=hashlib.sha256(decode_ply((d/'surface.kply').read_bytes())).hexdigest()
    assert mesh==z['record']['mesh']
    v=R.read(d/'verified.json')
    assert v['request']==dict(z['request'],data=v['request']['data']) and z['request']['parent']==C.PIN
    assert v['mesh']['sha']==mesh
    R.match(d/'joint.csv',q['score'])
    r,=csv.DictReader((d/'joint.csv').open())
    assert r['scan']==str(n) and r['tag']==t and r['mesh']==mesh
    dst=d/f'score/views/scan{n}';R.match(dst/'verified.json',q['views'])
    cam=R.verify(dst)
    assert len(set(cam['request']['test']))==25 and cam['request']['seal']==q['pred']
    proof=d/f'score/fixed23/scan{n}/K5'
    st=R.read(proof/'proof.json',q['geo'])
    R.match(proof/'verified.json',st['verified'])
    zp=R.read(proof/'verified.json')
    assert R.read(proof/'request.json')['seed']==23 and zp['row']['mesh']==mesh
    y={k:float(r[k]) for k in C.T}
    assert all(math.isfinite(a) for a in y.values())
    assert abs((y['d2s_keep']+y['s2d_keep'])/2-y['keep'])<1.e-9
    if t in ('NoCal','NoProp'):
        b=R.read(J/f'results/R168A/scan{n}/sealed.json')
        assert v['request']['data']==b['input'] and v['positions']==b['positions']
        opt=R.read(d/'optics169.json')
        if t=='NoCal':assert opt['frequency']['native']
        else:
            assert opt['propagated']==0
            o=R.read(J/f'results/R168A/scan{n}/Pile/optics168.json')
            assert o['frequency']==opt['frequency']
    return y
def summary(tag):
    j=TAGS.index(tag)
    parents={};probes={}
    for i in range(2):
        p=S/tag/f'side{i}.json'
        parents[str(i)]=R.sha(p)
        a=R.read(p);assert set(a)==set(map(str,A[(i+j)%2::2]))
        for n,f in a.items():probes[int(n)]=scene(tag,int(n),f)
    assert set(probes)==set(A)
    out=D/tag;record=[];paired=[]
    for part,nums in C.SPLITS.items():
        length=len(nums)
        ix=np.random.default_rng(16923).integers(0,length,(100000,length),dtype=np.int16)
        record.append(dict(part=part,tag=tag,**{k:C.mean(probes[n][k] for n in nums) for k in C.T}))
        for k in C.T:
            dif=np.array([C.gain(k)*(float(M[n][k])-probes[n][k]) for n in nums])
            lo,hi=np.quantile(dif[ix].mean(axis=1),[.025,.975]);delta=C.mean(dif)
            r=dict(part=part,tag=tag,k=k,gain=delta,wins=int(sum(dif>0)),lo=lo,hi=hi,median=float(np.median(dif)),
                  loo=(sum(dif)-max(dif))/(length-1),worst=min(dif),worstn=nums[int(np.argmin(dif))],
                  best=max(dif),bestn=nums[int(np.argmax(dif))],sign=C.prob(dif))
            paired.append(r)
    mini=[dict(n=n,**{k:format(probes[n][key],'.6f') for k,key in zip('CD A C F1 FG W Lf Lw'.split(),C.K[:4]+['fg_psnr','whole_psnr','fg_L200','whole_L200'])}) for n in A]
    files={}
    for k,rows in dict(scene=[dict(n=n,tag=tag,**probes[n]) for n in A],paired=paired,means=record,short=mini).items():
        f=out/(k+'.csv');R.table(f,rows);files[k]=R.sha(f)
    R.put(out/'verified.json',dict(program=P,sides=parents,files=files,baseline=G['tables']['long'],seed=16923,reps=100000))
    for part in ('all','other11'):
        r=next(x for x in paired if x['k']=='keep' and x['part']==part)
        print('GAIN169',tag,part,r['wins'],r['worstn'],*['%.6f'%r[x] for x in ['gain','lo','hi','loo','worst']],flush=True)
    def line(q):return ' '.join('%.6f'%q[k] for k in C.K[:4]+['fg_psnr','whole_psnr','fg_L200','whole_L200'])
    print('ABS169',tag,line(record[0]),flush=True)
    print('N110',tag,line(probes[110]),flush=True)
    print('DONE169',tag,R.sha(out/'verified.json'),flush=True)
def wait(t):
    for i in (0,1):
        f=S/t/f'side{i}.json';rc=J/'logs'/('169'+('Left' if not i else 'Right')+'B.rc')
        while not f.exists():
            if rc.exists():raise RuntimeError((rc,rc.read_text(),f))
            time.sleep(5)
if __name__=='__main__':
    assert sys.argv[1] in TAGS+['all']
    for t in (TAGS if sys.argv[1]=='all' else [sys.argv[1]]):
        wait(t);summary(t)

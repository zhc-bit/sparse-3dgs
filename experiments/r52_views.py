"""One pass over the exact 25-camera banks. No omission of zero-coverage images."""
from r52_seal import *
import r52_draw as W
import numpy as np,torch,gc,time
from statistics import mean
from experiments import r46_fifteen_eval as E
BASE=O/'views'
PROG=sha(Path(__file__))
SETS=('native','repeat','other','dp','factor')
KEYS=['psnr','ssim','L5','L200','hit5','miss_rate']
def batch(t):
    if t in ('K5','K5Center'):return 'native'
    if t in ('K5-r2','K5-r3'):return 'repeat'
    if t in ('MAtCha','MAtChaDA3'):return 'other'
    if t=='DPGS':return 'dp'
    assert t in F.TAGS+['D0','D7','D3']
    return 'factor'
def tags(n,name):return [t for t in sorted(gate()[0]['dtu'][str(n)]['fields']) if batch(t)==name]
def bank(n):
    gate()
    with patch.object(K,'BASE',E.TRUTH.parent):
        b,q=E.bank(n)
    assert len(b)==25 and set(x[0] for x in b)==set(HELD)
    cams,cal=W.cameras(n)
    for (v,kv,e,*rest),(i,k0,e0) in zip(sorted(b,key=lambda x:x[0]),sorted(cams,key=lambda x:x[0])):
        assert v==i
        np.testing.assert_allclose(kv,k0,atol=1.e-6,rtol=0)
        np.testing.assert_allclose(e,e0,atol=1.e-7,rtol=0)
    return b,q
def parse(d,n):
    with (d/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==50
    summary={}
    for part in ('whole','fg'):
        x=[r for r in rows if r['part']==part]
        assert len(x)==25 and {int(a['camera']) for a in x}==set(HELD)
        for key in KEYS:
            a=[float(v[key]) for v in x];assert all(map(math.isfinite,a))
            summary[part+'_'+key]=mean(a)
        if part=='whole':assert all(int(v['pixels'])==1920000 for v in x)
    return summary,rows
def prior(n,t,rec):
    if batch(t)!='factor' or n in F.FIVE or n in SIX and t=='D0':return
    stage='48B' if t in F.TAGS else '49C'
    group='dev' if n in F.DEV else 'six'
    d=J/f'results/{stage}-score'/group/t/f'views/scan{n}'
    if not (d/'verified.json').is_file():return
    v=R.verify(d);q=v['request'];x=F.ablation(n,t)
    assert q['scan']==n and q['seal']==x[2] and q['trial']['model']==rec['sha']
    if q['source']!=sha(E.HERE):return
    assert q['test']==list(HELD)
    return d
def start(name):
    gate()
    if name in ('other','dp'):return W.start('dp' if name=='dp' else 'main')
    from experiments.r46_kviews import R as eng
    eng.setup();torch.set_num_threads(2);W.cv2.setNumThreads(1)
    return None
def prediction(n,t,A=None):
    p,rec=get(n,t,'fields')
    if batch(t) in ('other','dp'):
        renderer,h,obj=W.reader(t,n,A)
        assert h==rec['sha']
        return renderer,obj
    from experiments.r46_kviews import M,R as eng,Q
    obj=M.fetched(p.parent,rec['sha'])
    def render(v,k,e):
        view=eng.P.View('score',k,e,1200,1600,'readout',-1)
        c=Q.center(view)
        with M.strict():return eng.render(Q.uniform(obj.geo,obj.run(c)),view)
    return render,obj
@torch.no_grad()
def live(n,t,A,data,d,req):
    from experiments import r33_full as V
    p,q=data
    spec=dict(req,truth=q,metric=sha(Path(V.measure.__code__.co_filename)),reader=sha(Path(W.__file__)))
    if (d/'verified.json').is_file():
        assert R.verify(d)['request']==json.loads(json.dumps(spec))
        return
    R.put(d/'request.json',spec)
    render,obj=prediction(n,t,A);rows=[];digests=[]
    for v,k,e,im,y,masks in p:
        r=render(v,k,e)
        W.check(r)
        fields=('z','alpha','rgb','id') if 'id' in r else ('z','alpha','rgb')
        digests.append(dict(scan=n,tag=t,camera=v,**{key:V.msha(r[key]) for key in fields}))
        stats=V.measure(n,t,v,0.,r['rgb'],r['z'],r['alpha'],im,y,masks)
        for u in stats:
            u.update(hit5=u['within5']/u['n'],miss_rate=u['miss']/u['n'])
        rows+=stats
        del r
    assert len(rows)==50 and len(digests)==25
    R.table(d/'metrics.csv',rows);R.table(d/'hash.csv',digests)
    R.seal(d,spec,[d/f for f in ('request.json','metrics.csv','hash.csv')])
    R.verify(d)
def run(name,part,total):
    assert name in SETS and 0<=part<total<=3
    A=start(name)
    todo=[(n,t) for n in ALL for t in tags(n,name)][part::total]
    assert todo
    for n in ALL:
        data=None
        for j,t in todo:
            if j!=n:continue
            src,rec=get(n,t,'fields')
            out=BASE/t/f'scan{n}'
            req=dict(scan=n,tag=t,model=rec,gate=gate()[1],program=PROG,bank=sha(E.HERE),cameras=list(HELD))
            if (out/'verified.json').exists():
                R.verify(out,req);continue
            tic=time.monotonic();d=prior(n,t,rec)
            if d is None:
                d=out/'details'
                if data is None:data=bank(n)
                live(n,t,A,data,d,req)
            sums,rows=parse(d,n)
            row=dict(scan=n,tag=t,model=rec['sha'],origin=str(d.relative_to(J)),proof=sha(d/'verified.json'),**sums)
            R.put(out/'summary.json',row)
            R.seal(out,req,[out/'summary.json'],wall_s=time.monotonic()-tic)
            print('PH52',n,t,*[round(row[k],6) for k in ['whole_psnr','fg_psnr','whole_L200','whole_hit5']],flush=True)
        del data;gc.collect();torch.cuda.empty_cache()
    print('PH52_DONE',name,len(todo),part,total,flush=True)
def combine():
    scenes=[];rows=[]
    for n in ALL:
        for t,rec in gate()[0]['dtu'][str(n)]['fields'].items():
            d=BASE/t/f'scan{n}';v=R.verify(d)
            assert v['request']['gate']==gate()[1] and v['request']['model']==rec
            q=read(d/'summary.json');p=J/q['origin'];match(p/'verified.json',q['proof']);R.verify(p)
            check,data=parse(p,n)
            assert all(q[k]==x for k,x in check.items())
            scenes.append(dict(q,wall_s=v['wall_s']))
            for r in data:rows.append(dict(r,arm=t,scan=n))
    assert len(scenes)==231 and len(rows)==11550
    b=PAPER/'views'
    R.put(b/'all.json',scenes);R.table(b/'scene.csv',scenes);R.table(b/'camera.csv',rows)
    R.seal(b,dict(gate=gate()[1],program=PROG),[b/k for k in ('all.json','scene.csv','camera.csv')])
    print('SCENES52',len(scenes),len(rows),sha(b/'verified.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='combine':combine()
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))

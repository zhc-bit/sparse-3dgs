"""168B/C. Frozen pair of full fields, original K5 route, seed 23 and 25 held cameras."""
import sys,csv,os,time,gc
from pathlib import Path
import r48_eval as E
import torch
from experiments import r43_record as R
J=E.J;sha=R.sha;read=R.read
SRC=J/'results/R168A'
P=sha(Path(__file__).resolve())
ROOT=J/'reports/168'/P[:12]
PROGRAM='1bd707ef039075a4a79e0da55c543551261fbb875e445ea5b47a91171c8601d0'
SCANS=[24,37,40,106,55,63,65,69,83,97,105,110,114,118,122]
ROSTER=['Pile','MeanPile']
def size(d):return sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
def guard():
    assert __debug__ and sha(Path(E.__file__))=='5fff4b67e9b8696bebb601aa751e02ddddbeccdb5c1b74ee6f3e6083f69c0755'
    assert (J/'logs/166duA.rc').read_text().strip()=='0' and (J/'logs/168PackA.rc').read_text().strip()=='0'
    lines=(J/'logs/168PackA.log').read_text().splitlines()
    assert 'CHECK stopped168 180' in lines
    credit=int([l for l in lines if l.startswith('TOTAL pack stopped168 ')][-1].split()[-1])
    base=int((J/'logs/166duA.log').read_text().split()[0])
    growth=sum(size(J/f'results/R{n}A') for n in (164,165,166,167,168))
    front=sum(size(J/f'results/48-inputs/scan{n}') for n in SCANS[-5:])
    bound=base+growth+front-credit+220000000+2*470000000
    print('STORAGE168',base,growth,front,credit,bound,flush=True)
    assert bound<1024000000000
def step(arm):
    assert arm in ROSTER and set(SCANS)==set(E.sets['all'])
    guard()
    pin,pack=E.records('R168A','all',ROSTER)
    scenes=read(SRC/'all-sealed.json',pin)
    for n in SCANS:
        lock=read(SRC/f'scan{n}/sealed.json',scenes[str(n)])
        assert lock['request']['program']==PROGRAM and lock['request']['fixed']==ROSTER
        for k in ROSTER:
            a,p=pack[k][n];v=read(p/'verified.json',lock['cells'][k])
            assert v['request']['data']==lock['input'] and v['positions']==lock['positions']
    root=ROOT/arm
    E.A.route(root,pack[arm],pin)
    note=dict(pin=pin,program=P,build=PROGRAM,arm=arm,order=SCANS,seed=23,cameras=list(E.A.E.TEST))
    R.put(root/'plan.json',note)
    assert len(note['cameras'])==25
    rows=[]
    for n in SCANS:
        start=time.monotonic()
        p=E.measured(root,n,pin)
        row=dict(scan=n,tag=arm,**{k:v for k,v in p.items() if k not in ('arm','source','tag','scan')})
        gc.collect();torch.cuda.empty_cache()
        E.A.E.views(n,pin)
        d=root/f'views/scan{n}'
        v=R.verify(d)
        assert v['request']['seal']==pin and v['request']['test']==note['cameras']
        z,=csv.DictReader((d/'summary.csv').open())
        assert int(z['scan'])==n
        row.update({k:float(x) for k,x in z.items() if k not in ('arm','scan')})
        row['source_id']=pack[arm][n][0]['model']
        row['retained']=sha(d/'verified.json')
        rows.append(row)
        R.table(root/f'joint-{n}.csv',[row])
        print('SCORE168',n,arm,row['keep'],row['F1'],row['fg_psnr'],row['whole_L200'],time.monotonic()-start,flush=True)
        gc.collect();torch.cuda.empty_cache()
    R.table(root/'joint.csv',rows)
    R.put(root/'scores.json',dict(request=note,items={str(n):sha(root/f'joint-{n}.csv') for n in SCANS},table=sha(root/'joint.csv')))
    print('SCORED168',arm,sha(root/'scores.json'),sha(root/'joint.csv'),flush=True)
if __name__=='__main__':step(sys.argv[1])

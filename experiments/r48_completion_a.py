"""A material gate, no inference, no new seed, no geometry write.
Historical material is never imported as supervision. Camera/pixel intersections
are diagnostics only, never counted as distinct 3-D tasks or surface area.
"""
from pathlib import Path
import sys,os,csv,json,hashlib,time
import numpy as np
from statistics import mean
from experiments import r43_record as R
from experiments.r43_record import sha,read,verify,match
J=R.checked(Path(os.environ['J']))
Y=R.base(45)/'results';A=R.base(46)/'results';Z=R.base(44)/'results'
W=J/'reports/completionA'
NS=(24,37,40,106)
roots=dict(joint1='90ac67ff952da5e0f9b0790336c9feed85fa69860a92b257f1dff5086699316b',voljoint1='ff8e4585c81d1b85fb7b85a07de62405e272559e3b0245c1f2cd52b8a0ef91dd')
frames={37:('b30a8f3b6353cef00e231537c9b27c96bc456e9115598edc5b3c156ccf12d68a','7110fbf4960257df5ad43885b2a9c44cadf0902f1b1d5b960a3af6154195b613','0be4f6a04001c1023ca966f2800548c420879e64312ac472d4fceac5eea6e8cc'),40:('c2191297c93d6140d7b32ae31d1ab2f1e33d7a3ec02a498e902ec2634b4d29c6','64c5cd229bc43838cfd5d9f0c7994dfaf8655640875af28f388eadc6021fe39c','a179137d2a1d0cb8ae2e0d3f4a82eada1f90d1606cb558dfb48100cac974da30')}
samples={24:'e9fac0cc17fed83daf32bc56cbc3ef64035bc40357efe5aae40ff1b2f8a9a94d',37:'b22467b86600cf76238de42c79590835dee56f1450e7c2ad62785d723d16bd6c',40:'646a0fa11f3debfeefbd6b5e20776dc5dda6533c4f6c28906dd84481bbad4411',106:'917d0784384cde1ce7b71e4be71682d70dbe3cbebddf6c0a53b7dba2f77e5418'}
scores={24:'3b1d70fc8b811cac4510a48811296f3f4ebed2dd48df291176c3d601baf3104f',37:'8f1cdea72c7e8267b20e68b2b8c8faaaf85e310910bcb957090bcc01ae655191',40:'c42ad33bc9fca5cec92ba9cd00f021b35215e6c6400fc7301fc3371695fc4958',106:'5f7a9958efef59efd15503bae01266d06f26fb066f15d52acdf9800e2f188a9f'}
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def valid(d,h):
    match(d/'verified.json',h);return verify(d)
def potential():
    out=[]
    for name,h in roots.items():
        p=Y/'45A-overlap'/name;valid(p,h)
        data=rows(p/'tasks.csv');assert len(data)==3456
        for n in NS:
            a=[r for r in data if int(r['scan'])==n]
            root=lambda k:{int(r['task']) for r in a if k is None or float(r[k])>0.}
            assert len(root(None))==24 and len(a)==864
            assert all(len({row['net'] for row in a if int(row['task'])==j})==1 for j in root(None))
            both=root('tight')&root('net')
            assert both==root('netTight')
            out.append(dict(cohort=name,scan=n,requests=len(a),unique_ids=24,depth_upper=len(root('net')),
                two_controls=len(root('tight')),both=len(both),both_ids='/'.join(map(str,sorted(both))),
                upper_pos_sum_mm2=sum({int(x['task']):max(0.,float(x['net'])) for x in a}.values()),
                upper_intersection_mm2=sum({int(x['task']):float(x['net']) for x in a if int(x['task']) in both}.values()),
                strong=len(root('strongTight')),seal=h))
            print('TASK',name,n,len(root('net')),len(root('tight')),len(both),flush=True)
    R.table(W/'upper-tasks.csv',out)
def video():
    out=[]
    for n in frames:
        for kind,h in zip(('control','viewcrafter','cami2v'),frames[n]):
            src=Y/'45B-pilot/trial1/motion'
            p=src/'graph1d'/f'scan{n}'/kind
            v=valid(p,h);valid(src/'graph1'/f'scan{n}'/kind,v['request']['primary'])
            data=rows(p/'summary.csv')
            for model in sorted({r['model'] for r in data}):
                a=[r for r in data if r['model']==model and r['arm'] in ('Left','Right')]
                if kind!='control':assert {int(r['seed']) for r in a}=={440031,440047} and len(a)==4
                good=sum(int(r['lateGood']) for r in a)
                both=sum(all(int(r['lateGood'])>0 and int(r['lateFwd'])>0 for r in a if r['arm']==k) for k in ('Left','Right')) if kind!='control' else None
                print('POSE',n,model,len(a),good,both,flush=True)
                out.append(dict(scan=n,model=model,clips=len(a),late=6*len(a),late_good=good,common_forward_routes=both,
                    seeds=','.join(map(str,sorted({int(r['seed']) for r in a}))),seal=h))
    R.table(W/'motion.csv',out)
    assert not any(r['late_good'] for r in out if r['model'] in ('viewcrafter','cami2v'))
def matrix():
    out=[];src=Y/'45G4-source/cond1'
    for n in NS:
        d=src/'sample'/f'scan{n}';q=valid(d,samples[n])
        sc=src/'score'/f'scan{n}';valid(sc,scores[n])
        raw=rows(sc/'results.csv')
        t=[r for r in raw if r['part']=='void' and r['case']=='All']
        cameras=sorted(set(int(r['camera']) for r in t));assert len(cameras)==4
        assert len(q['request']['seeds'])==2
        for cam in cameras:
            a={r['arm']:r for r in t if int(r['camera'])==cam}
            y=[r for r in raw if r['part']=='void' and int(r['camera'])==cam and r['arm']=='Metric' and r['case'] in ('Seed1','Seed2')]
            assert len(y)==2 and len({r['n'] for r in list(a.values())+y})==1
            out.append(dict(scan=n,camera=cam,n=int(a['Nearest']['n']),nearest=int(a['Nearest']['h5']),
                plane_proxy=int(a['Flat']['h5']),metric=int(a['Metric']['h5']),seed1=int(y[0]['h5']),seed2=int(y[1]['h5']),
                certified_recovered_generation_poses='NA',target_identity='NA',verifiable_mm2='NA',score=scores[n],source=samples[n]))
        u=out[-4:];print('VOID',n,*(sum(r[k] for r in u) for k in ('n','nearest','metric')),flush=True)
    R.table(W/'nominal-only.csv',out)
def pipes():
    path=A/'46VEX-six/p1/protocol22121836'
    match(path/'cross_view.py','d42ae9cea6a0cf712626f9cc1aa1c33e3230d4f98727fb9a1edf77dd9cf304dd')
    sys.path.insert(0,str(path));import cross_view as X
    G=X.G
    t=X.D/'pred';s=X.D/'score'
    pred='59100d831130d4dbf6468812c9ec9b8cd97c89f70c4e1d044185e60e2272edad'
    v=valid(t,pred);u=valid(s,'587f0fa7d5d21f8a0e103f1d9b02b12c16190aa55af5315271b9c8acc58a933b')
    assert u['request']['pin']==pred and u['request']['program']==v['request']
    valid(G.ROOT/'score','1011c864c32e4d545557f268e670174a224a49086f4aad5b0420841dddf11513')
    q,d,info,E,K,depth,holes=X.opens()
    truth=d.parent/'score';valid(truth,G.SCORE)
    labels={int(r['index']):r for r in rows(truth/'audit.csv') if r['window']=='3'}
    cams=q['names'];raw=info['raw'];px,py,border=X.C.mapgrid(info['camera'],raw,672,504)
    sources=[X.R.metric_depth('pipes',name,raw)[0] for name in cams[:3]]
    allscores=rows(s/'scores.csv');assert len(allscores)==2376
    old={(int(r['index']),int(r['seed']),r['arm'],r['area'],r['method']):r for r in allscores}
    masks={};out=[]
    with np.load(t/'selected.npz',allow_pickle=False) as f:
        for r in rows(t/'choice.csv'):
            i=int(r['index']);seed=int(r['seed']);label=r['arm']
            m=np.unpackbits(f[f'i{i}s{seed}{label}']).reshape(X.HW).astype(bool)
            assert G.tag(m)==r['mask'] and r['z']==G.tag(depth[i,seed]) and r['holes']==G.tag(holes[i])
            assert not (m&~holes[i]).any() and m.sum()==int(r['selected'])==holes[i].sum()//10
            masks[i,seed,label]=m
    assert len(masks)==110
    for i in X.INDICES:
        dep,h=X.R.metric_depth('pipes',cams[i],raw);assert h==labels[i]['rawsha']
        target=X.R.sample(dep,px,py,1,1,border).astype('f8');del dep
        types=dict(X.R.support(sources,[E[j] for j in range(3)],E[i],K,raw,target))
        for arm in X.METHODS:
            ma,mb=masks[i,0,arm],masks[i,1,arm]
            for kind,b in types.items():
                hit0,hit1=[(np.abs(depth[i,j]-target)<=.05)&b for j in [0,1]]
                for j,m,hit in ((0,ma,hit0),(1,mb,hit1)):
                    r=old[i,j,arm,kind,'Proposal'];assert int(r['n'])==int((m&b).sum()) and int(r['hit5'])==int((m&hit).sum())
                common=ma&mb&b
                out.append(dict(index=i,arm=arm,zone=kind,pixels=int(b.sum()),selected_seed0=int((ma&b).sum()),
                    selected_seed1=int((mb&b).sum()),intersection=int(common.sum()),both_hit5cm=int((common&hit0&hit1).sum()),
                    same_plane5cm=int((common&(np.abs(target-q['fixed'])<=.05)).sum()),depth=h))
    R.table(W/'pipes.csv',out)
    for a in X.METHODS:
        x=[r for r in out if r['zone']=='outside' and r['arm']==a]
        print('PIPES',a,*(sum(r[k] for r in x) for k in ('intersection','both_hit5cm','same_plane5cm')),flush=True)
def main():
    W.mkdir(parents=True,exist_ok=True)
    gate=read(J/'reports/48A-repeat.json');assert all(x['pass47'] for x in gate['rows']) and gate['delta']==.005
    K=J/'results/48A-1';a=read(K/'sealed.json')
    for n in NS:
        d=K/f'fixed-{n}-c1/cold/products';match(d/'field.json',a[str(n)]['model']);match(d/'surface.ply',a[str(n)]['mesh'])
    if sys.argv[1]=='seal':
        files=[W/(name+'.csv') for name in ('upper-tasks','motion','nominal-only','pipes')]
        assert all(p.exists() for p in files)
        assert len(rows(files[0]))==8 and len(rows(files[2]))==16 and len(rows(files[3]))==275
        assert all(not int(x['late_good']) for x in rows(files[1]) if x['model'] in ('cami2v','viewcrafter'))
        R.seal(W,dict(origin=sha(K/'sealed.json'),program=sha(Path(__file__)),generation=0,edits=0),files,
            eligible=False,reason='No DTU pair with two distinct physically supported tasks localized by two seeds. Camera commands and pixel agreement do not establish actual pose or target layer. No P1b certificate.',B=False)
        R.verify(W);print('A_STOP',sha(W/'verified.json'))
    else:dict(roots=potential,video=video,matrix=matrix,pipes=pipes)[sys.argv[1]]()
if __name__=='__main__':main()

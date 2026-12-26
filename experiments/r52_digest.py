"""Audit tables for the 52B/C review. The denominators are scenes, never pixels as IID data.
Each FOV contribution is a share of *all* available depth rays on each target camera.
"""
from r52_seal import *
from r52_portable import pack,asc
from statistics import mean
from pathlib import Path
import r52_paired as U
import numpy as np
SELF=sha(Path(__file__))
DOC=PAPER/'detail'/SELF[:12]
def getrows(path):
    with path.open() as f:return list(csv.DictReader(f))
def avg(rows,cols):return {k:mean(float(d[k]) for d in rows) for k in cols}
def store(name,data,receipts):
    d=DOC/name;files=[];req=dict(program=SELF,gate=gate()[1],inputs=receipts)
    for k,t in data.items():
        p=d/(k+'.csv');R.table(p,t);files.append(p)
    R.put(d/'values.json',data);files.append(d/'values.json')
    R.seal(d,req,files);R.verify(d,req)
    print('DETAIL52',name,sha(d/'verified.json'),flush=True)
def paths():
    q=PAPER/'paths/81beb96c801e/total'
    proof=R.verify(q)
    assert proof['request']['policy']['gate']==gate()[1] and len(proof['request']['inputs'])==15
    d=read(q/'audit.json')
    c='gain loss already_pct replace_pct joint_pct reversal_pct unique111_pct'.split()
    pack('s-rays',['scan','gain','loss','stable','alt','both','mixed','only111'],
        [[r['scan']]+asc(r,c,6) for r in d['path'] if r['part']=='whole' and r['threshold']==5])
    pack('s-hits',['part','mm','gain','loss','stable','alt','both','mixed','only111'],
        [[r['part'],r['key']]+asc(r,c,6) for r in d['summary'] if r['kind']=='threshold'])
    c='gain loss net coverage early late L200_gain'.split()
    pack('ray-effects',['part','arm','gain','loss','net','from_miss','early','late','L200'],
        [[r['part'],r['key']]+asc(r,c,6) for r in d['summary'] if r['kind']=='arm'])
    for r in d['paired']:
        if r['part']=='whole' and r['metric']=='net' and r['kind']=='arm':
            print('SHAFT52',r['key'],r['wins'],*[round(r[a],6) for a in ('diff','lo95','hi95','p_exact','jack_low','jack_high')],flush=True)
def stages():
    d=PAPER/'timing/full';R.verify(d)
    clock=read(d/'timing.json')
    tags='runtime weights load_native depth_flow position measure remeasure graph extinction geometry_checks appearance_input colour field_verify field common receipts'.split()
    stages=[];summary=[]
    for r in clock:
        if r['method']!='K5':continue
        a=dict(scan=r['scan'],run=r['repeat'])
        start=0.
        for tag in tags+['wall']:
            value=r['t_'+tag] if tag!='wall' else r['seconds']
            assert value>=start
            a[tag]=value;a[tag+'_part']=value-start
            if tag=='field':assert abs(value-r['field'])<1e-7
            start=value
        stages.append(a)
    assert len(stages)==45
    for tag in tags+['wall']:
        v=[r for r in stages if r['run']==1];assert len(v)==15
        head=avg(v,[tag,tag+'_part'])
        b=[mean(r[tag] for r in stages if r['scan']==n) for n in ALL]
        gap=[mean(r[tag+'_part'] for r in stages if r['scan']==n) for n in ALL]
        assert abs(mean(b)-mean(r[tag] for r in stages))<1e-10
        interval=U.interval(np.array(b)[U.samples(15)[0]].mean(1))
        summary.append(dict(event=tag,first=head[tag],increment=head[tag+'_part'],repeated=mean(b),part=mean(gap),**interval))
    assert abs(sum(r['part'] for r in summary)-summary[-1]['repeated'])<1e-9
    store('time',dict(stages=stages,summary=summary),[sha(d/'verified.json')])
    c='first increment repeated part lo95 hi95'.split()
    pack('profile',['event']+c,[[r['event']]+asc(r,c,7) for r in summary])
def areas():
    d=PAPER/'external';R.verify(d)
    val=read(d/'all.json')
    counts=getrows(d/'camera.csv');domains=getrows(d/'regions_raw.csv');trans=getrows(d/'transitions.csv')
    groups=['multi','solo','singleBlocked','singleUnknown','outside','blocked','unknown']
    idx={(r['scene'],int(r['index']),r['arm'],r['group']):r for r in domains}
    assert len(idx)==len(domains)==245*3*len(groups)
    camera={(r['scene'],int(r['index']),r['arm']):r for r in counts if r['kind']!='source'}
    assert len(camera)==245*3
    sub=[];summary=[];paired=[];recover=[];cover=[]
    s_keys='fraction D7 D3 D0 vsD3 vsD0'.split()
    t_keys='gain loss newly_covered already_covered net'.split()
    for part in ('near','all'):
        for s in Z.NAMES:
            cams=[i for scene,i,a in camera if s==scene and a=='D7' and (part=='all' or camera[s,i,a]['kind']==part) and int(camera[s,i,a]['n'])>0]
            assert cams
            totals=np.array([int(camera[s,i,'D7']['n']) for i in cams],dtype=np.float64)
            def share(a,key,group):
                return 100.*mean(float(idx[s,i,a,group][key])/den for i,den in zip(cams,totals))
            for group in groups:
                y={a:share(a,'hit5',group) for a in Z.ETH}
                p=share('D7','n',group)
                assert max(y.values())<=p+1e-10 and all(abs(share(a,'n',group)-p)<1e-10 for a in Z.ETH)
                row=dict(scene=s,part=part,group=group,views=len(cams),fraction=p,**y,vsD3=y['D7']-y['D3'],vsD0=y['D7']-y['D0'])
                sub.append(row)
            t=sub[-len(groups):]
            assert abs(sum(r['fraction'] for r in t)-100)<1e-8
            m={r['arm']:r for r in val if r['part']==part and r['scene']==s}
            for a in Z.ETH:
                assert abs(sum(r[a] for r in t)-m[a]['hit5'])<1e-8
                cover.append(dict(scene=s,part=part,arm=a,covered=m[a]['valid'],missing=100.-m[a]['valid'],
                    missed_penalty_cm=(100.-m[a]['valid'])*.2,remaining_cm=m[a]['cap20']-(100.-m[a]['valid'])*.2,cap20_cm=m[a]['cap20']))
            for a in ('D3','D0'):
                u,=[r for r in trans if r['scene']==s and r['part']==part and r['parent']==a and r['arm']=='D7']
                delta=m['D7']['hit5']-m[a]['hit5']
                x={k:float(u[k]) for k in ['gain','loss','add_hit','drop_hit','gain_common','loss_common']}
                c=dict(scene=s,part=part,parent=a,gain=x['gain'],loss=x['loss'],newly_covered=x['add_hit']-x['drop_hit'],
                       already_covered=x['gain_common']-x['loss_common'],net=delta)
                assert abs(c['net']-c['newly_covered']-c['already_covered'])<1.e-8 and abs(delta-c['gain']+c['loss'])<1.e-8
                recover.append(c)
        for g in groups:
            r=[v for v in sub if v['part']==part and v['group']==g];assert len(r)==6
            u=avg(r,s_keys)
            summary.append(dict(part=part,group=g,**u))
            z=U.dist(list(Z.NAMES),[v['D7'] for v in r],[v['D3'] for v in r],1)
            paired.append(dict(part=part,group=g,**z))
        for a in ('D3','D0'):
            ctrl=[v for v in recover if v['part']==part and v['parent']==a];assert len(ctrl)==6
            print('RECOVER52',part,a,*[round(v,6) for v in avg(ctrl,t_keys).values()],flush=True)
        c=[v for v in cover if v['part']==part and v['arm']=='D7']
        print('PENALTY52',part,*[round(v,6) for v in avg(c,['missed_penalty_cm','remaining_cm','cap20_cm']).values()],flush=True)
    store('eth',dict(rows=sub,summary=summary,paired=paired,recovered=recover,penalty=cover),[sha(d/'verified.json')])
    pack('contribution',['part','group']+s_keys,[[r['part'],r['group']]+asc(r,s_keys,6) for r in summary])
    pack('recovered',['scene','part','base','gain','loss','cover','common','net'],[[r['scene'],r['part'],r['parent']]+asc(r,t_keys,6) for r in recover])
if __name__=='__main__':
    gate()
    for name in sys.argv[1:]:{'time':stages,'eth':areas,'paths':paths}[name]()

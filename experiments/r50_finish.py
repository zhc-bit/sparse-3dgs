"""Post-seal clock-matched and source gate audit, keeping main and timed runs distinct."""
import sys,os
from pathlib import Path
import r48_stats as S,r49_decide as D,r49_rays as V,r50_feedback as B
from r48_stats import sets,table,J,R,avg
PROGRAM=R.sha(Path(__file__).resolve())
RES=J/'results'
def clocks(group,out):
    base=RES/('50TimeETH' if group=='eth' else '50Time')
    seal=R.read(base/(group+'-sealed.json'));a=[]
    for n,p in seal.items():
        d=base/(n if group=='eth' else 'scan'+n)
        q=R.read(d/'sealed.json',p)
        t={r['tag']:r for r in table(R.match(d/'time.csv',q['time']))}
        ratio=lambda k:float(t['Timed'][k])/float(t['Cross'][k])
        assert abs(ratio('seconds')-q['ratio'])<1.e-10
        a.append(dict(scan=n,group=group,steps=int(t['Timed']['steps']),cross=float(t['Cross']['seconds']),timed=float(t['Timed']['seconds']),
                 motionRatio=ratio('seconds'),fullCross=float(t['Cross']['total']),fullTimed=float(t['Timed']['total']),fullRatio=ratio('total')))
    R.table(out/'timing.csv',a)
    for k in ('motionRatio','fullRatio'):
        print('CLOCK',group,k,len(a),sum(abs(x[k]-1)<=.05 for x in a),*[round(avg(x[t] for x in a),6) for t in ('cross','timed','fullCross','fullTimed')],
              round(max(abs(x[k]-1) for x in a),7),[x['scan'] for x in a if abs(x[k]-1)>.05],flush=True)
    return R.sha(base/(group+'-sealed.json'))
def feedback():
    out=J/'reports/50-acceptance'
    saved={};rows=[]
    for group in ['dev','strict','six','eth']:
        file=B.BROOT/(group+'-sealed.json')
        saved[group]=R.sha(file);proof=R.read(file)
        for key,h in proof.items():
            d=B.BROOT/key;R.match(d/'verified.json',h)
            z=R.verify(d)
            m=table(d/'merge.csv');f=table(d/'folds.csv')
            counts={k:sum(int(x[k]) for x in f) for k in ('possible','numerator','self_pass','unsupported','out','checked')}
            assert counts['possible']==z['nodes'] and counts['numerator']==z['checked']
            trial=next(x for x in m if x['tag']=='F4')
            assert int(trial['accepted'])==counts['numerator']
            rows.append(dict(group=group,scene=key,**counts,adopted=int(trial['adopted']),rollback=int(not z['trial']['admit'] and counts['numerator']>0),
                 amplitude=float(trial['actual']),admit=int(z['trial']['admit']),time=z['feedback_s'],shuffle=z['shuffled_changed']))
        ss=[x for x in rows if x['group']==group]
        print('ACCEPT',group,len(ss),*[sum(x[k] for x in ss) for k in ('possible','numerator','self_pass','unsupported','out','checked','adopted','rollback','admit','shuffle')],
              round(avg(x['time'] for x in ss),6),flush=True)
    R.table(out/'accept.csv',rows);R.seal(out,dict(sources=saved,program=PROGRAM),[out/'accept.csv']);R.verify(out)
def dturays(group):
    V.run('50Time',group,([('50Time',{'Cross':'Cross','Timed':'Timed'})],[('Timed','Cross')],'Timed'))
def dtu(group):
    raw={};pins={};D.stack('50Time',group,raw,pins);D.stack('50C',group,raw,pins,{'F0':'F0','F4':'F4','F2':'F2'})
    out=J/f'reports/50Time-{group}';pins['clock']=clocks(group,out)
    p=J/f'reports/50Time-rays/{group}';R.verify(p);pins['rays']=R.sha(p/'verified.json')
    row=next(x for x in table(p/'transition-mean.csv') if x['part']=='whole')
    print('CORRECTIONS',group,*[round(float(row[k]),7) for k in ['fix','loss','net','damage_miss']],row['count_net'],flush=True)
    tests=D.save(out,group,raw,pins,[('Timed','Cross'),('F0','Cross'),('F2','Cross'),('F4','Cross')],dict(program=PROGRAM))
    for n in sets[group]:print('TROW',n,*[round(raw[n,k]['keep'],8) for k in ['Timed','Cross','F0','F2','F4']],flush=True)
    print('DTU_CLOCK',group,tests['Timed','Cross']['joint_numeric_only'],float(row['net'])>0,flush=True)
def eth():
    d=RES/'50TimeETH-score';v=R.read(d/'sealed.json');r=table(R.match(d/'scene.csv',v['summary']))
    out=J/'reports/50Time-eth'
    pin=clocks('eth',out);rows=[]
    assert v['input']==R.sha(RES/'50TimeETH/sealed.json')
    for scene,h in v['proof'].items():
        R.match(d/scene/'verified.json',h);R.verify(d/scene)
        def value(a,p,k):return float(next(x[k] for x in r if x['scene']==scene and x['part']==p and x['arm']==a))
        dx=lambda p,k:value('Cross',p,k)-value('Timed',p,k)
        row=dict(scene=scene,near=dx('near','hit5'),all5=dx('all','hit5'),psnr=dx('all','psnr'),valid=dx('all','valid'),cap20=dx('all','cap20'))
        print('XT',scene,*[round(x,7) for x in list(row.values())[1:]],flush=True);rows.append(row)
    R.table(out/'pairs.csv',rows)
    score=S.stats([x['near'] for x in rows]);photo=avg(r['psnr'] for r in rows)
    print('ETH_CLOCK',score['mean'],score['wins'],score['loo_low'],photo,score['mean']>=.2 and score['wins']>=5 and score['loo_low']>0 and photo>=-.02,flush=True)
    R.seal(out,dict(version=PROGRAM,lock=pin,score=R.sha(d/'sealed.json')),sorted(out.glob('*.csv')));R.verify(out)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='votes':feedback()
    elif mode=='rays':dturays(sys.argv[2])
    elif mode=='eth':eth()
    else:dtu(mode)

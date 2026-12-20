"""Independent aggregation of sealed shot, trial and scanner records, runs on CPU only."""
from . import r43_record as rec
from pathlib import Path
import csv,argparse,math,statistics as st
DEV=rec.DEV
def table(d,k):
    with rec.checked(d/(k+'.csv')).open() as s:return list(csv.DictReader(s))
def lock(d,h):
    rec.match(d/'verified.json',h)
    return rec.verify(d)
def compare(a,b,tol=1.e-7):
    assert math.isfinite(float(a)) and abs(float(a)-float(b))<=tol,(a,b,tol)
def split(s):return s.split()
def total(rows,name):return sum(int(r[name]) for r in rows)
def mean(rows,name):return st.mean(float(r[name]) for r in rows)
def indices(rows,part):
    return {int(r['camera']):r for r in rows if r['part']==part}
def allowed(d,n,k,s):
    q=lock(d,s);req=q['request']
    assert req['scan']==n and req['arm']==k
    data=q['summary'];v=table(d,'reload')
    assert len(v)==108 and total(v,'id_or_z')==0 and data['id_or_z']==data['source_bad']==0
    assert data['max_alpha']<=.01 and data['max_rgb']<=.01
    assert data['retained']==data['unique'] and data['active']<=data['retained']<=data['allowed']
    return dict(seconds=q['seconds'],peak=q['peak'],retries=data['retry'],max_alpha=data['max_alpha'],max_rgb=data['max_rgb'],
        **{name:data[name] for name in split("retained active tasks virtual")})
def inspect(d,pa,n,k,tag,score,scene,source):
    v=[a for a in table(d,'views') if a['arm']==k];assert len(v)==21
    j=next(a for a in table(d,'scenes') if a['arm']==k)
    q=allowed(pa/f'scan{n}',n,k,source)
    for z in split("retained active tasks virtual"):compare(q[z],j[z])
    cam={int(x['camera']) for x in v};assert len(cam)==21 and not cam.intersection({46,42,47,43})
    med=table(d,'metrics');parent=[a for a in med if a['arm']=='Low'];child=[a for a in med if a['arm']==k]
    pp={int(a['camera']):a for a in table(d,'protection') if a['arm']==k};assert set(pp)==cam
    a=indices(parent,'fg');b=indices(child,'fg');c=indices(parent,'whole');r=indices(child,'whole')
    assert all(set(z)==cam for z in (a,b,c,r))
    delta=[];full=[];s1=[];s2=[]
    for u in v:
        i=int(u['camera'])
        assert all(float(pp[i][t])==0. for t in ('H5','H20','lost','oldZ'))
        assert int(pp[i]['change'])==int(pp[i]['gained'])==int(u['changes'])
        assert int(u['newCorrect'])+int(u['oldRight'])+int(u['wrong'])==int(u['changes'])
        assert int(u['early20'])+int(u['late20'])==int(u['beyond20'])
        before,after=a[i],b[i];assert before['n']==after['n']
        for t in ('L200','L5'):compare(float(before[t])-float(after[t]),u['gain' if t=='L200' else 'gain5'])
        for old,new,name,store,ssim in [(a,b,'dPSNR',delta,s1),(c,r,'whole',full,s2)]:
            diff=10.*math.log10(float(old[i]['mse'])/float(new[i]['mse']))
            compare(diff,u[name],2.e-5)
            store.append(diff)
            if old[i]['ssim'] and new[i]['ssim']:ssim.append(float(new[i]['ssim'])-float(old[i]['ssim']))
    for label in split("gain gain5 dPSNR whole meanGain medianGain"):compare(mean(v,label),j[label])
    for label in split("newCorrect oldRight wrong beyond20 early20 late20 blockedOK blockedBad changes condition medianOK medianOver medianSame meanOK meanOver meanSame off ungauged"):compare(total(v,label),j[label])
    a=[o for o in table(d,'area') if o['arm']==k];t=[o for o in table(d,'tasks') if o['arm']==k]
    assert len(a)==12 and len(t)==24*12
    groups=[];seq=[]
    for e in a:
        arm=e['exclude'];rule=e['rule'];items=[l for l in t if l['rule']==rule and l['exclude']==arm]
        assert {int(o['task']) for o in items}==set(range(24))
        for attr in split("fixTask strongTask exactTask riskInside"):compare(sum(float(o[attr]) for o in items),e[attr],1.e-5)
        compare(float(e['fix'])-float(e['risk']),e['net'])
        pos=[o for o in items if float(o['net'])>0.]
        robust=[o for o in pos if float(o['strongTask'])>0.]
        assert len(pos)==int(e['positive']) and len(robust)==int(e['robust'])
        if rule=='disc':
            for z in split("fix exact strong risk positive robust net local"):compare(e[z],j[arm+z])
            if arm=='Union':seq=pos
        if arm=='Union':groups.append(e)
    assert len(seq)==int(j['Unionpositive'])
    out=dict(**j,seconds=q['seconds'],peak=q['peak'],retries=q['retries'],max_alpha=q['max_alpha'],max_rgb=q['max_rgb'],
             wins=sum(x>1.e-8 for x in delta),fullwins=sum(x>1.e-8 for x in full),
             ssim=st.mean(s1) if s1 else '',wholeSSIM=st.mean(s2) if s2 else '',
             grids=sum(float(e['net'])>0. for e in groups),worst=min(float(e['net']) for e in groups),
             verified=scene,activeTasks='|'.join(o['task'] for o in seq))
    return out,[dict(**v,grids=sum(float(u['net'])>0 for u in t if u['exclude']=='Union' and u['task']==v['task'])) for v in seq]
def main(batch,out,h):
    assert batch.isalnum() and out.isalnum()
    base=rec.base(44)/'results';p=base/'44F-capJudge'/out/batch
    m=lock(p/'all',h)['request'];tag=m['tag'];assert tag.endswith('Low') and m['batch']==batch
    a=base/'44F-fullAdd'/tag;src={k:lock(a/k/'sealed',pin)['request'] for k,pin in m['arms'].items()}
    s=table(p/'all','summary');rows=[];tasks=[];summaries=[]
    for k in m['arms']:
        labels=[]
        for n in DEV:
            d=p/f'scan{n}';pin=m['pins'][str(n)];b=lock(d,pin)['request']
            assert b['arms']==m['arms'] and b['tag']==tag and b['scan']==n
            v,pts=inspect(d,a/k,n,k,tag,h,pin,src[k]['pins'][str(n)])
            rows.append(v);tasks+=pts;labels.append(v)
        summed=next(x for x in s if x['arm']==k)
        avg=split('gain gain5 dPSNR whole meanGain medianGain')+[a0+b0 for a0 in ('Native','Union') for b0 in split('fix exact strong risk net local')]
        for f in summed:
            if f!='arm':compare(summed[f],mean(labels,f) if f in avg else total(labels,f))
        meets=[v for v in labels if int(v['Unionpositive'])>=2 and float(v['Unionnet'])>0.]
        robust=[v for v in labels if int(v['Unionrobust'])>=2 and float(v['Unionnet'])>0.]
        o=dict(**summed,meets=len(meets),robust=len(robust),positive=sum(float(x['Unionnet'])>0 for x in labels),
            elapsed=sum(float(v['seconds']) for v in labels),peak=max(int(v['peak']) for v in labels),
            retries=total(labels,'retries'),max_alpha=max(v['max_alpha'] for v in labels),max_rgb=max(v['max_rgb'] for v in labels),
            added=m['arms'][k],score=h)
        summaries.append(o)
        print('AUDITED',batch,k,o['meets'],o['robust'],round(float(o['Unionnet']),6),
              *[v['Unionpositive'] for v in labels],o['beyond20'],o['newCorrect'],flush=True)
    d=base/'44F-review'/out/batch
    files=[]
    for key,data in [('aggregate',summaries),('byScene',rows),('positive',tasks)]:
        if data:
            f=d/(key+'.csv');rec.table(f,data);files.append(f)
    req=dict(batch=batch,tag=tag,readout=out,score=h,arms=m['arms'],source=m['pins'],code=rec.sha(Path(__file__)))
    rec.seal(d,req,files);rec.verify(d,req);print('REVIEWED',batch,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('batch');p.add_argument('pin')
    z=p.parse_args();assert __debug__;main(z.batch,z.out,z.pin)

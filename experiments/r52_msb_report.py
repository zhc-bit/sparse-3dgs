"""Post-lock only. Compare gated replacement, matched residual, no-fine
and the identical four historical A runs. Replay C's median IDs and rays.
"""
import torch,gc,sys
from pathlib import Path
from statistics import mean
from unittest.mock import patch
import r52_ms_rays as Y
from r52_ms_rays import k,eng,R,read,sha,J,load,X,B,S
REV=sha(Path(__file__).resolve())
DEST=J/'reports/MSB'/REV[:12]
Z=J/'results/MSB'
ARMS=['Gate','Mix','Anchor']
OLD=['C','U70','F63','B32']
END=OLD+ARMS
PAIRS=[(t,'U70') for t in ARMS]+[('Gate',a) for a in ['Mix','Anchor','C','F63','B32']]+[('U70','C')]
def readM(n,a):
    with patch.object(S,'BASE',Z if a in ARMS else S.BASE):return ORIG(n,a)
ORIG=Y.motion
@torch.no_grad()
def check_points(n):
    _,w,_=B.inputs(n)
    labels=Y.labels(n,w)
    truth=k.T(X.profiles(n,w)[0],torch.float64)
    mask=labels['reliable'];weak=labels['weak']
    extra={'whole':torch.ones_like(mask),'reliable':mask,'weak':weak}
    err=lambda z:(z.double()*1000.-truth).abs()
    init=err(k.T(w['center']))
    base,after=readM(n,'U70')
    rows=[];counter=[]
    for t in END:
        m,s=readM(n,t)
        if t in ARMS:assert torch.equal(m[~mask],base[~mask])
        x=err(m);y=err(s)
        for a,h in extra.items():
            for j in range(3):
                use=h[j]&(truth[j]>0)
                assert use.any()
                avg=lambda v:float(v[j][use].double().mean())
                d=dict(scan=n,source=j,tag=t,part=a,N=int(use.sum()),mae0=avg(init.clamp_max(5)),maeM=avg(x.clamp_max(5)),maeS=avg(y.clamp_max(5)),
                    post_change_mm=1000*avg((s-after).abs()),post_change_pct=100*avg((s-after).abs()>1.e-6))
                for cut in [1,5]:
                    dmg=(init<=cut)&(x>cut);repaired=dmg&(y<=cut)
                    vals=dict(damage=dmg,repair=repaired,net_gain=(init>cut)&(x<=cut),loss_solver=(init<=cut)&(y>cut),gain_solver=(init>cut)&(y<=cut))
                    for key,u in vals.items():d[key+str(cut)]=100.*avg(u)
                rows.append(d)
        counter.append(dict(scan=n,tag=t,source_nodes=int(weak.sum()),moved_weak=int(((m!=base)&weak).sum()),
            after_weak=int((((s-after).abs()>1.e-6)&weak).sum()),max_mm=float((s-after).abs()[weak].max())*1000.))
    return rows,counter
def stats():
    a,h=S.qcheck('MSA');b,q=S.qcheck('MSB')
    assert set(b)=={(n,t) for n in S.DEV for t in ARMS}
    vals={**a,**b}
    test={};scores=[];diff=[];effects=[]
    for n in S.DEV:
        for t in END:scores.append(dict(scan=n,tag=t,**vals[n,t]))
    for x,y in PAIRS:
        z=S.A.comp(S.DEV,vals,y,x)
        high=lambda k:k in ('F1','F5') or k.endswith(('_psnr','_ssim','_hit5'))
        for key in vals[S.DEV[0],'Gate']:
            p=S.T.dist(S.DEV,*[[vals[n,t][key] for n in S.DEV] for t in [x,y]],1 if high(key) else -1)
            diff.append(dict(x=x,y=y,key=key,**p))
            if key in ('fg_hit5','fg_miss_rate'):z[key]=p['diff']
            if key=='keep':assert abs(p['diff']+z['mean'])<1.e-8
        z.update({f'gain{n}':vals[n,y]['keep']-vals[n,x]['keep'] for n in S.DEV})
        effects.append(z)
        print('MSB_DIFF',x,y,*[round(z[k],7) for k in ['mean','wins','loo_low','F1','s2d_keep','L200_pct','whole_psnr','fg_psnr','whole_hit5']],int(z['joint_numeric_only']),flush=True)
    return scores,diff,effects,dict(msa=h,msb=q)
def table(n):
    p=Z/f'scan{n}';h=read(Z/'dev-sealed.json')[str(n)]
    seal=read(p/'sealed.json',h)
    x=R.match(p/'diagnostic.csv',seal['tables']['diagnostic.csv'])
    v=[{k:w if k=='tag' else int(w) if k in ['n','outside','scan','violations','moved'] else float(w) for k,w in a.items()} for a in S.A.table(x)]
    assert len(v)==3 and [r['tag'] for r in v]==ARMS and all(t['outside']==0 for t in v)
    assert v[0]['violations']==v[2]['violations']==0 and abs(v[1]['moved_sum']/v[0]['moved_sum']-1)<.001
    return v
def held(D):
    rows=[]
    for n,h in D.items():
        d=DEST/f'scan{n}';R.match(d/'verified.json',h);R.verify(d)
        for t in S.A.table(d/'held.csv'):
            r={k:v if k in ['kind','part','x','y'] else float(v) for k,v in t.items()}
            if r['n']==0:continue
            r.update(net_pp=100*(r['gain']-r['loss'])/r['n'],net1_pp=100*(r['gain1']-r['loss1'])/r['n'],
                cover_pp=100*(r['new_cover']-r['new_miss'])/r['n'],dL200=r['dL200_sum']/r['n'],gain_pp=100*r['gain']/r['n'],loss_pp=100*r['loss']/r['n'])
            rows.append(r)
    fields=['gain_pp','loss_pp','net_pp','net1_pp','cover_pp','dL200']
    scene=S.summaries(rows,['scan','part','x','y'],fields)
    avg=S.summaries(scene,['part','x','y'],fields)
    for r in avg:
        f=lambda u:u['part']==r['part'] and u['x']==r['x'] and u['y']==r['y']
        a=[u for u in rows if f(u)];b=[u for u in scene if f(u)]
        if r['part'] in ['whole','reliable','weak','fg']:assert len(a)==100 and len(b)==4
        for q in ['n','gain','loss','new_cover','new_miss','lost_early','lost_late','lost_miss']:r[q]=int(sum(u[q] for u in a))
        for q in ['net_pp','net1_pp','cover_pp']:
            r['positive_'+q]=sum(u[q]>0 for u in b);r['negative_'+q]=sum(u[q]<0 for u in b)
    return scene,avg
def main():
    assert sys.argv[1:]==['report'] and __debug__
    eng.setup();torch.set_num_threads(2)
    scores,detail,compare,statsreq=stats()
    pin,pack,src=Y.Y.extract([('MSA',{t:t for t in OLD}),('MSB',{t:t for t in ARMS})],'dev')
    assert list(pack)==END
    events=[];count=[];records=[];proofs={}
    for n in S.DEV:
        req=dict(program=REV,scan=n,inputs=pin,checks=statsreq,replay=Y.PROG,stats=S.PROG,pairs=list(map(list,PAIRS)),order=END)
        p=DEST/f'scan{n}'
        records+=table(n)
        e,c=check_points(n);events+=e;count+=c
        with patch.object(S,'END',END),patch.object(S,'PAIRS',PAIRS),patch.object(Y,'motion',readM):
            Y.scan(n,p,req,pack,src)
        proofs[str(n)]=sha(p/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    scene,av=held(proofs);avg={(u['x'],u['y'],u['part']):u for u in av}
    for a in compare:
        x,y=a['arm'],a['parent']
        for k in ['whole','fg']:assert abs(a[k+'_hit5']*100-avg[x,y,k]['net_pp'])<1.e-8
        for p in ['whole','reliable','weak']:
            q=avg[x,y,p]
            print('MSB_HELD',x,y,p,*[round(q[t],7) for t in ['net_pp','net1_pp','cover_pp','dL200']],q['negative_cover_pp'],flush=True)
    cols=list(events[0])[5:]
    per=S.summaries(events,['scan','tag','part'],cols);track=S.summaries(per,['tag','part'],cols)
    for t in ARMS:
        f=lambda tag:next(q for q in track if q['tag']==tag and q['part']=='weak')
        for k in ['damage1','damage5','maeM','net_gain1','net_gain5']:assert f(t)[k]==f('U70')[k]
    d=DEST/'summary';short=d/'short'
    for name,cols,rows in [
        ('geo','scan tag keep d2s_keep s2d_keep F1 F5 cap20 mean',scores),
        ('rgb','scan tag whole_psnr fg_psnr whole_ssim fg_ssim whole_L200 whole_hit5 whole_miss_rate fg_L200 fg_hit5 fg_miss_rate',scores),
        ('fields','scan tag n alpha moved outside violations direct_mm absolute_mm real_delta',records),
        ('changes','arm parent mean wins loo_low worst F1 s2d_keep L200_pct whole_psnr fg_psnr',compare),
        ('tracks','tag part damage1 repair1 net_gain1 mae0 maeM maeS post_change_pct post_change_mm',[r for r in track if r['tag'] in ARMS+['U70','C']]),
        ('held','x y part net_pp net1_pp cover_pp dL200 negative_cover_pp',[r for r in av if r['part'] in ['whole','weak','reliable']]),
        ('target','scan part net_pp net1_pp cover_pp dL200',[r for r in scene if r['part'] in ['whole','weak','reliable'] and r['x']=='Gate' and r['y']=='U70']),
        ('weak','scan tag source_nodes moved_weak after_weak max_mm',[r for r in count if r['tag'] in ARMS])]:
        S.compact(short,name,cols.split(),rows)
    S.record(d,dict(program=REV,plan=sha(Z/'dev.json'),proofs=proofs,source=pin,checks=statsreq,cameras=700,
        readout='C median ID, camera within scene then scenes. Source ID until solve. 1 um tolerance for solver indirect motion.'),
        dict(scores=scores,detail=detail,compare=compare,source=events,per=per,track=track,weak=count,scenes=scene,held=av,fields=records))
if __name__=='__main__':main()

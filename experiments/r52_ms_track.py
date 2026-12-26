"""Descriptive post-seal audit of the repeated-correction hypothesis.
No fitting, no group searches, no external benchmark. Pixel-level temporal
states use identical (camera, u, v) throughout. The rendered median can
switch index, and is reported separately from the fixed-ID states.
"""
from pathlib import Path
from statistics import mean
from collections import defaultdict
import sys,gc
import torch
from torch.nn import functional as F
import r52_ms_rays as Y
from r52_ms_rays import S,R,sha,read,J,k,B,load,X
PROG=sha(Path(__file__).resolve());ROOT=S.OUT/('track-'+PROG[:12])
def footprint(mask,shape):
    # Linear overlap only: row-normalize (U U^T) within one source chart.
    # Edges/clamping handled by the exact same half-pixel synthesis as training.
    def basis(n,r):
        return F.interpolate(torch.eye(n,dtype=torch.float64,device=mask.device)[None],size=r,mode='linear',align_corners=False)[0].T
    h,w=shape
    a=basis(h,504);b=basis(w,672)
    def f(x):return (a@(a.T@x@b))@b.T
    z=mask.double()
    out=f(z)/f(torch.ones_like(z))
    assert torch.isfinite(out).all() and out.min()>=-1.e-8 and out.max()<=1.00000001
    return out
def quartile(z,m,high):
    rows=[]
    for v,t in zip(z,m):
        # Exact lower/upper quartile size. Stable ties resolve by original pixel ID.
        ids=torch.where(t.flatten())[0]
        order=ids[v.flatten()[ids].argsort(stable=True)]
        assert len(order)>8
        ct=len(order)//4;target=order[-ct:] if high else order[:ct]
        q=torch.zeros_like(t);q.flatten()[target]=True
        rows.append(q)
    return torch.stack(rows)
def record(x,b,s,d,cm,cs):
    hurt=x&~b;fixed=hurt&s
    added=~x&b
    return dict(initial=x,motion=b,solved=s,median=d,damage=hurt,repair=fixed,unfixed=hurt&~s,
        novel_solve=~x&~b&s,recovery=~b&s,retained_repair=fixed&d,motion_gain=added,
        gain_to_solver=added&s,gain_to_median=added&s&d,solver_gain=~x&s,solver_damage=x&~s,
        solved_to_lost=x&s&~d,median_gain=~x&d,median_damage=x&~d,
        saved_vs_C=x&~cm&b,extra_vs_C=x&cm&~b,kept_C_gain=~x&cm&b,dropped_C_gain=~x&cm&~b,
        fresh_gain=~x&~cm&b,kept_C_solve=~x&cs&s,dropped_C_solve=~x&cs&~s,
        fresh_solve=~x&~cs&s,saved_solve=x&~cs&s,extra_solve=x&cs&~s)
@torch.no_grad()
def scene(n,d,req,pack):
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);labels=Y.labels(n,w)
    rel,weak=[labels[k] for k in ('reliable','weak')]
    # Exposure groups fixed using the original lattice only, without reference depth or arm outputs.
    regions=dict(whole=torch.ones_like(rel),reliable=rel,weak=weak)
    exposure=[]
    for name,m,other in [('R',rel,weak),('W',weak,rel)]:
        refs=[footprint(other,s) for s in [(16,21),(32,42),(63,84)]]
        lo=quartile(refs[0],m,False);hi=quartile(refs[0],m,True);assert not (lo&hi).any()
        regions[name+'_low']=lo;regions[name+'_high']=hi
        for p,z in [('all',m),('low',lo),('high',hi)]:
            for j in range(3):
                exposure.append(dict(scan=n,index=j,part=name+'_'+p,n=int(z[j].sum()),
                    **{t:float(u[j][z[j]].mean()) for t,u in zip(['C','F32','F63'],refs)}))
    for key in ['weak_edge','weak_smooth','reliable_edge','reliable_smooth','conflict']:regions[key]=labels[key]
    truth=k.T(X.profiles(n,w)[0],torch.float64)
    ok=lambda z:(z>.01)&z.isfinite()&((z.double()*1000.-truth).abs()<=5.)
    init=ok(k.T(w['center']))
    rows=[];arms={}
    for t in S.TAGS:
        m,s=Y.motion(n,t)
        a=k.T(load(pack[t][n][1]/'median.npz')['z'])
        arms[t]=list(map(ok,[m,s,a]))
    for j in range(3):
        masks=torch.stack([(a[j]&(truth[j]>0)).flatten().double() for a in regions.values()])
        counts=masks.sum(1).long().tolist()
        for a in S.TAGS:
            bits=record(init[j],*(v[j] for v in arms[a]),arms['C'][0][j],arms['C'][1][j])
            z=torch.stack([v.flatten().double() for v in bits.values()])
            values=(masks@z.T).round().long().tolist()
            for part,num,vals in zip(regions,counts,values):
                r=dict(scan=n,source=j,tag=a,part=part,n=num,**dict(zip(bits,vals)))
                assert r['repair']+r['unfixed']==r['damage']
                assert r['repair']+r['novel_solve']==r['recovery']
                assert r['motion_gain']==r['kept_C_gain']+r['fresh_gain']
                assert r['solved']-r['initial']==r['solver_gain']-r['solver_damage']
                rows.append(r)
    R.table(d/'events.csv',rows);R.table(d/'exposure.csv',exposure)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('TRACK_MSA',n,len(rows),sha(d/'verified.json'),flush=True)
def summary(proofs):
    allrows=[];exp=[]
    for n in S.DEV:
        d=ROOT/f'scan{n}';R.match(d/'verified.json',proofs[str(n)]);R.verify(d)
        for row in S.A.table(d/'events.csv'):
            t={k:int(v) if k not in ('tag','part') else v for k,v in row.items()}
            if t['n']>0:allrows.append(t)
        exp.extend(S.A.table(d/'exposure.csv'))
    fields=list(allrows[0])[5:];assert fields[0]=='initial'
    group=['scan','tag','part'];bins=defaultdict(list)
    for r in allrows:bins[tuple(r[k] for k in group)].append(r)
    scenes=[]
    for key,rows in bins.items():
        rec=dict(zip(group,key))
        for q in fields:rec[q]=mean(100*r[q]/r['n'] for r in rows)
        for c,v in [('N','n'),('damageN','damage'),('repairN','repair'),('gainN','motion_gain'),('solveN','solver_gain')]:
            rec[c]=sum(r[v] for r in rows)
        div=lambda x,y:100*x/y if y>0 else None
        rec.update(motion_net=rec['motion']-rec['initial'],solver_net=rec['solved']-rec['initial'],median_net=rec['median']-rec['initial'],
            repair_share=div(rec['repair'],rec['recovery']),restored=div(rec['repair'],rec['damage']),
            C_gain_retained=div(rec['kept_C_gain'],rec['kept_C_gain']+rec['dropped_C_gain']),
            C_solve_retained=div(rec['kept_C_solve'],rec['kept_C_solve']+rec['dropped_C_solve']))
        scenes.append(rec)
    names=[k for k in scenes[0] if k not in group and not k.endswith('N')]
    stats=S.summaries(scenes,['tag','part'],names)
    across=S.summaries(exp,['scan','part'],['C','F32','F63'])
    energy=S.summaries(across,['part'],['C','F32','F63'])
    avg={(r['tag'],r['part']):r for r in stats}
    per={(r['tag'],r['part'],r['scan']):r for r in scenes}
    pairs=[];family=['whole','reliable','weak','R_high','R_low','W_high','W_low']
    for x,y in S.PAIRS:
        if y=='Old':continue
        for p in family:
            for metric in ['damage','repair','unfixed','motion_gain','solver_gain','solver_damage','motion_net','solver_net','median_net']:
                a,b=[[per[t,p,n][metric] for n in S.DEV] for t in [x,y]]
                pairs.append(dict(x=x,y=y,metric=metric,part=p,**S.T.dist(S.DEV,a,b,-1 if metric in ['damage','repair','unfixed','solver_damage'] else 1)))
    for part in ['whole','reliable','weak']:
        for tag in S.TAGS:
            print('TRACK_RESULT',tag,part,*[round(avg[tag,part][k],6) for k in ['damage','repair','unfixed','motion_gain','solver_gain','solver_net','median_net']],flush=True)
    dst=ROOT/'summary';small=dst/'short'
    cols='tag part damage repair unfixed motion_gain solver_gain solver_damage median_net'.split()
    for key,p in [('rates',family[:3]),('mixed',family[3:])]:
        S.compact(small,key,cols,[r for r in stats if r['part'] in p])
    S.compact(small,'retention','tag part kept_C_gain dropped_C_gain fresh_gain saved_vs_C extra_vs_C C_gain_retained C_solve_retained'.split(),
         [r for r in stats if r['part'] in ['reliable','weak']])
    S.compact(small,'exposure',['part','C','F32','F63'],energy)
    S.record(dst,dict(program=PROG,proofs=proofs,protocol='Post-hoc fixed-ID path diagnosis. First three steps fixed calibrated ray and source ID. Median on the same image pixel can change ID. Parts fixed without ground truth. Average fractions across 3 sources with valid data then 4 scenes. Restore/retain ratios are ratios within scene before scene averaging.'),
        dict(scenes=scenes,mean=stats,comparison=pairs,source_charts=exp,exposure=energy))
def main():
    assert sys.argv[1:]==['audit']
    torch.set_num_threads(2);pin,pack,src=Y.Y.extract([('MSA',{t:t for t in S.TAGS})],'dev')
    assert list(pack)==S.TAGS
    proofs={}
    for n in S.DEV:
        d=ROOT/f'scan{n}';r=dict(scan=n,seal=pin,reader=sha(Path(Y.__file__)),program=PROG,source=sha(Path(X.__file__)))
        scene(n,d,r,pack);proofs[str(n)]=sha(d/'verified.json');gc.collect();torch.cuda.empty_cache()
    summary(proofs)
if __name__=='__main__':main()

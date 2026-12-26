"""Score-only replay for the six four-scene arms and one historical K5.
Both members of every contrast must hash to their original view evaluations.
A source membership is fixed by the original C median contributor. It is
not attributed to the first physical layer. No target data is fed to a fit.
"""
from pathlib import Path
from statistics import mean
import math,gc,sys
import torch,numpy as np
import r52_ms_stats as S,r49_direct as X,r49_rays as Y,r48_depth as D
from r48_depth import k,eng,E,V,M,R,read,sha,J,load,B
HERE=Path(__file__).resolve();PROG=sha(HERE)
OUT=S.OUT/('rays-'+PROG[:12])
def reduce(n,v,kind,parts,states,pairs):
    # All items are compared on identical reference pixels / identical point IDs.
    masks=torch.stack([x.flatten().double() for x in parts.values()])
    counts=masks.sum(1).long().tolist();ans=[]
    for x,y in pairs:
        h=states[x];b=states[y]
        ok=h.abs()<=5;old=b.abs()<=5
        gain=ok&~old;loss=~ok&old
        keys=dict(hit=ok,base=old,gain=gain,loss=loss,new_miss=~h.isfinite()&b.isfinite(),
            new_cover=h.isfinite()&~b.isfinite(),miss=~h.isfinite(),lost_early=loss&(h< -5),
            lost_late=loss&(h>5)&h.isfinite(),lost_miss=loss&~h.isfinite(),
            gain1=(h.abs()<=1)&(b.abs()>1),loss1=(h.abs()>1)&(b.abs()<=1))
        data=torch.stack([a.flatten().double() for a in keys.values()])
        nums=(masks@data.T).round().long().tolist()
        change=h.abs().clamp_max(200)-b.abs().clamp_max(200)
        l200=(masks@change.double().flatten()).tolist()
        for name,num,vec,inc in zip(parts,counts,nums,l200):
            r=dict(scan=n,view=v,kind=kind,part=name,x=x,y=y,n=num,dL200_sum=inc,**dict(zip(keys,vec)))
            assert r['gain']-r['loss']==r['hit']-r['base'] and r['lost_early']+r['lost_late']+r['lost_miss']==r['loss']
            ans.append(r)
    return ans
def motion(n,a):
    if a=='Old':
        d=B.BASE/f'scan{n}'
        paths=[d/'proposal',d/'snapshot1'];files=['state.npz','update.npz']
    else:
        d=S.BASE/f'scan{n}';lock=read(d/'sealed.json')
        paths=[d/('move-'+a),d/('stereo-'+a)];files=['motion.npz','update.npz']
        for f,s in zip(paths,['moves','stereo']):R.match(f/'verified.json',lock[s][a])
    for p in paths:R.verify(p)
    return [k.T(load(p/f)['z']) for p,f in zip(paths,files)]
def labels(n,w):
    p=S.BASE/f'scan{n}'
    f=R.match(p/'regions.npz',read(p/'sealed.json')['tables']['regions.npz'])
    z=load(f)
    rel=k.T(z['reliable']).bool();weak=k.T(z['weak']).bool()
    _,_,edge,clash=D.source(w,n).reshape(4,3,504,672)
    assert not (rel&weak).any()
    return dict(reliable=rel,weak=weak,other=~(rel|weak),edge=edge==2,smooth=edge==1,conflict=clash==3,
        weak_edge=weak&(edge==2),weak_smooth=weak&(edge==1),reliable_edge=rel&(edge==2),reliable_smooth=rel&(edge==1))
def sources(n,w,pack,lab):
    y=k.T(X.profiles(n,w)[0],torch.float64)
    stages={k:{} for k in ('motion','solver','median')}
    fn=lambda z:torch.where((z>.01)&z.isfinite(),z.double()*1000.-y,torch.inf)
    ini=fn(k.T(w['center']))
    for a in S.END:
        z=motion(n,a)+[k.T(load(pack[a][n][1]/'median.npz')['z'])]
        for f,x in zip(stages,z):
            assert x.shape==y.shape
            stages[f][a]=fn(x)
    rows=[]
    for i in range(3):
        regs={'whole':y[i]>0,**{k:m[i]&(y[i]>0) for k,m in lab.items()}}
        for f,state in stages.items():
            q={k:v[i] for k,v in state.items()};q['init']=ini[i]
            rows+=reduce(n,i,f,regs,q,S.PAIRS+[(t,'init') for t in S.END])
    return rows
def audit(n,src):
    hashes={};metrics={}
    for tag,(stage,a) in src.items():
        d=J/f'results/{stage}-score/dev/{a}/views/scan{n}';R.verify(d)
        hashes[tag]={int(q['camera']):q for q in D.table(d/'hash.csv')}
        metrics[tag]={(int(q['camera']),q['part']):q for q in D.table(d/'metrics.csv')}
        assert len(hashes[tag])==25 and len(metrics[tag])==50
    return hashes,metrics
@torch.no_grad()
def scan(n,d,req,pack,src):
    if (d/'verified.json').exists():R.verify(d,req);return
    assert n in S.DEV and list(pack)==S.END
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);lab=labels(n,w)
    data=sources(n,w,pack,lab)
    R.table(d/'source.csv',data)
    del data,w
    hashes,metrics=audit(n,src)
    bank,_=E.A.E.bank(n);assert len(bank)==25
    models={a:M.fetched(p[n][1],p[n][0]['model']) for a,p in pack.items()}
    out=[];seen=[]
    for v,kv,e,im,y,s in bank:
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        q={};parts={'whole':truth>0,'fg':s['fg'][0].reshape(-1)[idx].bool()}
        for a,obj in models.items():
            r=D.render(obj,view)
            h={t:V.msha(r[t]) for t in ('z','id','alpha','rgb')}
            assert all(b==hashes[a][v][k] for k,b in h.items())
            seen.append(dict(scan=n,tag=a,view=v,**h))
            q[a]=D.states(r,idx)-truth
            if a=='C':
                ii=r['id'].reshape(-1)[idx].long()
                assert ii.max()<1016064 and ii.min()>=-1
                parts['no_C_id']=ii<0
                for t,u in lab.items():parts[t]=(ii>=0)&u.flatten()[ii.clamp_min(0)]
            del r
        vals=reduce(n,v,'held',parts,q,S.PAIRS)
        for t in vals:
            if t['part'] not in ('whole','fg'):continue
            x,y0=[metrics[a][v,t['part']] for a in (t['x'],t['y'])]
            assert int(x['n'])==int(y0['n'])==t['n']
            assert t['hit']==int(x['within5']) and t['base']==int(y0['within5']) and t['miss']==int(x['miss'])
            assert abs(t['dL200_sum']/t['n']-float(x['L200'])+float(y0['L200']))<1.e-6
        out+=vals
        if len(seen)%35==0:print('MSA_CHECK',n,v,len(seen),flush=True)
    assert len(seen)==175
    R.table(d/'held.csv',out);R.table(d/'hash.csv',seen)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('MSA_RAYS',n,len(out),sha(d/'verified.json'),flush=True)
def rollup(proofs):
    rows=[]
    for n in S.DEV:
        d=OUT/f'scan{n}';R.match(d/'verified.json',proofs[str(n)]);R.verify(d)
        for which in ['held','source']:
            for line in D.table(d/(which+'.csv')):
                r={t:v if t in ('kind','part','x','y') else float(v) if t=='dL200_sum' else int(v) for t,v in line.items()}
                if r['n']==0:continue
                for k in ['gain','loss','hit','base','new_cover','new_miss','miss','lost_early','lost_late','lost_miss','gain1','loss1']:
                    r[k+'_pp']=100.*r[k]/r['n']
                r.update(net_pp=r['gain_pp']-r['loss_pp'],net1_pp=r['gain1_pp']-r['loss1_pp'],
                    cover_pp=r['new_cover_pp']-r['new_miss_pp'],dL200=r['dL200_sum']/r['n'])
                rows.append(r)
    group=['kind','part','x','y']
    names=[k for k in rows[0] if k.endswith('_pp') or k=='dL200']
    totals=['n','gain','loss','new_cover','new_miss','lost_miss','lost_early','lost_late']
    def calc(data,cols):
        bins=S.defaultdict(list);answers=[]
        for r in data:bins[tuple(r[k] for k in cols)].append(r)
        for g,vals in bins.items():
            rec=dict(zip(cols,g))
            rec.update({k:mean(t[k] for t in vals) for k in names})
            rec.update({k:sum(t[k] for t in vals) for k in totals})
            rec.update(used=len(vals),pos=sum(r['net_pp']>0 for r in vals),pooled_pp=100.*(rec['gain']-rec['loss'])/rec['n'])
            answers.append(rec)
        return answers
    scene=calc(rows,['scan']+group);avg=calc(scene,group)
    st=S.OUT/'score';R.verify(st)
    tests=read(st/'values.json')['comparisons']
    effects={(v['x'],v['y']):v for v in tests}
    for v in avg:
        if v['kind']=='held' and v['part'] in ('whole','fg'):
            t=effects[v['x'],v['y']]
            assert v['used']==4 and abs(t['fg_hit_pp' if v['part']=='fg' else 'hit_pp']-v['net_pp'])<1.e-8
    dst=OUT/'summary';small=dst/'short'
    summary=lambda r:r['y']=='C' and r['part'] in ('whole','reliable','weak','edge','conflict')
    names='x part gain_pp loss_pp net_pp net1_pp dL200 cover_pp pos'.split()
    for kind in ['held','motion','solver','median']:
        S.compact(small,kind,names,[r for r in avg if summary(r) and r['kind']==kind])
    S.compact(small,'whole','x y gain_pp loss_pp net_pp net1_pp dL200 cover_pp pos'.split(),[r for r in avg if r['kind']=='held' and r['part']=='whole'])
    S.compact(small,'parts','x part gain_pp loss_pp net_pp net1_pp dL200 cover_pp pos'.split(),[r for r in avg if r['kind']=='held' and r['part'] in ['weak_edge','weak_smooth','reliable_edge','reliable_smooth','smooth'] and r['y']=='C'])
    S.record(dst,dict(program=PROG,scores=sha(st/'verified.json'),scenes=proofs,
        readout='Equal cameras with valid reference in part within scene, equal scenes. Counts separately pooled. Held partitions use C median contributor, not ground-truth visibility. Source locations fixed until solve; median re-reads that pixel.'),
        dict(scene=scene,means=avg))
def main():
    eng.setup();torch.set_num_threads(2)
    s=S.OUT/'score';R.verify(s)
    pin,data,src=Y.extract([('MSA',{t:t for t in S.TAGS}),('48B',{'111':'Old'})],'dev')
    proofs={}
    for n in S.DEV:
        req=dict(scan=n,source=pin,summary=sha(s/'verified.json'),pairs=list(map(list,S.PAIRS)),program=PROG,
            code={t.__name__:sha(Path(t.__file__).resolve()) for t in (D,X,Y,S)})
        d=OUT/f'scan{n}';scan(n,d,req,data,src)
        proofs[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    rollup(proofs)
if __name__=='__main__':
    assert sys.argv[1:]==['rays'];main()

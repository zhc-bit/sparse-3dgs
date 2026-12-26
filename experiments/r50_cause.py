"""Does motion create new errors later repaired by the end solver?
Evaluate crossed statuses on exactly the same pixel, then separately on
a tracked source Gaussian. Never pass score information to model construction.
"""
import os,sys,gc,time
import numpy as np,torch
from pathlib import Path
from collections import defaultdict
from statistics import mean
import r50_project as P,r49_direct as X,r49_rays as Y,r48_depth as D,r48_stage as S,r48_stats as Stats,r49_decide as Z
from r48_depth import R,J,k,B,sha,read,load,eng,V,M,Q,E,sets
VERSION=sha(Path(__file__).resolve())
DEST=J/'reports/50P'
KEYS=['center','moved','solved','fitted','harmed','repaired','retained_repair','still_harmed','stable','gain_motion','gain_final',
      'survived_motion_gain','gain_solver_new','gain_solver_all','first_motion_damage_then_alpha']
def masks(a,b,c,d):
    return torch.stack([a,b,c,d,a&~b,a&~b&c,a&~b&c&d,a&~b&~d,a&b&c&d,~a&b,~a&d,~a&b&d,~a&~b&c,~b&c,a&~b&~c&d])
def counts(n,view,tag,kind,a,b,c,d,parts):
    cols=masks(a,b,c,d).flatten(1).double()
    mat=torch.stack(list(parts.values())).flatten(1).double()
    out=(mat@cols.T).round().long().cpu().tolist();ret=[]
    for part,ct,row in zip(parts,mat.sum(1).tolist(),out):
        q=dict(scan=n,view=view,tag=tag,kind=kind,part=part,n=int(ct),**dict(zip(KEYS,row)))
        assert q['repaired']+q['gain_solver_new']==q['gain_solver_all'] and q['repaired']<=q['harmed']
        assert q['retained_repair']+q['still_harmed']+q['first_motion_damage_then_alpha']==q['harmed']
        ret.append(q)
    return ret
def groupdata(group,full):
    plans=[('48B',{'111':'K5'})]
    if full:plans.append(('50P',{a:a for a in P.TAGS}))
    return Y.extract(plans,group)
def sourceinfo(n,group,full,pack,d,req):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req);tic=time.monotonic()
    _,w,_=B.inputs(n);features=P.evidence(n,w);center=k.T(w['center'])
    if full:
        test=load(P.OUT/f'scan{n}/membership.npz')
        assert all(np.array_equal(k.arr(features[t]),test[t],equal_nan=True) for t in features)
    y=k.T(X.profiles(n,w)[0],torch.float64)
    assert y.shape==center.shape
    sel=features['active'];weak=(features['support']<2)&(features['parallax']>=1.)
    src=B.BASE/f'scan{n}'
    R.verify(src/'proposal');R.verify(src/'snapshot1')
    move={'K5':load(src/'proposal/state.npz')['z']}
    final={'K5':load(src/'snapshot1/update.npz')['z']}
    if full:
        base=P.OUT/f'scan{n}';proof=read(base/'sealed.json')
        for a in P.TAGS:
            for t,s in [('move-','moves'),('stereo-','stereo')]:
                sub=base/(t+a);R.match(sub/'verified.json',proof[s][a]);R.verify(sub)
            move[a]=load(base/('move-'+a)/'motion.npz')['z']
            final[a]=load(base/('stereo-'+a)/'update.npz')['z']
    labels={'all':torch.ones_like(sel),'reliable':sel,'weak_observable':weak,
            'competing':features['conflict'],'paired':features['support']==2,'not_reliable':~sel}
    rows=[];before=[]
    for a in move:
        z=[center,k.T(move[a]),k.T(final[a]),k.T(load(pack[a][n][1]/'median.npz')['z'])]
        z[-1]=torch.where(z[-1]>.01,z[-1],torch.inf)
        good=[(q.double()*1000.-y).abs()<=5. for q in z]
        for i in range(3):
            parts={name:m[i]&(y[i]>0) for name,m in labels.items()}
            # First three values use the same source position ID. The fourth
            # switches to visible depth at that source pixel, not the same ID.
            rows+=counts(n,i,a,'source',*[s[i] for s in good],parts)
            for name,valid in parts.items():
                if valid.any():
                    vals=[(q[i].double()*1000.-y[i]).abs()[valid] for q in z]
                    r=dict(scan=n,view=i,tag=a,part=name,n=int(valid.sum()))
                    for j,t in enumerate(('center','motion','solver','median')):
                        r[t+'_L20']=float(vals[j].clamp_max(20).mean())
                        r[t+'_L200']=float(vals[j].clamp_max(200).mean())
                        r[t+'_hit1']=int((vals[j]<=1).sum())
                    before.append(r)
    R.table(d/'source-depth.csv',before)
    stages=D.OUT/f'stage/scan{n}';field=D.OUT/f'field/scan{n}'
    R.verify(stages);R.verify(field);bank,_=E.A.E.bank(n)
    pre=S.fixed(w,w['center']);color=k.T(w['rgb']).reshape(-1,3)/255.
    fixed={a:(S.fixed(w,move[a]),S.fixed(w,final[a])) for a in move if a!='K5'}
    obj={a:M.fetched(pack[a][n][1],pack[a][n][0]['model']) for a in fixed}
    for it,(v,K,e,im,y,s) in enumerate(bank):
        lab=load(field/f'labels{v}.npz');code=k.T(load(stages/f'path{v}.npz')['path'],torch.int32)
        idx=(y>0).flatten().nonzero().flatten();assert len(idx)==len(code)
        assert np.array_equal(lab['valid'],np.packbits(k.arr(y>0)))
        truth=y.flatten()[idx].double()
        view=eng.P.View('score',K,e,1200,1600,'readout',-1)
        def render(g):
            with M.strict():return eng.render(Q.uniform(g,color),view)
        def right(r):return (D.states(r,idx)-truth).abs()<=5.
        first=render(pre)
        start=right(first);assert torch.equal(start,((code>>8)&3)==0)
        mid=first['id'].flatten()[idx].long()
        visibility=k.T(lab['label'],torch.uint8)[1]
        parts={'all':torch.ones_like(start),'gt_multi':visibility==4,'gt_single':visibility==3,'gt_hidden':visibility==2,
               'gt_outside':visibility==0,'gt_inframe_unknown':visibility==1}
        for t in ['reliable','weak_observable','competing','paired','not_reliable']:
            parts[t]=(mid>=0)&labels[t].flatten()[mid.clamp_min(0)]
        for a in move:
            if a=='K5':m,h,f=[((code>>j)&3)==0 for j in (6,4,2)]
            else:
                m,h=[right(render(g)) for g in fixed[a]]
                f=right(D.render(obj[a],view))
            rows+=counts(n,v,a,'held',start,m,h,f,parts)
        if it in (0,9,19,24):print('REPAIR',group,n,v,it+1,round(time.monotonic()-tic,1),flush=True)
    R.table(d/'counts.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
def summarize(group,base):
    byscene=[];totals=defaultdict(list)
    for n in sets[group]:
        d=base/f'scan{n}';R.verify(d)
        records=defaultdict(list)
        for x in D.table(d/'counts.csv'):
            if int(x['n']):records[x['tag'],x['kind'],x['part']].append(x)
        for (a,b,c),rows in records.items():
            z=dict(scan=n,tag=a,kind=b,part=c,n=sum(int(x['n']) for x in rows),views=len(rows))
            for key in KEYS:
                z[key]=100.*mean(int(x[key])/int(x['n']) for x in rows)
                z['total_'+key]=sum(int(x[key]) for x in rows)
            for name,den in [('damage_rate','center'),('recovered','harmed'),('share','gain_solver_all')]:
                num='harmed' if name=='damage_rate' else 'repaired'
                z[name]=100*z[num]/z[den] if z[den]>0 else None
            byscene.append(z);totals[a,b,c].append(z)
    result=[]
    for (a,b,c),rows in totals.items():
        z=dict(tag=a,kind=b,part=c,scenes=len(rows))
        for key in list(rows[0])[4:]:
            vals=[x[key] for x in rows if x[key] is not None]
            z[key]=(sum if key in ('n','views') or key.startswith('total_') else mean)(vals) if vals else None
        if c in ('all','gt_multi','reliable','weak_observable') and (a in ('K5','Project') or c in ('all','reliable')):
            print('CYCLE',group,a,b,c,*[round(z[t],6) if z[t] is not None else '-' for t in ('center','harmed','repaired','recovered','share','gain_motion','fitted')],flush=True)
        result.append(z)
    R.table(base/'by-scene.csv',byscene);R.table(base/'mean.csv',result)
@torch.no_grad()
def run(group,full=False):
    assert group=='dev' or (group=='six' and not full)
    eng.setup();torch.set_num_threads(2);k.precise()
    pins,pack,_=groupdata(group,full)
    base=DEST/('new' if full else 'history')/group;checks={}
    for n in sets[group]:
        d=base/f'scan{n}'
        req=dict(version=VERSION,group=group,scan=n,guard=P.VERSION,methods=pins,position=sha(D.OUT/f'stage/scan{n}/verified.json'),
           note='source ID exact until solver, median at same source pixel. Held group by fixed center contributor. Equal cameras within each scene.',
           target=sha(D.OUT/f'field/scan{n}/verified.json'),labels=sha(Path(X.__file__)),tolerance_mm=5)
        sourceinfo(n,group,full,pack,d,req);gc.collect();torch.cuda.empty_cache();checks[str(n)]=sha(d/'verified.json')
    summarize(group,base);R.seal(base,dict(version=VERSION,scans=checks),sorted(base.glob('*.csv')));R.verify(base)
    print('CYCLE_DONE',group,full,sha(base/'verified.json'),flush=True)

def cfg():
    return [('50P',{a:a for a in P.TAGS}),('48B',{'111':'K5','011':'NoMotion'})],[(x,'Project') for x in ['K5','NoMotion','Uniform','Shuffle','ShuffleAmp']],'K5'
def score():
    plans,pairs,_=cfg();raw={};pins={}
    for task,z in plans:Z.stack(task,'dev',raw,pins,z)
    nd=DEST/'new/dev';hd=DEST/'history/dev';rd=J/'reports/50P-rays/dev'
    for d,l in [(nd,'new'),(hd,'past'),(rd,'rays')]:R.verify(d);pins[l]=sha(d/'verified.json')
    past=D.table(hd/'mean.csv');current=D.table(nd/'mean.csv')
    assert past==[t for t in current if t['tag']=='K5']
    data={(t['tag'],t['kind'],t['part']):t for t in current}
    ray={(t['parent'],t['part']):t for t in D.table(rd/'transition-mean.csv') if int(t['scenes'])}
    for a,b in pairs:
        for part in ['whole','stable_multi','gt_multi','gt_single','edge']:
            if (a,part) not in ray:continue
            row=ray[a,part];print('RAY50P',a,part,round(float(row['net']),7),row['count_net'])
    region=[]
    for p in ['source','held']:
        for q in ['reliable','weak_observable','competing','all']:
            for a in ['K5','Uniform','Shuffle','ShuffleAmp']:
                if (a,p,q) not in data:continue
                changes={k:float(data['Project',p,q][k])-float(data[a,p,q][k]) for k in ('harmed','repaired','gain_motion','moved','solved','fitted')}
                region.append(dict(method=a,unit=p,part=q,**changes))
                if a=='K5' or q=='reliable':print('PRESERVE',a,p,q,*[round(v,7) for v in changes.values()])
    R.table(DEST/'comparison/regions.csv',region)
    z=Z.save(DEST/'comparison','dev',raw,pins,pairs,dict(program=VERSION))
    q=z['K5','Project'];print('PROJECT50',q['enough'],q['guards'],q['joint_numeric_only'],all(z[a,b]['mean']>0 for a,b in pairs),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='history':run('dev');run('six')
    elif sys.argv[1]=='new':run('dev',True);Y.run('50P','dev',cfg())
    elif sys.argv[1]=='score':score()
    else:raise ValueError(sys.argv[1])

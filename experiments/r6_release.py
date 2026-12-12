"""Audit a frozen round-six batch. Creates offline tables; never writes a training decision."""
import argparse,csv,collections,json
from pathlib import Path
import numpy as np
from . import r6_library as L
from . import real_anchor_surface as s

R,N=L.R,L.N
K=['scan'+str(n) for n in N]
BANK='6F4'
def rows(p):
    with p.open(encoding='utf8') as f:return list(csv.DictReader(f))
def avg(z):
    return float(np.mean(z))
def cubics(dst):
    table=[]; refs=[]; written={}
    for when in ['A0','post']:
        for k in K:
            for channel in ['surface','volume']:
                folder=(R/'6DEv2'/channel/k/k if when=='A0' else R/'rebind'/k/k)
                path=folder/('results.json' if when=='A0' else channel+'-results.json')
                y=s.read(path)
                if channel=='volume':
                    cones=s.read(folder/'registered.json')['tasks']
                    assert len(cones)==len(y['rows'])
                for j,a in enumerate(y['rows']):
                    key=a['task_id'] if channel=='surface' else cones[j]['task_id']
                    group=(when,k,channel,key)
                    assert group not in written
                    written[group]=True
                    if channel=='volume':
                        items=[('cone',dict(action='new_layer',different=None,protected=a.get('preliminary_pass'),
                               ideal=a.get('candidate_readable',False),query=a['query'],parent_area_mm2=a.get('area_mm2'),failures=a['failures']))]
                    else:
                        items=list(a['slots'].items()) or [('no_action',dict(query=False,failures=[a['plan'].get('abort','unresolved')]))]
                    for label,b in items:
                        table.append(dict(phase=when,scan=k,channel=channel,task_id=key,slot=label,B3=label in a.get('B3',[]),B4=label in a.get('B4',[]),
                           action=b.get('action'),parameter=b.get('value'),trial_area_mm2=b.get('parent_area_mm2'),
                           distinct=b.get('different'),protected_or_preliminary=b.get('protected'),ideal=b.get('ideal'),
                           exported=b.get('exported'),rollback=b.get('rollback'),query=b.get('query',False),
                           committed=False,committed_mm2=0,reason='|'.join(map(str,b['failures'])),source=str(path)))
                        assert not b.get('query',False)
                refs.append(dict(phase=when,scan=k,channel=channel,file=str(path),sha=s.sha(path),summary=y['summary']))
    for when in ('A0','post'):
        for channel,total in [('surface',104),('volume',32)]:
            assert sum(a==when and b==channel for a,_,b,_ in written)==total
    L.table(dst/'trial-ledger.csv',table)
    s.put(dst/'task-stages.json',refs)
    ledger=[dict(scan=n,method=m,seed=seed,status='P1_NOT_MET',actual_calls=0,
                 net_area_rate='NA',delta_L200='NA',reason='No compatible real endpoints or qualified volume')
            for n in N for seed in (601,607) for m in ('R2','R3','D1','D2','D3')]
    L.table(dst/'query-ledger.csv',ledger)
    print('TASKS',len(written),len(table),'P1=0; no generation delta',flush=True)

def whole(dst):
    frozen=s.read(R/BANK/'frozen.json')
    series=['A0','A1','A2','A3','C4','gaussian','anchor_gaussian','hits','area','g_count','g_area',
        'i1-a4','i1-a5','i1-a5_shared','I3','i3-vanilla','i3-a5','i3-a5_shared',
        'I3_gaussian','I3_anchor_gaussian','fix_local32','post_A0loc_gaussian','post_A0loc_anchor_gaussian']
    series+=sorted(a for a in frozen[K[0]] if '_peel_' in a)
    controls=['A0','gaussian','C4','hits','area','anchor_gaussian','g_count','g_area','I3','I3_gaussian','I3_anchor_gaussian']
    strong=[('I1','gaussian'),('I3','I3_gaussian')]
    out=[];gate=[]
    for k in K:
        scene={r['arm']:r for r in rows(R/BANK/k/'metrics.csv')}
        z=np.load(R/BANK/k/'depth.npz')
        cache={a:z[a] for a in ['gt']+series}
        y=cache['gt']
        for front,parent in strong:
            ref='A0' if front=='I1' else 'I3'
            data=[a for a in series if scene[a]['parent']==ref]
            def check(a):
                if a==ref:return True
                if a not in controls and '_peel_' not in a:return None
                if a.endswith('_raw_count') or a.endswith('_anchor'):return None
                q=R/'audit-control'/a/k/'result/surface-audit.json'
                if not q.exists():return None
                t=s.read(q)['export']['standard']
                assert t['sha256']==frozen[k][a]['sha']
                return bool(t['source_pass'])
            for a in data:
                ep=L.measures(y,cache[parent]); e=L.measures(y,cache[a])
                g=np.minimum(ep,200)-np.minimum(e,200)
                out.append(dict(scan=k,front=front,arm=a,relative_to=parent,L200=float(scene[a]['L200']),
                        gain=avg(g),harm_mm=avg(np.maximum(-g,0.)),hit_to_miss=int((np.isfinite(ep)&~np.isfinite(e)).sum()),
                        input_mesh_guard=check(a),**L.compare(ep,e)))
            # Linearized oracle bound only for the explicitly enumerated bank. No online selection.
            for label,subset in [('all', [a for a in z.files if a!='gt' and not a.startswith('G_') and scene[a]['parent']==ref and not a.endswith('_old')]),
                                ('checked', [a for a in data if check(a) is True])]:
                assert parent in subset
                q=L.report(y,z,parent,subset)
                gate.append(dict(front=front,scan=k,relative_to=parent,subset=label,L200=float(scene[parent]['L200']),
                         **{x:q[x] for x in ['f','bound','optimistic','best','gain','safe','safe_gain']}))
        z.close()
    L.table(dst/'paired-to-first-pass.csv',out)
    L.table(dst/'action-bounds.csv',gate)
    for front,p in strong:
        for label in ['all','checked']:
            v=[x for x in gate if x['front']==front and x['subset']==label]
            print('BOUND',front,label,*[round(avg([x[j]for x in v]),6)for j in ('L200','optimistic','safe_gain')])
    totals=[]
    for a in series:
        q=[j for j in out if j['arm']==a]
        assert len(q)==4
        totals.append(dict(arm=a,relative_to=q[0]['relative_to'],L200=avg([j['L200']for j in q]),
           gain=avg([j['gain']for j in q]),improved=sum(j['gain']>1.e-7 for j in q),
           max_H=max(j['H']for j in q),max_Hgood=max(j['Hgood']for j in q),
           source_pass=sum(j['input_mesh_guard'] is True for j in q),audited=sum(j['input_mesh_guard'] is not None for j in q),
           **{metric:sum(j[metric]for j in q) for metric in ['new','lost','rescued','hit_to_miss']}))
    L.table(dst/'paired-mean.csv',totals)

def dtu(dst,require):
    banks=s.read(R/BANK/'frozen.json')
    by_sha={};spec={}
    files=list(R.glob('dtu/*/scan*/output/metrics.json'))+list(R.glob('dtu-check/*/scan*/output/metrics.json'))
    for p in files:
        t=s.read(p);inputs=t['inputs'];n=inputs['scan']
        assert inputs['seed']==23 and n in N and inputs['truncation_mm']==20
        folder=p.parent; trace=folder/'dtueval-trace.json'
        if not trace.exists():continue
        f=s.read(trace)
        assert f['dist_d2s']['sha256'] and f['dist_s2d']['sha256']
        expected={k:v for k,v in inputs.items() if k!='mesh'}
        assert spec.setdefault(n,expected)==expected
        rc=folder.parent/'score.rc'
        if rc.exists():assert int(rc.read_text())==0
        assert abs((t['accuracy_mm']+t['completeness_mm'])/2.-t['chamfer_mm'])<1.e-10
        item=(n,inputs['mesh'])
        if item in by_sha:assert by_sha[item][1]==t
        by_sha[item]=(p,t,rc.exists())
    pairs=[];missing=[];table=[]
    required=['A0','gaussian','g_count','g_area','I3','I3_gaussian','fix_local32','post_A0loc_gaussian',
              'I1_peel_backed','I3_peel_fused','A1','A2','A3','i1-a5','i3-vanilla','i3-a5']
    for arm in required+['i1-a4','i1-a5_shared','i3-a5_shared']:
        vals=[]
        for k,n in zip(K,N):
            b=banks[k][arm]; h=b['sha']
            s.verified(L.checked(Path(b['path'])),h)
            if (n,h) not in by_sha:
                missing.append([arm,k]);continue
            source,t,rc=by_sha[(n,h)]
            pairs.append(dict(arm=arm,scan=n,mesh=h,file=str(source),sha=s.sha(source),exit_receipt=rc,
                              **{x:y for x,y in t.items()if x!='inputs'}))
            vals.append([t[q+'_mm']for q in ('accuracy','completeness','chamfer')])
        if len(vals)==4:
            a=np.array(vals)
            table.append(dict(arm=arm,accuracy=avg(a[:,0]),completeness=avg(a[:,1]),CD=avg(a[:,2]),
                **dict(zip(K,a[:,2])),**{'omit_'+k:avg(np.delete(a[:,2],i))for i,k in enumerate(K)}))
    L.table(dst/'DTU-sources.csv',pairs)
    if table:L.table(dst/'DTU-mean.csv',table)
    s.put(dst/'DTU-status.json',dict(required=required,found=len(files),paired=len(pairs),missing=missing,spec=spec))
    print('CD',len(files),len(pairs),missing,flush=True)
    if require:assert not any(a in required for a,k in missing)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('label')
    ap.add_argument('--require',action='store_true')
    a=ap.parse_args()
    assert a.label.isalnum()
    dst=R/'tables'/a.label
    dst.mkdir(parents=True)
    cubics(dst)
    whole(dst)
    dtu(dst,a.require)
    s.put(dst/'complete.json',dict(files={f.name:s.sha(f)for f in dst.iterdir()if f.is_file()},program=s.sha(Path(__file__)),
      stage=BANK,bank_hash=s.sha(R/BANK/'frozen.json'),notes='Offline only. Source guard limited to mesh/real events, no P0 or P1 claim. Reuse CD only for identical serialized PLY and evaluation inputs.'))
if __name__=='__main__':main()


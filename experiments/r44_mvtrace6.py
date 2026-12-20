"""44F6/45D4 post-hoc attrition only. No model, sampler, or veto may read these outputs."""
from . import r44_f6bridge as Z
from .r44_f6bridge import ARMS,W,task,rec,R,sh,np,argparse,Path,rk
from scipy.spatial import cKDTree
import csv
FIRST='32077e8fb98de03d04ab66563a5c66488648714acb93d4ed3c55d1ff81a9713c'
OLD='84341a8bf2ebaa86c7b4771a11898b48d1a92ee1f4f5dfbc2a572c976782dca2'
AUDIT='097c4f5806c5daf7d90ede1313602a14798c851c8c0b05ca86923ced7f160885'
VETO='7b6da99d1d1d40d0e61f0f1524fd1a6f45ffa33679b1f9a4cc2aa188119883d7'
COMMIT='220ef1f95c2cf99d3d721491378d7a9785690aeebc6cd4d0796c1582e71d00cb'
BASE=rec.base(44)/'results'
def tab(path):
    with path.open() as f:return list(csv.DictReader(f))
def check(path,h):
    rec.match(path/'verified.json',h);return rec.verify(path)
def previous():
    a=rec.base(45)/'results/45C9-audit/mv1'
    g=check(a/'frozen',FIRST)['request'];assert g['previous']==OLD
    a2=rec.base(45)/'results/45C9-audit/mv2'
    q=check(a2/'frozen',AUDIT)['request'];assert q['previous']==VETO and q['models']==list(ARMS)
    b=check(W.root('multiProof2'),COMMIT)['request']
    assert b['pin']['veto']==VETO
    v=check(Z.folder('veto')/'frozen',VETO)['request']
    u=check(Z.folder('query')/'frozen',v['previous'])['request']
    assert u['models']==list(Z.Old.ARMS) and v['old']==OLD
    return a2,q,b,u,a,g
def align(r,x,idx,ok):
    # Same-camera, same-pixel identity. Geometric proximity is a different,
    # many-to-one query within a fixed task sphere, measured in millimetres.
    ids=r['id'];n=len(ids)
    present=np.isin(ids,x['id'][idx]);hit=np.zeros(n,bool);closest=np.full(n,-1,'i8')
    assert len(np.unique(ids))==n and len(np.unique(idx))==len(idx)
    for task0 in np.unique(r['task']):
        a=np.flatnonzero(r['task']==task0);b=idx[x['task'][idx]==task0]
        if not len(b):continue
        dist,i=cKDTree(x['x'][b].astype('f8')).query(r['x'][a].astype('f8'))
        keep=dist<=.005
        hit[a]=keep;closest[a[keep]]=b[i[keep]]
    assert np.isin(closest[hit],idx).all()
    return dict(total=n,localized=int(ok.sum()),locations=len(idx),tasks=len(np.unique(x['task'][idx])),
         same=int(present.sum()),same_good=int((ok&present).sum()),near=int(hit.sum()),near_good=int((ok&hit).sum()),
         unique=len(np.unique(closest[ok&hit])),confirmed=int((ok&hit&r['accepted']).sum()),
         good_old=int((ok&r['accepted']).sum()),retained=int((ok&hit&r['retained']).sum()),good_kept=int((ok&r['retained']).sum()))
def run(n,k,final,prev):
    choice='Low' if n==37 else 'Mid'
    a,m,b,u,old,h=prev;d=a/f'scan{n}';q=check(d,m['pins'][str(n)])['request']
    assert q['scan']==n and q['previous']==VETO
    orig=old/f'scan{n}';check(orig,h['pins'][str(n)])
    rays=rk.arr(orig/'rays.npz');truth=rk.arr(d/'judgment.npz')
    correct=abs(rays[Z.source(k)]-rays['observed_mm'])<=5.
    Q=Z.folder('query')/f'scan{n}'
    check(Q,u['pins'][str(n)])
    x=rk.arr(Q/(Z.source(k)+'.npz'));ix=np.flatnonzero(x['chosen'])
    assert np.array_equal(ix,truth[k+'_eligible'])
    yes=ix[truth[k+'_accepted']];good=ix[truth[k+'_correct']];bad=ix[truth[k+'_conflict']]
    maybe=ix[truth[k+'_unproven']]
    assert np.array_equal(np.sort(np.r_[good,bad,maybe]),yes)
    p=W.dest(n,k,'multiProof2');pr=check(p,b['sets'][str(n)+'-'+k])
    written=rk.arr(p/'layer.npz')['ix']
    assert len(written)==pr['summary']['kept']
    F,V,T=Z.names(k)
    file=BASE/'44F-protected-lock'/F/'sealed.json'
    reg=rec.read(file,final['parent'])
    node=BASE/f'44F-protected/scan{n}'/F/choice
    meta=check(node,reg['files'][str(n)+'-'+choice])
    raw=rk.arr(node/'addition.npz');combined=raw['ix']
    assert np.array_equal(raw['row'],x['id'][combined])
    root=BASE/f'44F-protected-read/scan{n}'/V
    scan=check(root,final['read'][str(n)])
    assert scan['request']['seal']==final['parent']
    virtual=np.unique(rk.arr(root/choice/'virtual.npz')['act'])
    old=BASE/f'44D-append-physical/scan{n}'/T
    area=check(old,final['physical'][str(n)])
    assert area['request']['native']==final['read'][str(n)]
    frames=[rk.arr(root/f) for f in scan['files'] if f.startswith(choice+'/v') and f.endswith('/events.npz')]
    assert len(frames)==21
    z={field:np.concatenate([f[field] for f in frames]) for field in ('action','task','zone','measured','z_trial','previous')}
    assert (z['previous']<0).all() and np.array_equal(z['action']>=0,z['task']>=0)
    inside=z['zone']>=0;ids=z['action'];live=inside&(ids>=0)
    new=np.unique(ids[live]);error=np.abs(z['z_trial'].astype(float)*1000.-z['measured'])
    signed=z['z_trial'].astype(float)*1000.-z['measured']
    over=z['zone']>=0
    prior=np.isin(ids,bad)
    pool=[]
    for w0 in range(24):
        def tally(mask):return int((here&mask).sum())
        v=np.flatnonzero(x['task']==w0)
        here=live&(z['task']==w0)
        assert np.array_equal(x['task'][ids[here]],z['task'][here])
        pool.append(dict(scan=n,arm=k,task=w0,chosen=int(np.isin(ix,v).sum()),accepted=int(np.isin(yes,v).sum()),
            kept=int(np.isin(combined,v).sum()),contributors=len(np.unique(ids[here])),changed=int(here.sum()),
            outside=int(((~over)&(z['task']==w0)).sum()),correct=tally(error<=5.),early=tally(signed< -5.),late=tally(signed>5.),
            early20=tally(signed< -20.),late20=tally(signed>20.),blocked=tally(z['zone']==2),
            bcorrect=tally((z['zone']==2)&(error<=5.)),bgross=tally((z['zone']==2)&(error>20.)),
            same=tally(np.isin(ids,good)),unsafe=tally(prior),unsafeGross=tally(prior&(error>20.))))
    assert sum(j['changed'] for j in pool)==int(live.sum())
    stages={'Proposed':np.arange(len(x['id'])),'Chosen':ix,'Veto':yes,'Protected':written,'Joint':combined,'Virtual':virtual,'Read':new}
    for l,r in [('Proposed','Chosen'),('Chosen','Veto'),('Veto','Protected'),('Protected','Joint'),('Joint','Virtual'),('Joint','Read')]:
        assert np.isin(stages[r],stages[l]).all()
    rows=[]
    for tag,y in stages.items():
        zz=align(rays,x,y,correct)
        rows.append(dict(scan=n,arm=k,choice=choice,stage=tag,source_correct=int(np.isin(y,good).sum()),
            source_unsafe=int(np.isin(y,bad).sum()),source_unknown=int(np.isin(y,maybe).sum()),**zz))
    markers={'all':inside,'old':inside&~live,'supported':inside&np.isin(ids,good),
            'conflict':inside&np.isin(ids,bad),'unproven':inside&np.isin(ids,maybe)}
    assert np.array_equal(sum(list(markers.values())[1:]),inside.astype(int))
    details=[]
    for state,w in markers.items():
        def count(flag):return int((w&flag).sum())
        direct=np.unique(ids[live&w]);affected=np.unique(ids[w&live&(error>20.)])
        details.append(dict(scan=n,arm=k,choice=choice,state=state,changed=int(w.sum()),
            correct_new=count(live&(error<=5.)),correct_old=count(~live&(error<=5.)),direct=len(direct),tasks=len(np.unique(x['task'][direct])),correct=count(error<=5.),wrong=count(error>5.),
            gross=count(error>20.),bad_ids=len(affected),bad_tasks=len(np.unique(x['task'][affected])),
            early=count(signed< -5.),late=count(signed>5.),early20=count(signed< -20.),late20=count(signed>20.),
            blocked=count(z['zone']==2),blocked_ok=count((z['zone']==2)&(error<=5.)),blocked_gross=count((z['zone']==2)&(error>20.)),
            zone0=count(z['zone']==0)))
    sel=details[0]
    ref=[y for y in tab(old/'native.csv') if y['arm']==choice]
    assert len(ref)==21 and all(sum(int(y[k0]) for y in ref)==sel[k1] for k0,k1 in [('changes','changed'),('correct','correct_new'),('oldRight','correct_old'),('wrong','wrong'),('beyond20','gross')])
    assert sel['correct']==sel['correct_new']+sel['correct_old'] and sel['changed']==sel['correct']+sel['wrong']
    return rows,details,pool
def record(k,h):
    assert k in ARMS
    r=BASE/'44F-protected-summary'/Z.names(k)[0]
    final=check(r,h)['request'];assert set(final['read'])==set(map(str,rec.DEV))
    req=dict(arm=k,lock=h,proposals=COMMIT,audit=AUDIT,veto=VETO,**R.meta(__file__,Z.__file__))
    root=rec.checked(BASE/'44F-chain2'/k)
    if (root/'verified.json').exists():rec.verify(root,req);return
    evidence=previous();rows=[];physical=[];tasks=[]
    for n in rec.DEV:
        a,b,e=run(n,k,final,evidence);rows+=a;physical+=b;tasks+=e
    assert len(rows)==28 and len(physical)==20 and len(tasks)==96
    assert sum(r['total'] for r in rows if r['stage']=='Proposed')==2625
    files=[]
    for name,x in [('flow',rows),('damage',physical),('tasks',tasks)]:
        p=root/(name+'.csv');rec.table(p,x);files.append(p)
    rec.seal(root,req,files);rec.verify(root,req)
    print('MV_CHAIN',k,rec.sha(root/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=ARMS);p.add_argument('pin')
    a=p.parse_args();assert __debug__;record(a.arm,a.pin)

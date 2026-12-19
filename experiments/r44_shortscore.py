"""Read-only D2b extension, identical 21 real and 72 virtual cameras to the eight-arm experiment."""
import argparse,time,gc
import torch,numpy as np,cv2
from . import r44_surfacebank as S,r44_crossaudit as D,r44_shortcheck as C
from .r44_surfacebank import W,R,B,rec,sh,L,rk,N
def cohort(n,groups,pin):
    t=time.monotonic();d=R.location(n,'compare1','44D-routes')
    fit=C.F.receipt(n,'side1','fit');v=C.F.receipt(n,'side1','check')
    loc=D.directory(n,'cross1');r=rec.verify(loc)
    assert r['request']['score_only'] and r['request']['locks']==N.PINS
    y=rk.arr(loc/'cohort.npz');assert L.digest(y)==r['digest']
    assert np.array_equal(y['idx'],fit['idx'])
    req=dict(scan=n,pin=pin,cohort=rec.sha(loc/'verified.json'),fit=C.PIN,check=groups['short1']['pin']['check'],
        **W.protocol(__file__,D.__file__,C.__file__,C.F.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rows=[]
    for arm in C.ARMS:
        ids=fit[arm+'_kept'];allowed=fit[arm+'_side']
        j=np.searchsorted(v['idx'],ids);assert np.array_equal(v['idx'][j],ids)
        h=np.searchsorted(y['idx'],ids);assert np.array_equal(y['idx'][h],ids)
        q=lambda x:y[x][h]
        b=lambda key:v[key][j]
        assert np.array_equal(q('p_yes'),b('wideF_yes')) and np.array_equal(q('v_yes'),b('wideV_yes'))
        yes=v[arm+'_yes'];chosen=v[arm+'_sides']
        assert np.array_equal(chosen.any(1),yes) and np.array_equal(ids[yes],v[arm+'_kept'])
        cols=lambda a,b:np.column_stack([a,b])
        support=cols(q('d_left')&q('c_left'),q('d_right')&q('c_right'))
        diagonals=cols(q('d_left')&q('c_right'),q('d_right')&q('c_left'))
        pair=cols(b('crossL_yes'),b('crossR_yes'))&allowed
        wide=b('wideF_yes')&b('wideV_yes')
        depth=q('d_yes')&q('c_yes')
        bad=q('d_conflict')|q('c_conflict')
        assert not (depth&bad).any()
        sub=W.dest(n,arm,'short1');proof=groups['short1']['sets'][str(n)+'-'+arm]
        rec.match(sub/'verified.json',proof);m=rec.verify(sub)
        ix=rk.arr(sub/'layer.npz')['ix'];live=np.isin(ids,ix)
        assert live.sum()==len(ix) and not (live&~yes).any()
        e=rk.arr(sub/'credits.npz')
        visible=np.isin(ids,ix[e['median_Local'].max(0)>0])
        assert visible.sum()==m['summary']['median']
        labels=dict(prior=np.ones(len(ids),bool),wide=wide,diagonal=pair.any(1),same=yes,
               live=live,median=visible,wideOnly=wide&~yes,sameOnly=yes&~wide,both=wide&yes)
        for label,bok in labels.items():
            tr=diagonals if label=='diagonal' else support
            who=pair if label=='diagonal' else (allowed if label in ('prior','wide','wideOnly') else chosen)
            sig=(tr&who).any(1)
            task=y['task'][h]
            count=lambda a:int((a&bok).sum())
            tasks=lambda a:len(np.unique(task[a&bok]))
            rows.append(dict(scan=n,arm=arm,stage=label,passed=int(bok.sum()),tasks=tasks(bok),fit=count(q('d_yes')),
                  check=count(q('c_yes')),dual=count(q('d_dual')&q('c_dual')),supported=count(depth),exact=count(sig&depth),
                  conflict=count(bad),unknown=count(~depth&~bad),supportedTasks=tasks(depth),exactTasks=tasks(sig&depth),
                  veto=count(q('c_selected')),baseline=count(q('v_selected'))))
    rec.table(d/'cohort.csv',rows);rec.seal(d,req,[d/'cohort.csv'],seconds=time.monotonic()-t)
    rec.verify(d,req)
    for x in rows:
        if x['stage'] in ('prior','same','median'):print('ROUTE44D',n,*(x[k] for k in 'arm stage passed supported exact conflict unknown exactTasks'.split()),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--pin',required=True);p.add_argument('--scan',type=int,nargs='+',choices=rec.DEV,required=True)
    p.add_argument('--tag',default='nativeD2');p.add_argument('--mode',choices=['native','bank','cohort'],required=True)
    a=p.parse_args()
    books=N.all_locks({'short1':a.pin})
    assert books['short1']['pin']['fit']==C.PIN
    if a.mode!='cohort':
        cv2.setNumThreads(1);R.setup();N.renderer.check_id()
    with torch.no_grad():
        for n in a.scan:
            if a.mode=='cohort':cohort(n,books,a.pin)
            elif a.mode=='native':N.score(n,books,a)
            else:S.replay(n,'bankD2',books)
            gc.collect()
            if a.mode!='cohort':torch.cuda.empty_cache()
if __name__=='__main__':main()

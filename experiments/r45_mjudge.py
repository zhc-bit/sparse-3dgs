"""Apply 44F4's geometric checks and 45C9's referee unchanged to 45D1.
Each phase is a separate process. The training program has no dependency on this module.
"""
from . import r45_mviews as D,r45_sidequery as U
from .r45_mviews import S,C,R,ARM,MODES,rec,np,torch,cv2,argparse,time,Path,contextlib,patch,gc
import csv
@contextlib.contextmanager
def variant():
    make=S.meta
    def version(*files):return make(__file__,D.__file__,*files)
    with contextlib.ExitStack() as s:
        for mod,k,value in ((S,'PHOTO',ARM),(U,'PHOTO',ARM),(C,'MODES',MODES),(S,'meta',version)):
            s.enter_context(patch.object(mod,k,value))
        yield
def summary(t):
    from . import r45_sideaudit as V
    V.seal(t);d=U.book(t,'audit');q=rec.verify(d)['request']
    assert q['models']==list(ARM)
    with (d/'common.csv').open() as f:common=list(csv.DictReader(f))
    with (d/'actions.csv').open() as f:actions=list(csv.DictReader(f))
    assert {r['arm'] for r in actions}==set(ARM)
    assert {r['model'] for r in common}==set(MODES)
    for row in actions:assert int(row['correct'])+int(row['conflict'])+int(row['unproven'])==int(row['accepted'])
    print('D1_AUDIT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=['test','query','veto','audit'])
    p.add_argument('--tag',default='mv1');p.add_argument('--seal',action='store_true')
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,default=list(rec.DEV))
    a=p.parse_args();assert __debug__ and a.tag.startswith('mv') and a.tag.isalnum()
    with variant():
        if a.step=='test':
            assert U.PHOTO==S.PHOTO==ARM and len(ARM)==5 and C.MODES==MODES and len(MODES)==12
            assert S.base(a.tag,'depth')!=S.base('side1','depth')
            assert set(S.meta()['code'])>={'r45_mjudge.py','r45_mviews.py'}
            print('D1_PHASES',list(S.PHOTO),flush=True)
        elif a.seal:
            if a.step=='audit':summary(a.tag)
            else:U.seal(a.tag,a.step)
        else:
            prev={'query':'depth','veto':'query','audit':'veto'}[a.step]
            q,h=U.previous(a.tag,prev)
            assert q['models']==list(MODES if a.step=='query' else ARM)
            R.setup();cv2.setNumThreads(1)
            if a.step=='audit':
                from . import r45_sideaudit as V
                action=V.run
            else:action=getattr(U,a.step)
            for n in a.scan:action(n,a.tag);gc.collect();torch.cuda.empty_cache()

"""Only sealed method scripts are executed. No truth, pair maps or identifiers are read."""
from pathlib import Path
import argparse,json,subprocess,sys,os
from . import r44_stereo as M,r44_window as W,r44_deeper as C
PINS=('550aeba891592619cd0cdabea4779dac61e4613975c44a8e3be334db9b225c35',
'e5a50520e21b62d7c4fa2178feaec8c12e66cd8042c6796a58c48ce8898bec14',
'6c0a49f6d29fe94bc284f74579f57db8f2bd0dbfdfcc03d1f64afd18b87ff5a5')
LEVELS=('001','010','011','100','101','110')
MOD=(('a','stereo','STEREO44',M),('b','window','LOCK44B',W),('c','deeper','LOCK44C',C))
def launch(root,save,ver,phase,existing=None):
    src=root/ver;dst=save/ver
    seen=dict(existing or {})
    for code,mod,token,module in MOD:
        stage=code+'-'+phase
        path=dst/stage
        args=[sys.executable,'-u','-B','-m','experiments.r44_'+mod,phase,'--donor',src/'donor','--out',path]
        check=phase=='check'
        if check:args+=['--check',src/'check']
        if code=='a' and check:args+=['--fit',dst/'a-fit','--seal',seen['a-fit']]
        if code=='b':
            args+=['--first',dst/('a-'+phase),'--a',seen['a-'+phase]]
            if check:args+=['--prior',dst/'b-fit','--seal',seen['b-fit']]
        if code=='c':
            args+=['--fit',dst/'a-fit','--first',seen['a-fit'],'--newfit',dst/'b-fit','--fitsha',seen['b-fit']]
            if check:args+=['--frozen',dst/'a-check','--second',seen['a-check'],'--newcheck',dst/'b-check',
                        '--chksha',seen['b-check'],'--prior',dst/'c-fit','--locked',seen['c-fit']]
        log=dst/(stage+'.log')
        dst.mkdir(parents=True,exist_ok=True)
        if not log.exists():
            with log.open('xb') as out:subprocess.run(list(map(str,args)),check=True,stdout=out,stderr=subprocess.STDOUT)
        lines=log.read_text(encoding='utf8').splitlines()
        last=lines[-1].split()
        assert last[:3]==[token,phase,'96'] and len(last)==4
        seen[stage]=last[-1]
        info=module.locked(path,last[-1],phase)
        assert all(rec['donor']==M.sha(src/'donor'/(k+'.npz')) for k,rec in info['cases'].items()) if code=='a' else True
        if code=='a' and check:assert all(rec['check']==M.sha(src/'check'/(k+'.npz')) for k,rec in info['cases'].items())
        print('LOCKFACT44',ver,stage,last[-1],flush=True)
    return seen
def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['fit','check'])
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--fitsha')
    a=p.parse_args();src=M.ensure(a.data.resolve());dst=a.out.resolve()
    assert tuple(M.sha(Path(m.__file__)) for m in (M,W,C))==PINS and __debug__
    assert dst.parent==src.parent and dst!=src
    dst.mkdir(exist_ok=True);M.ensure(dst)
    job=M.sha(Path(__file__))
    if a.phase=='check':
        capture=dst/'fit.json';assert M.sha(capture)==a.fitsha
        old=json.loads(capture.read_bytes())
        assert old['job']==job and tuple(old['cases'])==LEVELS
        for k in LEVELS:
            for letter,_,_,module in MOD:
                key=letter+'-fit'
                module.locked(dst/k/key,old['cases'][k][key],'fit')
    else:
        assert a.fitsha is None
        old=dict(cases={k:{} for k in LEVELS})
    result={}
    for k in LEVELS:result[k]=launch(src,dst,k,a.phase,old['cases'][k])
    lock=dst/(a.phase+'.json')
    M.put(lock,dict(job=job,pins=PINS,phase=a.phase,prior=a.fitsha,cases=result))
    print('ENDFACT44',a.phase,M.sha(lock),flush=True)
if __name__=='__main__':main()

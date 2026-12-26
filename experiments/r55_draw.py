"""Two prespecified extra random draws in each source camera, four
development scenes only. Calibrate how much is due to read count alone.
"""
import sys,torch
from pathlib import Path
from r54_small import compare,aperture,refine,build,sha,A
from r53_build import J,read,k,R
P=sha(Path(__file__).resolve());TAGS=['Draw2','Draw3']
PIN='01d820c5f90a2f23d58bc28938b7df4c8a812a0b54e18e9c1beb38de12c033b4'
def maker(n,trip,w,src,u,v,b):
    r=J/'results/R54C';p=r/f'scan{n}'
    proof=read(p/'sealed.json',read(r/'dev-sealed.json',PIN)[str(n)])
    lock=read(R.match(p/'solver.json',proof['tables']['solver.json']))
    pool=aperture(trip,w,u,b)
    state,meta=compare(n,*pool)
    for t,o in state.items():
        assert lock[t]['depth']==k.rawsha(k.arr(o['cycle']))
        assert lock[t]['support']==k.rawsha(k.arr(o['cycle_valid']))
    obs={};notes={}
    for t,i in zip(TAGS,(10000,20000)):
        s,g=compare(n+i,*pool)
        assert torch.equal(s['Fine']['cycle'],state['Fine']['cycle'])
        assert g['per_view']==meta['per_view']
        obs[t]=s['Count'];notes[t]=g
    out,h=refine(n,w,u,b,obs)
    assert len({h[t]['support'] for t in TAGS}|{lock['Count']['support']})==3
    h['draws']=notes;h['parent']=PIN
    print('DRAWS',n,notes,flush=True)
    return out,h
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R55A0',P,TAGS,maker,'Seeds 550207+n and 560207+n. Exact camera budgets and width-7 core. Report all three including R54C. Diagnostic only.','55limitA0',1360000000)

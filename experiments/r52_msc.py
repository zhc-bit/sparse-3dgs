"""Factor the fixed U70 effect on four development scenes. Frozen upstream C/U.
No optimization over grid shape, amplitude, or terminal settings.
"""
import sys,gc
from pathlib import Path
import torch
import r52_msa as A
from r52_msa import J,R,k,B,sha,read,load
VER=sha(Path(__file__).resolve());DIR=J/'results/MSC'
PIN='cf4d1c348973af690c76c8ec9f5392181d306a73153b00449396ab5360040673'
TAGS=['C00','U00','C01','U01','C10','U10']
def usage():
    return sum(p.stat().st_size for p in DIR.rglob('*') if p.is_file())
def scene(n,guard):
    trip,w,h=B.inputs(n)
    src=A.ROOT/f'scan{n}';s=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])
    assert h==s['request']['front']
    d=DIR/f'scan{n}';r=dict(scan=n,program=VER,front=h,protocol=guard,pin=sha(src/'sealed.json'))
    if (d/'sealed.json').exists():
        m=read(d/'sealed.json');assert m['request']==r
        for t in TAGS:
            p=d/t;R.match(p/'verified.json',m['cells'][t]);R.verify(p)
        return
    R.put(d/'request.json',r)
    shots={};cells={};old=B.original(w)
    for a,tag in [('C','C'),('U','U70')]:
        for sub,key in [('move-','moves'),('stereo-','stereo'),('','cells')]:
            p=src/(sub+tag);R.match(p/'verified.json',s[key][tag]);v=R.verify(p)
        cells[a+'11']=v
        shots[a]=(load(src/('move-'+tag)/'motion.npz'),load(src/('stereo-'+tag)/'update.npz'))
        assert v['request']['data']==B.sig(shots[a][1])
    assert torch.equal(k.T(shots['C'][0]['delta'])*.7,k.T(shots['U'][0]['delta']))
    for tag in TAGS:
        gc.collect();torch.cuda.empty_cache()
        assert usage()<3190000000
        a,t,b=tag;m,u=shots[a]
        y=u if t=='1' else old
        data=dict(z=(u if b=='1' else m)['z'],target=y['target'],mask=y['mask'])
        v=B.field(trip,w,data,d/tag,dict(r,tag=tag,T=int(t),S=int(b)))
        cells[tag]=v
        print('MSC_MESH',n,tag,round(v['time']['mesh'],3),usage(),flush=True)
    proofs=B.check_cells({('0' if a=='C' else '1')+t+b:v for (a,t,b),v in cells.items()})
    assert len(proofs)==12
    R.put(d/'sealed.json',dict(request=r,proofs=proofs,cells={t:sha(d/t/'verified.json') for t in TAGS},
            existing={a+'11':s['cells'][t] for a,t in [('C','C'),('U','U70')]}))
    print('MSC_SCAN',n,len(proofs),sha(d/'sealed.json'),flush=True)
def main():
    assert sys.argv[1:]==['build'] and __debug__
    before=int((J/'logs/MSDuAfterB.log').read_text().split()[0])
    assert before+3500000000<=1024000000000
    A.init();k.precise();k.reset39();read(A.ROOT/'dev-sealed.json',PIN)
    p=DIR/'dev.json'
    R.put(p,dict(protocol='https://chatgpt.com/space/page_41885d69430c81918766bcdb60021d1f',program=VER,tags=TAGS,
      parent=PIN,engine=B.PROGRAM,upstream=A.VERSION,byte_limit=3500000000,workspace_bytes=before,
      parts='first letter is C or 0.70*C, then target T, then position S. Both full endpoints from MSA.'))
    for n in A.DEV:scene(n,sha(p));gc.collect();torch.cuda.empty_cache()
    v=DIR/'dev-sealed.json';R.put(v,{str(n):sha(DIR/f'scan{n}/sealed.json') for n in A.DEV})
    assert usage()<3340000000
    print('MSC_SEAL',24,sha(v),usage(),flush=True)
if __name__=='__main__':main()

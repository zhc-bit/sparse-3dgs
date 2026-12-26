"""Diagnostic only, additional 1 mm + clipped absolute error on locked A.
Use the original event definitions and masks. No changes to the six models.
"""
import torch,sys,gc
from pathlib import Path
import r52_ms_track as L
from r52_ms_track import S,R,sha,read,J,B,X,k,Y,load
PROG=sha(Path(__file__).resolve())
ROOT=S.OUT/('millimetre-'+PROG[:12])
@torch.no_grad()
def single(n):
    d=ROOT/f'scan{n}'
    ref=L.ROOT/f'scan{n}'
    R.verify(ref)
    req=dict(version=PROG,reference=sha(ref/'verified.json'),reader=L.PROG,scan=n)
    if (d/'verified.json').exists():
        R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);labs=Y.labels(n,w)
    r,g=labs['reliable'],labs['weak']
    truth=k.T(X.profiles(n,w)[0],torch.float64)
    def err(z):return (z.double()*1000.-truth).abs()
    init=err(k.T(w['center']))
    parts=dict(whole=torch.ones_like(r),reliable=r,weak=g)
    for a,t,opp in [('R',r,g),('W',g,r)]:
        u=L.footprint(opp,(16,21))
        for label,hi in [('low',False),('high',True)]:parts[a+'_'+label]=L.quartile(u,t,hi)
    for key in ['weak_edge','weak_smooth','reliable_edge','reliable_smooth','conflict']:parts[key]=labs[key]
    check={(a['part'],a['tag'],int(a['source'])):a for a in S.A.table(ref/'events.csv')}
    rows=[]
    for t in S.TAGS:
        m,s=map(err,Y.motion(n,t))
        assert torch.isfinite(m+s+init).all()
        if t=='C':cm,cs=m,s
        data=dict(mae0=init.clamp_max(5),maeM=m.clamp_max(5),maeS=s.clamp_max(5),
            decrease=(init.clamp_max(5)-m.clamp_max(5)).relu(),increase=(m.clamp_max(5)-init.clamp_max(5)).relu(),
            undo=(m.clamp_max(5)-init.clamp_max(5)).relu().minimum((m.clamp_max(5)-s.clamp_max(5)).relu()))
        for b in [1,5]:
            bit=L.record(init<=b,m<=b,s<=b,s<=b,cm<=b,cs<=b)
            for q in 'damage repair unfixed motion_gain solver_damage solver_gain kept_C_gain fresh_gain dropped_C_gain'.split():data[q+str(b)]=bit[q]
        for j in range(3):
            f=torch.stack([(v[j]&(truth[j]>0)).flatten().double() for v in parts.values()])
            vals=f@torch.stack([q[j].flatten().double() for q in data.values()]).T
            for p,N,a in zip(parts,f.sum(1).long().tolist(),vals.tolist()):
                x=check[p,t,j];assert int(x['n'])==N
                if not N:continue
                z={q:u/N if q[0:3]=='mae' or q in ('increase','decrease','undo') else 100*u/N for q,u in zip(data,a)}
                for q,v in zip(data,a):
                    if q.endswith('5'):assert round(v)==int(x[q[:-1]])
                assert abs(z['maeM']-z['mae0']+z['decrease']-z['increase'])<1.e-7
                rows.append(dict(scan=n,source=j,part=p,tag=t,n=N,**z))
    R.table(d/'measured.csv',rows);R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('FINECHECK',n,len(rows),sha(d/'verified.json'),flush=True)
def main():
    assert sys.argv[1:]==['diagnose']
    torch.set_num_threads(2);raw=[];proofs={}
    for n in S.DEV:
        single(n);d=ROOT/f'scan{n}';proofs[str(n)]=sha(d/'verified.json')
        raw.extend(S.A.table(d/'measured.csv'));gc.collect();torch.cuda.empty_cache()
    cols=list(raw[0])[5:];assert cols[0]=='mae0'
    scene=S.summaries(raw,['scan','part','tag'],cols)
    mean=S.summaries(scene,['tag','part'],cols)
    dst=ROOT/'summary';short=dst/'short'
    for a,p in [('micro',['whole','reliable','weak']),('overlap',['R_low','R_high','W_low','W_high']),('edges',['weak_edge','weak_smooth','reliable_edge','reliable_smooth'])]:
        S.compact(short,a,'tag part damage1 repair1 motion_gain1 solver_damage1 solver_gain1 mae0 maeM maeS'.split(),[v for v in mean if v['part'] in p])
    S.compact(short,'error','tag part decrease increase undo'.split(),[v for v in mean if v['part'] in ['whole','reliable','weak']])
    S.record(dst,dict(program=PROG,sign='1 mm rates in percent, error terms in mm after clipping to 5 mm. undo = min(max(e_M-e_I,0),max(e_M-e_S,0)). For attribution only.',scenes=proofs),dict(scene=scene,means=mean))
if __name__=='__main__':main()

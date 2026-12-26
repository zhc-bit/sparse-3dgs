"""Post-seal fixed source-ray accounting for R54A/B. Use reference depths
only after replay of all observations has matched their prediction hashes.
Report effects per stratum and contributions with a common denominator.
"""
import sys,torch,gc
from pathlib import Path
import r54_phase as Q,r54_aperture as W
import r52_ms_rays as Y
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
from r52_ms_rays import S,X,eng
PROG=sha(Path(__file__).resolve())
OUT=J/'reports/54Source'/PROG[:12]
ROOT={'R54A1':'c43a6acfc1937919c8266f82c0c02f2769cfb2f1ddf655ef886b441795040452',
      'R54B':'5f5ecadda9831f4595d01bf12284caed693f9b2208e91d3aa703c026a30249b9'}
def audit(n,p,req):
    if (p/'verified.json').exists():R.verify(p,req);return
    R.put(p/'request.json',req)
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    old=load(src/'stereo-U70'/'measurement.npz');base=T(u['z'])
    m=T(old['valid']).bool();d=T(old['d']);state=T(v['z'])
    proof=read(src/'sealed.json');R.match(src/'U70'/'verified.json',proof['cells']['U70']);R.verify(src/'U70')
    median=T(load(src/'U70'/'median.npz')['z'])
    bank={};ab={}
    for series,pin in ROOT.items():
        folder=J/'results'/series;scan=folder/f'scan{n}'
        h=read(scan/'sealed.json',read(folder/'dev-sealed.json',pin)[str(n)])
        g=read(R.match(scan/'solver.json',h['tables']['solver.json']))
        obs=Q.raw(n,trip,w,u,old) if series=='R54A1' else W.candidates(*W.aperture(trip,w,u,old))[0]
        ab[series]=sha(scan/'solver.json')
        for tag,a in obs.items():
            q=a['cycle_valid'];b=a['cycle']
            assert g[tag]['support']==k.rawsha(k.arr(q)) and g[tag]['depth']==k.rawsha(k.arr(b))
            f=tag+'-state.npz';z=T(load(R.match(scan/f,h['tables'][f]))['z'])
            R.match(scan/tag/'verified.json',h['cells'][tag]);R.verify(scan/tag)
            y=T(load(scan/tag/'median.npz')['z']);bank[tag]=(q,b,z,y)
    R.put(p/'matched.json',ab)
    truth=T(X.profiles(n,w)[0],torch.float64);lab=Y.labels(n,w)
    err=lambda x:torch.where((x>.01)&x.isfinite(),(x.double()*1000.-truth).abs(),torch.inf)
    hits=lambda x,t:(x<=t).double()
    out=[]
    for tag,(q,b,z,y) in bank.items():
        parts=dict(add=q&~m,lost=~q&m,same=q&m,empty=~q&~m)
        assert torch.stack(list(parts.values())).int().sum(0).eq(1).all()
        parts.update(all=torch.ones_like(m),weak=lab['weak'],trusted=lab['reliable'],weakadd=lab['weak']&q&~m,edgeadd=lab['edge']&q&~m,edge=lab['edge'])
        for stage,candidate,ref in [('read',base+.001*b,base+.001*d),('solve',z,state),('median',y,median)]:
            a0=err(ref);a1=err(candidate);delta=a0.clamp_max(20)-a1.clamp_max(20)
            diff=lambda t:100.*(hits(a1,t)-hits(a0,t))
            for i in range(3):
                total=int((truth[i]>0).sum())
                line=[]
                for key,g in parts.items():
                    mask=(truth[i]>0)&g[i]
                    mean=lambda x:float(x[i][mask].double().mean()) if mask.any() else 0.
                    r=dict(scan=n,tag=tag,source=i,stage=stage,part=key,n=int(mask.sum()),base=total,
                           rate=100.*float(mask.sum())/total,gain=mean(delta),global20=float(delta[i][mask].sum())/total,
                           d1=mean(diff(1.)),d5=mean(diff(5.)),ref=mean(a0.clamp_max(20)),new=mean(a1.clamp_max(20)))
                    line.append(r)
                assert sum(t['n'] for t in line[:4])==total
                assert abs(sum(t['global20'] for t in line[:4])-line[4]['gain'])<1.e-7
                out.extend(line)
    R.table(p/'events.csv',out);R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('TRACK',n,len(out),flush=True)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2)
    rows=[];parents={}
    for n in S.DEV:
        p=OUT/f'scan{n}';req=dict(code=PROG,root=ROOT,scan=n,base=PIN,reader=Y.PROG,phase=Q.P,span=W.P)
        audit(n,p,req);parents[str(n)]=sha(p/'verified.json')
        rows+=S.A.table(p/'events.csv');gc.collect();torch.cuda.empty_cache()
    fields='rate gain global20 d1 d5 ref new'.split()
    by=S.summaries(rows,['scan','tag','stage','part'],fields)
    avg=S.summaries(by,['tag','stage','part'],fields);dst=OUT/'summary'
    for key,sets in [('cells',['add','lost','same','empty']),('core',['all','weak','trusted']),('new',['weakadd','edgeadd','edge'])]:
        v=[]
        for a in avg:
            if a['stage']!='solve' or a['part'] not in sets:continue
            entries={b['stage']:b for b in avg if b['part']==a['part'] and b['tag']==a['tag']}
            v.append(dict(tag=a['tag'],part=a['part'],rate=a['rate'],read=entries['read']['global20'],solve=a['global20'],
                median=entries['median']['global20'],solve1=a['d1'],med1=entries['median']['d1']))
        S.compact(dst/'short',key,'tag part rate read solve median solve1 med1'.split(),v)
    S.record(dst,dict(version=PROG,proof=parents,metric='global capped20 contributions versus U70. Equal cameras, equal scenes. Read at an unavailable point is the common motion. Source median can switch layers.'),dict(by=by,avg=avg))
if __name__=='__main__':main()

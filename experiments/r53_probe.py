"""R53A. Two independent *directions* from the original 49-bin read.
Split source edges, predict which frozen endpoint to trust, then audit against
the other edge and fixed-ID references. Never use targets in the proposal.
"""
import sys,gc,torch
from pathlib import Path
from experiments import r33_refit as F
import r52_ms_rays as Y
from r52_ms_rays import S,R,J,k,eng,sha,read,X,B,D,load
P=sha(Path(__file__).resolve());OUT=J/'reports/53A'/P[:12]
PIN='cf4d1c348973af690c76c8ec9f5392181d306a73153b00449396ab5360040673'
T=k.T
def fetch(n,t):
    src=J/'results/MSA';d=src/f'scan{n}';v=read(d/'sealed.json',read(src/'dev-sealed.json',PIN)[str(n)])
    m=d/('move-'+t);s=d/('stereo-'+t)
    for p,x in [(m,'moves'),(s,'stereo')]:R.match(p/'verified.json',v[x][t]);R.verify(p)
    a=load(m/'motion.npz');u=load(s/'update.npz');b=load(s/'measurement.npz')
    return T(a['z']),T(b['d']),T(b['valid']).bool(),T(u['z']),b
def edges(b,name):
    return torch.stack([torch.stack([T(b[f'e{i}{j}_{name}']) for j in range(3) if i!=j]) for i in range(3)],1)
def solve(w,z,d,m):
    a=F.solve_chart(0,w,dict(z=k.arr(z)),d,m.float(),False,[])
    return z+.001*a[0]
@torch.no_grad()
def measure(n,d,req):
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);u,h,m,post,b=fetch(n,'U70');c,_,_,cp,_=fetch(n,'C')
    assert torch.equal(solve(w,u,h,m),post)
    vote=edges(b,'d');ok=edges(b,'cycle').bool()
    diff=1000.*(c-u);pred={};stats=[]
    for i in [0,1]:
        obs=torch.where(ok[i],vote[i],0.)
        trial=solve(w,u,obs,ok[i]);step=1000.*(trial-u)
        mode=(diff*step>.5*diff.square())
        chosen=torch.where(mode,c,u)
        pred['side'+str(i)]=chosen
        support=ok[1-i]
        base=vote[1-i]
        stats.append(dict(scan=n,side=i,observed=int(ok[i].sum()),test=int(support.sum()),both=int(ok.all(0).sum()),
           held_dgain=float(((abs(base)-abs(base-diff*mode))[support]).double().mean()),
           chosen=int(mode.sum())))
    both=(pred['side0']==c)&(pred['side1']==c)
    pred['agree']=torch.where(both,c,u)
    pred['fused']=torch.where(diff*((post-u)*1000.)>.5*diff.square(),c,u)
    pred['C']=c;pred['U70']=u;pred['postC']=cp;pred['postU']=post
    pred['mid']=u+.5*(c-u)
    pred['restore']=torch.where(diff*((post-u)*1000.)<0,T(w['center']),u)
    # Counterfactual scale picked by residual sign, without a true-depth query.
    for tag in ['agree','fused']:
        a=pred[tag];v=(a-u).abs().double().sum()/diff.abs().double().sum()*1000.
        pred[tag+'Match']=u+v*(c-u)
    digests={t:k.rawsha(k.arr(x)) for t,x in pred.items()}
    R.put(d/'proposals.json',digests)
    truth=T(X.profiles(n,w)[0],torch.float64);lab=Y.labels(n,w);rows=[]
    def err(z):return abs(1000*z.double()-truth)
    e=err(u);ep=err(post)
    for tag,z in pred.items():
        r=err(z);ref=ep if tag.startswith('post') else e
        for name,mask in [('whole',torch.ones_like(m)),('weak',lab['weak']),('reliable',lab['reliable']),('weak_edge',lab['weak_edge']),('weak_no_read',lab['weak']&~m)]:
            for j in range(3):
                real=mask[j]&(truth[j]>0)
                if not real.any():continue
                avg=lambda x:float(x[j][real].double().mean())
                rows.append(dict(scan=n,tag=tag,part=name,source=j,n=int(real.sum()),change=100*avg(abs(z-u)>1.e-6),
                    gain=avg(ref.clamp_max(5)-r.clamp_max(5)),hit1=100*avg((r<=1).float()-(ref<=1).float()),
                    hit5=100*avg((r<=5).float()-(ref<=5).float())))
    R.table(d/'events.csv',rows);R.table(d/'split.csv',stats)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
    print('PROBE',n,stats,flush=True)
def main():
    assert __debug__ and sys.argv[1:]==['audit']
    eng.setup();k.precise();torch.set_num_threads(2);rows=[];checks=[];proof={}
    for n in S.DEV:
        d=OUT/f'scan{n}';req=dict(program=P,pin=PIN,scan=n,reader=Y.PROG)
        measure(n,d,req);proof[str(n)]=sha(d/'verified.json');rows+=S.A.table(d/'events.csv')
        checks+=S.A.table(d/'split.csv');gc.collect();torch.cuda.empty_cache()
    fields=['change','gain','hit1','hit5'];by=S.summaries(rows,['scan','tag','part'],fields)
    avg=S.summaries(by,['tag','part'],fields)
    q=OUT/'summary'
    for key in ('weak','whole','reliable','weak_edge','weak_no_read'):
        S.compact(q/'short',key,['tag']+fields,[r for r in avg if r['part']==key])
    S.compact(q/'short','split','scan side observed test both held_dgain chosen'.split(),checks)
    S.record(q,dict(version=P,parents=proof),dict(means=avg,by=by))
if __name__=='__main__':main()

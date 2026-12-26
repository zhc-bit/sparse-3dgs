"""Post-hoc, no new fitted candidates. Explain weak-source changes after
a reliable-only intervention by replaying the fixed, four-neighbour solver.
Break changes in weights induced by z, measurement inputs on reliable
nodes, and inputs on the remaining nodes into three factors. All outcomes
restricted to weak nodes, whose motion was bit-identical before the solve.
"""
from pathlib import Path
from statistics import mean
import torch,itertools,gc,sys
from experiments import r33_refit as F
from r52_ms_rays import S,R,J,k,eng,sha,read,X,B,D,load
import r52_ms_rays as Y
PROG=sha(Path(__file__).resolve());OUT=J/'reports/MSB'/('transfer-'+PROG[:12])
ARMS=['Gate','Mix','Anchor']
def get(n,t):
    src=J/'results'/('MSA' if t=='U70' else 'MSB');d=src/f'scan{n}'
    v=read(d/'sealed.json',read(src/'dev-sealed.json')[str(n)])
    m=d/('move-'+t);s=d/('stereo-'+t)
    for p,x in [(m,'moves'),(s,'stereo')]:R.match(p/'verified.json',v[x][t]);R.verify(p)
    a=load(m/'motion.npz')
    u=load(s/'update.npz');b=load(s/'measurement.npz')
    return tuple(k.T(z) for z in [a['z'],b['d'],b['valid'],u['z']])
@torch.no_grad()
def measure(n,d,req):
    if (d/'verified.json').is_file():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);labels=Y.labels(n,w);r=labels['reliable'];weak=labels['weak']
    truth=k.T(X.profiles(n,w)[0],torch.float64);valid=weak&(truth>0)
    base=get(n,'U70');rows=[];checks=[];count=[]
    def solve(z,h,m):
        tr=[]
        v=F.solve_chart(0,w,dict(z=k.arr(z)),h,m.float(),False,tr)
        # Absolute starting depth of every weak node is identical, for all interventions.
        return z+.001*v[0]
    def drift(a,b):return (a-b).double().abs()*1000
    def err(a):return (a.double()*1000.-truth).abs()
    def match(a,b,t,tag):
        x=drift(a,b)
        checks.append(dict(scan=n,tag=tag,arm=t,max_mm=float(x.max()),count=int((x>0).sum()),above1um=int((x>.001).sum())))
        assert not (x>.001).any(),checks[-1]
    baseline=solve(*base[:3]);match(baseline,base[3],'U70','replay')
    for t in ARMS:
        c=get(n,t)
        assert torch.equal(base[0][~r],c[0][~r])
        out={0:baseline}
        # bit 0: graph edge weights. bit 1: reliable observations. bit 2: observations off R.
        for e in range(1,8):
            z=c[0] if e&1 else base[0]
            mask=(r if e&2 else torch.zeros_like(r))|(~r if e&4 else torch.zeros_like(r))
            h,m=[torch.where(mask,c[j],base[j]) for j in [1,2]]
            out[e]=solve(z,h,m)
        match(out[7],c[3],t,'replay')
        src0=base[3];src1=c[3]
        changed=drift(src1,src0)>.001
        different=(base[2]!=c[2])|((base[1]!=c[1])&((base[2]>0)|(c[2]>0)))
        # Split observed errors among changed vs unchanged local observations.
        count_if=lambda x:int((x&weak).sum())
        rec=dict(scan=n,tag=t,n=count_if(weak),changed=count_if(changed),different=count_if(different),both=count_if(changed&different),
            changed_unchanged_measure=count_if(changed&~different),over01=count_if(drift(src1,src0)>.1),over1=count_if(drift(src1,src0)>1.),
            n_ref=int(valid.sum()),changed_ref=int((changed&valid).sum()))
        for q in [1,5]:
            pos=valid&(err(src1)<=q)&(err(src0)>q);neg=valid&(err(src0)<=q)&(err(src1)>q)
            for lab,ii in [('gain',pos),('loss',neg)]:
                rec[lab+str(q)]=int(ii.sum())
                rec[lab+'Changed'+str(q)]=int((ii&changed).sum())
        count.append(rec)
        for j in range(3):
            test=valid[j];allw=weak[j]
            for name in ['shift','clipped','loss1','loss5']:
                def metric(z):
                    if name=='shift':return float(drift(z[j],baseline[j])[allw].mean())
                    val=err(z)[j][test]
                    if name=='clipped':return float(val.clamp_max(5).mean())
                    return 100*float((val>int(name[-1])).double().mean())
                cost={e:metric(x) for e,x in out.items()}
                total=cost[7]-cost[0]
                order=[]
                for perm in itertools.permutations([1,2,4]):
                    bits=0;values={}
                    for bit in perm:
                        values[bit]=cost[bits|bit]-cost[bits];bits|=bit
                    order.append(values)
                g,u,v=[mean(r[b] for r in order) for b in [1,2,4]]
                assert abs(g+u+v-total)<1.e-9
                rows.append(dict(scan=n,index=j,tag=t,key=name,delta=total,edges=g,onR=u,offR=v,**{'v'+str(e):x for e,x in cost.items()}))
        print('TRANSFER',n,t,rec['changed'],rec['changed_unchanged_measure'],rec['gain1'],rec['loss1'],rec['gain5'],rec['loss5'],flush=True)
    for tag,x in [('factor',rows),('events',count),('replay',checks)]:R.table(d/(tag+'.csv'),x)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
def report(proofs):
    fields=['edges','onR','offR','delta']
    a=[];events=[];checks=[]
    for n,h in proofs.items():
        d=OUT/f'scan{n}'
        R.match(d/'verified.json',h);R.verify(d)
        a+=S.A.table(d/'factor.csv')
        events+=S.A.table(d/'events.csv')
        checks+=S.A.table(d/'replay.csv')
    by=S.summaries(a,['scan','tag','key'],fields)
    avg=S.summaries(by,['tag','key'],fields);totals=[]
    for tag in ARMS:
        data=[r for r in events if r['tag']==tag]
        sums={k:sum(int(x[k]) for x in data) for k in list(data[0])[2:]}
        totals.append(dict(tag=tag,**sums))
    assert all(x['n']==3652054 for x in totals)
    assert totals[0]['changed']==320070
    p=OUT/'summary';short=p/'short'
    S.compact(short,'events','tag n changed different both changed_unchanged_measure over01 over1 n_ref changed_ref'.split(),totals)
    S.compact(short,'errors','tag gain1 loss1 gain5 loss5 gainChanged1 lossChanged1 gainChanged5 lossChanged5'.split(),totals)
    S.compact(short,'factor','tag key delta edges onR offR'.split(),avg,9)
    S.compact(short,'replay','scan arm max_mm count above1um'.split(),checks)
    S.record(p,dict(program=PROG,proofs=proofs,description='Posthoc solver attribution on weak nodes. 8 combinations of edge weights and on/off-R cycle inputs. Equal cameras then equal scenes. Shift and clipped error in mm. Loss rates in percentage points. Exact Shapley over 6 orders. No rerendering of intermediate hybrids.'),
          dict(by=by,means=avg,totals=totals))
def main():
    assert sys.argv[1:]==['trace'] and __debug__
    eng.setup();k.precise();torch.set_num_threads(2)
    proofs={}
    for n in S.DEV:
        d=OUT/f'scan{n}';req=dict(version=PROG,scan=n,parents=[sha(J/f'results/{q}/dev-sealed.json') for q in ('MSA','MSB')],solver=sha(Path(F.__file__)),reader=Y.PROG)
        measure(n,d,req);proofs[str(n)]=sha(d/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    report(proofs)
if __name__=='__main__':main()

"""58A after scoring. Which term changes the positions of unmeasured rays?
Solve linear systems in double precision. Allocate a finite change in clipped
absolute error by a secant, without fitting or changing any sealed prediction."""
import sys,gc,torch
from pathlib import Path
import r58_exchange as E
import r55_influence as L
from r52_ms_rays import S,X,eng
from r53_build import A,B,J,R,k,T,sha,read,parent,load,PIN
P=sha(Path(__file__).resolve());OUT=J/'reports/58Terms'/P[:12]
LOCK='be09f95af0c30c4baa9eaf9e2f587d5b4afc0105cca8f28eaf3769b156a0aed0'
def scan(n,p,req):
    if (p/'verified.json').exists():R.verify(p,req);return
    trip,w,h=B.inputs(n);src,u,c,v=parent(n,w,h)
    R.put(p/'request.json',req)
    b=load(src/'stereo-U70/measurement.npz')
    obs,detail,controls=E.collect(n,trip,w,u,v,b)
    obs['Fine']=controls['Fine']
    states,_=E.refine(n,w,u,b,obs);z=T(u['z']);orig=T(b['valid']).bool()
    for t in obs:
        root,digest=('R54C',E.FINE) if t=='Fine' else ('R58A',LOCK)
        r=J/'results'/root;s=r/f'scan{n}';f=t+'-state.npz'
        h=read(s/'sealed.json',read(r/'dev-sealed.json',digest)[str(n)])
        assert B.sig(load(R.match(s/f,h['tables'][f])))==B.sig(states[t][0])
    edge=L.stencil(w,z)
    m=obs['Fine']['cycle_valid'];d=obs['Fine']['cycle'].double()
    fine,ef,st=L.solve(edge,m,(m*d)[None]);fine=fine[0]
    gt=T(X.profiles(n,w)[0],torch.float64);valid=gt>0.
    err=lambda a:(a+1000.*z.double()-gt).abs().clamp_max(20.)
    rows=[];test=[]
    for t in E.TAGS:
        a=obs[t]['cycle_valid'];r=obs[t]['cycle'].double()
        common=a&m;added=a&~m;lost=m&~a
        assert torch.equal(d[orig],r[orig]) and not (orig&~a).any()
        forces=torch.stack([a*r,added*(r-fine),lost*(fine-d),common*(r-d)])
        x,res,steps=L.solve(edge,a,forces);y=x[0]
        delta=y-fine;parts=x[1:]
        defect=float(abs(parts.sum(0)-delta).max());assert defect<1.e-5,defect
        assert float(y.abs().max())<12.0001
        change=err(fine)-err(y)
        ratio=torch.where(delta.abs()>1.e-10,change/delta,0.)
        attr=parts*ratio
        assert float((attr.sum(0)-change).abs().max())<1.1e-5
        actual=T(states[t][0]['z']).double()*1000.-z.double()*1000.
        old=T(states['Fine'][0]['z']).double()*1000.-z.double()*1000.
        test.append(dict(scan=n,tag=t,err=max(res,ef),steps=max(steps,st),defect=defect,
                         impl=float((actual-old-delta).abs().mean())))
        for key,reg in dict(all=valid,absent=~a&~m,novel=added,drop=lost,read=common&~orig,old=orig).items():
            select=reg&valid
            def avg(q):return float(q[select].sum()/valid.sum())
            rows.append(dict(scan=n,tag=t,part=key,share=avg(valid.double()),observed=avg(err(old)-err(actual)),
                exact=avg(change),add=avg(attr[0]),loss=avg(attr[1]),revised=avg(attr[2]),shift=avg(delta.abs())))
        print('ATTR',n,t,rows[-5],test[-1],flush=True)
    R.table(p/'checks.csv',test);R.table(p/'terms.csv',rows);R.seal(p,req,B.allfiles(p));R.verify(p,req)
@torch.no_grad()
def main():
    assert __debug__ and sys.argv[1] in ('0','1','collect')
    eng.setup();k.precise();torch.set_num_threads(2)
    assert read(J/'results/R58A/dev.json')['program']==E.P
    rows=[];tests=[];locks={}
    for idx,n in enumerate(S.DEV):
        p=OUT/f'scan{n}';req=dict(scan=n,code=P,source=E.P,solver=L.P,input=LOCK,fine=E.FINE,base=PIN)
        if sys.argv[1]!='collect':
            if idx%2==int(sys.argv[1]):scan(n,p,req);gc.collect();torch.cuda.empty_cache()
        else:
            R.verify(p,req);locks[str(n)]=sha(p/'verified.json')
            rows+=S.A.table(p/'terms.csv');tests+=S.A.table(p/'checks.csv')
    if sys.argv[1]=='collect':
        avg=S.summaries(rows,['tag','part'],[a for a in rows[0] if a not in ('scan','tag','part')])
        d=OUT/'summary'
        S.compact(d/'short','terms','tag part observed exact add loss revised shift'.split(),avg,7)
        S.compact(d/'short','check',list(tests[0]),tests,10)
        S.record(d,dict(code=P,locks=locks,note='Postseal scalar attribution of S, equal scenes. Not CD and not a new fit.'),
                 dict(rows=rows,checks=tests,avg=avg))
if __name__=='__main__':main()

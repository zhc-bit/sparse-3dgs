"""45C7 independent pre-locked read. Oracle here is a bound, not a predicted update."""
from . import r45_peakselect as S,r45_withdrawread as V
from .r45_withdrawread import table,subset,W,H,U,R,rec,meta,np,time,Path,argparse
FRESH='68a2293062bf3fc2963b3fce47110821f615ce311dd7bfdd222a56d55ffe6538'
def recover(p,a,k):
    i=p['task'];s=p['side'];j=p['grid'];step=p['delta'];N=len(a)
    assert np.all((p['corr']>=.5)&(p['texture']>=.02)&(abs(j-48)>=2))
    np.testing.assert_allclose(step,np.clip(.25*p['axis']*(j-48)*.0005,-.006,.006),atol=1.e-10,rtol=0.)
    raw=p['corr']-p['old'];base=raw.copy()
    if k=='Center':base=raw+.04*p['C_Dec']
    elif k=='Frozen':base=raw+.04*(p['C_Dec']+p['S_Frozen'])
    elif k!='RGB':
        m='Dec' if k=='Reproject' else k
        base=raw+.04*(p['C_'+m]+p['S_'+m])
    np.testing.assert_allclose(base,p[k],rtol=0,atol=1.e-13)
    # Separate row-wise verification of ties, threshold, and no-peak behavior.
    best={}
    for index,(v,t,b,r) in enumerate(zip(base,i,s,j)):
        item=(-v,abs(r-48),b,r,index)
        if t not in best or item<best[t]:best[t]=item
    keep=np.array([(best[m][-1] if m in best and -best[m][0]>=.04 else -1) for m in range(N)])
    np.testing.assert_allclose(H.vector(a,k),np.where(keep<0,0.,step[keep]),atol=1.e-12,rtol=0)
    return keep
def check(n,name,d,v):
    raw=table(d,'proposals',v);det=table(d,'details',v)
    a=subset(raw,n,name);b=subset(det,n,name);tag=f'{n}-{name}.npz'
    with np.load(rec.match(d/tag,v['files'][tag]),allow_pickle=False) as f:p=dict(f)
    i=p['task'];x=H.vector(a,'cls').astype(int)
    assert np.array_equal(x[i],p['cls']) and np.array_equal(np.bincount(i,minlength=len(a)),H.vector(b,'peaks'))
    for k in S.CTRL:
        idx=recover(p,a,k)
        assert np.array_equal(idx,H.vector(b,k+'_row'))
    main=H.vector(a,'Reproject')!=0
    assert np.array_equal(main,H.vector(a,'SameSites')!=0)
    assert np.array_equal(np.bincount(x[main],minlength=4),np.bincount(x[H.vector(a,'ByCount')!=0],minlength=4))
    return a,b,p
def parts(x):
    return [('single',x==0),('multi',x==1),('conflict',x==2),('stable',x==3),('weak',x<2)]
def diagnose(n,name,a,b,p,truth):
    i=p['task'];step=p['delta'];N=len(a)
    z=H.vector(truth,'center');t=H.vector(truth,'depth');good=t>.1
    e0=abs(z-t)*1000.;oracle=e0.copy()
    np.minimum.at(oracle,i,abs(z[i]+step-t[i])*1e3)
    orig=abs(z[i]+4*step-t[i])*1e3
    upper=e0.copy();np.minimum.at(upper,i,orig)
    # Oracle only over permitted actions. Central K is always admissible.
    q=H.vector(a,'Reproject');moved=q!=0.
    e1=abs(z+q-t)*1e3;assert (e1>=oracle-1.e-8).all()
    pt=H.vector(b,'peaks')>0;x=H.vector(a,'cls').astype(int)
    rows=[];audit=[]
    for label,band in [('all',good),('0to1',e0<=1.),('1to5',(e0>1.)&(e0<=5.)),
                     ('5to11',(e0>5.)&(e0<=11.)),('11to20',(e0>11.)&(e0<=20.)),('over20',e0>20.)]:
        for group,mask in parts(x):
            g=good&band&mask
            cnt=lambda c:int((c&g).sum())
            r=dict(scan=n,model=name,group=group,band=label,valid=int(g.sum()),available=cnt(pt),selected=cnt(moved),
                base5=cnt(e0<=5),hit5=cnt(e1<=5),ideal5=cnt(oracle<=5),far5=cnt(upper<=5),
                no5=cnt((oracle>5)&(e0<=11)),up5=cnt((e1<=5)&(e0>5)),down5=cnt((e1>5)&(e0<=5)),
                win20=cnt((e1<=20)&(e0>20)),loss20=cnt((e1>20)&(e0<=20)),
                accurate=cnt(e1<e0),inferior=cnt(e1>e0),gain=float((e0-e1)[g].sum()),upper=float((e0-oracle)[g].sum()))
            for key in ('RGB','ByCount','Frozen','Center','SameSites'):
                delta=H.vector(a,key);other=abs(z+delta-t)*1000.
                r[key+'_different']=cnt(q!=delta)
                r[key+'_better']=cnt(e1<other);r[key+'_worse']=cnt(e1>other)
                r[key+'_extra']=float((other-e1)[g].sum())
            rows.append(r)
    for j in range(N):
        m=int(b[j]['Reproject_row'].split('.')[0]);assert (m>=0)==moved[j]
        assert m<0 or int(i[m])==j
        audit.append(dict(scan=n,model=name,task=j,cls=int(x[j]),valid=int(good[j]),peaks=int(float(b[j]['peaks'])),
              K=float(e0[j]) if good[j] else '',trial=float(e1[j]) if good[j] else '',oracle=float(oracle[j]) if good[j] else '',
              chosen=int(moved[j]),shift=float(p['S_motion'][m]) if moved[j] else '',near=float(p['S_near'][m]) if moved[j] else ''))
    return rows,audit
def run(t,h):
    start=time.monotonic();d=S.I.home(t,'peaks');rec.match(d/'verified.json',h);v=rec.verify(d)
    assert v['n']==3981 and v['request']['foot']==S.FOOT
    for key,pin in v['request']['code'].items():rec.match(Path(__file__).parent/key,pin)
    methods=v['columns'];assert methods==['K',*S.CTRL,'ByCount','SameSites']
    all0={(n,k):check(n,k,d,v) for n in rec.DEV for k in W.SAMPLES}
    meas={'Original':U.ref(),'Repeat':V.baseline(FRESH)[2]}
    cases=[];stats=[];checks=[];metrics=[]
    for (n,k),(a,b,p) in all0.items():
        y=subset(meas[k],n)
        z=V.independently(n,k,a,y);sc=U.score(n,k,methods,a,b,y);V.validate(z,sc)
        metrics+=sc;checks+=z;r,q=diagnose(n,k,a,b,p,y);stats+=r;cases+=q
    final=V.reduce(checks)
    assert len(cases)==3981 and len(checks)==8*len(methods)*5 and len(stats)==8*5*6
    for row in final:V.show(row)
    for name in W.SAMPLES:
        g=[r for r in stats if r['model']==name and r['band']=='all' and r['group']=='weak']
        print('PEAK_LIMIT',name,*(sum(x[key] for x in g) for key in ('available','base5','hit5','ideal5','far5','Frozen_different','SameSites_different')))
    out=S.I.home(t,'scored');req=dict(tag=t,proposal=h,original=U.PIN,repeat=FRESH,**meta(__file__,S.__file__,V.__file__,U.__file__))
    rec.put(out/'request.json',req);files=[out/'request.json']
    for label,data in [('metrics',metrics),('verified-sums',checks),('cases',cases),('diagnostic',stats),('summary',final)]:
        q=out/(label+'.csv');rec.table(q,data);files.append(q)
    rec.seal(out,req,files,n=len(cases),scores=len(checks),seconds=time.monotonic()-start)
    rec.verify(out,req)
    print('C7_VERIFIED',rec.sha(out/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--proposal',required=True)
    a=p.parse_args();run(a.tag,a.proposal)

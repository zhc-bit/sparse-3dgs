"""Evaluate the C6 bridge against unchanged axial-depth measurements, with paired location decisions kept explicit."""
from . import r45_withdrawread as V,r45_bridge as B
from .r45_withdrawread import subset,U,table,H,R,rec,argparse,time,Path,np,meta,W
def run(t,h,f):
    st=time.monotonic()
    saved=B.home(t,'bridge');rec.match(saved/'verified.json',h)
    root=rec.verify(saved)
    for key,value in root['request']['code'].items():rec.match(Path(__file__).parent/key,value)
    raw=table(saved,'proposals',root);exp=table(saved,'details',root)
    assert len(raw)==len(exp)==root['n']==3981
    real=B.read(t,root['request']['observed'])
    old=H.root('joint1');rec.match(old/'verified.json','e065fb286a0f5477547e298efddd7047c030347cd6d2da9e5466db4a17edeecc')
    repl,_,fresh,_,_=V.baseline(f)
    frozen={'Original':table(old,'proposals'),'Repeat':repl};meas={'Original':U.ref(),'Repeat':fresh}
    methods=root['columns'];scores=[];checks=[];case=[];coverage=[]
    for n in rec.DEV:
        for name in W.SAMPLES:
            a=subset(raw,n,name);b=subset(exp,n,name);truth=subset(meas[name],n)
            g=subset(real,n,name);c=subset(frozen[name],n,'Dec')
            assert len(c)==len(a)==len(truth)==len(b)==len(g)
            np.testing.assert_allclose(H.vector(a,'LowDec'),H.vector(c,'LowSelf'),rtol=0.,atol=1.e-9)
            np.testing.assert_allclose(H.vector(b,'decQ'),H.vector(c,'MarLocalQ'),rtol=0.,atol=1.e-9)
            ref=U.score(n,name,methods,a,b,truth)
            z=V.independently(n,name,a,truth);V.validate(z,ref);checks+=z;scores+=ref
            for j,(y,p,q,s) in enumerate(zip(truth,a,b,g)):
                assert int(p['task'])==j and int(s['task'])==j
                z0=float(y['center']);d=float(y['depth']);e0=abs(z0-d)*1e3
                valid=d>.1
                close=float(s['valid'])>0;fuse=float(p['Joint'])!=0.
                assert (not fuse or close) and fuse==(float(q['accepted'])>0)
                new=abs(z0+float(p['Joint'])-d)*1e3
                realerr=abs(float(s['stereo'])-d)*1e3
                case.append(dict(scan=n,model=name,task=j,cls=int(y['cls']),measured=int(valid),
                    supported=int(close),joint=int(fuse),K=e0 if valid else '',moved=new if valid else '',
                    stereo=realerr if valid and close else '',dual=int(float(s['dual'])),
                    base_wrong=int(valid and e0>5.),change=int(valid)*((new<=5.)-(e0<=5.)),
                    corrected=int(valid and new<=5.<e0),damaged=int(valid and e0<=5.<new)))
            for label,subset0 in [('all',lambda r:True),('supported',lambda r:r['supported']),('joint',lambda r:r['joint'])]:
                w=[r for r in case if r['scan']==n and r['model']==name and r['cls']<2 and subset0(r)]
                z=[r for r in w if r['measured']]
                coverage.append(dict(scan=n,model=name,group=label,N=len(w),valid=len(z),
                     miss5=sum(r['base_wrong'] for r in z),repairable=sum(5.<r['K']<=11. for r in z),
                     match5=sum(r['stereo']!='' and r['stereo']<=5 for r in z),
                     gain=sum(r['change'] for r in z)))
    final=V.reduce(checks);assert len(final)==2*len(methods)
    for name in W.SAMPLES:
        g=[r for r in coverage if r['model']==name and r['group']=='supported']
        print('REACH',name,*(sum(r[key] for r in g) for key in ('N','valid','miss5','repairable','match5')))
        for row in final:
            if row['model']==name and row['key'] in ('K','Stereo','Double','LowDec','Joint','SourceSame','DecSame','ByMAD','Shift','Plane'):V.show(row)
    d=B.home(t,'bridge-eval');req=dict(tag=t,proposal=h,old=U.PIN,repeat=f,**meta(__file__,B.__file__,V.__file__,U.__file__))
    rec.put(d/'request.json',req);files=[d/'request.json']
    for lab,rows in [('metrics',scores),('verified-sums',checks),('cases',case),('coverage',coverage),('summary',final)]:
        v=d/(lab+'.csv');rec.table(v,rows);files.append(v)
    rec.seal(d,req,files,n=len(case),scores=len(checks),seconds=time.monotonic()-st)
    rec.verify(d,req);print('BRIDGE_VERIFIED',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True)
    p.add_argument('--proposal',required=True);p.add_argument('--replicate',required=True)
    a=p.parse_args();run(a.tag,a.proposal,a.replicate)

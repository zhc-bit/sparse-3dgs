"""45B2. Referee readout for frozen RGB/feature proposals. No fitting here."""
from . import r45_weakgate as G,r45_peakread as D
from .r45_weakgate import W,rec,argparse,np,meta,GRID
import csv,time
def score(n,name,key,include,z0,depth,axis,candidate):
    valid=(depth>.1)&include
    err0=abs(z0-depth)*1000.
    err=abs(z0+axis*GRID[candidate]-depth)*1000.
    act=candidate!=48
    better=valid&(err<err0)
    worse=valid&(err>err0)
    row=dict(scan=n,group=name,key=key,total=int(include.sum()),valid=int(valid.sum()),action=int((include&act).sum()),
        scored=int((valid&act).sum()),better=int(better.sum()),worse=int(worse.sum()),delta=float(np.sum(err0[valid]-err[valid])),
        absolute=float(err[valid].sum()),baseline=float(err0[valid].sum()))
    for d in (1,5,10):
        orig=err0<=d;yes=err<=d
        vals=dict(hit=(yes&valid),base=(orig&valid),win=(~orig&yes&valid),loss=(orig&~yes&valid))
        row.update({k+str(d):int(x.sum()) for k,x in vals.items()})
        assert row['hit'+str(d)]-row['base'+str(d)]==row['win'+str(d)]-row['loss'+str(d)]
    return row
def run(tag,pin):
    t0=time.monotonic();p=G.home(tag);rec.match(p/'verified.json',pin)
    lock=rec.verify(p)['request'];assert lock['source']==G.LOCK
    a=list(csv.DictReader(open(p/'estimates.csv')));assert len(a)==2323
    keys=list(a[0])[3:];assert keys[:3]==['K','RgbForceB','RgbForceU']
    ref={};raw=[];results=[]
    for n in rec.DEV:
        r=G.get(n);L=r['label'];k,e=W.R.src.camera(n,W.SOURCES)
        d,ref[str(n)]=D.Q.referee(n,25)
        z,y=D.lookup(d,k[1],e[1],r['x'])
        subset=[x for x in a if int(x['scan'])==n];assert len(z)==len(subset)
        axis=r['ray']@e[1,:3,:3][2];assert (axis>.65).all()
        for i,u in enumerate(subset):
            assert int(u['task'])==i and int(u['cls'])==L[i]
            raw.append(dict(scan=n,task=i,cls=int(L[i]),depth=float(y[i]),center=float(z[i]),axis=float(axis[i])))
        for key in keys:
            idx=np.array([int(v[key]) for v in subset]);assert idx.min()>=0 and idx.max()<97
            for label,inc in [(v,L==j) for j,v in enumerate(W.NAMES)]+[('weak',L<2)]:
                results.append(score(n,label,key,inc,z,y,axis,idx))
    dest=rec.checked(rec.base(45)/'results'/'45B-weakread'/tag)
    req=dict(tag=tag,predictions=pin,source=G.LOCK,referee=ref,**meta(__file__,G.__file__,W.__file__,D.__file__,D.Q.__file__))
    rec.put(dest/'request.json',req)
    rec.table(dest/'scores.csv',results);rec.table(dest/'sampled.csv',raw)
    rec.seal(dest,req,[dest/x for x in ('request.json','scores.csv','sampled.csv')],seconds=time.monotonic()-t0)
    rec.verify(dest,req)
    for key in keys:
        g=[x for x in results if x['group']=='weak' and x['key']==key]
        tot=lambda k:sum(x[k] for x in g)
        print('WEAK_READ',key,*[tot(k) for k in ['valid','action','scored','better','worse','hit1','hit5','win5','loss5']],
            round(tot('delta')/max(1,tot('valid')),6),flush=True)
    print('WEAK_DIAG',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--tag',required=True);ap.add_argument('--pin',required=True)
    a=ap.parse_args();run(a.tag,a.pin)

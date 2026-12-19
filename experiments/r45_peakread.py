"""Use referee depths for diagnosis AFTER the 56 peaks have been locked."""
from . import r45_peakfit as A,r32_restore as Q
from .r45_peakfit import M,P,R,rec,SOURCES,path,meta,np,cv2,argparse
import time,csv
def lookup(d,k,e,x):
    uv,z=P.project(x,k,e);p,q=np.rint(uv).astype('i8').T
    assert p.min()>=0 and p.max()<1600 and q.min()>=0 and q.max()<1200
    y=d[q,p].astype('f8')*.001
    return z,y
def score(n,j,x,d,ks,es,k,e,images,mode):
    pt=x[40];ray=pt-P.center(e[1]);ray/=np.linalg.norm(ray)
    p=x+M.DEPTHS[:,None,None]*ray
    s,t=A.profile(p,k,e,images)
    cols={};keep=np.ones(81,bool);samples=[]
    for i in (0,1,2):
        z,y=lookup(d[i],ks[i],es[i],x)
        good=(y>.1)&(abs(z-y)<=.005)
        keep&=good
        cols[f'view{SOURCES[i]}']=int(good.sum())
        cols[f'err{SOURCES[i]}']=float(abs(z[40]-y[40])*1000.) if y[40]>.1 else -1.
        uv,_=P.project(x,k[i],e[i]);samples.append(M.samples(images[i],uv[None]))
    a,b=M.score(samples[0],samples[1]);u,v=M.score(samples[2],samples[1])
    mid=min(float(a[0]),float(u[0]));texture=min(float(b[0]),float(v[0]))
    gap=float(s[0]-s[1:].max());admit=int(s[0]>=.8 and t[0]>=.02 and gap>=.04)
    check=int(mid>=.8 and texture>=.02);err=cols['err25']
    return dict(scan=n,task=j,mode=mode,both=int(keep.sum()),centre=int(keep[40]),visible=int(keep[40] and keep.sum()>=65),
        ncc=float(s[0]),gap=gap,texture=float(t[0]),best=int(s.argmax()),read=admit,centreNCC=mid,centreCheck=check,
        valid=int(err>=0),correct1=int(0<=err<=1),correct5=int(0<=err<=5),**cols)
def run(tag,seal):
    p=A.dest(tag);rec.match(p/'verified.json',seal);old=rec.verify(p)
    assert old['request']['stamps']==A.PINS
    rows=list(csv.DictReader(open(p/'frozen.csv')));assert len(rows)==56
    wt=time.monotonic();records=[];blind=[];summaries=[];sources={}
    for n in rec.DEV:
        pts,k,e,pics=A.load(n);ks,es=R.src.camera(n,SOURCES)
        np.testing.assert_allclose(es,e,atol=2.e-6,rtol=0.)
        raw=[Q.referee(n,c) for c in SOURCES];d=[q[0] for q in raw];sources[str(n)]=[q[1] for q in raw]
        before=list(csv.DictReader(open(path(n,'blind1','45A-masking')/'checks.csv')))
        for j,pt in enumerate(pts):
            fit,=[w for w in rows if int(w['scan'])==n and int(w['task'])==j]
            plane,ray=A.make(pt,e[1]);z,y=lookup(d[1],ks[1],es[1],plane)
            valid=(y>.1)&(abs(y-np.where(y[40]>.1,y[40],z[40]))<.05)
            shifted=plane+ray*((y[40]-z[40])/(ray@es[1,:3,:3][2])) if y[40]>.1 else plane
            origin=P.center(es[1])
            conf=origin+(plane-origin)*np.where(valid,y/z,1.)[:,None]
            peak=plane+ray*A.GRID[int(fit['index'])]
            for mode,x in [('K',plane),('centre',shifted),('depth',conf),('peak',peak)]:
                r=score(n,j,x,d,ks,es,k,e,pics,mode)
                r['depthSupport']=int(valid.sum())
                if mode=='K':
                    previous,=[w for w in before if w['method']=='true' and int(w['task'])==j]
                    assert abs(float(previous['ncc'])-r['ncc'])<.002 and int(previous['read'])==r['read']
                r['accepted']=int(fit['accepted']) if mode=='peak' else r['read']
                r['checked']=r['accepted']*r['centreCheck']
                records.append(r)
        for mode in ('K','centre','depth','peak'):
            g=[r for r in records if r['mode']==mode and r['scan']==n]
            avg=lambda key:float(np.mean([r[key] for r in g]))
            cnt=lambda key:sum(r[key] for r in g)
            out=dict(scan=n,mode=mode,total=len(g),valid=cnt('valid'),within1=cnt('correct1'),within5=cnt('correct5'),visible=cnt('visible'),
                ncc=avg('ncc'),texture=sum(r['texture']>=.02 for r in g),high=sum(r['ncc']>=.8 for r in g),read=cnt('read'),
                accepted=cnt('accepted'),passed=cnt('checked'),falseAccepted=sum(r['accepted'] and r['valid'] and not r['correct5'] for r in g),
                falsePassed=sum(r['checked'] and r['valid'] and not r['correct5'] for r in g))
            print('DIAGNOSTIC45',*out.values(),flush=True);summaries.append(out)
    dest=rec.checked(rec.base(45)/'results'/'45A-peakread'/tag)
    req=dict(tag=tag,seal=seal,depth=sources,**meta(__file__,M.__file__,A.__file__,Q.__file__,R.src.__file__))
    rec.put(dest/'request.json',req);rec.table(dest/'observations.csv',records);rec.table(dest/'summary.csv',summaries)
    rec.seal(dest,req,[dest/x for x in ('request.json','observations.csv','summary.csv')],seconds=time.monotonic()-wt)
    rec.verify(dest,req);print('DIAG_READY',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--seal',required=True)
    a=p.parse_args();cv2.setNumThreads(1);run(a.tag,a.seal)

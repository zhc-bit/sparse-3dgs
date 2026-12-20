"""44F10. Produce fixed 24 slots per scene without any side image or score."""
from . import r44_openfield as I
from .r44_openfield import rec,L,rk,R,T,D,np,gc,DEV,Path,cKDTree,argparse,GROUPS
import csv
def rows(p):
    with rec.checked(p).open() as f:return list(csv.DictReader(f))
def floorcell(x,w):
    return np.floor(x/w).astype('i8')
def unique(x,index,w):
    _,j=np.unique(floorcell(x[index],w),axis=0,return_index=True)
    return index[j]
def paired(p,ix):
    rays=p['ray'][ix];blocks=p['side'][ix,0]
    return (len(np.unique(rays)),sum(len(np.unique(v[v>=0])) for v in blocks.T))
def rank(p,domain):
    x=p['x'].astype('f8');prior=p['legacy']
    assert prior.shape==(24,3) and np.min(cKDTree(prior).query(prior,k=2)[0][:,1])>=.03
    assert domain in GROUPS
    if domain=='Legacy':return prior.copy(),0
    subset={'Coarse':p['coarse'],'Dense':p['mm']<=128}.get(domain,np.ones(len(x),bool))
    ix=np.flatnonzero(subset)
    if len(ix)==0:return prior.copy(),0
    j=unique(x,ix,.002);coarse=unique(x,j,.004)
    tree=cKDTree(x[j]);pool=x[coarse]
    credit=[]
    for st in range(0,len(pool),400):
        for cell in tree.query_ball_point(pool[st:st+400],.014,workers=2):
            ids=j[np.asarray(cell,'i8')]
            nearby=ids[p['near'][ids]]
            a=(*paired(p,ids),len(ids))
            credit.append((*paired(p,nearby),*a) if domain=='Nearby' else a)
    order=sorted(range(len(pool)),key=lambda i:(*[-a for a in credit[i]],i))
    chosen=[]
    def nonoverlap(x,c):
        return len(c)==0 or (np.linalg.norm(np.array(c)-x,axis=1)>=.030).all()
    for i in order:
        if nonoverlap(pool[i],chosen):chosen.append(pool[i])
        if len(chosen)==24:break
    while True:
        cand=chosen.copy()
        for c in prior:
            if len(cand)==24:break
            if nonoverlap(c,cand):cand.append(c)
        if len(cand)==24:break
        chosen.pop()
    xyz=np.stack(cand);assert np.min(cKDTree(xyz).query(xyz,k=2)[0][:,1])>=.03
    return xyz,len(chosen)
def measure(n,p,domain,centres,chosen):
    xyz=p['x'].astype('f8')
    ix=unique(xyz,np.arange(len(xyz)),.002)
    grid=cKDTree(xyz[ix]);dist=cKDTree(p['legacy']).query(centres)[0]*1000.
    logs=[];found=[]
    for i,(centre,j) in enumerate(zip(centres,grid.query_ball_point(centres,.014,workers=2))):
        sub=ix[np.asarray(j,'i8')];found.append(sub);a,b=paired(p,sub)
        common=sub[p['both'][sub]];c,d=paired(p,common)
        u,v=paired(p,sub[p['near'][sub]])
        logs.append(dict(scan=n,policy=domain,task=i,x=centre[0],y=centre[1],z=centre[2],
           proposed=int(i<chosen),mm=dist[i],outside=int(dist[i]>=30.),rays=a,blocks=b,qualified=int(min(a,b)>=4),
           commonRays=c,commonBlocks=d,both=int(min(c,d)>=4),nearRays=u,nearBlocks=v,near=int(min(u,v)>=4),
           fresh=int(min(a,b)>=4 and dist[i]>=30.),freshBoth=int(min(c,d)>=4 and dist[i]>=30.),
           freshNear=int(min(u,v)>=4 and dist[i]>=30.)))
    total=np.concatenate(found);assert len(total)==len(np.unique(total))
    a,b=paired(p,total);c,d=paired(p,total[p['near'][total]])
    info=dict(scan=n,policy=domain,unionRays=a,unionBlocks=b,nearUnique=c,nearSide=d)
    for key in ('proposed','qualified','both','near','fresh','freshNear','freshBoth','outside'):
        info[key]=sum(r[key] for r in logs)
    return logs,info
def tests():
    old=np.stack([np.arange(24)*.04,np.zeros(24),np.ones(24)],1)
    x=np.empty((0,3));ix=np.array([],int)
    p=dict(x=x,legacy=old,near=ix>0,both=ix>0,mm=ix,ray=ix,side=np.empty((0,2,2),'i4'),coarse=ix>0)
    for domain in GROUPS:
        y,m=rank(p,domain)
        assert m==0 and np.array_equal(y,old) and measure(0,p,domain,y,m)[-1]['qualified']==0
    n=8;d=np.arange(n)
    a=np.stack([np.zeros(n),np.ones(n),1.+d*.0025],1)
    z=np.concatenate([a,a+.2,a+.4])
    v=np.arange(3*n);side=np.broadcast_to(v[:,None,None],(3*n,2,2))
    q=dict(x=z,ray=v,side=side,legacy=old,near=v>=2*n,both=v>0,mm=np.full(len(z),80),coarse=v>=0)
    y,k=rank(q,'Nearby')
    assert k==3 and y[0,1]>1.3 and measure(0,q,'Nearby',y,k)[-1]['freshNear']==1
    assert measure(0,dict(q,ray=v*0),'Nearby',y,k)[-1]['qualified']==0
    print('RANK_GEOMETRY_OK',flush=True)
def loc(t,tag):
    assert tag.isalnum();return I.root(t)/tag
def run(t,tag,pin):
    d=I.root(t)/'frozen';rec.match(d/'verified.json',pin)
    a=rec.verify(d)['request'];assert a['tag']==t and a['baseline']==I.PIN
    dest=loc(t,tag);allrows=[];notes=[];points={};files=[];masks=[]
    for n in DEV:
        q=I.folder(t,n);rec.match(q/'verified.json',a['pins'][str(n)])
        target=dict(I.spec(t,n),commit=a['commit'])
        h=rec.verify(q,target);p=rk.arr(q/'probes.npz')
        assert L.digest(p)==h['digest'] and np.array_equal(p['near'],p['both']&(p['distance']>5.)&(p['distance']<=20.))
        masks+=rows(q/'coverage.csv')
        for domain in GROUPS:
            x,k=rank(p,domain)
            r,s=measure(n,p,domain,x,k)
            points[str(n)+'_'+domain]=x
            assert len(r)==24 and len(x)==24
            allrows+=r;notes.append(s)
            print('TASK_F10',n,domain,k,s['qualified'],s['fresh'],s['both'],s['near'],flush=True)
        del p;gc.collect()
    okay={}
    for key in GROUPS:
        rows0=[s for s in notes if s['policy']==key];assert len(rows0)==4
        okay[key]=dict(qualified=sum(s['qualified']>=2 for s in rows0),outside=sum(s['fresh']>=2 for s in rows0),
            both=sum(s['freshBoth']>=2 for s in rows0),near=sum(s['freshNear']>=2 for s in rows0))
    req=dict(tag=t,out=tag,open=pin,budget=I.PIN,legacy=T.PIN,groups=list(GROUPS),decision=okay,
        **R.meta(__file__,I.__file__))
    for table,data in [('tasks',allrows),('summary',notes),('coverage',masks)]:
        file=dest/(table+'.csv');rec.table(file,data);files.append(file)
    path=dest/'centres.npz';rk.pack(path,**points);assert L.digest(points)==L.digest(rk.arr(path))
    rec.seal(dest,req,files+[path],identity=L.digest(points))
    rec.verify(dest,req);print('TASK_LOCK',rec.sha(dest/'verified.json'),flush=True)
def get(n,domain,h,t='space1',tag='balls1'):
    d=loc(t,tag);rec.match(d/'verified.json',h);q=rec.verify(d);r=q['request']
    assert n in DEV and r['tag']==t and domain in r['groups'] and r['budget']==I.PIN
    arr=rk.arr(d/'centres.npz');assert L.digest(arr)==q['identity']
    return arr[str(n)+'_'+domain]
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--pin');a.add_argument('--tag',default='space1');a.add_argument('--out',default='balls1')
    z=a.parse_args();assert __debug__;tests()
    if z.pin:run(z.tag,z.out,z.pin)

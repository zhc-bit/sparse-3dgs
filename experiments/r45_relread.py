"""C10 signed readout after all predictions. One paired conditional experiment.
No task membership information is used by the predictive step.
"""
from . import r45_relative as F,r44_d1ref as ref
from .r45_relative import S,C,rec,D,P,rk,L,Path,np,cv2,argparse,time,CAM,gc,ARMS,MODES
import csv,statistics as st,math
CAND='a2545cc80a9c6b7bc3d640a2afa9e2ecf07306f695fdc7e6935e63260e528ca2'
AUDIT='218c9dfc59fdecb1489bd94ebbedeaadcce5e681a00a0f308fc905bfff976e03'
BASE='relative1'
CONTROL=('Closest','Plane','RelReplayLayer','RelShiftLayer')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C10-audit'/t)
def table(p):
    with p.open() as f:return list(csv.DictReader(f))
def locked(n):
    q=F.root(BASE)/'sealed';rec.match(q/'verified.json',CAND)
    u=rec.verify(q)['request']
    for k,h in u['code'].items():rec.match(Path(__file__).parent/k,h)
    p=F.root(BASE)/f'scan{n}'
    rec.match(p/'verified.json',u['pins'][str(n)]);w=rec.verify(p)
    a=rk.arr(p/'predicted.npz');assert w['identity']==L.digest(a)
    f=S.base(F.OLD,'audit')/'frozen';rec.match(f/'verified.json',AUDIT)
    b=rec.verify(f)['request'];d=S.site(n,F.OLD,'audit')
    z=S.link(n,F.OLD,'audit',b['pins'][str(n)])
    assert z['request']['inputs']==F.LOCK and z['request']['balls']==S.Z.REACH
    r=rk.arr(d/'rays.npz')
    depth,proof=ref.privileged(n,S.Pair.target(rec.DEV),CAM)
    assert proof==z['request']['source'] and depth.shape==(2,1200,1600)
    return a,r,depth,proof
def domain(a,dep):
    ids=a['id'];x=ids%1600;y=ids//1600%1200;j=ids//1920000
    assert ((0<=ids)&(ids<3840000)).all()
    interior=(x>0)&(x<1599)&(y>0)&(y<1199)
    w=np.stack([dep[j,(y+dy).clip(0,1199),(x+dx).clip(0,1599)] for dx,dy in ((0,0),(-1,0),(1,0),(0,1),(0,-1))])
    actual=w[0].astype('f8')
    keep=interior&(w.min(0)>200.)&((w.max(0)-w.min(0))<=6.)
    front=keep&(actual<a['Front']);back=keep&(actual>a['Back']);hit=keep&~(front|back)
    assert int(hit.sum()+front.sum()+back.sum())==int(keep.sum())
    return actual,dict(inside=hit,front=front,back=back,invalid=~keep)
def index(a,r,actual):
    key=lambda z:z['task'].astype('i8')*3840000+z['id']
    u=key(a);v=key(r);s=np.argsort(u);i=s[np.searchsorted(u[s],v)]
    assert np.all(u[i]==v) and len(np.unique(i))==len(v)
    assert np.array_equal(actual[i],r['observed_mm'])
    for m in MODES:assert np.max(np.abs(a['source'+m][i]-r[m]))<.001
    return i
def taskavg(q,task):
    count=np.bincount(task,minlength=24);a=np.bincount(task,weights=q,minlength=24);i=count>0
    assert i.any()
    return float(np.mean(a[i]/count[i]))
def metrics(n,context,arm,task,y,z):
    assert len(y) and len(y)==len(z)==len(task) and np.isfinite(z).all()
    d=z-y;e=np.abs(d);loss=np.minimum(e,200.)
    out=dict(scan=n,part=context,arm=arm,count=len(y),tasks=len(np.unique(task)),hit5=int((e<=5.).sum()),
             hit3=int((e<=3.).sum()),early=int((d< -5.).sum()),late=int((d>5.).sum()),
             L200=float(loss.mean()),hit=float((e<=5.).mean()),T_L=taskavg(loss,task),T_hit=taskavg(e<=5.,task))
    assert out['hit5']+out['early']+out['late']==out['count']
    return out
def shape(n,a,ix,truth,source):
    rows=[]
    for j,cam in enumerate(CAM):
        for k in range(24):
            sel=ix[(a['id'][ix]//1920000==j)&(a['task'][ix]==k)]
            if len(sel)<2:continue
            valid=np.logical_and.reduce([a['full'+m][sel] for m in MODES])
            loc=sel[valid];y=truth[loc]
            if len(loc)<2:continue
            u=y-y.mean()
            # Pair order is lexicographic in pixel ID. Differences under one mm are ties in the reference.
            order=np.argsort(a['id'][loc]);p,q=np.triu_indices(len(loc),1)
            p,q=order[p],order[q];diff=u[p]-u[q]
            use=np.abs(diff)>=1.
            for m in ('PlaneNull',*MODES):
                w=a['source'+m][loc] if m!='PlaneNull' else np.zeros_like(y)
                v=w-w.mean()
                num=np.dot(v,u);norm=np.linalg.norm(v)*np.linalg.norm(u)
                pair=(v[p]-v[q])*np.sign(diff)
                concord=float(((pair[use]>0)+.5*(pair[use]==0)).mean()) if use.any() else ''
                rows.append(dict(scan=n,part=source,cam=cam,task=k,arm=m,count=len(y),pairs=int(use.sum()),
                   order=concord,correlation=float(num/norm) if norm>1.e-9 else '',
                   sd=float(np.std(u)),std_model=float(np.std(v)),mae=float(np.abs(v-u).mean()),
                   rms=float(np.sqrt(np.mean((v-u)**2)))))
    return rows
def run(n,t):
    start=time.monotonic();a,r,dep,proof=locked(n)
    req=dict(scan=n,tag=t,domain=CAND,audit=AUDIT,proof=proof,**S.meta(__file__,F.__file__,ref.__file__))
    d=root(t)/f'scan{n}'
    if (d/'verified.json').is_file():rec.verify(d,req);return
    y,sets=domain(a,dep);i=index(a,r,y)
    assert sets['inside'][i].all(),(n,np.sum(~sets['inside'][i]))
    rec.put(d/'request.json',req);files=[d/'request.json']
    contexts=dict(fixed=i,retained=i[r['retained'].astype(bool)],accepted=i[r['accepted'].astype(bool)],
        supported=i[r['supported'].astype(bool)],double=i[r['dual'].astype(bool)])
    for k in ('inside','front','back'):contexts[k]=np.flatnonzero(sets[k])
    rows=[];tasks=[];s=[];gates=[];pairs=[]
    tasks0=a['task'].astype('i4')
    for name,ix in contexts.items():
        if not len(ix):continue
        task=tasks0[ix];truth=y[ix]
        if name in ('fixed','retained'):s+=shape(n,a,ix,y,name)
        for m in ARMS:
            z=a[m][ix]
            row=metrics(n,name,m,task,truth,z);r0=m[3:]
            row['fallback']=int((~a[('valid' if m[:3]=='Rel' else 'full')+r0][ix]).sum()) if r0 in MODES else 0
            rows.append(row)
            if name in ('fixed','inside','retained'):
                for k in np.unique(task):
                    sub=task==k
                    q=metrics(n,name,m,task[sub],truth[sub],z[sub])
                    tasks.append(dict(task=int(k),**q))
        block={r['arm']:r for r in rows if r['part']==name}
        for key in ('RelDecLayer','RelDA3Local','RelDA3Layer','AbsDA3Local'):
            for ctrl in CONTROL:
                x,b=block[key],block[ctrl]
                p=b['T_L']-x['T_L'];q=x['T_hit']-b['T_hit']
                pairs.append(dict(scan=n,part=name,method=key,control=ctrl,gain=p,added=q,won=int(p>0 and q>0)))
    stat=dict(scan=n,count=len(y),unique=len(np.unique(a['id'])),tasks=len(np.unique(tasks0)),probe=len(i),
        **{k:int(v.sum()) for k,v in sets.items()})
    assert sum(stat[k] for k in sets)==len(y)
    for key in ('inside','front','back','invalid'):
        flag=sets[key];stat[key+'5']=int((flag&(np.abs(a['Closest']-y)<=5.)).sum()) if key!='invalid' else ''
    for key in ('RelDecLayer','RelDA3Local','RelDA3Layer','AbsDA3Local'):
        sel=[r for r in pairs if r['part']=='fixed' and r['method']==key];assert len(sel)==4
        gates.append(dict(scan=n,arm=key,beats=sum(r['won'] for r in sel),complete=int(all(r['won'] for r in sel))))
    if not s:s=[dict(scan=n,part='no_pairs',cam='',task='',arm='None',count=0,pairs=0,order='',correlation='',sd='',std_model='',mae='',rms='')]
    for k,v in [('context',rows),('tasks',tasks),('domain',[stat]),('paired',pairs),('shape',s),('gate',gates)]:
        assert v,(n,k)
        f=d/(k+'.csv');rec.table(f,v);files.append(f)
    rec.seal(d,req,files,seconds=time.monotonic()-start);rec.verify(d,req)
    print('C10_READ',n,len(i),stat['inside'],stat['front'],stat['back'],*[r['beats'] for r in gates],flush=True)
def summary(t):
    pins={};fields=('context','tasks','domain','paired','shape','gate');data={k:[] for k in fields}
    for n in rec.DEV:
        p=root(t)/f'scan{n}';x=rec.verify(p)['request']
        assert x['scan']==n and x['domain']==CAND and x['audit']==AUDIT and x['tag']==t
        pins[str(n)]=rec.sha(p/'verified.json')
        for k in fields:data[k]+=table(p/(k+'.csv'))
    assert sum(int(q['probe']) for q in data['domain'])==2625
    out=[]
    for role in ('fixed','retained','accepted','supported','double','inside','front','back'):
        for m in ARMS:
            a=[r for r in data['context'] if r['part']==role and r['arm']==m]
            if not a:continue
            row=dict(part=role,arm=m,scenes=len(a))
            for key in ('tasks','count','hit5','early','late','fallback'):row[key]=sum(int(r[key]) for r in a)
            for key in ('L200','T_L','hit','T_hit'):row[key]=st.mean(float(r[key]) for r in a)
            if role=='fixed':assert len(a)==4 and row['count']==2625
            out.append(row)
    observed=[]
    for m in ('PlaneNull',*MODES):
        for role in ('fixed','retained'):
            v=[r for r in data['shape'] if r['arm']==m and r['part']==role]
            if not v:continue
            q=dict(part=role,arm=m,subgroups=len(v),points=sum(int(x['count']) for x in v))
            for key in ('order','correlation','sd','std_model','mae','rms'):
                u=[float(r[key]) for r in v if r[key]!='']
                q[key]=st.mean(u) if u else '';q['n_'+key]=len(u)
            observed.append(q)
    data['averages']=out;data['relative']=observed
    p=root(t)/'all';req=dict(domain=CAND,audit=AUDIT,tag=t,scans=pins,**S.meta(__file__,F.__file__,ref.__file__))
    files=[]
    for k,v in data.items():
        f=p/(k+'.csv');rec.table(f,v);files.append(f)
    rec.seal(p,req,files);rec.verify(p,req)
    for k in ('RelDecLayer','RelDA3Local','RelDA3Layer','AbsDA3Local'):
        print('REL_CTRL',k,sum(int(r['complete']) for r in data['gate'] if r['arm']==k),flush=True)
    print('REL_LOCK',rec.sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='read1');p.add_argument('--seal',action='store_true')
    k=p.parse_args();assert __debug__;cv2.setNumThreads(1)
    if k.seal:summary(k.tag)
    else:
        for n in rec.DEV:run(n,k.tag);gc.collect()

"""45C11 evaluation of fixed ranks. Load the sealed ordinal predictions before the
conditional reference samples. Neither source complement is fit on test positions.
"""
from . import r45_ordinal as O,r45_relread as V
from .r45_ordinal import B,S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc
import csv,statistics as st
PRIOR='89c5e28afb461ec1a4e96fa61c3ef00b579bf620ca37b57ddb7b6a9c5aa4fc55'
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C11-read'/t)
def book(h):
    a=O.root('rank1')/'sealed';rec.match(a/'verified.json',h)
    b=rec.verify(a)['request'];assert b['source']==V.CAND==O.SEAL
    for k,y in b['code'].items():rec.match(Path(__file__).parent/k,y)
    d=V.root('read1')/'all';rec.match(d/'verified.json',PRIOR);v=rec.verify(d)
    assert v['request']['domain']==V.CAND
    return b['pins'],{(int(r['scan']),r['part'],r['arm']):r for r in V.table(d/'context.csv')}
def read(n,h,src,t,ref):
    stamp=time.monotonic()
    p=O.root('rank1')/f'scan{n}';rec.match(p/'verified.json',src);r=rec.verify(p)
    assert r['request']['prior']==O.SEAL and r['request']['scan']==n
    w=rk.arr(p/'ranks.npz');assert L.digest(w)==r['digest'] and set(w)==set(O.RANK)
    a,old,dep,proof=V.locked(n);assert L.digest(a)==r['request']['identity']
    req=dict(scan=n,tag=t,model=h,scene=src,prior=PRIOR,audit=V.AUDIT,depth=proof,
             **S.meta(__file__,V.__file__,O.__file__,B.__file__))
    dst=root(t)/f'scan{n}'
    if (dst/'verified.json').is_file():rec.verify(dst,req);return
    y,dom=V.domain(a,dep);i=V.index(a,old,y);assert dom['inside'][i].all()
    allsets=dict(fixed=i,retained=i[old['retained'].astype(bool)])
    for k in ('inside','front','back','invalid'):allsets[k]=np.flatnonzero(dom[k])
    rec.put(dst/'request.json',req);files=[dst/'request.json'];rows=[];detail=[];select=[]
    task=a['task'].astype('i4')
    primary=O.depth(a,w,'Pair')
    for role,ix in allsets.items():
        if not len(ix):continue
        tx=task[ix];truth=y[ix];b=a['Closest'][ix]
        for name in (*O.ARMS,'RelDecLayer','RelDA3Layer'):
            z=a[name][ix] if name.startswith('Rel') else O.depth(a,w,name)[ix]
            change=np.abs(z-b)>1.e-8
            now=dict(scan=n,part=role,arm=name,count=len(ix),changed=int(change.sum()),
                action=float(change.mean()),shift=float(np.abs(z-b).mean()),moved1=int((np.abs(z-b)>.1).sum()))
            if role!='invalid':
                met=V.metrics(n,role,name,tx,truth,z)
                now.update(met)
                if name in ('Plane','Closest','RelDecLayer','RelDA3Layer'):
                    val=ref[n,role,name]
                    for k in ('count','hit5','L200','T_L','T_hit'):assert abs(float(val[k])-met[k])<1.e-7
                if role in ('fixed','retained','inside'):
                    for target in np.unique(tx):
                        ids=tx==target
                        v=V.metrics(n,role,name,tx[ids],truth[ids],z[ids])
                        detail.append(dict(task=int(target),**v))
                if role=='front':
                    now['wrong']=int((z>truth+5.).sum())
                elif role=='back':now['wrong']=int((z<truth-5.).sum())
                rows.append(now)
                u=np.abs(primary[ix]-truth);v=np.abs(z-truth)
                select.append(dict(scan=n,part=role,arm=name,count=len(tx),new_hit=int(((u<=5)&(v>5)).sum()),
                  lost_hit=int(((v<=5)&(u>5)).sum()),gain=V.taskavg(np.minimum(200.,v)-np.minimum(200.,u),tx),
                  plus=V.taskavg((u<=5).astype(float)-(v<=5),tx)))
            else:rows.append(now)
    for name,tab in [('context',rows),('tasks',detail),('pairs',select)]:
        fields=list(dict.fromkeys(k for r in tab for k in r))
        p=dst/(name+'.csv');rec.table(p,[{k:r.get(k,'') for k in fields} for r in tab]);files.append(p)
    rec.seal(dst,req,files,seconds=time.monotonic()-stamp);rec.verify(dst,req)
    z,=[x for x in select if x['part']=='inside' and x['arm']=='Closest']
    print('C11_SIDE',n,z['gain'],z['plus'],flush=True)
def summary(t,h):
    src,_=book(h);pins={};tables={'context':[],'tasks':[],'pairs':[]}
    for n in rec.DEV:
        p=root(t)/f'scan{n}';q=rec.verify(p)['request']
        assert q['scene']==src[str(n)] and q['model']==h and q['scan']==n and q['tag']==t
        for name in tables:tables[name]+=V.table(p/(name+'.csv'))
        pins[str(n)]=rec.sha(p/'verified.json')
    out=[]
    for role in ('inside','fixed','retained','front','back','invalid'):
        for name in (*O.ARMS,'RelDecLayer','RelDA3Layer'):
            a=[r for r in tables['context'] if r['arm']==name and r['part']==role]
            assert len(a)==4 or (role=='retained' and len(a)>0)
            pairs=[r for r in tables['pairs'] if r['arm']==name and r['part']==role]
            v=dict(part=role,arm=name,scenes=len(a))
            for key in ('count','changed','moved1','wrong','hit5'):v[key]=sum(int(r[key]) for r in a if r[key]!='')
            for key in ('action','shift','T_L','T_hit','L200','hit'):
                vals=[float(r[key]) for r in a if r[key]!=''];v[key]=st.mean(vals) if vals else ''
            if role!='invalid':
                assert len(pairs)==len(a)
                v.update(vsL=st.mean(float(x['gain']) for x in pairs),vsH=st.mean(float(x['plus']) for x in pairs),
                   won=sum(float(x['gain'])>0 and float(x['plus'])>0 for x in pairs),
                   add=sum(int(x['new_hit']) for x in pairs),lost=sum(int(x['lost_hit']) for x in pairs))
            else:v.update(vsL='',vsH='',won='',add='',lost='')
            out.append(v)
    x={r['arm']:r for r in out if r['part']=='inside'}
    assert all(r['count']==204769 for r in x.values())
    positive=lambda k:x[k]['vsL']>0 and x[k]['vsH']>0
    geometry=positive('Closest') and positive('Plane') and x['Closest']['won']>=3
    signal=geometry and all(positive(k) for k in ('DA3Layer','NoGuide','Offset','Shuffled'))
    tables['average']=out
    a=root(t)/'all';req=dict(tag=t,model=h,group=pins,prior=PRIOR,**S.meta(__file__,V.__file__,O.__file__))
    files=[]
    for k,v in tables.items():
        p=a/(k+'.csv');rec.table(p,v);files.append(p)
    rec.seal(a,req,files,geometry=bool(geometry),signal=bool(signal));rec.verify(a,req)
    print('C11_RESULTS',geometry,signal,x['Pair']['T_L'],x['Pair']['T_hit'],x['Closest']['won'],flush=True)
    print('C11_LOCK',rec.sha(a/'verified.json'),flush=True)
if __name__=='__main__':
    k=argparse.ArgumentParser();k.add_argument('--tag',default='order1');k.add_argument('--lock',required=True)
    a=k.parse_args();cv2.setNumThreads(1);assert __debug__
    pins,ref=book(a.lock)
    for n in rec.DEV:read(n,a.lock,pins[str(n)],a.tag,ref);gc.collect()
    summary(a.tag,a.lock)

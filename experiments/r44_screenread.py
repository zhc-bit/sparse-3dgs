"""44F7. Score frozen depth-only rejection without modifying F6 proposal membership.
Each ceiling is verified over every pixel before looking up any event in that frame.
"""
import csv,statistics as st
from scipy.spatial import cKDTree
from . import r44_screen as S,r44_f6bridge as Z,r44_holdarea as A,r44_mvtrace6 as M
from .r44_screen import rec,R,DEV,np,torch,sh,Path,gc,argparse
from .r44_f6bridge import rk,D
BASE=rec.base(44)/'results'
def table(f):
    with f.open() as u:return list(csv.DictReader(u))
def registry(k):
    s,r,w=Z.names(k)
    origin=BASE/'44F-chain2'/k
    record=rec.verify(origin)['request']
    assert record['arm']==k and record['proposals']==M.COMMIT
    path=BASE/'44F-protected-summary'/s
    rec.match(path/'verified.json',record['lock']);a=rec.verify(path)['request']
    assert a['balls']==D.PIN and tuple(S.CAM)==tuple(A.N.COMMON)
    return record['lock'],a,table(path/'F6-scenes.csv')
def logs(n,k,book):
    _,r,w=Z.names(k);_,h,s=book
    p=BASE/f'44F-protected-read/scan{n}'/r
    d=BASE/f'44D-append-physical/scan{n}'/w
    rec.match(p/'verified.json',h['read'][str(n)]);rec.match(d/'verified.json',h['physical'][str(n)])
    assert rec.verify(p)['request']['seal']==h['parent'] and rec.verify(d)['request']['native']==h['read'][str(n)]
    denom={(z['arm'],int(z['view'])):int(z['n']) for z in table(d/'native.csv')}
    assert len(denom)==42
    rows={v['arm']:v for v in s if int(v['scan'])==n}
    return p,d,denom,rows
def surface(n):
    gt,_,w=A.A.inputs(n)
    centres=D.region(n,D.BALLS,D.PIN)['xyz'].astype('f8')*1000.
    return gt,w['area'],cKDTree(centres)
def evidence(q,camera,ceil):
    assert np.allclose(camera.k,q['K'],rtol=0,atol=1.e-6) and np.allclose(camera.e,q['E'],rtol=0,atol=1.e-7)
    px=q['pixel'];assert len(px)==len(set(px.tolist())) and (q['previous']<0).all() and (q['now']>=0).all()
    code=int(q['camera'][0])*2000000+px.astype('i8')
    ix=torch.as_tensor(px,device='cuda',dtype=torch.long)
    lim=sh.numpy(torch.stack([ceil[x].flatten()[ix] for x in S.ARMS],1))
    z=q['z_trial'].astype('f8')*1000.
    take=z[:,None]<=lim.astype('f8')*1000.+5.
    assert take[:,0].all()
    delta=z-q['measured'];ok=abs(delta)<=5.;bad=abs(delta)>20.;fg=q['zone']>=0
    return dict(px=code,keep=take,fg=fg,ok=ok,bad=bad,old=q['task']<0,blocked=q['zone']==2,
                late=delta>20.,save=200.-np.minimum(abs(delta),200.))
def audit(n,k,t,rows,denom,area,ref,physical):
    x={key:np.concatenate([r[key] for r in rows]) for key in rows[0]}
    fg=x['fg'];good=fg&x['ok'];err=fg&~x['ok'];bad=fg&x['bad'];hide=x['blocked']
    weight=np.concatenate([np.full(len(z['px']),1./denom[t,i]/len(S.CAM)) for z,i in zip(rows,S.CAM)])
    # Is the changed ray bound to a specific measured surface and repeated physical action?
    r=rk.arr(area/(t+'-observations.npz'));p=rk.arr(area/(t+'-points.npz'))
    gt,mass,tree=physical
    rid=r['v'].astype('i8')*2000000+r['px'];order=np.argsort(x['px'])
    rev=order[np.searchsorted(x['px'][order],rid)]
    assert np.array_equal(x['px'][rev],rid) and fg[rev].all()
    assert np.array_equal(x['ok'][rev],r['good'])
    i=r['i'];d,c=tree.query(gt[i],distance_upper_bound=15.00000001,workers=2)
    inside=np.isfinite(d);local=inside&(c==r['task'])
    # SameTask in holdarea was set only for geometrically valid strict hidden matches.
    fix=r['sameTask']&np.isin(i,p['eligible'])
    exact=fix&r['sameAction'];two=exact&r['twoVirtual']
    risk=~r['good']
    for b,name in [(fix,'fix'),(exact,'exact'),(risk,'risk'),(fix&local,'fixTask'),(risk&inside,'riskInside')]:
        assert np.array_equal(np.unique(i[b]),p[name]),(n,k,t,name)
    def calc(keep,b):
        return float(mass[np.unique(i[keep&b])].sum())
    lines=[];cases=[]
    for j,mode in enumerate(S.ARMS):
        use=x['keep'][:,j];keep=use[rev];z=two&keep
        code=(i[z].astype('i8')<<32)+r['act'][z]
        u,idx,cnt=np.unique(code,return_inverse=True,return_counts=True)
        strong=np.zeros(len(i),bool);strong[z]=cnt[idx.ravel()]>=2
        if j==0:assert np.array_equal(np.unique(i[strong]),p['strong'])
        new=calc(keep,fix);cost=calc(keep,risk)
        row=dict(scan=n,arm=k,policy=t,selected=int(t==('Low' if n==37 else 'Mid')),mode=mode)
        item=[]
        for label in range(24):
            right=calc(keep,fix&local&(c==label));harm=calc(keep,risk&inside&(c==label))
            repeat=calc(keep,strong&local&(c==label))
            item.append(dict(**row,task=label,fix=right,harm=harm,repeat=repeat,net=right-harm))
        cases.extend(item)
        num=lambda m:int((m&use).sum())
        line=dict(**row,true=num(good&~x['old']),old=num(good&x['old']),wrong=num(err),over20=num(bad),
            hidden=num(good&hide),hidden20=num(bad&hide),outside=num(~fg),late20=num(fg&x['late']),
            correct=new,risk=cost,net=new-cost,exact=calc(keep,exact),strong=calc(keep,strong),
            gain=float((weight*x['save'])[use&fg].sum()),tasks=sum(int(b['net']>0) for b in item),
            robust=sum(int(b['net']>0 and b['repeat']>0) for b in item))
        if j==0:
            for name in ('true','wrong','over20','tasks','robust','correct','risk','net','gain','exact','strong'):
                assert abs(line[name]-float(ref[name]))<1.e-5,(n,k,t,name,line[name],ref[name])
        lines.append(line)
    return lines,cases
def run(n,t,h,batch,books):
    seal=S.root(t)/'sealed';rec.match(seal/'verified.json',h)
    q=rec.verify(seal)['request'];d=S.root(t)/'freeze'/f'scan{n}'
    rec.match(d/'verified.json',q['pins'][str(n)])
    spec=rec.verify(d)['request'];assert q['arms']==list(S.ARMS)
    auth={int(r['camera']):r for r in table(d/'rays.csv')}
    lock={k:v[0] for k,v in books.items()}
    out=S.root(t)/'audit'/batch/f'scan{n}'
    req=dict(scan=n,tag=t,lock=h,data=lock,**R.meta(__file__,S.__file__,Z.__file__,D.__file__,A.__file__))
    if (out/'verified.json').exists():rec.verify(out,req);return
    code,X=S.build(n,t)
    assert {**code,'commit':spec['commit']}==spec
    proofs={k:logs(n,k,books[k]) for k in books}
    data={(k,a):[] for k in books for a in ('Low','Mid')}
    for j,v in enumerate(S.CAM):
        row,caps=S.pred(n,v,X)
        assert {k:str(x) for k,x in row.items()}==auth[v]
        for k,a in data:
            p=proofs[k][0];raw=rk.arr(p/a/f'v{v:02d}'/'events.npz')
            assert int(raw['camera'][0])==v
            data[k,a].append(evidence(raw,X[-1][v],caps))
        del caps
        if (j+1)%7==0:print('SCREEN_REPLAY',n,j+1,flush=True)
    del X
    physical=surface(n)
    rows=[];task=[];files=[]
    for k,a in data:
        p,area,denom,b=proofs[k];act=data[k,a]
        x,y=audit(n,k,a,act,denom,area,b[a],physical);rows+=x;task+=y
        # Original frame event ids plus a packed replayable rejection mask.
        f=out/(k+'-'+a+'.npz');f.parent.mkdir(exist_ok=True,parents=True)
        mask=np.concatenate([r['keep'] for r in act])
        rk.pack(f,px=np.concatenate([r['px'] for r in act]),mask=np.packbits(mask,axis=1));files.append(f)
        assert np.array_equal(np.unpackbits(rk.arr(f)['mask'],axis=1,count=len(S.ARMS)),mask)
    for name,r in [('scenes',rows),('tasks',task)]:
        p=out/(name+'.csv');rec.table(p,r);files.append(p)
    rec.seal(out,req,files);rec.verify(out,req)
    print('SCREEN_SCORE',n,len(rows),rec.sha(out/'verified.json'),flush=True)
def report(t,h,batch,books):
    pins={};data=[];d=S.root(t)/'audit'/batch
    for n in DEV:
        q=d/f'scan{n}';b=rec.verify(q)['request']
        assert b['lock']==h and b['tag']==t and b['scan']==n and b['data']=={k:x[0] for k,x in books.items()}
        pins[str(n)]=rec.sha(q/'verified.json')
        data+=table(q/'scenes.csv')
    groups=[]
    for k in books:
        for policy in ('Leave','Low','Mid'):
            for mode in S.ARMS:
                a=[x for x in data if x['arm']==k and x['mode']==mode and
                  (x['policy']==policy if policy!='Leave' else x['selected']=='1')]
                assert len(a)==4 and sorted(int(x['scan']) for x in a)==sorted(DEV)
                v=dict(arm=k,choice=policy,mode=mode)
                for col in 'true old wrong over20 hidden hidden20 outside late20 tasks robust'.split():
                    v[col]=sum(int(x[col]) for x in a)
                for col in 'correct risk net exact strong gain'.split():v[col]=st.mean(float(x[col]) for x in a)
                groups.append(v)
                if policy=='Leave' and mode=='NThree':print('SCREEN_EFFECT',k,v['true'],v['over20'],round(v['net'],6),flush=True)
    dest=d/'all';files=[]
    for k,r in [('summary',groups),('scenes',data)]:
        f=dest/(k+'.csv');rec.table(f,r);files.append(f)
    req=dict(batch=batch,lock=h,pins=pins,arms=list(books),**R.meta(__file__,S.__file__))
    rec.seal(dest,req,files);rec.verify(dest,req)
    print('SCREEN_SUMMARY',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['score','report']);p.add_argument('--lock',required=True)
    p.add_argument('--tag',default='front1');p.add_argument('--batch',required=True)
    p.add_argument('--arms',nargs='+',choices=Z.ARMS,required=True);p.add_argument('--scan',nargs='+',type=int,choices=DEV)
    a=p.parse_args();assert __debug__ and a.batch.isalnum() and len(set(a.arms))==len(a.arms)
    books={k:registry(k) for k in a.arms}
    if a.phase=='report':report(a.tag,a.lock,a.batch,books)
    else:
        R.setup()
        for n in a.scan or DEV:run(n,a.tag,a.lock,a.batch,books);gc.collect();torch.cuda.empty_cache()

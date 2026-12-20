"""45C12. Post hoc decomposition on the dev side cameras. Truth-defined
backgrounds are explicit counterfactuals. Never export their predictions.
"""
from . import r45_maskord as G,r45_ordread as H
from .r45_ordread import V,O,B,S,C,rec,rk,L,Path,np,cv2,argparse,time,CAM,gc,csv,st
PREVIOUS='f158851d2e7596f0370e567f4cc252b9920b90c3ff0126b58cbe57f3ec5f67fa'
ORACLE=('OracleNoFront','OracleNoBack','OracleValid','OracleInside')
MODES=G.MASKS+ORACLE
ACT=G.ARMS+O.BASIC
MEAS=('T_L','T_hit','offset','shape','cost','mse','inverse','change','support')
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results/45C12-audit'/t)
def check(h):
    p=G.root('mask1')/'sealed';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request'];assert q['base']==G.BASE
    for k,v in q['code'].items():rec.match(Path(__file__).parent/k,v)
    d=H.root('order1')/'all';rec.match(d/'verified.json',PREVIOUS)
    assert rec.verify(d)['request']['model']==G.BASE
    return q['pins'],{(int(r['scan']),r['part'],r['arm']):r for r in V.table(d/'context.csv')}
def variables(n,h,pin):
    d=G.root('mask1')/f'scan{n}';rec.match(d/'verified.json',pin);p=rec.verify(d)
    assert p['request']['base']==G.BASE and p['request']['scan']==n
    z=rk.arr(d/'frozen.npz');assert p['digest']==L.digest(z)
    a,old,dep,proof=V.locked(n);assert p['request']['original']==L.digest(a)
    y,b=V.domain(a,dep);i=V.index(a,old,y);assert b['inside'][i].all()
    ix=dict(inside=np.flatnonzero(b['inside']),fixed=i,retained=i[old['retained'].astype(bool)])
    return a,y,b,ix,z,proof
def choices(n,a,b,z):
    for mode in G.MASKS:
        yield mode,z[mode+'Mask'],{k:z[mode+k] for k in G.ARMS}
    for mode,keep in zip(ORACLE,(~b['front'],~b['back'],~b['invalid'],b['inside'])):
        yield mode,keep,G.masked(n,a,keep)
def moments(tx,j,y,d):
    # Group by task x camera. The task risk always averages over the ORIGINAL
    # pixel distribution of both cameras, not uniformly over camera labels.
    g=tx*2+j;n=np.bincount(g,minlength=48);ix=n>0;assert len(n)==48
    mean=lambda v:np.bincount(g,weights=v,minlength=48)/np.maximum(1,n)
    uy=mean(y);ud=mean(d);a=2*uy*ud
    b=2*mean((y-uy[g])*(d-ud[g]));c=mean(d*d)
    m=mean(y*y-(y-d)**2);r=mean(y*y-(y+d)**2)
    np.testing.assert_allclose(a+b-c,m,rtol=1e-9,atol=1.e-8)
    np.testing.assert_allclose(-a-b-c,r,rtol=1e-9,atol=1.e-8)
    fields=dict(offset=a,shape=b,cost=c,mse=m,inverse=r)
    out={k:V.taskavg(v[g],tx) for k,v in fields.items()}
    assert abs(out['mse']-V.taskavg(y*y-(y-d)**2,tx))<1.e-8
    detail=[dict(task=int(t)//2,cam=CAM[t%2],count=int(n[t]),mean_y=uy[t],mean_d=ud[t],
         **{k:v[t] for k,v in fields.items()}) for t in np.flatnonzero(ix)]
    return out,detail
def one(n,t,h,pin,old):
    start=time.monotonic();a,y,b,ix,z,proof=variables(n,h,pin)
    p=root(t)/f'scan{n}'
    req=dict(scan=n,tag=t,seal=h,scene=pin,prior=PREVIOUS,proof=proof,
             **S.meta(__file__,G.__file__,O.__file__,V.__file__,H.__file__))
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req);cells=[];groups=[];context=[];files=[p/'request.json']
    for mode,keep,w in choices(n,a,b,z):
        for m in ACT:
            vals=O.depth(a,w,m)
            for key,u in ix.items():
                if len(u)==0:continue
                tx=a['task'][u].astype('i4');truth=y[u];b0=a['Closest'][u];d=vals[u]-b0
                row=V.metrics(n,key,m,tx,truth,vals[u])
                if mode=='All':
                    r=old[n,key,m]
                    for k in ('count','hit5','T_L','T_hit'):assert abs(float(r[k])-row[k])<1.e-8
                stats,tab=moments(tx,a['id'][u]//1920000,truth-b0,d)
                cells.append(dict(**row,mode=mode,**stats,change=V.taskavg(np.abs(d)>1.e-8,tx),
                                  support=V.taskavg(keep[u],tx)))
                if m in ('Pair','NoGuide','Offset','DA3Layer','Shuffled'):
                    groups.extend(dict(scan=n,part=key,mode=mode,arm=m,**r) for r in tab)
            if m in ('Pair','Closest'):
                for role,mask in b.items():
                    if not mask.any():continue
                    wrong=(vals>y+5.) if role=='front' else (vals<y-5.)
                    context.append(dict(scan=n,part=role,mode=mode,arm=m,count=int(mask.sum()),
                        keep=int((mask&keep).sum()),action=int((mask&(np.abs(vals-a['Closest'])>1.e-8)).sum()),
                        wrong=int((mask&wrong).sum()) if role in ('front','back') else ''))
    for key,tab in [('cells',cells),('groups',groups),('context',context)]:
        f=p/(key+'.csv');rec.table(f,tab);files.append(f)
    rec.seal(p,req,files,seconds=time.monotonic()-start);rec.verify(p,req)
    print('MASK_READ',n,len(cells),len(groups),flush=True)
def summary(t,h,pins):
    parts={k:[] for k in ('cells','groups','context')};seen={}
    for n in rec.DEV:
        p=root(t)/f'scan{n}';q=rec.verify(p)['request']
        assert q['seal']==h and q['scene']==pins[str(n)] and q['tag']==t and q['scan']==n
        seen[str(n)]=rec.sha(p/'verified.json')
        for k in parts:parts[k]+=V.table(p/(k+'.csv'))
    avg=[];wins=[]
    for role,num in [('inside',204769),('fixed',2625),('retained',1407)]:
        for mode in MODES:
            data={k:{} for k in ACT}
            for r in parts['cells']:
                if r['mode']==mode and r['part']==role:data[r['arm']][int(r['scan'])]=r
            base=data['Closest'];v=data['Pair'];assert base
            for k,a in data.items():
                assert set(a)==set(base)
                row=dict(part=role,mode=mode,arm=k,scenes=len(a),count=sum(int(u['count']) for u in a.values()),
                     hits=sum(int(u['hit5']) for u in a.values()),**{e:st.mean(float(x[e]) for x in a.values()) for e in MEAS})
                assert row['count']==num
                if role=='inside':assert len(a)==4
                dl=[float(y['T_L'])-float(v[n]['T_L']) for n,y in a.items()]
                dh=[float(v[n]['T_hit'])-float(y['T_hit']) for n,y in a.items()]
                row.update(vsL=st.mean(dl),vsH=st.mean(dh),won=sum(u>0 and x>0 for u,x in zip(dl,dh)))
                avg.append(row)
            pair={x['arm']:x for x in avg if x['part']==role and x['mode']==mode}
            ok=all(pair[m]['vsL']>0 and pair[m]['vsH']>0 for m in ('Closest','Plane','DA3Layer','Shuffled','NoGuide','Offset'))
            wins.append(dict(part=role,mode=mode,oracle=mode in ORACLE,passed=mode in G.MASKS and role=='inside'
                                      and ok and pair['Closest']['won']>=3))
            np.testing.assert_allclose(pair['Pair']['inverse'],pair['Reverse']['mse'],atol=1.e-7)
    parts.update(average=avg,criteria=wins)
    d=root(t)/'all';req=dict(tag=t,seal=h,group=seen,prior=PREVIOUS,**S.meta(__file__,G.__file__,V.__file__))
    files=[]
    for k,v in parts.items():
        f=d/(k+'.csv');rec.table(f,v);files.append(f)
    rec.seal(d,req,files);rec.verify(d,req)
    print('MECHANISM_LOCK',rec.sha(d/'verified.json'),flush=True)
def unit():
    t=np.array([0,0,0,1,1]);j=np.array([0,0,1,1,1]);y=np.array([1.,3.,-2.,-1.,1.]);d=y.copy()
    x,r=moments(t,j,y,d);assert len(r)==3
    assert abs(x['mse']-V.taskavg(y*y,t))<1.e-10 and abs(x['shape']-5/3)<1.e-10
    u,_=moments(t,j,y,-d);assert abs(u['mse']-x['inverse'])<1.e-10
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='audit1');p.add_argument('--lock',required=True)
    q=p.parse_args();assert __debug__;cv2.setNumThreads(1);unit();pins,old=check(q.lock)
    for n in rec.DEV:one(n,q.tag,q.lock,pins[str(n)],old);gc.collect()
    summary(q.tag,q.lock,pins)

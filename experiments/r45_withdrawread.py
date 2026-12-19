"""Independent row-level audit and paired contrasts for C4 and C5. No proposal changes."""
from . import r45_decision as D,r45_pairread as U
from .r45_decision import W,G,T,H,rec,R,meta,np,argparse,time,Path
from scipy.stats import rankdata
def table(folder,name,v=None):
    if v is None:v=rec.verify(folder)
    return H.records(folder,v,name+'.csv')
def folder(label,t):return rec.checked(rec.base(45)/'results'/label/t)
def baseline(h):
    d=folder('45C-freshread','replicate1');rec.match(d/'verified.json',h)
    v=rec.verify(d);p=W.C.book('replicate1')
    rec.match(p/'verified.json',v['request']['pred']);book=rec.verify(p)['request']
    assert book['lock']==W.NEW and book['n']==1658
    rows=[];details=[];time0=[]
    for n in rec.DEV:
        f=W.C.where(n,'replicate1');rec.match(f/'verified.json',book['book'][str(n)]);q=rec.verify(f)
        assert q['request']['scan']==n and q['request']['lock']==W.NEW
        rows+=table(f,'proposals',q);details+=table(f,'details',q)
        time0+=table(f,'summary',q)
        assert q['forward']==2400 and len(table(f,'trace',q))==300
    assert len(rows)==len(details)==4974 and len(time0)==36
    for n in rec.DEV:
        for b in range(3):
            z=[x for x in time0 if int(x['scan'])==n and int(x['b'])==b]
            assert len(z)==3 and len({x['noise'] for x in z})==1 and max(float(x['repeat']) for x in z)<1.e-5
    return rows,details,table(d,'sampled',v),table(d,'metrics',v),table(d,'summary',v)
def subset(a,n,k=None):
    return [x for x in a if int(x['scan'])==n and (k is None or x['model']==k)]
def independently(n,k,a,b):
    # Pure row loop, not the vectorized scorer. Recompute per-threshold transitions.
    stats=[]
    assert len(a)==len(b)
    for i,(p,t) in enumerate(zip(a,b)):
        assert int(p['scan'])==int(t['scan'])==n and int(p['task'])==int(t['task'])==i
        assert int(p['cls'])==int(t['cls']) and p['model']==k and float(p['K'])==0
    for col in list(a[0])[4:]:
        for g,group in enumerate(('single','multi','conflict','stable','weak')):
            pairs=[(p,t) for p,t in zip(a,b) if (int(t['cls'])==g if group!='weak' else int(t['cls'])<2)]
            raw=[(float(t['center']),float(t['depth']),float(p[col])) for p,t in pairs]
            ok=[(u,v,y) for u,v,y in raw if v>.1]
            assert all(np.isfinite(y) for _,_,y in raw)
            err=[(abs(u-v)*1e3,abs(u+y-v)*1e3) for u,v,y in ok]
            r=dict(scan=n,model=k,key=col,group=group,N=len(pairs),valid=len(err),n=sum(y!=0. for _,_,y in raw),
                 measured=sum(y!=0. for _,_,y in ok),delta=sum(x-y for x,y in err),base=sum(x for x,_ in err),total=sum(x for _,x in err))
            for mm in (1,5,10,20):
                r['base'+str(mm)]=sum(x<=mm for x,_ in err);r['hit'+str(mm)]=sum(y<=mm for _,y in err)
                r['win'+str(mm)]=sum(x>mm>=y for x,y in err);r['loss'+str(mm)]=sum(y>mm>=x for x,y in err)
            stats.append(r)
    return stats
def validate(table0,table1):
    def code(x):return (int(x['scan']),x['model'],x['key'],x['group'])
    z={code(x):x for x in table1}
    assert len(table0)==len(z)==len(table1)
    for p in table0:
        v=z[code(p)]
        for k in p:
            if k not in ('model','key','group'):assert abs(float(v[k])-p[k])<1.e-6,(code(p),k,v[k],p[k])
def reduce(rows):
    books=[]
    for model,key in dict.fromkeys((x['model'],x['key']) for x in rows):
        sub=[x for x in rows if x['model']==model and x['key']==key and x['group']=='weak']
        assert len(sub)==4 and min(x['valid'] for x in sub)>0
        out=dict(model=model,key=key)
        for k in ('N','n','valid','measured','base5','hit5','win5','loss5','win20','loss20','base1','hit1'):
            out[k]=sum(x[k] for x in sub)
        delta=np.array([x['delta']/x['valid'] for x in sub])
        pt=np.array([x['win5']-x['loss5'] for x in sub])
        out.update(change=float(delta.mean()),rate=float(np.mean(pt/np.array([x['valid'] for x in sub]))*100),
            positive=int((delta>0).sum()),hit_scenes=int((pt>0).sum()),worst_loo=float(((delta.sum()-delta)/3).min()),
            worst5_loo=int((pt.sum()-pt).min()),scenes=','.join(map(str,pt)))
        books.append(out)
    return books
def show(x):
    print(x['model'],x['key'],x['n'],x['valid'],x['hit5'],x['win5'],x['loss5'],x['win20'],x['loss20'],
          round(x['change'],5),x['positive'],x['scenes'],flush=True)
def risk(n,k,det,rows,target):
    v=H.vector
    y=v(target,'depth');z=v(target,'center')
    was=abs(z-y)*1000.;after=abs(z+v(rows,'All')-y)*1000.
    ok=(v(target,'cls')<2)&(y>.1)
    out=[]
    for key in ('sigma','SideGuide','MixGuide','SideCal','SideBoth','SidePlane','SideLocal'):
        score=abs(v(det,key))
        for label,danger,repair in [('cross',(was<=5)&(after>5),(was>5)&(after<=5)),('continuous',after>was,after<was)]:
            sel=(danger|repair)&ok
            x=score[sel];t=danger[sel];a=int(t.sum());b=len(t)-a
            auc=float((rankdata(x)[t].sum()-a*(a+1)/2)/(a*b)) if a*b else None
            out.append(dict(scan=n,model=k,name=key,type=label,danger=a,repair=b,auc=auc,median=float(np.median(score[ok]))*1000.))
    return out
def evaluate(ref,pin,t):
    start=time.monotonic();rows,extra,fresh,scores,summary=baseline(ref)
    tables=[];checks=[];side=[];comp=[]
    if not pin:
        d=folder('45C-reaudit','replicate1')
        for n in rec.DEV:
            for model in ('Replay','Full','Dec'):
                checks+=independently(n,model,subset(rows,n,model),subset(fresh,n))
        validate(checks,scores)
        final=reduce(checks)
        for x in final:
            a,=[y for y in summary if x['model']==y['model'] and x['key']==y['key']]
            for name in ['hit5','change','rate','loss5','win20','loss20','n','measured','positive']:assert abs(float(a[name])-x[name])<1.e-7
            if x['key'] in ('K','PlaneQ','MarLocalQ','LowSelf','JointSelf','PhotoSelf','LowByGain') and (x['model']=='Dec' or x['key'] in ('LowSelf','MarLocalQ')):show(x)
        tables=[('audit',checks),('scenes',final)]
    else:
        p=D.directory(t);rec.match(p/'verified.json',pin);q=rec.verify(p)
        assert q['n']==3981 and q['request']['tag']==t
        a0=table(p,'proposals',q);b0=table(p,'details',q)
        old=H.root('joint1');rec.match(old/'verified.json','e065fb286a0f5477547e298efddd7047c030347cd6d2da9e5466db4a17edeecc')
        origin=table(old,'proposals');original=U.ref()
        truth={'Original':original,'Repeat':fresh}
        parents={'Original':origin,'Repeat':rows}
        d=folder('45C-withdraw-read',t);methods=q['columns']
        for n in rec.DEV:
            for k in W.SAMPLES:
                a=subset(a0,n,k);b=subset(b0,n,k);y=subset(truth[k],n)
                prior=subset(parents[k],n,'Dec')
                assert len(prior)==len(a)==len(y)==len(b)
                for name,prev in [('Noise','LowSelf'),('All','MarLocalQ'),('PlaneAll','PlaneQ'),('LocalAll','LocalQ')]:
                    np.testing.assert_allclose(H.vector(a,name),H.vector(prior,prev),rtol=0.,atol=1.e-9)
                refpart=U.score(n,k,methods,a,b,y);checked=independently(n,k,a,y);validate(checked,refpart)
                side+=risk(n,k,b,a,y)
                checks+=checked;scores=[]
                for key in ('Noise','MixGuide','SideCal','SidePlane','SideBoth'):
                    g=H.vector(a,'SideGuide');x=H.vector(a,key)
                    l=H.vector(y,'cls')
                    assert all(np.count_nonzero(g[l==i])==np.count_nonzero(x[l==i]) for i in range(4))
                    v=(l<2)&(H.vector(y,'depth')>.1)
                    comp.append(dict(scan=n,model=k,vs=key,select=int(((g!=0)&v).sum()),both=int(((x!=0)&(g!=0)&v).sum()),
                        different=int(((x!=g)&v).sum())))
        final=reduce(checks)
        for item in final:
            if item['key'] in ('K','Noise','SideGuide','MixGuide','SideCal','SideBoth','SidePlane','Bound','BoundNoise','MixBound'):show(item)
        tables=[('audit',checks),('scenes',final),('risk',side),('pairs',comp)]
    req=dict(source=ref,decisions=pin,**meta(__file__,D.__file__,U.__file__,W.__file__))
    d.mkdir(parents=True,exist_ok=True);paths=[]
    for key,tab in tables:
        f=d/(key+'.csv');rec.table(f,tab);paths.append(f)
    if not (d/'verified.json').exists():rec.seal(d,req,paths,seconds=time.monotonic()-start)
    rec.verify(d,req);print('AUDIT_LOCK',rec.sha(d/'verified.json'),len(checks),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='withdraw1');p.add_argument('--baseline',required=True)
    p.add_argument('--decisions');a=p.parse_args();evaluate(a.baseline,a.decisions,a.tag)

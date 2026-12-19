"""R46B3 audit at source. One receipt for each six-scene paired comparison."""
import argparse,csv,time,itertools,statistics as st
from . import r46_splitread as M
from .r46_splitread import H,X,V,G,Z,rec,np,SIX,PARENTS,CAP,METHODS
from .r46_moveviews import S
ALL=['Parent','Gradient','Signed','Pivot','CapLive']
def read(d,f,q):
    p=rec.match(d/f,q['files'][f])
    with open(p) as w:return list(csv.DictReader(w))
def match(x,y,eps=1.e-7):
    assert abs(float(x)-float(y))<=eps,(x,y)
def get(rows,**crit):
    row,=[v for v in rows if all(v[k]==str(x) for k,x in crit.items())]
    return row
def fg(d,v,out,key):
    rows=read(d,'metrics.csv',v);sums=read(d,'summary.csv',v)
    assert len(rows)==75 and len(sums)==3
    for part in ['fg','whole','common']:
        y=[x for x in rows if x['part']==part];assert len(set(x['camera'] for x in y))==len(y)==25
        r=get(sums,part=part)
        for name in ('L5','L200','miss_rate','psnr','ssim','mse'):
            avg=st.mean(float(x[name]) for x in y);match(avg,r[name])
            out[part+'_'+name]=avg
        if part=='fg' and key!='Parent':
            for name in ('H5','H20','repair20'):
                avg=st.mean(float(x[name])/int(x['n']) for x in y);match(avg,r[name])
                out[name]=avg
    return {x['camera']:int(x['n']) for x in rows if x['part']=='fg'}
def volume(d,n,h,keys,values,prior=None):
    doc=rec.verify(d);assert doc['request']['lock']==h
    rows=read(d,'summary.csv',doc);ct=read(d,'cost.csv',doc)
    for key in keys:
        u=get(ct,arm=key,grid='1c')
        v=get(rows,arm=key,grid='1c',zone='all')
        m=values[key]
        m.update(signature=u['signature'],points=int(u['points']))
        for x in ('d','s'):
            a=float(v[x+'_total'])/int(v[x+'_n'])
            b=float(v[x+'_sum20'])/int(v[x+'_kept'])
            m[x+'All']=a;m[x+'In']=b
        m['cd']=.5*(m['dIn']+m['sIn']);m['mean']=.5*(m['dAll']+m['sAll'])
        match(m['mean'],v['mean']);match(m['cd'],v['cd'])
        for zone in ('blocked','single','multi','all'):
            p=get(rows,arm=key,grid='1c',zone=zone)
            m[zone+'_F5']=float(p['F5']);m[zone+'_F1']=float(p['F1'])
    if prior is not None:
        parent=get(ct,arm='Parent',grid='1c')
        assert parent['signature']==prior['signature'] and int(parent['points'])==prior['points']
        p=get(rows,arm='Parent',grid='1c',zone='all')
        for x in ('mean','cd'):match(p[x],prior[x])
def run(a,h):
    start=time.monotonic();tag='split1';parent=Z.PINS[a]
    u=H.root(a,tag);seal=H.locked(a,tag,h);v=rec.verify(u)
    prev=S.verify(a,'move1',parent);b=S.root(a,'move1')
    ledger=read(u,'ledger.csv',v);old=read(b,'summary.csv',rec.verify(b))
    assert len(ledger)==len(old)==12
    pages=[];logs=[];refs={}
    for n in SIX:
        s0=prev['scenes'][str(n)];s=seal['scenes'][str(n)]
        for name in ('source','field','parent','median'):assert s[name]==s0[name]
        anchor=rec.base(42)/f'results/42E/views/scan{n}'/a
        ck=rec.read(anchor/'verified.json');values={key:dict(scan=n,aperture=a,key=key) for key in ALL}
        base=values['Parent'];base['net']=0
        counts=fg(anchor,ck,base,'Parent')
        for scheme in ('move','split'):
            f,prefix,bk,lock,arms=(X.dst,'move1',s0,parent,['Pivot','CapLive']) if scheme=='move' else (M.dest,tag,s,h,METHODS)
            p=f(a,prefix,n);q=rec.verify(p);r=q['request']
            assert r['seal']==lock and r['prior']==rec.sha(anchor/'verified.json') and r['parent']==s0['field']
            link=read(p,'grid-link.csv',q);assert len(link)==6 and all(x['median']==s0['median'] for x in link)
            refs[f'{n}-{scheme}']=rec.sha(p/'verified.json')
            for k in arms:
                target=p/k;par=values[k];rec.match(target/'verified.json',q['files'][k+'/verified.json'])
                score=rec.verify(target)
                assert score['request']['model']==bk['branches'][k] and score['request']['seal']==lock
                assert fg(target,score,par,k)==counts
                if scheme=='move':
                    entry=get(old,scan=n,name=k)
                    par.update(net=int(entry['live']),source_depth_changes=0)
                    assert int(entry['source_all_z'])==0
                else:
                    entry=get(ledger,scan=n,key=k)
                    net=int(entry['net']);assert int(entry['requested'])==CAP and net==int(entry['eligibility'])-int(entry['rejected'])
                    assert 0<=net<=CAP and net==bk['branches'][k]['net']
                    with G.scope(a,'move1'):dest=Z.T.root(n,tag,CAP,k)
                    rec.match(dest/'verified.json',entry['receipt']);doc=rec.verify(dest)
                    gu=read(dest,'reload.csv',doc);assert len(gu)==36 and all(x['passed']=='True' for x in gu)
                    for x in gu:assert all(float(x[v])==0 for v in ('ids','z','hits','bad'))
                    z=[x for x in link if x['key']==k];assert len(z)==3
                    netz=sum(int(x['changed']) for x in z)
                    par.update(net=net,source_depth_changes=netz)
                    logs.append(dict(**entry,changed_work=netz,unchanged_work=sum(x['before']==x['after'] for x in z)))
            volume(f(a,prefix,n,'volume'),n,lock,(['Parent']+list(arms)) if scheme=='move' else list(arms),values,None if scheme=='move' else base)
        pages.extend(values.values())
    comparisons=[]
    for left,right in [('Parent','Gradient'),('Parent','Signed'),('Parent','Pivot'),('Parent','CapLive'),('Gradient','Signed'),('Gradient','CapLive'),('Signed','CapLive'),('Pivot','CapLive')]:
        for field in ['fg_L200','fg_L5','fg_psnr','whole_psnr','whole_ssim','fg_ssim','fg_miss_rate','cd','mean','dAll','sAll','blocked_F5','single_F5','multi_F5','all_F5']:
            x,y=[np.array([next(z[field] for z in pages if z['scan']==n and z['key']==key) for n in SIX]) for key in (left,right)]
            z=(y-x)*(1 if field.endswith(('F5','psnr','ssim')) else -1)
            signs=np.array(list(itertools.product((-1,1),repeat=6)))
            comparisons.append(dict(parent=a,left=left,right=right,field=field,before=float(x.mean()),after=float(y.mean()),
                improvement=float(z.mean()),reduction_min=float(z.min()),wins=int((z>0).sum()),loo_lo=float(((z.sum()-z)/5).min()),
                loo_hi=float(((z.sum()-z)/5).max()),p=float(np.mean(abs(signs@z)>=abs(z.sum())-1.e-12))))
    dst=rec.checked(rec.base(46)/'results/46B-summary'/a/tag)
    req=dict(source=h,baseline=parent,views=refs,**G.protocol(__file__,M.__file__,V.__file__,X.__file__))
    rec.put(dst/'request.json',req);files=[dst/'request.json']
    for key,rows in [('scenes',pages),('budgets',logs),('contrasts',comparisons)]:
        # rec.table expects a common schema.
        keys=list(dict.fromkeys(k for row in rows for k in row))
        path=dst/(key+'.csv');rec.table(path,[{k:r.get(k,'') for k in keys} for r in rows]);files.append(path)
    for k in ALL:
        sub=[x for x in pages if x['key']==k]
        print(k,sum(x['net'] for x in sub),*[round(st.mean(x[key] for x in sub),6) for key in ('fg_L200','fg_L5','fg_psnr','whole_psnr','mean','blocked_F5')],
            round(max(x.get('H20',0) for x in sub)*100,5),flush=True)
    for row in comparisons:
        if row['right']=='CapLive' and row['field']=='fg_L200':print(row['left'],'vsCap',round(row['improvement'],6),row['wins'],round(row['loo_lo'],6),flush=True)
    if not (dst/'verified.json').exists():rec.seal(dst,req,files,seconds=time.monotonic()-start)
    rec.verify(dst,req);print('SPLIT_AUDIT',rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--aperture',choices=PARENTS,required=True);p.add_argument('--lock',required=True)
    args=p.parse_args();run(args.aperture,args.lock)

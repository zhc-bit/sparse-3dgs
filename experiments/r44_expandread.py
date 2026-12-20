"""G9-D. Inspect only fixed actions. Independent masks and measured depths never change an action."""
from . import r44_expand as F,r44_rankscore as W,r44_routeread as G8
from .r44_expand import D,G,R,A,B,L,rk,np,sh,rec,Path,torch,argparse,gc,DEV
from .r44_comparecap import N,mean
import math
G8PIN='62124805ca3ed8f6fb7cc6ac5c3f782eb95df6313bcb2813cbf28739f46308cb'
def read(t,h):
    d=F.area(t)/'sealed';rec.match(d/'verified.json',h);q=rec.verify(d)['request']
    assert q['tag']==t and q['lock']==F.LOCK
    for k,x in q['code'].items():rec.match(Path(__file__).parent/k,x)
    p=D.base('route1')/'compareB'/'all';rec.match(p/'verified.json',G8PIN)
    return q,rec.verify(p)['request']['pins']
def choices(n,i,c):
    f=c['zF']>.01;l=c['zL']>.01;b=c['new']
    v=c['support'];none=c['free']==0
    a=f&(v>=1)&none;d=f&(v>=2)&none
    rng=np.random.default_rng(490007+n*1000+i)
    ids=np.flatnonzero(f);alpha=ids[np.lexsort((ids,-c['opacity'][ids]))];rand=rng.permutation(ids)
    def part(k,s):
        z=np.zeros_like(f);z[s[:int(k.sum())]]=True;assert z.sum()==k.sum()
        return z
    groups=[]
    def put(arm,sel,k,second=None):
        if second is None:groups.append((arm,sel,c['z'+k],c['c'+k]));return
        peer,j=second
        groups.append((arm,sel|peer,np.where(sel,c['z'+k],c['z'+j]),np.where(sel[:,None],c['c'+k],c['c'+j])))
    for name,sel,code in [('First',f,'F'),('Large',l,'L'),('Seen',a,'F'),('Two',d,'F'),('Cap',b,'B')]:
        put(name,sel,code);put('NN'+name,sel,'N')
    for suf,q in [('One',a),('Two',d)]:
        put('Alpha'+suf,part(q,alpha),'F');put('Random'+suf,part(q,rand),'F')
    put('Front',f,'F',(b,'B'));put('CapThen',b,'B',(f,'F'));put('SafeThen',b,'B',(a,'F'))
    put('SameF',b&f,'F');put('SameB',b&f,'B');put('SameN',b&f,'N')
    return groups
def score(n,i,c,old,photo,y,mask,m):
    idx=c['px'].astype('i8');p=torch.as_tensor(idx,device=y.device)
    at=lambda x:sh.numpy(x.flatten()[p])
    assert np.all(np.diff(idx)>0)
    measured=at(y).astype('f8');fg=at(mask).astype(bool);valid=fg&(measured>0)
    pos=np.flatnonzero(valid);u=idx[pos];ix=np.searchsorted(old['pixel'],u)
    assert np.array_equal(u,old['pixel'][ix]) and np.array_equal(measured[pos],old['y'][ix])
    assert not old['alpha'][ix].any() and np.array_equal(old['b'][ix],c['new'][pos])
    assert np.array_equal(old['Bz'][ix],c['zB'][pos]) and old['dark'][ix].all()
    hidden=np.zeros_like(valid);hidden[pos]=old['zone'][ix]==2
    vis=np.zeros_like(valid);vis[pos]=old['zone'][ix]>=3
    count=int(m[i,'Full','fg']['n']);before=m[i,'Full','whole'];area=int(before['pixels'])
    assert count==int((mask&(y>0)).sum()) and area==y.numel()
    expected=photo.reshape(-1,3)[p]
    assert np.array_equal(sh.numpy(expected.amax(1)>10./255.)[pos],old['lit'][ix])
    rgb=sh.numpy(expected).astype('f8');e0=np.square(rgb).mean(1)
    size=lambda x:int(x.sum())
    n0=float(before['mse']);t0=int(mask.sum());f0=float(m[i,'Full','fg']['mse'])
    out=[]
    for name,s,z,color in choices(n,i,c):
        msk=valid&s
        assert (z[s]>.01).all()
        err=z.astype('f8')*1000.-measured
        good=msk&(abs(err)<=5.);gross=msk&(abs(err)>20.)
        diff=np.square(color.astype('f8')-rgb).mean(1)-e0
        up=diff< -1.e-12;down=diff>1.e-12
        target=sh.numpy(expected.amax(1)>10./255.)&msk;bright=color.max(1)>1./255.
        ps=-10.*math.log10(n0+diff[s].sum()/area)
        fgps=-10.*math.log10(f0+diff[s&fg].sum()/t0)
        loss=np.minimum(abs(err[msk]),200.)
        out.append(dict(scan=n,camera=i,arm=name,total=count,raw=size(s),valid=size(msk),
            off=size(s&~fg),unknown=size(s&fg&~valid),good=size(good),gross=size(gross),
            early=size(msk&(err< -20.)),late=size(msk&(err>20.)),
            hidden=size(hidden&s),hidOK=size(good&hidden),hidBad=size(gross&hidden),
            visible=size(vis&s),visOK=size(good&vis),visBad=size(gross&vis),
            gain=float((200.-loss).sum()/count),dPSNR=ps-float(before['psnr']),
            dFG=fgps-float(m[i,'Full','fg']['psnr']),target=size(target),fixed=size(target&bright&up),
            wrong=size(target&bright&down),still=size(target&~bright),correct3d=size(target&bright&up&good),
            false3d=size(target&bright&up&gross),degraded=size(down&s)))
    assert len(out)==20
    return out
def report(rows,scope):
    a=[]
    for scan in scope:
        for arm in dict.fromkeys(x['arm'] for x in rows):
            b=[x for x in rows if x['arm']==arm and (scan=='all' or int(x['scan'])==scan)]
            assert len(b)==(84 if scan=='all' else 21)
            numer={k:sum(int(x[k]) for x in b) for k in b[0] if k not in ('scan','camera','arm','dPSNR','dFG','gain')}
            vals={k:mean(float(x[k]) for x in b) for k in ('dPSNR','dFG','gain')}
            positive=[x for x in b if int(x['valid'])>0]
            for key in ('good','gross'):
                vals[key+'Ratio']=mean(int(x[key])/int(x['valid']) for x in positive) if positive else 0.
            a.append(dict(scan=scan,arm=arm,**numer,**vals,views=len(positive)))
    return a
@torch.no_grad()
def run(t,h,out):
    doc,gt=read(t,h);allrows=[];pins={}
    for n in DEV:
        p=F.area(t)/f'scan{n}';rec.match(p/'verified.json',doc['pins'][str(n)])
        q=rec.verify(p)['request'];assert q['scan']==n and q['lock']==F.LOCK
        for k,y in q['code'].items():rec.match(Path(__file__).parent/k,y)
        plan={int(x['camera']):x for x in A.table(p/'summary.csv')}
        d=F.area(t)/out/f'scan{n}';old=D.base('route1')/'compareB'/f'scan{n}'
        rec.match(old/'verified.json',gt[str(n)]);o=rec.verify(old)['request']
        m,_,previous=W.previous('dev',n)
        target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
        bank,_,_,sig=N.bank34(n,DEV,target);views=G.camera(n,'dev')
        assert sig==o['signature']==previous['truth']
        req=dict(scan=n,tag=t,out=out,lock=h,reference=G8PIN,measure=sig,**R.meta(__file__,F.__file__,W.__file__))
        if not (d/'verified.json').exists():
            rec.put(d/'request.json',req);rows=[]
            for i,k,e,im,y,sets in bank:
                if i not in D.IDS:continue
                assert np.array_equal(k,views[i].k) and np.array_equal(e,views[i].e)
                c=rk.arr(p/f'v{i:02d}.npz');assert L.digest(c)==plan[i]['content']
                r=rk.arr(old/f'v{i:02d}.npz')
                rows+=score(n,i,c,r,im,y,sets['fg'][0],m)
            assert len(rows)==21*20
            rec.table(d/'views.csv',rows)
            rec.seal(d,req,[d/'request.json',d/'views.csv'])
        rec.verify(d,req);pins[str(n)]=rec.sha(d/'verified.json')
        allrows+=A.table(d/'views.csv');print('RIM_BENCH',n,len(allrows),flush=True)
        del bank;gc.collect();torch.cuda.empty_cache()
    d=F.area(t)/out/'all';a=report(allrows,['all',*DEV]);rec.table(d/'report.csv',a)
    rec.seal(d,dict(tag=t,lock=h,out=out,pins=pins,**R.meta(__file__,F.__file__)),[d/'report.csv'])
    rec.verify(d);print('RIM_D_SCORED',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag');p.add_argument('lock');p.add_argument('out')
    a=p.parse_args();assert __debug__;R.setup();run(a.tag,a.lock,a.out)

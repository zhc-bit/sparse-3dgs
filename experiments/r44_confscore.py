"""44G5. Only this process can open held sensor images and measured depths."""
from . import r44_confidence as G,r43_score as N,r42_geo as geo
from .r44_confidence import R,P,Q,A,S,rec,np,torch,sh,csv,Path,DEV,TRANSFER,SUBSETS,ARMS,gc,argparse
from .r32_motion import T
from statistics import mean
class Zones(geo.Zones):
    def __init__(self,n):
        assert n in TRANSFER
        self.n=n;E=rec.base(42)/'results/42E'
        pin='092cd7ccee54d68fa8f878f88f18205eae13bef80b1d0a9f3b33fa9fc8155cf8'
        tag=rec.read(E/'transfer-inputs.json',pin)['scenes'][str(n)]
        d=E/f'42B/calibration/scan{n}'
        q=rec.match(d/'aperture.npz',rec.read(d/'check.json',tag)['aperture'])
        with np.load(q,allow_pickle=False) as a:
            self.K,self.E,self.A=[T(a[k],torch.float64) for k in ('K','E','A')]
        self.refs=[];self.hashes={}
        for src in rec.INPUTS:
            z,h=geo.referee(n,src)
            self.refs.append(T(z,torch.float64));self.hashes[str(src)]=h
        self.hashes['projection']=rec.sha(q)
CONTROL='7363a4b06e3e1e0a3c66e259133bbc84929a549af2d3b4eb8206f02e5c3cb072'
H='92725b939de5f5376b20fc43c6104c76930de2c56408a66ba3f9c5999a8afd7a'
def lock(t,h):
    p=G.root(t)/'sealed';rec.match(p/'verified.json',h)
    q=rec.verify(p)['request'];assert tuple(q['arms'])==ARMS and q['tag']==t
    assert set(q['pins'])==set(map(str,SUBSETS[q['group']]))
    for file,z in q['code'].items():rec.match(Path(__file__).parent/file,z)
    return q
def control(n):
    if n in DEV:
        root=S.root('median1')/'evaluation';p=root/'all';ref=CONTROL
        rec.match(p/'verified.json',ref);h=rec.verify(p)['request']['pins'][str(n)];d=root/f'scan{n}'
    else:
        root=rec.base(46)/'results/46H-once/NativeH2';p=root/'report/all';ref=H
        rec.match(p/'verified.json',ref)
        g='0' if n in (55,65,83) else '1';d=root/f'read/scan{n}'
        h=rec.verify(p)['request']['source'][g]['scans'][str(n)]['views']
    rec.match(d/'verified.json',h);rec.verify(d)
    a=A.table(d/'metrics.csv')
    return {(x['arm'],int(x['camera']),x['part']):x for x in a},ref,h
def partitions(n,i,a,y,sel,labels,median,area,choices):
    mask=sel[area];depth=y[area][mask].double()
    pred=median[area][mask].double()*1000.
    delta=pred-depth;err=delta.abs();loss=err.clamp_max(200.)
    proposals=torch.stack([choices[k][mask] for k in ARMS])
    valid=area[sel];z=labels[valid]%8
    assert len(z)==len(err)
    weights=torch.stack([torch.ones_like(z,dtype=torch.bool),*[z==m for m in range(len(geo.ZONES))]])
    assert weights[1:].sum(0).eq(1).all()
    fields=dict(take=proposals,correct=proposals&(err<=5.),gross=proposals&(err>20.),early=proposals&(delta< -5.),
         late=proposals&(delta>5.),gain=proposals*(200.-loss),error=proposals*loss)
    score=sh.numpy((weights.double()@torch.cat(list(fields.values())).double().T).view(len(weights),len(fields),len(ARMS)))
    assert np.max(abs(score[0]-score[1:].sum(0)))<1.e-5
    rows=[]
    for u,m in enumerate(('all',*geo.ZONES)):
        for j,k in enumerate(ARMS):
            row=dict(scan=n,camera=i,arm=k,zone=m,N=len(labels))
            row.update({x:float(s) for x,s in zip(fields,score[u,:,j])})
            rows.append(row)
    return rows
@torch.no_grad()
def run(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats()
    b=lock(t,h);group=b['group'];ss=SUBSETS[group];assert n in ss
    p=G.root(t)/'freeze'/f'scan{n}';rec.match(p/'verified.json',b['pins'][str(n)])
    q=rec.verify(p)['request'];assert q['group']==group and q['scan']==n
    for f,a in q['code'].items():rec.match(Path(__file__).parent/f,a)
    frozen={int(r['camera']):r for r in A.table(p/'sealed.csv')}
    prev,old,pin=control(n)
    src=G.source(n,group);dev=G.device(t,n);assert src.info==q['model'] and dev.sha==q['ptx']
    target=N.target(ss);assert N.ready(ss)==rec.read(target/'eligibility.json')
    bank,_,_,sig=N.bank34(n,ss,target);views=G.camera(n,group)
    zones=geo.Zones(n) if n in DEV else Zones(n)
    assert len(frozen)==len(bank)==25 and set(frozen)==set(views)
    d=G.root(t)/'audit'/f'scan{n}'
    req=dict(tag=t,group=group,scan=n,predictions=h,prior=old,base=pin,masks=zones.hashes,truth=sig,
        **R.meta(__file__,G.__file__,N.__file__,geo.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);allrows=[];regions=[];outside=[]
    compare={'Full':'Full','Cond':'Cond','Cond25':'Cond25'} if n in DEV else {'Full':'Once'}
    for j,(i,k,e,im,y,sets) in enumerate(bank):
        v=views[i];assert np.array_equal(k,v.k) and np.array_equal(e,v.e)
        stat,packed=G.maps(n,i,v,src,dev)
        assert all(str(x)==frozen[i][name] for name,x in stat.items())
        f,median,_,area,gates=packed;fg=sets['fg'][0];sel=fg&(y>0)
        labels=zones.camera(k,e,y.double(),sel)
        zs=partitions(n,i,f,y,sel,labels,median,area,gates);regions+=zs
        grp={z['arm']:z for z in zs if z['zone']=='all'}
        assert len(grp)==len(ARMS)
        errors=lambda c:(c.clamp(0.,1.)-im).square().mean(2)
        olderr=errors(f['rgb']);all_count=int(sel.sum())
        for key,change,z,c in G.render(packed):
            assert torch.equal(f['z'][~change],z[~change]) and torch.equal(f['rgb'][~change],c[~change])
            assert not (change&(f['id']>=0)).any() and (z[change]>.01).all()
            assert int(change.sum())==int(frozen[i][key])
            rows=N.measure(n,key,i,0.,c,z,f['alpha'],im,y,sets)
            for r in rows:
                if key in compare:
                    u=prev[compare[key],i,r['part']]
                    for col in ('psnr','n','L200','L5','miss','within5'):
                        assert abs(float(u[col])-r[col])<1.e-5,(n,i,key,col,u[col],r[col])
                r.pop('mean_alpha')
            active,=[r for r in rows if r['part']=='fg'];assert active['n']==all_count
            if key=='Full':baseline=active
            gr=grp[key]
            assert baseline['miss']-active['miss']==gr['take'] and active['within5']-baseline['within5']==gr['correct']
            assert abs(gr['gain']/all_count-baseline['L200']+active['L200'])<1.e-6
            cnt=int(change.sum());off=int((change&~fg).sum());outside_err=float(((errors(c)-olderr)*(~fg)).double().sum())
            unknown=int((change&fg&~sel).sum())
            assert cnt==off+unknown+gr['take']
            outside.append(dict(scan=n,camera=i,arm=key,rays=fg.numel(),fill=cnt,off=off,no_gt=unknown,outside_delta=outside_err))
            allrows+=rows
        if (j+1)%10==0:print('RAY_SCORE',n,j+1,round(R.now()-start,3),flush=True)
        del packed,f,median,area,gates
    files=[d/'request.json']
    for name,x in [('metrics',allrows),('external',outside),('regions',regions)]:
        p=d/(name+'.csv');rec.table(p,x);files.append(p)
    rec.seal(d,req,files,seconds=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('RAY_DONE',n,rec.sha(d/'verified.json'),flush=True)
def report(t,h):
    book=lock(t,h);ns=SUBSETS[book['group']];u=G.root(t)/'audit';pins={};scores=[];regions=[]
    def average(rows,cols,match):
        a=[x for x in rows if all(x[k]==v for k,v in match.items())]
        assert len(a)==len(ns) and set(x['scan'] for x in a)==set(ns)
        return dict(**match,**{k:mean(x[k] for x in a) for k in cols})
    for n in ns:
        p=u/f'scan{n}';q=rec.verify(p)['request']
        assert q['predictions']==h and q['prior']==(CONTROL if n in DEV else H) and q['scan']==n and q['tag']==t
        pins[str(n)]=rec.sha(p/'verified.json')
        a=A.table(p/'metrics.csv');b=A.table(p/'external.csv');z=A.table(p/'regions.csv')
        for k in ARMS:
            r=dict(scan=n,arm=k)
            for part in ('fg','whole'):
                group=[x for x in a if x['arm']==k and x['part']==part]
                assert len(group)==25==len({x['camera'] for x in group})
                for v in ('L5','L200','psnr','ssim'):r[part+'_'+v]=mean(float(x[v]) for x in group)
                for v in ('miss','within5','late','early'):r[part+'_'+v]=mean(int(x[v])/int(x['n']) for x in group)
            group=[x for x in b if x['arm']==k];assert len(group)==25
            for v in ('fill','off','outside_delta','no_gt'):r[v]=mean(float(x[v])/int(x['rays']) for x in group)
            scores.append(r)
        for key,code in sorted(set((x['arm'],x['zone']) for x in z)):
            group=[x for x in z if x['arm']==key and x['zone']==code]
            assert len(group)==25==len({x['camera'] for x in group})
            r=dict(scan=n,arm=key,zone=code)
            for col in group[0]:
                if col not in r and col not in ('N','camera'):r[col]=mean(float(x[col])/int(x['N']) for x in group)
            regions.append(r)
    means=[average(scores,[k for k in scores[0] if k not in ('scan','arm')],dict(arm=a)) for a in ARMS]
    groups=[average(regions,[k for k in regions[0] if k not in ('scan','arm','zone')],dict(arm=a,zone=b))
            for a,b in sorted(set((x['arm'],x['zone']) for x in regions))]
    for n in ns:
        match=[x['fill'] for x in scores if x['scan']==n and x['arm'] in ('Entry','TopA','Random')]
        assert len(match)==3 and len(set(match))==1
    d=u/'all';req=dict(tag=t,seal=h,group=book['group'],pins=pins,**R.meta(__file__,G.__file__))
    files=[]
    for k,data in [('scenes',scores),('events',regions),('average',means),('regions',groups)]:
        f=d/(k+'.csv');rec.table(f,data);files.append(f)
    rec.seal(d,req,files);rec.verify(d,req)
    print('SUPPORT_REPORT',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['score','report'])
    p.add_argument('--tag',required=True);p.add_argument('--pin',required=True)
    a=p.parse_args();assert __debug__
    if a.action=='report':report(a.tag,a.pin)
    else:
        R.setup()
        group=lock(a.tag,a.pin)['group']
        for n in SUBSETS[group]:run(n,a.tag,a.pin);gc.collect();torch.cuda.empty_cache()

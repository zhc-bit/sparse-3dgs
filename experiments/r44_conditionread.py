"""44G3d independent scoring with a locked candidate raster and exact same-ray controls."""
from . import r44_conditional as C,r44_sparseread as B
from .r44_conditional import R,P,Q,M,A,S,J,torch,np,sh,csv,rec,Path,DEV,argparse,ARMS,gc
from statistics import mean
N=B.N
DATA='ae7c933a031b1112416d747aac224e5f533a6c627f6470eb5442545213055eb4'
def book(t,h):
    p=S.root(t)/'condition/sealed';rec.match(p/'verified.json',h)
    req=rec.verify(p)['request'];assert req['selection']==M.GUARD and req['tag']==t
    for k,x in req['code'].items():rec.match(Path(__file__).parent/k,x)
    return req
def zone(maps,sel,y,labels,n,i):
    main,aux,use,med,exp,_=maps
    d=y[sel].double();a=main['alpha'][sel];missing=main['id'][sel]<0
    mask=use[sel];assert not (mask&~missing).any()
    err=lambda z:(z[sel].double()*1000.-d)
    ranges={'all':missing,'none':missing&(a==0),'low':mask&(a<.25),'high':mask&(a>=.25),'invalid':missing&(a>0)&~mask}
    for j,k in enumerate(B.ZONES[1:]):ranges[k]=missing&((labels%8)==j)
    base=torch.stack(list(ranges.values())).double()
    assert (base[1:5].sum(0)==missing).all() and (base[5:].sum(0)==missing).all()
    def stat(z,hit):
        delta=err(z);loss=delta.abs().clamp_max(200.)
        return dict(take=hit,correct=hit&(loss<=5.),gross=hit&(loss>20.),gain=hit*(200.-loss),
            early=hit&(delta< -5.),late=hit&(delta>5.),error=hit*loss)
    rows=[];ex=stat(exp,mask);cd=stat(med,mask)
    def add(key,x):
        t=sh.numpy(base@torch.stack([torch.ones_like(d),*x.values()],1).double())
        assert max(abs(t[0]-t[1:5].sum(0)))<1.e-5 and max(abs(t[0]-t[5:].sum(0)))<1.e-5
        for code,r in zip(ranges,t):
            rows.append(dict(scan=n,camera=i,zone=code,arm=key,N=len(d),miss=float(r[0]),**{k:float(z) for k,z in zip(x,r[1:])}))
    add('Mean',ex);add('Cond',cd)
    for k,v in aux.items():
        chosen=missing&(v['z'][sel]>.01)
        add('Sp'+k,stat(v['z'],chosen))
        same=chosen&mask
        add('SpCommon'+k,stat(v['z'],same));add('MeanCommon'+k,stat(exp,same));add('CondCommon'+k,stat(med,same))
        add('Mix'+k,stat(torch.where(use&(main['alpha']>=.25),med,v['z']),chosen|(mask&(a>=.25))))
    return rows
def old(n):
    r=S.root('guard1')/'read';rec.match(r/'all/verified.json',DATA)
    p=r/f'scan{n}';rec.match(p/'verified.json',rec.verify(r/'all')['request']['scans'][str(n)])
    rec.verify(p)
    return {(x['arm'],int(x['camera']),x['part']):x for x in A.table(p/'metrics.csv')}
@torch.no_grad()
def run(n,t,h):
    start=R.now();torch.cuda.reset_peak_memory_stats();q=book(t,h)
    d=C.gate(S.root,n,t);rec.match(d/'verified.json',q['pins'][str(n)])
    r=rec.verify(d)['request']
    for k,x in r['code'].items():rec.match(Path(__file__).parent/k,x)
    manifest={int(z['camera']):z for z in A.table(d/'sealed.csv')};assert len(manifest)==25
    prev=old(n);X,arms,ctx,dev=C.source(n,t);assert r['ptx']==dev.sha
    rt=N.target(DEV);assert N.ready(DEV)==rec.read(rt/'eligibility.json')
    cameras=Q.views(n);bank,_,_,hh=N.bank34(n,DEV,rt);zones=N.geo.Zones(n)
    assert len(bank)==25 and set(cameras)==set(manifest)
    p=S.root(t)/'evaluation'/f'scan{n}'
    req=dict(tag=t,scan=n,seal=h,old=DATA,ptx=dev.sha,camera=hh,labels=zones.hashes,**R.meta(__file__,C.__file__,B.__file__,N.__file__))
    if (p/'verified.json').exists():rec.verify(p,req);return
    rec.put(p/'request.json',req)
    rows=[];stats=[];outside=[]
    for j,(i,k,e,im,y,sets) in enumerate(bank):
        v=cameras[i];assert np.array_equal(k,v.k) and np.array_equal(e,v.e)
        proof,maps=C.maps(v,X,arms,ctx,dev)
        assert all(str(x)==manifest[i][key] for key,x in proof.items())
        fg=sets['fg'][0];sel=fg&(y>0);labels=zones.camera(k,e,y.double(),sel);ref=maps[0]
        z=zone(maps,sel,y,labels,n,i)
        lut={x['arm']:x for x in z if x['zone']=='all'}
        main={}
        for key,a in C.predict(maps):
            change=(ref['id']<0)&(a['z']>.01)
            assert torch.equal(ref['z'][~change],a['z'][~change]) and torch.equal(ref['rgb'][~change],a['rgb'][~change])
            # Alpha is not a prediction of the alternative depth rule. Keep the parent's value for statistics.
            rs=N.measure(n,key,i,0.,a['rgb'],a['z'],ref['alpha'],im,y,sets)
            for u in rs:
                if key in ('Full','SpA','SpC'):
                    prior=prev[dict(Full='Full',SpA='RawAdjoint',SpC='RawClear')[key],i,u['part']]
                    assert all(abs(float(prior[k0])-u[k0])<1.e-5 for k0 in ('psnr','n','L200','L5','miss','within5'))
                if u['part']=='fg':main[key]=u
                u.pop('mean_alpha')
            f=main['Full'];b=main[key]
            assert f['miss']-b['miss']==int(change[sel].sum()) and b['within5']>=f['within5']
            if key in lut:
                v0=lut[key];assert v0['correct']==b['within5']-f['within5']
                assert abs(v0['gain']/f['n']-f['L200']+b['L200'])<1.e-6
            mse=lambda r:(r['rgb'].clamp(0.,1.)-im).square().mean(2)
            outside.append(dict(scan=n,camera=i,arm=key,rays=fg.numel(),fill=int(change.sum()),off=int((change&~fg).sum()),
                outside_delta=float(((mse(a)-mse(ref))*(~fg)).double().sum()),no_gt=int((change&fg&~sel).sum())))
            rows+=rs
        stats+=z
        if (j+1)%10==0:print('COND_SCORE',n,j+1,round(R.now()-start,2),flush=True)
    files=[p/'request.json']
    for k,z in [('metrics',rows),('regions',stats),('external',outside)]:
        f=p/(k+'.csv');rec.table(f,z);files.append(f)
    rec.seal(p,req,files,wall=R.now()-start,peak=torch.cuda.max_memory_allocated());rec.verify(p,req)
def report(t,h):
    book(t,h);u=S.root(t)/'evaluation';pins={};scores=[];regions=[]
    for n in DEV:
        p=u/f'scan{n}';q=rec.verify(p)['request']
        assert q['seal']==h and q['old']==DATA and q['scan']==n and q['tag']==t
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
    means=[B.average(scores,[k for k in scores[0] if k not in ('scan','arm')],dict(arm=a)) for a in ARMS]
    groups=[B.average(regions,[k for k in regions[0] if k not in ('scan','arm','zone')],dict(arm=a,zone=b))
            for a,b in sorted(set((x['arm'],x['zone']) for x in regions))]
    for suffix in ('A','C'):
        for code in ['all','blocked','outside']:
            r=[x for x in groups if x['zone']==code and x['arm'].endswith('Common'+suffix)]
            assert len(r)==3 and len(set(x['take'] for x in r))==1
    d=u/'all';req=dict(tag=t,seal=h,prior=DATA,pins=pins,**R.meta(__file__,C.__file__))
    files=[]
    for k,data in [('scenes',scores),('events',regions),('average',means),('regions',groups)]:
        f=d/(k+'.csv');rec.table(f,data);files.append(f)
    rec.seal(d,req,files);rec.verify(d,req)
    print('COND_FINISH',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=('score','report'))
    p.add_argument('--tag',default='median1');p.add_argument('--seal',required=True);a=p.parse_args();assert __debug__
    if a.step=='report':report(a.tag,a.seal)
    else:
        R.setup();R.renderer.check_id()
        for n in DEV:run(n,a.tag,a.seal);gc.collect();torch.cuda.empty_cache()

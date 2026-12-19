"""44G2: matched K versus native K, full SH3 appearance, all visible-depth events.
This is target-side attribution, never emits per-ray actions for reconstruction.
"""
from . import r44_nativefield as F,r44_interval as G
from .r44_interval import M,N,B,R,rec,sh,L,gc,torch,np,time,argparse,mean,Path,csv
from unittest.mock import patch
PROOF='a5ba1d051a81ba8fe51243bc9d17948f364f6743d2de5e2a2cab313e22411ef9'
ARM=('K','Native')
ZONE=N.geo.ZONES
def parse(p):
    with p.open() as f:return list(csv.DictReader(f))
def site(n,t):return R.location(n,t,'44G-full-events')
def hue(n):
    o=rec.base(46)/'results/43G-reads/order1';p=o/'all'
    rec.match(p/'verified.json',PROOF)
    r=rec.verify(p)['request'];assert r['fits']==F.TRAIN
    a=o/f'scan{n}';rec.match(a/'verified.json',r['reads'][str(n)])
    d=rec.verify(a);assert d['request']['lock']==F.TRAIN
    z={int(x['view']):x['rgb'] for x in parse(a/'hash.csv') if x['arm']=='SH3'}
    assert len(z)==25
    return z
def load(n,key):
    d,_,h,*_=R.eq.state(n,key)
    p,i=N.read_parent(n,key,dict(field=h['field']))
    return p,i,sh.tensors(sh.read(d/'field.npz'))
def sections(n,v,old,pred,part,labels,mask,y,angle,lock,raw):
    mid=pred['id'][mask].long()
    z=pred['z'][mask].double()*1000;other=old['z'][mask].double()*1000
    gt=y[mask].double()
    err=lambda a:torch.where(a>.01,(a-gt).abs().clamp_max(200.),200.)
    u=err(other);w=err(z);fix=u-w;miss=mid<0
    assert torch.equal(miss,z==0.)
    rows={}
    rows['all']=torch.ones_like(miss)
    for j,key in enumerate(ZONE):rows['zone_'+key]=(labels%8)==j
    rows['absent']=miss
    positive=mid.clamp_min(0)
    for key in ('stable2','conflict','weak','unknown','hidden'):
        rows['surface_'+key]=(~miss)&part[key][positive]
    for i in range(4):rows['seen'+str(i)]=(~miss)&(part['seen'][positive]==i)
    for key,m in [('close',angle>=.95),('oblique',(angle>=.5)&(angle<.95)),('grazing',(angle>=-.05)&(angle<.5)),('reverse',angle<-.05)]:
        rows['orientation_'+key]=(~miss)&m[positive]
    B=raw[0]
    assert B.shape==(len(z),16)
    bad=(mid!=B[:,1].long())|((~miss)&((B[:,0].double()-z).abs()>.05))
    no=bad|((~miss)&lock[positive])
    gain=lambda j:torch.where(no,0.,(w-B[:,j]).clamp_min(0.))
    vals=dict(n=torch.ones_like(w),matched=u,native=w,gain=fix,positive=fix.clamp_min(0.),negative=(-fix).clamp_min(0.),
        oldmiss=(other==0),miss=miss,recovered=(other==0)&~miss,newmiss=(other>0)&miss,
        saved=(u>5)&(w<=5),hurt=(u<=5)&(w>5),H20=(u<=20)&(w>20),
        early=(~miss)&(z<gt-20),late=(~miss)&(z>gt+20),earlyloss=w*((~miss)&(z<gt-20)),
        free=gain(4),decrease=gain(3),weak_decrease=gain(6),increase=gain(2),weak=gain(7))
    s=torch.stack(list(rows.values())).double()
    for keys in (list(rows)[1:7],list(rows)[7:13],['absent']+list(rows)[13:17],['absent']+list(rows)[17:]):
        assert torch.all(sum(rows[x].int() for x in keys)==1)
    z=sh.numpy(s@torch.stack(list(vals.values()),1).double())
    return [dict(scan=n,camera=v,N=len(mid),group=k,**{a:b for a,b in zip(vals,line)}) for line,k in zip(z,rows)]
def direction(v,X,part,normal):
    # Resolve arbitrary surfel normal sign by the camera with largest contribution.
    # No training contribution falls back to the generating source lattice.
    C=torch.as_tensor(np.stack([R.P.center(e) for e in X.E]),device='cuda',dtype=torch.float32)
    mode=torch.argmax(part['weight'],0)
    mode=torch.where(part['weight'].amax(0)>0,mode,torch.arange(len(mode),device='cuda')//(504*672))
    ray=lambda c:torch.nn.functional.normalize(c-X.obj['xyz'],dim=1)
    x=(ray(C[mode])*normal).sum(1)
    cur=torch.as_tensor(R.P.center(v.e),device='cuda',dtype=torch.float32)
    return (ray(cur)*normal).sum(1)*torch.where(x<0,-1.,1.)
@torch.no_grad()
def trial(n,t,pin):
    t0=R.now();torch.cuda.reset_peak_memory_stats()
    X,w=F.restore(n,'full3',pin);rgb=hue(n);hist={k:load(n,k) for k in ARM}
    rt=N.target(rec.DEV);assert N.ready(rec.DEV)==rec.read(rt/'eligibility.json')
    bank,_,_,hh=N.bank34(n,rec.DEV,rt)
    zones=N.geo.Zones(n)
    assert len(bank)==25 and all(hh==i['request']['proof'] and zones.hashes==i['request']['source'] for _,i,_ in hist.values())
    seals={k:rec.sha(p/'verified.json') for k,(p,_,_) in hist.items()}
    req=dict(scan=n,tag=t,training=F.TRAIN,support=pin,prior=seals,profile=F.CONFIG,source=PROOF,
        truth=zones.hashes,cameras=hh,**R.meta(__file__,F.__file__,G.__file__,G.O.__file__,N.__file__,B.__file__))
    d=site(n,t)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    dev=G.engine(n,t)
    if n==24:G.test(dev)
    part={k:torch.as_tensor(v,device='cuda') for k,v in w.items()};lock=part['stable2']
    normal=torch.as_tensor(L.frames(X.s.field['quat'])[:,:,2].copy(),device='cuda',dtype=torch.float32)
    assert normal.shape==(len(lock),3)
    record=[];paired=[];checks=[];kernel=G.solve
    for j,(camera,k,e,im,y,sets) in enumerate(bank):
        v=R.P.View('score',k,e,1200,1600,'readout',-1);proof={};f=f'v{camera:02d}/verified.json'
        for key,(p,r,_) in hist.items():
            proof[key]=rec.read(p/f,r['files'][f]);assert proof[key]['view']==camera
        before=R.render(hist['K'][2],v)
        for key,h in proof['K']['sha'].items():assert N.msha(before[key])==h
        expected=dict(proof['Native']);expected['sha']=dict(expected['sha'],rgb=rgb[camera])
        cam,field=R.forward(X.obj,v);pred=B.render(v,cam,field)
        mask=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),mask)
        raw=[]
        def audit(*args):
            out=kernel(*args);raw.append(out[mask.flatten()].clone());return out
        with patch.object(G,'solve',audit):
            rows,meta=G.compare(dev,n,v,field,pred,expected,y,mask,labels,lock)
        assert meta['camera']==camera and len(raw)==1
        detail=sections(n,camera,before,pred,part,labels,mask,y,direction(v,X,part,normal),lock,raw)
        prior,=[r for r in proof['K']['metrics'] if r['part']=='fg']
        head=detail[0];den=head['N']
        assert abs(head['matched']/den-prior['L200'])<1.e-5 and head['oldmiss']==prior['miss']
        assert abs(head['native']-rows[0]['l200'])<1.e-5 and abs(head['free']-rows[0]['free_on'])<1.e-5
        record+=rows;paired+=detail;checks.append(meta)
        if j%5==4:print('GX_CAM',n,j+1,round(R.now()-t0,1),flush=True)
    files=[d/'request.json']
    for name,table in [('bounds',record),('slices',paired),('replay',checks)]:
        p=d/(name+'.csv');rec.table(p,table);files.append(p)
    rec.seal(d,req,files,driver=dev.sha,seconds=R.now()-t0,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
    print('GX_SEALED',n,rec.sha(d/'verified.json'),flush=True)
def lock(t,pin):
    dest=rec.checked(rec.base(44)/'results/44G-full-lock'/t)
    books={};files=[]
    for field in ('bounds','slices'):
        by=[]
        for n in F.DEV:
            d=site(n,t);q=rec.verify(d)
            assert q['request']['support']==pin and q['request']['scan']==n
            books[str(n)]=rec.sha(d/'verified.json')
            raw=parse(d/(field+'.csv'));cols=list(raw[0])[4:]
            for group in dict.fromkeys(r['group'] for r in raw):
                r=[x for x in raw if x['group']==group]
                assert len(r)==25==len(set(z['camera'] for z in r))
                by.append(dict(scan=n,group=group,**{k:mean(float(x[k])/int(x['N']) for x in r) for k in cols}))
        pooled=[]
        for group in dict.fromkeys(r['group'] for r in by):
            a=[x for x in by if x['group']==group];assert len(a)==4
            pooled.append(dict(scan=0,group=group,**{k:mean(x[k] for x in a) for k in cols}))
        p=dest/(field+'.csv');rec.table(p,by+pooled);files.append(p)
        print('GX_MEAN',field,*[round(pooled[0][k],7) for k in (('l200','free_on','down_on','weak_on') if field=='bounds' else ('matched','native','gain','free'))],flush=True)
    req=dict(tag=t,checks=books,prior=PROOF,support=pin,**R.meta(__file__,F.__file__,G.__file__))
    rec.seal(dest,req,files);rec.verify(dest,req)
    print('GX_LOCK',rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['read','seal'])
    p.add_argument('--pin',required=True);p.add_argument('--tag',default='range2')
    p.add_argument('--scan',nargs='+',type=int,choices=F.DEV,default=list(F.DEV))
    a=p.parse_args()
    if a.action=='seal':lock(a.tag,a.pin)
    else:
        R.setup();N.cv2.setNumThreads(1);N.renderer.check_id()
        for n in a.scan:trial(n,a.tag,a.pin);gc.collect();torch.cuda.empty_cache()

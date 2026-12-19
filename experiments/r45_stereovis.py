"""R45A6 verify independent paired-source points and route upper bounds, before depth readout."""
from . import r45_epipolar as Epi,r45_dense as D
from .r45_epipolar import A,C,P,R,rec,L,rk,sh,SOURCES,PINS,triangulate,np,cv2,argparse,time,gc,Path
from .r45_calibration import torch,cKDTree,state,spread,routes
REACH='33b3b8c326488dc53456b95f14f04cff07137ea032f956cd01005904180b186d'
STEREO='6039677bf30e008b19fd7f168a7d7993f3108820b9931074f120d4c154768264'
def place(n,t):return A.path(n,t,'45A-paired')
def book(t):
    assert t.isalnum()
    return rec.checked(rec.base(45)/'results'/'45A-paired-lock'/t)
def sources(n,h):
    d=Epi.book('stereo1');rec.match(d/'verified.json',STEREO)
    p=Epi.folder(n,'stereo1');rec.match(p/'verified.json',rec.verify(d)['request']['book'][str(n)])
    q=rec.verify(p);ep=rk.arr(p/'stereo.npz');assert L.digest(ep)==q['identity']
    m=rec.base(44)/'results/44E-balls-lock/reach1'
    rec.match(m/'verified.json',REACH);ref=rec.verify(m)['request']['book'][str(n)]
    p=rec.base(44)/f'results/44E-balls/scan{n}/reach1'
    rec.match(p/'verified.json',ref);v=rec.verify(p)
    g=rk.arr(p/'balls.npz');assert L.digest(g)==v['identity']
    assert np.array_equal(g['old'],h['centres']) and np.array_equal(g['xyz'],h['x'][g['centres']])
    d=A.path(n,'routes1');rec.match(d/'verified.json',PINS[str(n)]);rec.verify(d)
    old=rk.arr(d/'poses.npz')
    f=A.path(n,'triang1','45A-triangulation');rec.match(f/'verified.json',D.SPARSE[str(n)]);rec.verify(f)
    sparse=rk.arr(f/'calibration.npz')
    return ep,g,old,sparse
def offered(data,key,name,real,part,K,E,ref):
    i,j=[q for q in range(3) if q!=ref];prefix=f'r{key}_'
    get=lambda k:data[prefix+k]
    x=get('x');ok=get('good');err=get('err')
    masks=[state(x,o,k,e,part['stable2']) for o,k,e in zip(real,K,E)]
    v=masks[ref];hidden=ok&v['behind'];front=hidden&v['front']
    accepted=front&masks[i]['same']&masks[j]['same']
    if name=='SIFT':
        assert np.array_equal(accepted,get('accepted'))
        coherent=accepted;order=err
    else:
        coherent=D.supported(x,accepted)>=3
        order=err+get('mutual')+.5*(1.-get('ncc'))
    return x,coherent&accepted,order,dict(total=len(x),triangulated=int(ok.sum()),hidden=int(hidden.sum()),stable=int(front.sum()),
               dual=int(accepted.sum()),coherent=int((coherent&accepted).sum()))
def support(flags):
    return (flags[1:10].sum(0)>=2)&flags[10:].any(0)&~flags[0]
@torch.no_grad()
def run(n,t):
    t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
    X,part,h,root=A.source(n);ep,new,old,sp=sources(n,h)
    K,E,_,_=Epi.pull(n);matched=[x for x in X.actual if x.key.startswith('matched-')]
    assert np.array_equal(E,X.E) and all(np.array_equal(v.k,k) for v,k in zip(matched,K))
    d=place(n,t);req=dict(scan=n,tag=t,primary=PINS[str(n)],prior=D.SPARSE[str(n)],inputs=root,stereo=STEREO,
        location=REACH,generated=0,**A.meta(__file__,C.__file__,Epi.__file__,D.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    p,o,*_=A.probes(X,dict(h,centres=new['centres']),part)
    points=np.stack([old['probes'],p]);covered=np.stack([old['occluded'],o])
    vis=[R.cpu(R.render(X.obj,v)) for v in matched]
    obs=[];axes=[];summaries=[];stored=dict(points=points,covered=covered);weights=[]
    cloud=cKDTree(sh.numpy(X.obj['xyz']).astype('f8'))
    for ref in (1,0,2):
        key=SOURCES[ref]
        k,cams,paths,_,_=routes(n,ref,X,matched[ref])
        if ref==1:assert np.array_equal(cams,old['E']) and np.array_equal(k,old['K'])
        poses=np.stack([P.center(e) for e in cams.reshape(-1,4,4)])
        clearance=cloud.query(poses,k=1,workers=2)[0].reshape(12,16)
        ids=np.where(part['stable2']&part['stable'][ref])[0];ids=ids[::max(1,len(ids)//16000)]
        anchor=sh.numpy(X.obj['xyz'])[ids].astype('f8')
        check=[];sam=[points.reshape(-1,3),anchor];pos=sum(map(len,sam))
        for method,data in [('SIFT',sp),('SGM',ep)]:
            xyz,ok,order,diag=offered(data,key,method,vis,part,K,E,ref)
            for j,label in enumerate(('Density','Opportunity')):
                away=cKDTree(points[j,:,0]).query(xyz)[0]>.030
                ix=spread(xyz,ok&away,order);x=xyz[ix]
                if not j and method=='SIFT':assert np.array_equal(ix,data[f'r{key}_selected'])
                name=f'r{key}_{method}_{label}'
                stored[name+'_xyz']=x;stored[name+'_index']=ix;sam.append(x)
                sl=slice(pos,pos+len(ix));pos+=len(ix)
                ds=dict(scan=n,ref=key,method=method,group=label)
                summaries.append(dict(**ds,**diag,isolated=len(ix),C=len(ix[::2]),T=len(ix[1::2])))
                check.append((name,j,ds,sl))
        samples=np.concatenate(sam);liveall=np.zeros((12,16,240),bool);uvall=np.zeros((12,16,240,2))
        show=np.zeros((12,16,len(samples)-240-len(anchor)),bool);base=240+len(anchor)
        for i,item in enumerate(paths):
            counts=[];bins=[]
            for l,e in enumerate(cams[i]):
                uv,z=P.project(samples,k,e)
                img=R.render(X.obj,P.View('lookup',k,e,576,1024,'explore',key))
                inside,dep=A.sample(uv,z,img,128,768,576)
                ok=inside&((dep<=.01)|(z-dep<=.005))
                liveall[i,l]=ok[:240];uvall[i,l]=uv[:240];show[i,l]=ok[base:]
                aux=inside&(dep>.01)&(abs(dep-z)<=.005);xy=uv[240:base][aux[240:base]]
                ix=np.floor((xy+.5-[128.,0.])/192.).astype(int)
                counts.append(len(xy));bins.append(len(np.unique(ix,axis=0)))
            item.update(anchors_min=min(counts),bins_min=min(bins),legal=int(min(counts)>=64 and min(bins)>=6 and clearance[i].min()>.03))
        chosen=A.retain(paths)
        if ref==1:
            assert list(old['selected'])==chosen
            assert np.array_equal(liveall[:,:,:120].reshape(12,16,24,5),old['clear'])
        stored[f'r{key}_target']=liveall;stored[f'r{key}_poses']=cams;stored[f'r{key}_K']=k
        for name,j,ds,sl in check:
            f=show[:,:,sl.start-base:sl.stop-base];stored[name+'_clear']=f
            if j==0 and ds['method']=='SIFT':assert np.array_equal(f,sp[f'r{key}_exposed'][:,:,24:])
            for i,row in enumerate(paths):
                tags=f[i];cal=support(tags[:,::2]);test=support(tags[:,1::2])
                paired=tags[:,::2][:,cal].any(1)
                flags=liveall[i].reshape(16,2,24,5)[:,j];uv=uvall[i].reshape(16,2,24,5,2)[:,j]
                c=flags[:,:,0]
                valid=(c[1:10].sum(0)>=2)&c[10:].any(0)&covered[j,:,0]
                jointly=valid&(c[1:10]&paired[1:10,None]).any(0)&(c[10:]&paired[10:,None]).any(0)
                sep=np.linalg.norm(uv[:,:,1:]-uv[:,:,0:1],axis=3)
                pair=c[:,:,None]&flags[:,:,1:]&covered[j,:,1:][None]&covered[j,:,0][None,:,None]
                split=(pair[1:10].sum(0)>=2)&pair[10:].any(0)&((pair&(sep>=4.)).sum(0)>=2)
                ready=jointly&bool(test.any())
                obs.append(dict(**ds,route=i,frozen=int(i in old['selected']),actual=int(i in chosen),legal=row['legal'],
                    visible=int(valid.sum()),C=int(cal.sum()),T=int(test.sum()),joint=int(jointly.sum()),both=int(ready.sum()),
                    resolved=int((ready&split.any(1)).sum()),taskBits=sum(1<<int(x) for x in np.flatnonzero(ready))))
        print('EPIPATH',n,key,len(chosen),[v['isolated'] for v in summaries[-4:]],flush=True)
    assert len(obs)==144 and len(summaries)==12
    rec.table(d/'summary.csv',summaries);rec.table(d/'routes.csv',obs)
    rk.pack(d/'audit.npz',**stored);assert L.digest(stored)==L.digest(rk.arr(d/'audit.npz'))
    rec.seal(d,req,[d/f for f in ('request.json','summary.csv','routes.csv','audit.npz')],identity=L.digest(stored),
        seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('PAIR_READY',n,rec.sha(d/'verified.json'),flush=True)
def seal(t):
    d=book(t);pins={}
    for n in rec.DEV:
        p=place(n,t);v=rec.verify(p);req=v['request']
        assert req['scan']==n and req['commit']==A.meta()['commit'] and req['location']==REACH and req['stereo']==STEREO
        pins[str(n)]=rec.sha(p/'verified.json')
    req=dict(tag=t,pins=pins,**A.meta(__file__));rec.put(d/'request.json',req);rec.seal(d,req,[d/'request.json'])
    rec.verify(d,req);print('PAIR_SEAL',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',type=int,choices=rec.DEV,nargs='+')
    p.add_argument('--seal',action='store_true');a=p.parse_args();cv2.setNumThreads(1)
    if a.seal:assert not a.scan;seal(a.tag)
    else:
        assert a.scan
        R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()

"""44G8-M. Seal full-frame hole readout before target decoding; source geometry only."""
from . import r44_gardenfit as J,r44_mipkread as H,r44_confidence as G
from .r44_mipkread import T,N,C,B,Q,A,K,sh,rec,torch,np,Path,math,argparse
from .r44_mipdata import dest,base
from types import SimpleNamespace as NS
import gc,time
BS={3:'4a1eb8a8a8edf47c8a508fe27259b4d429d930f1bd0722be015c27b58c16b848',
    5:'b7923d7297ead2f423f580e018cfa3d7d2af57f2d6aafbb207a25f21161c2abd'}
SCENES=('bonsai','garden')
METHODS=('K','Cond','Alpha25','Support','Top','Random','Black')
SEED=440807
def root(scene,tag):
    assert scene in SCENES and tag.isalnum()
    return rec.checked(base()/'proposals'/scene/tag)
def digest(q):return B.sha(sh.numpy(q))
def record(folder,a):
    # Only hashed metadata. No target image or stored prediction is used to select a pixel.
    d=dest(folder);h=rec.read(d/'test/verified.json')['request']
    info=J.posed() if folder=='garden' else B.data.posed(folder,a)
    assert h['scene']==folder and h['lock']==a and h['part']=='test' and h['views']==info['views'][N:]
    assert len(h['views'])==10 and len(set(x['name'] for x in info['views']))==10+N
    return list(zip(h['views'],h['sizes']))
def model(scene,h):
    pin=J.trainpin() if scene=='garden' else K['pin']
    d=Q.folder(scene,'compact2');rec.match(d/'verified.json',h)
    if scene=='bonsai':
        assert h==BS[N]
        geo,params,doc,draw=H.read_model('compact2',h)
    else:
        doc=rec.verify(d);q=doc['request']
        assert all(q[k]==v for k,v in J.preset('compact2').items())
        spec=rec.read(d/'field.json')
        assert spec['order']==3 and spec['views']==N and spec['geometry']==q['geometry']
        assert spec['sizes']==doc['stats'] and spec['count']==N*448*672
        for k,m in spec['files'].items():rec.match(d/k,m)
        with np.load(d/'geometry.npz',allow_pickle=False) as f:geo=sh.tensors(dict(f))
        params=C.stream(d/'angles.bin',spec['count'],q['geometry'])
        draw=C.runner(C.load(),geo['xyz'],params)
    q=doc['request'];assert q['scene']==scene and q['degree']==3 and q['step']==24 and q['lam']==.035
    assert q['geometry']==sh.geo_digest(geo) and q['pin']==pin and len(geo['xyz'])==N*448*672
    assert doc['stats']['literal']==0 and set(geo)==set(sh.GEOMETRY)
    _,src=Q.read(scene,pin,images=False);assert q['source']==src
    return pin,src,geo,draw
def sources(geo,draw,src):
    z=[];e=np.array(src['E']);t=src['unit']
    hw=rec.read(dest(src['scene'])/'train/verified.json')['request']['sizes'];assert len(hw)==N
    k=np.array([Q.cal.resize(np.array(j),u,(448,672)) for j,u in zip(src['K'],hw)])
    for a,b in zip(k,e):
        _,frame=H.direct(geo,draw,a,b,448,672)
        z.append(frame['z'])
    return k,e,torch.stack(z,0).contiguous()
def assess(P,src):
    k,e,img=src;h,w=img.shape[1:];assert len(img)==N and N in (3,5)
    cast=lambda x:torch.as_tensor(x,dtype=torch.float64,device=P.device)
    K0=cast(k);E=cast(e)
    vote=[];free=[];seen=[]
    for j in range(N):
        u=P@E[j,:3,:3].T+E[j,:3,3]
        z=u[:,2];q=u@K0[j].T
        x,y=(q[:,:2]/z.clamp_min(.01)[:,None]+.5).floor().long().T
        a=(z>.01)&(x>=0)&(y>=0)&(x<w)&(y<h)
        raw=img[j,y.clamp(0,h-1),x.clamp(0,w-1)]
        valid=a&(raw>.01)
        vote.append(valid&((raw-z).abs()<=.005))
        free.append(valid&(raw-z>.005))
        seen.append(valid)
    return [torch.stack(v).sum(0).byte() for v in (vote,free,seen)]
def get(scene,store,dev,src,cam,hw,index):
    pin,meta,geo,draw=store
    h,w=hw;k,e=B.camera(cam,w,h);E=Q.invert_unit(e,meta['unit'])
    color,frame=H.direct(geo,draw,k,E,h,w)
    z=frame['z'];alpha=frame['alpha'];rgb=frame['rgb'];blank=z<=0.
    assert rgb.shape==(h,w,3) and torch.isfinite(rgb).all() and torch.isfinite(z).all() and torch.isfinite(alpha).all()
    view=NS(k=k,e=E,height=h,width=w)
    obj=dict(geo,color=color,origin=color.new_empty((len(color),0)),coeff=color.new_empty((len(color),0,3)))
    raster,stack=G.R.forward(obj,view)
    permit=blank&(alpha<.5)
    # G.condition only queries the sign of id, never the identity. This is the missing-depth mask.
    frame['id']=torch.where(permit,-1,0)
    if bool((permit&(alpha>0.)).any()):
        match,mz,cond,s,frac,peak=G.condition(view,dev,raster,stack,frame)
    else:
        match=torch.zeros_like(permit);mz=torch.zeros_like(z);cond=rgb.clone()
        s=dict(active=0,fail=0);frac=alpha.new_zeros((0,2));peak=alpha.new_zeros(0)
    assert torch.all(~match|((alpha>0.)&blank&(alpha<.5)&(mz>.01)))
    y,x=torch.where(match);pt=G.unproject(view,y,x,mz[match])
    votes,free,seen=assess(pt,src)
    old=rgb.clamp(0.,1.).contiguous();xy=(y*w+x).long();ix=sh.numpy(xy).astype('i4')
    mass,plane=frac[:,0],frac[:,1]
    good=(mass>=.8)&(plane>=.5)&(votes>=1)&(free==0)
    expected=int(good.sum());a=sh.numpy(alpha[match])
    dark=old.amax(-1)<=1./255.
    out=dict(pixel=ix,alpha=a,z=sh.numpy(mz[match]),mass=sh.numpy(mass),plane=sh.numpy(plane),
             new=sh.numpy(cond[match]),old=sh.numpy(old[match]),agree=sh.numpy(votes),early=sh.numpy(free),seen=sh.numpy(seen))
    order=np.lexsort((ix,-a));q=np.random.default_rng(SEED+N*1000+int(cam['idx'])).permutation(len(ix))
    at=lambda z:np.isin(np.arange(len(ix)),z[:expected])
    out.update(K=np.zeros(len(ix),bool),Cond=np.ones(len(ix),bool),Alpha25=a>=.25,Support=sh.numpy(good),
               Top=at(order),Random=at(q),Black=sh.numpy(dark[match]))
    assert all(int(out[j].sum())==expected for j in ('Top','Random','Support'))
    assert len(ix)==s['active']-s['fail'] and (a>0).all() and (a<.5).all()
    assert np.all(np.diff(ix)>0) and np.isfinite(out['new']).all() and np.allclose(out['new'],np.clip(out['old']/a[:,None],0.,1.),rtol=0,atol=2.e-6)
    # Keep a lossless bit code per affected sensor. Values at other positions can never be replaced.
    for key,mask in (('miss',blank),('zero',blank&(alpha<=0.)),('black',dark)):
        out[key]=np.packbits(sh.numpy(mask),axis=None,bitorder='little')
    meta=dict(scene=scene,idx=cam['idx'],index=index,H=h,W=w,section=cam['part'],name=cam['name'],
        null=int(blank.sum()),zero=int((blank&(alpha<=0.)).sum()),black=int(dark.sum()),
        blackLow=int((dark&blank&(alpha>0.)).sum()),fail=s['fail'],censored=int((blank&(alpha>=.5)).sum()),
        rgb=digest(old),depth=digest(z),attenuation=digest(alpha),setHash=G.R.L.digest(out))
    for name in METHODS:
        meta['count'+name]=int(out[name].sum())
        m=old.clone();m.view(-1,3)[xy[torch.as_tensor(out[name],device=z.device)]]=cond[match][torch.as_tensor(out[name],device=z.device)]
        meta['sha'+name]=digest(m)
    assert meta['shaK']==meta['rgb'] and meta['null']==meta['zero']+len(ix)+s['fail']+meta['censored']
    return meta,sh.numpy(old),out
def deposit(p,**arrays):
    with rec.produce(p) as f:np.savez_compressed(f,**arrays)
def load(p):
    with rec.checked(p).open('rb') as stream:
        with np.load(stream,allow_pickle=False) as f:return dict(f)
@torch.no_grad()
def run(scene,h,tag):
    T.setup();state=model(scene,h);pin,meta,geo,draw=state;views=record(scene,pin)
    d=root(scene,tag);src=sources(geo,draw,meta)
    dev=G.O.Device(root(scene,tag+'cuda'),G.KERNEL,('collect','confidence'))
    req=dict(scene=scene,tag=tag,inputs=N,source=pin,lock=h,methods=list(METHODS),unit=meta['unit'],
        kernel=dev.sha,srcDepth=digest(src[-1]),rseed=SEED,
        code={Path(k).name:rec.sha(Path(k)) for k in (__file__,H.__file__,J.__file__,T.__file__,G.__file__,G.C.__file__,G.O.__file__,Q.__file__,B.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);files=[d/'request.json'];rows=[]
        start=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for ii,(camera,hw) in enumerate(views):
            info,raw,a=get(scene,state,dev,src,camera,hw,ii)
            pred=d/f'frame{ii}.npz';deposit(pred,original=raw,**a)
            z=load(pred);assert B.sha(z.pop('original'))==info['rgb'] and G.R.L.digest(z)==info['setHash']
            files.append(pred);rows.append(info)
            print('HOLE_LOCKED',scene,N,ii,len(a['pixel']),info['zero'],info['countSupport'],flush=True)
            del raw,a,z;gc.collect()
        rec.table(d/'views.csv',rows);files.append(d/'views.csv')
        rec.seal(d,req,files,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req)
    print('HOLE_FROZEN',scene,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock');p.add_argument('tag')
    a=p.parse_args();assert __debug__;run(a.scene,a.lock,a.tag)

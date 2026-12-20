"""44G8-M. No action updates. All tests against the same ten original full frames."""
from . import r44_mipholes as P
from .r44_mipholes import H,T,N,J,B,Q,A,G,K,sh,rec,np,torch,Path,math,argparse,gc,time,SCENES,METHODS
from statistics import mean,median
BREF={3:'025b899f9dc3ddd24a2f5de3d5243cbf3ab8133b16f12c21644f0f24ae79eaf1',
      5:'7d5ccfeb921a82d4352a7e6e833a21a87a7da58f9cf4b3c9f62d6efa85d534da'}
def verify(s,t,h):
    f=P.root(s,t);rec.match(f/'verified.json',h)
    z=rec.verify(f);r=z['request']
    assert r['inputs']==N and r['tag']==t and r['scene']==s and r['methods']==list(METHODS)
    assert r['source']==(J.trainpin() if s=='garden' else K['pin'])
    for file,pin in r['code'].items():rec.match(Path(__file__).parent/file,pin)
    a=H.U.table(f/'views.csv');assert [int(x['index']) for x in a]==list(range(10))
    return f,r,a,z
def checked(scene,req):
    d=Q.folder(scene,'rgb1');r=rec.verify(d)['request'];assert r['pin']==req['source']
    v=rec.verify(d/'L3')['fit'];assert v['degree']==3 and v['step']==24 and v['geometry']==r['geometry']
    c=Q.folder(scene,'compact2');rec.match(c/'verified.json',req['lock'])
    q=rec.verify(c)['request']
    assert r['geometry']==q['geometry'] and q['source']==r['source'] and q['parent']==r['parent']
    model=sh.tensors(sh.read(d/'L3'/v['file']));assert sh.geo_digest(model)==r['geometry']
    root=P.dest(scene)/'test';test=rec.verify(root)['request']
    assert test['lock']==r['pin']
    hist=None
    if scene=='bonsai':
        p=B.folder(scene,'compact2');rec.match(p/'verified.json',BREF[N]);rec.verify(p)
        hist=H.U.table(p/'per-view.csv')
    return model,root,rec.sha(root/'verified.json'),rec.sha(d/'verified.json'),hist
def err(x,y):
    delta=x.astype('f8')-y.astype('f8')/255.
    return np.einsum('ijk,ijk->ij',delta,delta)/3.
def stat(x):
    return -10.*math.log10(x) if x>0. else None
def write(p,x):
    ok,b=B.cv2.imencode('.png',B.u8(x)[...,::-1],[B.cv2.IMWRITE_PNG_COMPRESSION,1]);assert ok
    with rec.produce(p) as f:f.write(b.tobytes())
    assert np.array_equal(B.imgread(p),B.u8(x))
def view(f,root,folder,model,cam,hw,row,u,j,hist):
    h,w=hw;npix=h*w
    assert [int(row[x]) for x in ['index','idx','H','W']]==[j,cam['idx'],h,w] and row['name']==cam['name']
    z=P.load(f/f'frame{j}.npz');x=z.pop('original')
    assert x.shape==(h,w,3) and x.dtype==np.float32 and B.sha(x)==row['rgb'] and G.R.L.digest(z)==row['setHash']
    k,e=B.camera(cam,w,h);w2c=Q.invert_unit(e,u)
    before=sh.rays(model,k,w2c,h,w)
    dense=sh.numpy(before['rgb'].clamp(0.,1.))
    assert P.digest(before['alpha'])==row['attenuation'] and P.digest(before['z'])==row['depth']
    dev=float(abs(x-dense).max());assert dev<=2.e-5
    gt=B.imgread(root/cam['name'])
    assert gt.shape==x.shape and gt.dtype==np.uint8
    unlock=H.psnr(x,gt);ref=H.psnr(dense,gt)
    assert abs(unlock-ref)<1.e-4
    if hist is not None:
        b=hist[j]
        assert b['rgb']==B.sha(x) and b['ref']==B.sha(gt) and b['old']==B.sha(dense)
        assert abs(float(b['direct'])-unlock)<1.e-10
    unpack=lambda key:np.unpackbits(z[key],bitorder='little',count=npix).reshape(h,w).astype(bool)
    miss=unpack('miss');zero=unpack('zero');black=unpack('black')
    assert np.array_equal(miss,sh.numpy(before['z']<=0.))
    assert np.array_equal(black,x.max(2)<=1./255.)
    assert np.array_equal(zero,miss&sh.numpy(before['alpha']<=0.))
    px=z['pixel'];assert np.all(miss.ravel()[px]) and not zero.ravel()[px].any()
    assert np.array_equal(x.reshape(-1,3)[px],z['old'])
    lit=gt.max(-1)>10
    target=miss&black&lit
    e0=err(x,gt);a=target&~zero;nonblack=miss&~black
    rows=[];files=[]
    for name in METHODS:
        act=z[name];ix=px[act];y=x.copy()
        y.reshape(-1,3)[ix]=z['new'][act]
        assert B.sha(y)==row['sha'+name]
        assert len(ix)==int(row['count'+name]) and np.isfinite(y).all() and y.min()>=0. and y.max()<=1.
        loss=err(y,gt)
        score=stat(float(loss.mean()));assert abs(score-H.psnr(y,gt))<1.e-10
        dark=y.max(-1)<=1./255.
        changed=(x!=y).any(2)
        assert not (changed&(~miss|zero)).any() and int(changed.sum())<=len(ix)
        better=loss<e0-1.e-14;worse=loss>e0+1.e-14
        removed=target&~dark;fix=removed&better
        count=lambda t:int(t.sum())
        att=np.zeros_like(miss);att.reshape(-1)[ix]=True
        assert (att|~changed).all()
        assert count(removed)==count(fix)+count(removed&worse)+count(removed&~better&~worse)
        assert count(target)==count(target&dark)+count(removed)
        assert np.isclose(float(loss.sum()-e0.sum()),float((loss[att]-e0[att]).sum()),atol=1.e-8)
        if name in ('K','Cond','Support','Black','Alpha25'):
            loc=folder/f'v{j:02d}-{name}.png';write(loc,y);files.append(loc)
        sq=float(loss.sum()*3.);total=int(y.size)
        r=dict(index=j,idx=cam['idx'],section=cam['part'],name=cam['name'],method=name,n=npix,
          psnr=score,base=unlock,dense=ref,denseError=dev,sse=sq,samples=total,delta=score-unlock,
          miss=count(miss),zero=count(zero),positive=count(miss&~zero),black=count(black),blackHit=count(black&~miss),
          target=count(target),targetZero=count(target&zero),targetAlpha=count(a),taken=len(ix),
          changed=count(changed),touched=count(att&target),fixed=count(fix),bad=count(removed&worse),
          tied=count(removed&~better&~worse),still=count(target&dark),darkened=count(dark&~black),
          helped=count(better),hurt=count(worse),collateral=count(worse&~target),hitChanged=count(changed&~miss),
          nonblackHurt=count(worse&nonblack),nonblackHelp=count(better&nonblack),
          targetLoss=float(loss[target].sum()),positiveLoss=float(loss[miss&~zero].sum()),
          blackLoss=float(loss[a].sum()),missingLoss=float(loss[miss].sum()),
          totalLoss=float(loss.sum()),tag=B.sha(y),truth=B.sha(gt))
        assert abs(stat(r['sse']/total)-score)<1.e-10 and r['darkened']==0
        rows.append(r)
    assert rows[0]['changed']==0 and abs(rows[0]['psnr']-unlock)<1.e-10
    assert len({r['taken'] for r in rows if r['method'] in ('Support','Top','Random')})==1
    return rows,files
def group(a):
    out=[]
    for scope in ('all','near','wide'):
        for k in METHODS:
            b=[x for x in a if x['method']==k and (scope=='all' or x['section']==scope)]
            assert len(b)==(10 if scope=='all' else 5)
            agg={key:sum(x[key] for x in b) for key in b[0] if key not in ('idx','name','index','section','method','truth','tag','base','delta','psnr','dense','denseError')}
            p=[x['delta'] for x in b]
            out.append(dict(part=scope,method=k,psnr=mean(x['psnr'] for x in b),dense=mean(x['dense'] for x in b),
              denseError=max(x['denseError'] for x in b),delta=mean(p),median=median(p),lo=min(p),hi=max(p),
              better=sum(t>1.e-10 for t in p),worse=sum(t< -1.e-10 for t in p),**agg))
    return out
@torch.no_grad()
def score(scene,tag,lock,out):
    T.setup();f,r,old,train=verify(scene,tag,lock)
    poses=P.record(scene,r['source']);model,root,test,dense,hist=checked(scene,r)
    d=B.folder(scene,out)
    req=dict(scene=scene,inputs=N,test=test,dense=dense,lock=lock,tag=tag,out=out,model=r['lock'],
        methods=r['methods'],code={Path(z).name:rec.sha(Path(z)) for z in (__file__,P.__file__,H.__file__,B.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',req);files=[d/'request.json'];a=[]
        st=time.monotonic();torch.cuda.reset_peak_memory_stats()
        for j,((cam,hw),row) in enumerate(zip(poses,old)):
            x,y=view(f,root,d/'frames',model,cam,hw,row,r['unit'],j,hist)
            a+=x;files+=y;gc.collect()
            print('HOLE_VIEW',N,scene,j,x[0]['target'],x[1]['fixed'],round(x[1]['delta'],5),flush=True)
        assert len(a)==10*len(METHODS)
        b=group(a)
        for name,rows in [('views',a),('report',b)]:
            z=d/(name+'.csv');rec.table(z,rows);files.append(z)
        rec.seal(d,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated(),
                 prepare=train['seconds'],predictionPeak=train['peak'])
    rec.verify(d,req)
    print('HOLE_RESULT',scene,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES)
    p.add_argument('tag');p.add_argument('lock');p.add_argument('out')
    a=p.parse_args();assert __debug__;score(a.scene,a.tag,a.lock,a.out)

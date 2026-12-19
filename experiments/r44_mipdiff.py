"""43G2-M, same fixed format and threshold as DTU. Compare already locked
Bonsai models in their own rights. Encode and evaluate in separate processes.
"""
from . import r44_dualcodec as Z,r44_mipaxis as A,r44_mipaxisread as U,r44_mipshade as S,r44_mipscore as B
from .r44_mipaxisread import SC,K,N,Q,sh,rec,torch,np,gc,Path,time,argparse,SimpleNamespace,math,statistics,arr
CODEC='d7620ee655188bd03fcb339a3fdb38da1bbd264054507e16feb7ff1afea2e0ba'
MODEL,EVAL={"3":["8d482ea1b957be6669ce2f60894b6da1aad8a3b2966c9f743dc72ba53dd7f607","b09542fa7b18127a1d4b869b2aabff4ec19eac4be9914023bf3a4e49e4a818d4"],"5":["92f97536359ce16de8e4072b771e9d5456af35c24e0daefac0f153f9d0f40115","d2ddcad91e6743849a61b8489c890a84395d44b9e7bdab33511985555e31f0ed"]}[str(N)]
ARMS=('SH3','Axis3')
def spec(tag):
    assert __debug__ and tag.isalnum() and Z.EPS==1.e-5 and N in (3,5) and SC=='bonsai'
    rec.match(Path(Z.__file__),CODEC)
    return dict(inputs=N,scene=SC,old=MODEL,ref=K['colors'],pin=K['pin'],tag=tag,codec=CODEC,
                modes=list(ARMS),limit=Z.EPS,code=rec.sha(Path(__file__).resolve()))
def prepare():
    Q.M.configure();S.precise();Q.k.reset39();torch.cuda.reset_peak_memory_stats()
@torch.no_grad()
def write(tag):
    prepare();t=time.monotonic();d=A.location(tag)
    req=spec(tag)
    if (d/'verified.json').exists():
        rec.verify(d,req);print('DIFF_LOCK',N,rec.sha(d/'verified.json'));return
    p=A.parents();(k,e,im,_),meta=Q.read(SC,K['pin'])
    assert meta==p['source']
    cam=[S.calibration(a,b,*c.shape[:2]) for a,b,c in zip(arr(S.T(k)),e,im)]
    centers=torch.stack([c.raster_settings.campos for c in cam]).contiguous()
    ref,unit=U.acquire('axis2',MODEL)
    assert unit==meta['unit']
    g=p['geometry'];xyz=ref['SH3']['xyz'];count=len(xyz)
    assert count==N*S.PIXELS
    direc=Z.directions(xyz,centers)
    for i,c in enumerate(cam):assert torch.equal(S.direction(c,xyz),direc[:,i])
    files=[d/'request.json'];rec.put(files[0],req);rows=[]
    for key in ARMS:
        obj=sh.fold(ref[key]);assert sh.geo_digest(obj)==g
        out=d/(key+'.bin')
        with out.open('xb') as f:
            s=Z.encode(f,xyz,centers,obj['color'],obj['coeff'],g)
        assert out.stat().st_size==s['size']
        files.append(out);rows.append(dict(inputs=N,arm=key,count=count,sh1=count*48,sh3=count*192,**s))
        print('DIFF_SIZE',N,key,s['size'],s['literal'],flush=True)
    rec.table(d/'pack.csv',rows);files.append(d/'pack.csv')
    rec.seal(d,req,files,geometry=g,parent=p['parent'],source=B.sha(arr(centers)),
             seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(d,req);print('DIFF_LOCK',N,rec.sha(d/'verified.json'),flush=True)
def decode(tag,lock):
    d=A.location(tag);rec.match(d/'verified.json',lock)
    z=rec.verify(d,spec(tag));geo=Q.folder(SC,'geo1')
    rec.match(geo/'verified.json',z['parent']);rec.verify(geo)
    # Geometry is the only common input. Discard any initial colours.
    a=Q.load(geo/'geometry.npz');a.pop('color0')
    assert set(a)==set(sh.GEOMETRY)
    g=sh.geo_digest(a);assert g==z['geometry']
    base=sh.tensors(a);bank={};stats={}
    params={x['arm']:x for x in U.table(d/'pack.csv')}
    for key in ARMS:
        with (d/(key+'.bin')).open('rb') as f:
            q,v,c=Z.decode(f,base['xyz'],g)
        assert B.sha(arr(c))==z['source'] and len(c)==N
        assert all(int(params[key][k])==val for k,val in v.items())
        bank[key]=dict(base,**q);stats[key]=v
    return bank,stats
def psnr(x,gt):
    y=x.astype('f8')*255.-gt
    return 10.*math.log10(gt.size*255.**2/math.fsum(np.einsum('ijk,ijk->i',y,y)))
@torch.no_grad()
def test(tag,lock):
    prepare();t=time.monotonic()
    req=dict(model=lock,reference=EVAL,test=K['test'],**spec(tag));dst=B.folder(SC,tag)
    if (dst/'verified.json').exists():
        rec.verify(dst,req);print('DIFF_SCORE',N,rec.sha(dst/'verified.json'));return
    bank,stats=decode(tag,lock)
    ref,unit=U.acquire('axis2',MODEL)
    old=B.folder(SC,'axis2')
    rec.match(old/'verified.json',EVAL);assert rec.verify(old)['request']['lock']==MODEL
    before={(int(x['idx']),x['method']):x for x in U.table(old/'per-view.csv')}
    count=S.PIXELS*N
    err={}
    for key in ARMS:
        for f in sh.GEOMETRY:assert torch.equal(ref[key][f],bank[key][f])
        err[key]=Z.certify(sh.fold(ref[key]),bank[key])
    d,frames=B.testviews(SimpleNamespace(scene=SC,pin=K['pin']))
    rec.match(d/'verified.json',K['test'])
    rec.put(dst/'request.json',req);rows=[];out=[];files=[dst/'request.json']
    for v,(h,w) in zip(frames['views'],frames['sizes']):
        gt=B.imgread(d/v['name']);i=v['idx']
        assert gt.shape==(h,w,3)==(1039,1559,3)
        k,e=B.camera(v,w,h);e=Q.invert_unit(e,unit)
        for key in ARMS:
            prev=before[i,key];assert B.sha(gt)==prev['ref_sha']
            a=sh.rays(ref[key],k,e,h,w);b=sh.rays(bank[key],k,e,h,w)
            assert torch.equal(a['alpha'],b['alpha']) and torch.equal(a['z'],b['z'])
            assert B.sha(arr(a['alpha']))==prev['alpha_sha']
            x=a['rgb'];y=b['rgb'];diff=x.double()-y.double()
            assert torch.isfinite(diff).all()
            u=arr(x.clamp(0,1));v0=arr(y.clamp(0,1));z=B.sha(u)
            assert z==prev['image_sha'],(N,i,key,'reference changed')
            p=psnr(u,gt);q=psnr(v0,gt);assert abs(float(prev['psnr'])-p)<1.e-10
            changes=int(np.count_nonzero(np.rint(u*255.)!=np.rint(v0*255.)))
            rows.append(dict(n=N,arm=key,camera=i,file=v['name'],part=v['part'],pixels=w*h,ref=p,psnr=q,
                change=q-p,max_rgb=float(diff.abs().max()),rms=float(diff.square().mean().sqrt()),
                changed=changes,samples=gt.size,rgb=z,decoded=B.sha(v0),alpha=prev['alpha_sha']))
    for key,s in stats.items():
        a=[r for r in rows if r['arm']==key];assert len(a)==len(set(r['camera'] for r in a))==10
        avg=lambda k:statistics.mean(r[k] for r in a)
        peak=max(r['max_rgb'] for r in a);db=max(abs(r['change']) for r in a)
        short=int(s['size']<48*count)
        passed=int(s['size']<192*count and peak<=2.e-5 and db<1.e-4 and s['literal']/count<=.01)
        out.append(dict(n=N,arm=key,points=count,sh1=count*48,sh3=count*192,**s,
            max_coeff_bound=err[key][0],mean_coeff_bound=err[key][1],max_rgb=peak,max_db=db,
            psnr0=avg('ref'),psnr=avg('psnr'),delta=avg('change'),changed=sum(r['changed'] for r in a),
            samples=sum(r['samples'] for r in a),belowSH1=short,qualified=passed))
        print('DIFF_REPLAY',N,key,peak,db,short,passed,flush=True)
    for name,data in [('per-view',rows),('summary',out)]:
        f=dst/(name+'.csv');rec.table(f,data);files.append(f)
    rec.seal(dst,req,files,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    rec.verify(dst,req);print('DIFF_SCORE',N,rec.sha(dst/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['pack','read'])
    p.add_argument('--tag',default='dual1');p.add_argument('--lock')
    a=p.parse_args()
    if a.action=='pack':write(a.tag)
    else:test(a.tag,a.lock)

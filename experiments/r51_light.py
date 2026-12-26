"""51D. Same frozen 48B/111 input, no held views in this program.
  H: Explicit SH3 as reference, recompute direct solve on the original unfused image operators.
  J: Deployed sparse direct SH3 as reference, solve explicit SH3 (+SH0, SH1) on identical cached operators.
The two tests have distinct numerical references. Never compare independently reconstructed geometry.
"""
import sys,time,gc,os,math
from types import SimpleNamespace as NS
from pathlib import Path
import torch,numpy as np
from experiments import r43_color as C, r46_packpairfix as Pa
from r48_depth import R,J,k,B,sha,read,load,eng,V,M,Q,E,sets
opt=C.opt;sh=C.sh;K=M.K;Z=K.Z
OUT=J/'results/51D'
VERSION=sha(Path(__file__).resolve())
def sync():torch.cuda.synchronize();return time.monotonic()
def prepare(n,a,p):
    trip,w,src=B.inputs(n);obj=M.fetched(p,a['model']);geo=obj.geo
    assert sh.geo_digest(geo)==a['geometry']
    c0=k.T(w['rgb']).reshape(-1,3)/255.
    h=(geo['xyz'],geo['quat'],geo['scale'],c0,geo['axis'][:,1:].contiguous())
    mat=C.mix.make(h,geo['reference'],geo['axis'].T.contiguous(),c0)
    fullK,e,img,_=trip;im=k.T(np.stack(img))/255.
    views=dict(full=[(k.calibration(c,x,*im.shape[1:3]),y) for c,x,y in zip(k.arr(k.T(fullK)),e,im)],std=k.cameras(w))
    return w,src,obj,c0,mat,views,fullK
def dense(tag,S,c0,op,geo):
    saved={}
    def emit(t,x,*rest):
        assert not saved and t==24 and sh.degree(x)==int(tag[-1])
        saved.update(x)
    h,y,u=opt.run(tag,S,c0,op,emit,C.light.prepare_preconditioner,steps=(24,),reg=.035)
    assert len(h)==6 and len(y)==36 and h[-1]['step']==24
    return dict(geo,**saved),h,y,u
def compact_file(file,geo):
    g=sh.geo_digest(geo)
    a=M.U.stream(file,len(geo['xyz']),g)
    return NS(geo=geo,params=a,run=M.U.runner(M.U.load(),geo['xyz'],a))
def decode(file,geo):
    with file.open('rb') as f:
        q,s,c=Z.decode(f,geo['xyz'],sh.geo_digest(geo))
    assert s['literal']==0
    return dict(geo,**q),s,c
def numdiff(A,B):
    t=(A-B).abs()
    return dict(worst=float(t.max()),mean=float(t.double().mean()),bytes_diff=int(((A.clamp(0,1)*255.).round()!=(B.clamp(0,1)*255.).round()).sum()),num=A.numel())
def inspect(n,arm,x,ck,path,w,fullK,p):
    dec,stat,c=decode(path,ck.geo)
    assert torch.equal(c,ck.params[-1]) and all(torch.equal(x[u],ck.geo[u]) for u in sh.GEOMETRY)
    bound=Pa.envelope(dec,x)
    orig=load(p/'median.npz')['z'];pairs=[]
    for j,(ka,e) in enumerate(zip(w['K'],w['E'])):
        for aa,hw in ((ka,(504,672)),(fullK[j],(1200,1600))):
            a=sh.rays(x,aa,e,*hw);b=M.rays(ck,aa,e,*hw)
            assert all(torch.equal(a[t],b[t]) for t in ('z','alpha'))
            if hw[0]==504:assert np.array_equal(sh.numpy(a['z']),orig[j])
            pairs.append(dict(scan=n,arm=arm,camera=j,h=hw[0],depth=V.msha(a['z']),alpha=V.msha(a['alpha']),**numdiff(a['rgb'],b['rgb'])))
    # Random unit directions per Gaussian, plus direct CUDA shading from random centers.
    rand=[];gen=torch.Generator(device='cuda').manual_seed(510400+n)
    for j in range(8):
        if j<4:
            v=torch.nn.functional.normalize(torch.randn(len(x['xyz']),3,generator=gen,device='cuda'),dim=-1)
            A=sh.raw(x,v);B1=sh.raw(dec,v)
        else:
            cen=c.mean(0)+torch.nn.functional.normalize(torch.randn(3,device='cuda',generator=gen),dim=0)*.25
            v=torch.nn.functional.normalize(cen[None]-x['xyz'],dim=-1)
            A=sh.raw(x,v).clamp(0,1);B1=ck.run(cen.contiguous())
        rand.append(dict(scan=n,arm=arm,test='random_direction' if j<4 else 'random_center_cuda',ordinal=j,**numdiff(A,B1)))
    z=dict(scan=n,arm=arm,**bound,source=max(t['worst'] for t in pairs),
          direction=max(t['worst'] for t in rand[:4]),center_cuda=max(t['worst'] for t in rand[4:]),
          compact=path.stat().st_size,literal=stat['literal'],flat=stat['flat'],rank1=stat['rank1'],rank2=stat['rank2'])
    print('SH_TEST',n,arm,z['over'],*[round(z[k]*1.e6,5) for k in ('worst','source','direction','center_cuda')],z['compact'],flush=True)
    return z,pairs,rand
def plain(x):
    if isinstance(x,dict):return {a:plain(b) for a,b in x.items()}
    if isinstance(x,(list,tuple)):return [plain(a) for a in x]
    if isinstance(x,np.generic):return x.item()
    return x
@torch.no_grad()
def one(n,a,p,req,d):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req);torch.cuda.reset_peak_memory_stats()
    w,src,obj,c0,mat,views,fullK=prepare(n,a,p);geo=obj.geo
    details=[];tests=[];sources=[];random=[];cost=[]
    for arm in ('J','H'):
        t=sync()
        if arm=='J':S,storage=M.cache(views,mat,M.Rows.load());op=M.op
        else:S=C.light.prepare_light(views,mat,'both');storage=0;op=C.op
        cc=M.centres(S,geo['xyz']);assert torch.equal(cc,obj.params[-1])
        timeS=sync()-t
        for tag in (['SH0','SH1','SH3'] if arm=='J' else ['SH3']):
            t=sync();torch.cuda.reset_peak_memory_stats();x,h,y,u=dense(tag,S,c0,op,geo);duration=sync()-t
            peak=torch.cuda.max_memory_allocated()
            file=d/(arm+tag+'.npz')
            with R.produce(file) as fp:sh.encode(fp,x,True,a['geometry'])
            loaded=sh.read(file,geo)
            assert all(np.array_equal(loaded[j],sh.numpy(x[j])) for j in x)
            del loaded
            cost.append(dict(scan=n,arm=arm,tag=tag,operator=timeS,cache=storage,elapsed=duration,fit=u['prep']+u['iters_s'],peak=peak,
                bytes=file.stat().st_size,geometry=(p/'geometry.npz').stat().st_size,extra=0,train=h[-1]['obj']))
            details.append(dict(arm=arm,tag=tag,h=h,y=y,u=u))
            print('SH_FIT',n,arm,tag,round(duration,3),peak,file.stat().st_size,flush=True)
            if tag!='SH3':del x
        t=sync();torch.cuda.reset_peak_memory_stats()
        with M.strict():payload,h,y,u=K.solve(S,c0,op)
        duration=sync()-t;peak=torch.cuda.max_memory_allocated()
        out=d/(arm+'direct.bin')
        with M.strict():
            with R.produce(out) as f:stat=K.store(f,payload,cc,a['geometry'])
            rebuilt=compact_file(out,geo);assert M.replay(rebuilt,payload,cc)
        same=sha(out)==sha(p/'angles.bin')
        cost.append(dict(scan=n,arm=arm,tag='direct',operator=timeS,cache=storage,elapsed=duration,fit=u['prep']+u['iterate']+u['pack'],peak=peak,
                  bytes=out.stat().st_size,geometry=(p/'geometry.npz').stat().st_size,extra=(p/'field.json').stat().st_size,train=h[-1]['obj']))
        details.append(dict(arm=arm,tag='direct',h=h,y=y,u=u,stat=stat,original_bytes=same))
        z,b,r=inspect(n,arm,x,rebuilt,out,w,fullK,p)
        z.update(original_bytes=same);tests.append(z);sources.extend(b);random.extend(r)
        if arm=='J' and not same:
            z,b,r=inspect(n,'J_frozen',x,obj,p/'angles.bin',w,fullK,p)
            z.update(original_bytes=True);tests.append(z);sources.extend(b);random.extend(r)
        del S,x,rebuilt,payload;gc.collect();torch.cuda.empty_cache()
    R.put(d/'details.json',plain(details))
    for name,rows in [('cost',cost),('bound',tests),('sources',sources),('random',random)]:R.table(d/(name+'.csv'),rows)
    R.seal(d,req,B.allfiles(d),triplet=src);R.verify(d,req)
    print('SH_PIN',n,sha(d/'verified.json'),flush=True)
def main(group):
    eng.setup();torch.set_num_threads(2);k.precise();k.reset39()
    pin,pack=E.records(J/'results/48B',group,['111']);proof={}
    for n in sets[group]:
        a,p=pack['111'][n];d=OUT/f'scan{n}'
        req=dict(program=VERSION,source=pin,scan=n,group=group,model=a,op=M.identity(),solver=sha(Path(opt.__file__)),envelope=sha(Path(Pa.__file__)),seed=510400+n)
        one(n,a,p,req,d);proof[str(n)]=sha(d/'verified.json');gc.collect();torch.cuda.empty_cache()
    R.put(OUT/(group+'-sealed.json'),proof);print('SH_LOCK',group,sha(OUT/(group+'-sealed.json')),flush=True)
if __name__=='__main__':main(sys.argv[1])

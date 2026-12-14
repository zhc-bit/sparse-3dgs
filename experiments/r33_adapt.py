"""R33C2. Inverse optical calibration with two shared opacity coefficients per surfel.
The queried projection Jacobian sets the mixing coefficients. No query label, fit or camera ID.
"""
from .r33_model import *

def freq(cam,X):
    q=cam.raster_settings
    f=math.sqrt(q.image_width*q.image_height/(4.*q.tanfovx*q.tanfovy))
    v=q.viewmatrix
    return f/(X@v[:3,2]+v[3,2]).clamp_min(.02)
def reference_cam(w,G):
    cams=cameras(w)
    r=torch.cat([freq(c[0],a) for c,a in zip(cams,G[0].chunk(3))])
    assert (r>0.).all() and torch.isfinite(r).all()
    return r
def blend(cam,X,f0):
    r=freq(cam,X)/f0
    return (1.125*r.square()-.125).clamp(0.,1.)
def material(axis,t):
    return torch.lerp(axis[0],axis[1],t).clamp(0.,.86)
def query(cam,M):
    if not isinstance(M,dict):return M
    if M['kind']!='two':
        from .r33_light import apply_cam
        return apply_cam(cam,M)
    G=M['base'];a=material(M['a'],blend(cam,G[0],M['reference']))
    return set_a(G,a)
def make(G,F0,axis,C):
    assert axis.shape==(2,len(G[0])) and axis.min()>=0. and axis.max()<=.86
    return dict(kind='two',base=set_rgb(G,C),a=axis,reference=F0)
def axes_digest(m):
    return digest((*m['base'][:4],m['reference'],m['a']))
def reload33(n,tag,k):
    _,q,_=receipt(n,tag)
    if q['type']!='adaptive':
        from .r33_shape import load_shape
        return load_shape(n,tag,k)
    assert q['base']==receipt(n,q['parent'])[2]
    w,b,G=payload(n,q['parent'],q.get('geometry_arm','middle'))
    a=get(n,tag,k);f0=reference_cam(w,G)
    M=make(G,f0,T(a['axis']),T(a['color']))
    assert axes_digest(M)==q['states'][k]['digest']
    return w,M,idmap(T(b['z']))
def mix_mats(w,G,f0,bank):
    for q in bank:
        i,s=q['view'],q['s'];h,b,sub,ds=coords(*w['z'].shape[-2:],s)
        cam=calibration(lattice(w['K'][i],ds),w['E'][i],h,b)
        q['mix']=blend(cam,G[0],f0)
        z=q['mix'].chunk(3)[i];target=1. if s>0 else .0
        assert abs(z-target).max()<1.e-4
        q['cam']=cam
def coupled(e,n,bank,G,k,lo,hi,lab,cov,trace,steps=48,code='z'):
    a0=torch.stack([torch.full_like(G[4].flatten(),x) for x in [lo,hi]])
    if lab==cov==0:return a0
    def score(x):
        s=(x-a0).square().sum()
        for q in bank:
            a=material(x,q['mix'])
            s+=operator(e,q,code,a,a,a,lab,cov,2)[:,3].sum()
        return float(s/x.numel())
    x=a0.clone();y=x.clone();d=torch.ones_like(x)
    best=ini=score(x);r=x.clone()
    for j in range(steps):
        g=y-a0
        for q in bank:
            # Extrapolate before projection. Both endpoint diagonals use the same positive row sum.
            t=q['mix'];a=torch.lerp(y[0],y[1],t);u=torch.zeros_like(t);v=torch.zeros_like(t)
            operator(e,q,code,a,u,v,lab,cov,int(j==0))
            g[0]+=(1.-t)*u;g[1]+=t*u
            if not j:d[0]+=(1.-t)*v;d[1]+=t*v
        z=(y-g/d).clamp(0.,.86)
        y=z+(j/(j+3.))*(z-x);x=z
        if j+1 in (1,4,16,32,steps):
            loss=score(x);assert math.isfinite(loss)
            trace.append(dict(scan=n,arm=k,iter=j+1,loss=loss,ini=ini,low=float(x[0].mean()),high=float(x[1].mean())))
            if loss<best:best=loss;r=x.clone()
    return r
def replay_cam(w,M,ids,n,k):
    rows=[];pack=[]
    for i,(cam,t) in enumerate(cameras(w)):
        F0=query(cam,M);o,a,err=origin(cam,F0,ids)
        z=depth32(o);mse=(t-o['rgb'].clamp(0.,1.)).square().mean()
        pack.append(dict(z=arr(z),rgb=byte(o['rgb']),alpha=arr(o['alpha'].half()),share=arr(a.half())))
        rows.append(dict(scan=n,arm=k,source=SOURCES[i],test='full',hit=int((z>0).sum()),n=z.numel(),
            alpha=float(o['alpha'].mean()),self_mass=float(a[...,i].mean()),err=err,mse=float(mse),
            psnr=float(-10.*torch.log10(mse)),dominant=int((a.argmax(-1)==i).sum())))
    return rows,{k:np.stack([v[k] for v in pack]) for k in pack[0]}

def scramble(mat,n,how):
    b=mat.reshape(2,3,-1)
    if how=='avg':return b.mean(-1,keepdim=True).expand_as(b).reshape_as(mat).contiguous()
    gen=torch.Generator(device='cuda').manual_seed(330218+n)
    sh=torch.stack([r[:,torch.randperm(r.shape[1],device=r.device,generator=gen)] for r in b.transpose(0,1)],1)
    assert torch.equal(sh.sort(-1).values,b.sort(-1).values)
    return sh.reshape_as(mat)
KEYS2='area floor vis dual avg perm ctr dualrgb floorrgb areargb ctrrgb avgrgb permrgb light lightrgb lvis lvisrgb lctr lctrrgb'.split()
@torch.no_grad()
def fit(n,tag,keys):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    base=source(n)[2];w,G,Y,m=data33(n);parent=receipt(n,base)[2];f0=reference_cam(w,G)
    engine=Device(d,PROGRAM,('collect','pick','lines','solve'));test=micro(engine)
    bank=assemble(engine,n,w,G,Y,m,(1,-3,3))
    mix_mats(w,G,f0,bank);cams=cameras(w);ids=idmap(m)
    rows=[];checks=[];trace=[];colors=[];rates=[];states={};weights={}
    def solve(h):
        if h in weights:return weights[h]
        if h in ('perm','avg'):a=scramble(solve('dual'),n,h)
        else:
            coverage=0. if h in ('area','floor') else 2.
            lab=8. if h in ('dual','ctr','light','lctr') else 0.
            a=coupled(engine,n,bank,G,h,.86/9. if h in ('area','light','lvis','lctr') else .24,.86,lab,coverage,trace,code='center' if h in ('ctr','lctr') else 'z')
        weights[h]=a
        return a
    for k in keys:
        start=time.monotonic();fitc=k.endswith('rgb')
        name=k[:-3] if fitc else k
        a=solve(name)
        M=make(G,f0,a,G[3]);torch.cuda.synchronize();tk=time.monotonic()
        if fitc:
            C=invert(n,k,[(c,query(c[0],M)) for c in cams],G[3],24,colors)
            M=make(G,f0,a,C)
        torch.cuda.synchronize();te=time.monotonic()
        r,pack=replay_cam(w,M,ids,n,k);rows+=r
        if fitc and name in states:
            with np.load(d/(name+'.npz')) as prior:
                np.testing.assert_array_equal(pack['z'],prior['z'])
                np.testing.assert_array_equal(pack['alpha'],prior['alpha'])
        archive(d,files,k,**pack,axis=arr(a),color=arr(M['base'][3]))
        states[k]=dict(count=len(ids),digest=axes_digest(M),geometry=digest((*G[:3],a,f0)))
        v=[check_predictions(engine,q,w,query(q['cam'],M),k,n) for q in bank];checks+=v
        err=sum(i['error']+i['invalid'] for i in v)
        rates.append(dict(scan=n,arm=k,low=float(a[0].mean()),high=float(a[1].mean()),solve_s=tk-start,
            color_s=te-tk,full_s=time.monotonic()-start))
        for f,y in [('trace',trace),('source',rows),('rates',rates),('color',colors),('checks',checks)]:
            if y:table(d/(f+'.csv'),y)
        print('FIT',n,k,round(float(a[0].mean()),4),round(float(a[1].mean()),4),round(np.mean([i['psnr'] for i in r]),4),
              sum(i['actual'] for i in v),err,round(te-tk,3),round(time.monotonic()-t,2),flush=True)
        assert not err,(k,err)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,tag,d,files,__file__,type='adaptive',parent=base,base=parent,geometry=receipt(n,source(n)[1])[2],
           arms=keys,states=states,tests=test,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',choices=KEYS2,default=KEYS2)
    a=p.parse_args()
    for n in a.scan:fit(n,a.out,a.arms)
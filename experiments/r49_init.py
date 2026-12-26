"""49A source-only replay and strong controls. No target loader.
Metrics that need reference depths live in a separate, post-freeze executable.
"""
from r48_front import *
import r48_factor as B
from experiments import r32_transport as T0
from statistics import median
HERE=Path(__file__).resolve()
VERSION=sha(HERE)
ROOT=R.checked(J/'results/49A')
ARMS=['D0','D1','D2','D3','D3i','D4','D5','D6','D7']
STRONG=['D2','D3','D3i','D4','D5']
PROTOCOL=dict(pin=PIN,initial_hours=5.9,program=VERSION,api=B.PROGRAM,steps=[180,49,48,24],device='NVIDIA A100',seed=601,score_seed=23,
    budget_bytes=1024000000000,views=[22,25,28],resolution=[504,672],initial='common three-photo primary raw z',arms=ARMS,strong=STRONG,
    selection='minimum four-scene arithmetic mean official CD with list order as tiebreak; compare all guards separately',
    valid='K5 neutral, abs(log ratio) <0.105, score>0.03. discard both for >3mm conflict',
    median_min=256,global_fallback='identity',per_fallback='global',affine='8 IRLS, Huber 2.5mm or scaled inverse, positive slope, src std >=1mm, valid positive field in [0.1,3]m',
    patch=64,stride=32,min_patch=12,window_fallback='D3',slope_fallback='D2',single='five levels x 32 steps, K5 adjacency, no cross-view ties',
    unitJacobian='D6 sets A=1 in cross-view residual only',next='D8 and exchange/count/uniform controls only, at most one anomaly repair, no tuning on six')
def signals(src,w):
    p=load(src/'pairs.npz')
    edges={};K0,E,z=[k.T(w[t]) for t in ('K','E','z')]
    for i,j in permutations(range(3),2):
        pref=f'e{i}{j}_'
        q={t[len(pref):]:k.T(x,torch.bool if x.dtype==bool else torch.float32) for t,x in p.items() if t.startswith(pref)}
        assert set(q)=={'valid','q','epi','t0','zero','neutral','cycle_score','fb'}
        q['neutral']=q['neutral'].bool();q['valid']=q['valid'].bool()
        P=front.geometry32(K0,E,i,j,z)
        c,u,v,t=front.axis(P,z[i])
        assert torch.allclose(q['epi'],((q['q']-c)*v).sum(-1),equal_nan=True,atol=1e-5) and torch.equal(q['t0'],t)
        q['ok']=q['neutral']&(q['cycle_score']>.03)&((1000*(q['zero']/z[i]).log()).abs()<105)
        edges[i,j]=q
    return edges
def raw(src):
    # Verify eight forwards after order reversal, without consulting integrated positions.
    proof=R.verify(src);order=read(src/'orders.json')
    assert len(order)==8 and [x['res'] for x in order]==[672,1008]+[672]*6
    with np.load(src/'evidence.npz') as cache:base={t:cache[t] for t in ('K','E','rgb','z','conf','ids','basis')}
    with np.load(src/'depth8.npz') as a:
        w={t:a['p0_'+t] for t in ['K','E','rgb','z','conf']}
        for i,r in enumerate(order):
            ix=sorted(r['order']);g='p'+str(i)+'_'
            assert np.array_equal(a[g+'E'],w['E'][ix]) or np.max(np.abs(a[g+'E']-w['E'][ix]))<1e-6
            assert np.isfinite(a[g+'z']).all() and a[g+'z'].min()>0
            if i!=1:assert np.array_equal(w['rgb'][ix],a[g+'rgb'])
        assert all(np.array_equal(v,base[t]) for t,v in w.items())
    w.update(ids=base['ids'],basis=base['basis'])
    return w
def evidence(src):
    w=raw(src);pairs=signals(src,w)
    fields,links,base,offset=front.reduce32(w,pairs,'zero')
    count=torch.stack([sum([pairs[i,j]['ok'].int() for j in range(3) if i!=j]) for i in range(3)])
    assert torch.equal(fields['keep'],(count>0)&~fields['conflict'])
    return w,pairs,fields,links,base,offset,count
def affine(x,y,m,xmin,xmax,back,inv=False,minimum=256):
    # row x samples; minimum number and spread are tested in metric depth.
    X=x.double();Y=y.double();sw=m.double()
    n=sw.sum(1,keepdim=True)
    av=(X*sw).sum(1,keepdim=True)/n.clamp_min(1)
    var=((X-av).square()*sw).sum(1,keepdim=True)/n.clamp_min(1)
    valid=(n>=minimum)&(var>=1e-6)
    if inv:X=X.reciprocal();Y=Y.reciprocal()
    scale=.0025*Y.square() if inv else .0025
    weight=sw
    for _ in range(8):
        mass=weight.sum(1,keepdim=True).clamp_min(1e-10)
        xx=(weight*X).sum(1,keepdim=True)/mass
        yy=(weight*Y).sum(1,keepdim=True)/mass
        s=(weight*(X-xx)*(Y-yy)).sum(1,keepdim=True)/(weight*(X-xx).square()).sum(1,keepdim=True).clamp_min(1e-14)
        b=yy-s*xx
        err=(s*X+b-Y).abs().clamp_min(1e-12)
        weight=sw*(scale/err).clamp_max(1.)
    for v in (xmin.double(),xmax.double()):
        q=s*(v.reciprocal() if inv else v)+b
        if inv:q=q.reciprocal()
        valid&=(q>.1)&(q<3.)&q.isfinite()
    valid&=(s>0)&s.isfinite()&b.isfinite()
    return torch.where(valid,s.float(),back[0]),torch.where(valid,b.float(),back[1]),valid
def globalaff(z,y,m,per,inv):
    x=z.flatten(1)
    return affine(x,y.flatten(1),m.flatten(1),x.amin(1,True),x.amax(1,True),
                  (per.reshape(3,1)**(-1 if inv else 1),torch.zeros_like(per.reshape(3,1))),inv)
def local(z,y,m,globalfit):
    import torch.nn.functional as nn
    def windows(t):
        # 504 -> 512. Pad only invalid measurements. Window centres 31.5, 63.5, ...
        t=nn.pad(t[:,None].float(),(0,0,0,8),mode='replicate')
        return nn.unfold(t,64,stride=32).transpose(1,2).reshape(-1,4096)
    x=windows(z);b=windows(y)
    valid=windows(m).bool()
    valid&=nn.unfold(nn.pad(torch.ones_like(m[:,None],dtype=torch.float32),(0,0,0,8)),64,stride=32).transpose(1,2).reshape(-1,4096).bool()
    back=tuple(q.expand(-1,15*20).reshape(-1,1) for q in globalfit[:2])
    # Reject a non-positive interpolant anywhere in its full +/- 32px footprint.
    xmin,xmax=[f(z.flatten(1),1,True).expand(-1,15*20).reshape(-1,1) for f in (torch.amin,torch.amax)]
    a,b,ok=affine(x,b,valid,xmin,xmax,back,False,12)
    v,u=torch.meshgrid(torch.arange(504,device='cuda'),torch.arange(672,device='cuda'),indexing='ij')
    pts=torch.stack([(u-31.5)/(32*19)*2-1,(v-31.5)/(32*14)*2-1],-1)
    q=nn.grid_sample(torch.stack([a,b],1).view(3,15,20,2).permute(0,3,1,2),pts[None].expand(3,-1,-1,-1),align_corners=True,padding_mode='border')
    return z*q[:,0]+q[:,1],ok.view(3,15,20),a,b
def center(w,p,f,L,base,off,tag):
    z=k.T(w['z']);m=f['keep']
    t={};extras={}
    if tag=='D0':return z,t,extras
    if tag=='D1':return z*(.001*base).exp(),t,extras
    per=(.001*off).exp()
    if tag=='D2':return z*per[:,None,None],t,extras
    if tag.startswith('D3') or tag=='D4':
        inv=tag=='D3i';y=z*(.001*f['delta']).exp()
        a,b,ok=globalaff(z,y,m,per,inv)
        t=dict(a=a.flatten().tolist(),b=b.flatten().tolist(),valid=ok.flatten().tolist())
        if tag=='D4':
            x,good,slopes,biases=local(z,y,m,(a,b))
            t['fallback']=int((~good).sum());extras=dict(window=good,scale=slopes,bias=biases)
        elif inv:x=(a[:,:,None]/z+b[:,:,None]).reciprocal()
        else:x=z*a[:,:,None]+b[:,:,None]
        return x,t,extras
    assert tag in ('D5','D6','D7')
    links=L if tag!='D6' else [(*v[:-1],torch.ones_like(v[-1])) for v in L]
    return z*torch.exp(.001*front.diffuse32(w,f,links,off,cross=tag!='D5')),t,extras
def direct(w,pairs,f,x):
    K0,E,z=map(k.T,(w['K'],w['E'],w['z']))
    row=[];arrays={}
    for (i,j),q in pairs.items():
        P=front.geometry32(K0,E,i,j,z)
        D0,t=P
        def diff(a):
            q0=D0*a[...,None]+t
            return (q0[...,:2]/q0[...,2:].clamp_min(.01)-q['q']).norm(dim=-1)
        keep=f['keep'][i]&q['ok'];e=diff(x[i]);pre=diff(z[i])
        areas=dict(i=i,j=j,observed=int(q['ok'].sum()),accepted=int(keep.sum()))
        for name,v in [('after',e),('before',pre)]:
            a=v[keep].double()
            areas[name]=float(a.mean()) if len(a) else None
            areas[name+'_med']=float(a.median()) if len(a) else None
        row.append(areas)
        arrays[f'e{i}{j}']=k.arr(e[keep].half())
    return row,arrays
def package(w,p,f,x):
    modes,t=front.bounds32(w,p,f,x)
    lo,hi=modes['joint']
    return dict(w,center=k.arr(x),delta=k.arr(f['delta']),keep=k.arr(f['keep']),low=k.arr(lo),high=k.arr(hi)),t
def input_path(n):
    return folder(n) if isinstance(n,int) else R.checked(J/'results/48B-ETH'/n/'inputs')
def rel(n):
    return f'scan{n}' if isinstance(n,int) else n
def loadcenter(w,f,path,tag,doverify=True):
    q=path/tag
    if doverify:R.verify(q)
    a=load(q/'result.npz')
    return dict(w,keep=k.arr(f['keep']),delta=k.arr(f['delta']),**{t:a[t] for t in ('center','low','high')})
def checkd7(src,ww):
    with np.load(src/'evidence.npz') as a:
        for t in ww:assert np.array_equal(ww[t],a[t]),(t,float(np.max(abs(ww[t].astype(float)-a[t]))))
def predict(n,group,arms):
    src=input_path(n);out=ROOT/rel(n);pin=sha(src/'verified.json');t=N.sync()
    w,p,f,L,b,off,count=evidence(src)
    request=dict(scan=n,front=pin,program=VERSION,group=group,arms=arms)
    if (out/'sealed.json').exists():
        v=read(out/'sealed.json');assert v['request']==request
        for key,h in v['cells'].items():R.match(out/key/'verified.json',h);R.verify(out/key)
        return
    R.put(out/'request.json',request)
    c=out/'anchors.npz'
    save(c,point_id=np.flatnonzero(k.arr(f['keep'])).astype('i4'),support=k.arr(count.byte()),weight=k.arr(f['weight']),
         conflict=k.arr(f['conflict']),delta=k.arr(f['delta']),**{f'v{i}{j}':k.arr(a['ok']) for (i,j),a in p.items()})
    common=dict(scale=float(b),offset=off.tolist(),keep=int(f['keep'].sum()),conflicts=int(f['conflict'].sum()),anchors=sha(c),front=pin)
    R.put(out/'common.json',common)
    print('INPUT',n,common['keep'],common['conflicts'],round(N.sync()-t,3),flush=True)
    cells={}
    for key in arms:
        d=out/key;req=dict(request,arm=key,common=sha(out/'common.json'))
        if (d/'verified.json').exists():R.verify(d,req)
        else:
            start=N.sync();torch.cuda.reset_peak_memory_stats()
            x,param,aux=center(w,p,f,L,b,off,key);step=N.sync()
            assert torch.isfinite(x).all() and x.min()>.01
            ww,meta=package(w,p,f,x);end=N.sync()
            if key=='D7':checkd7(src,ww)
            rows,errs=direct(w,p,f,x)
            R.table(d/'reprojection.csv',rows)
            save(d/'result.npz',**{t:ww[t] for t in ('center','low','high')},**{t:k.arr(v) for t,v in aux.items()})
            save(d/'reprojection.npz',**errs)
            R.seal(d,req,B.allfiles(d),params=param,meta=meta,peak=torch.cuda.max_memory_allocated(),
                compute_s=step-start,with_bounds_s=end-start,hashes=B.sig(ww))
            R.verify(d,req)
            print('INIT',n,key,round(step-start,4),round(end-start,4),param.get('fallback',0),flush=True)
        cells[key]=sha(d/'verified.json')
    R.put(out/'sealed.json',dict(request=request,cells=cells,common=sha(out/'common.json')))
    print('SCENE',n,len(cells),sha(out/'sealed.json'),flush=True)
@torch.no_grad()
def main(group,chosen=None):
    init();k.precise();k.reset39()
    if group=='dev':ns=DEV;arms=ARMS
    else:
        assert group in ('six','eth') and chosen in STRONG
        sel=read(ROOT/'decision.json');assert sel['strong']==chosen
        if group=='six':ns=SIX
        else:
            from r48_eth import NAMES
            ns=NAMES
        arms=[chosen,'D7']
    plan=dict(PROTOCOL,group=group,seq=list(ns),run_arms=arms,inputs={str(n):sha(input_path(n)/'verified.json') for n in ns},
        limits=sha(J/'reports/protocol48A.json'),estimate=sha(J/'reports/48A-repeat.json'),eval=sha(Path(os.environ['SC'])))
    R.put(ROOT/(group+'.json'),plan)
    for n in ns:predict(n,group,arms);gc.collect()
    R.put(ROOT/(group+'-sealed.json'),{str(n):sha(ROOT/rel(n)/'sealed.json') for n in ns})
    print('LOCK',group,sha(ROOT/(group+'-sealed.json')),flush=True)
if __name__=='__main__':main(*sys.argv[1:])

"""33F1. Virtual camera interventions on challengers near the boundary of a calibrated chart.
No raw pixels beyond the same 1160x870 crops. No evaluation poses, images or masks.
"""
from .r33_light import *
import hashlib
from scipy.spatial.transform import Rotation,Slerp
F1='expand flat full guard random close risk projection extent one gaps active strict'.split()
def join(a,b):
    return tuple(torch.cat((x,y),0).contiguous() for x,y in zip(a,b))
def sample_field(cam,m):
    if m['kind']!='ring':
        from .r33_anatomy import lookup
        return lookup(cam,m)
    G=query(cam,m['parent'])
    if 'mul' in m:
        return (*G[:2],G[2]*m['mul'][:,None],*G[3:])
    X,Q,S,C,A=m['extra']
    alpha=material(m['ax'],blend(cam,X,m['f0']))
    return join(G,(X,Q,S,C,alpha[:,None]))
def extension(M,data,ids):
    x=lambda k:T(data[k])
    if 'mul' in data:return dict(kind='ring',parent=M,mul=x('mul')),ids
    G=tuple(x(k) for k in ['X','Q','S','C','A'])
    label=torch.cat((ids,T(data['identity'],torch.long)))
    return dict(kind='ring',parent=M,extra=G,f0=x('f0'),ax=x('ax')),label
def signature33(data):
    return {k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in data.items()}
def load_visibility(n,tag,k):
    _,q,_=receipt(n,tag)
    if q['type']!='ring':
        from .r33_anatomy import load_anatomy
        return load_anatomy(n,tag,k)
    src=q['parent'];assert receipt(n,src)[2]==q['lock'][str(n)]
    w,M,ids=load_light(n,src,q['base_arm'])
    info=q['states'][k];a=get(n,tag,k)
    data={f:a[f] for f in info['fields']}
    assert signature33(data)==info['digest']
    body,ids=extension(M,data,ids)
    return w,body,ids
def surface(w,M):
    h,b=w['z'].shape[-2:];X=M['parent']['base'][0].view(3,h,b,3)
    z=[]
    for p,e in zip(X,w['E']):z.append(p@T(e[2,:3])+float(e[2,3]))
    return torch.stack(z)
def ring(w,M,flat=False,stride=4,pad=112):
    z=surface(w,M);_,h,b=z.shape
    rgb=T(w['rgb'])/255.
    Y,X=[torch.arange(-pad,v+pad,stride,device=z.device)+(stride-1)*.5 for v in (h,b)]
    y,x=torch.meshgrid(Y,X,indexing='ij')
    uv=torch.stack([x,y],-1)
    anchor=uv.clamp(min=0.)
    anchor=torch.minimum(anchor,T([b-1,h-1]))
    diff=uv-anchor;dt=torch.linalg.norm(diff,dim=-1);normal=F.normalize(diff,dim=-1)
    is_out=dt>0
    assert int(is_out.sum())==19600
    D=T([[1/stride,0,(pad+.5)/stride-.5],[0,1/stride,(pad+.5)/stride-.5],[0,0,1.]])
    groups=[];owners=[];distance=[]
    for i,(k,e) in enumerate(zip(w['K'],w['E'])):
        y0=sample(z[i],anchor);colors=sample(rgb[i],anchor)
        if not flat:
            inv=y0.reciprocal()
            slopes=torch.stack([(inv-1./sample(z[i],anchor-normal*r))/r for r in (4.,8.,16.,24.,32.)])
            g=slopes.median(0).values
            mad=abs(slopes-g).median(0).values
            dz=torch.where(mad*y0.square()<.001,g,0.)
            shift=(inv+dz*dt).clamp_min(.1).reciprocal()-y0
            cap=(dt*.002).clamp_max(.12)
            y0=(y0+shift.clamp(-cap,cap)).clamp_min(.21)
        G,ok=surf.form(y0,D@T(k),e,colors,foot=.72,flat=flat)
        assert ok.all()
        groups.append(tuple(x[is_out.flatten()] for x in G))
        owners.append(torch.full_like(dt[is_out],i,dtype=torch.long));distance.append(dt[is_out])
    H=surf.fuse(groups)
    cams=cameras(w)
    f=torch.cat([freq(c[0],a) for c,a in zip(cams,H[0].chunk(3))])/stride
    ax=torch.stack([torch.full_like(f,x) for x in (.24,.86)])
    assert torch.isfinite(f).all() and f.min()>0.
    return dict(kind='ring',parent=M,extra=H,f0=f,ax=ax),torch.cat(owners),torch.cat(distance)
def subset(m,ids,use):
    x,q,s,c,a=m['extra']
    return dict(X=arr(x[use]),Q=arr(q[use]),S=arr(s[use]),C=arr(c[use]),A=arr(a[use]),
        identity=arr(ids[use]),f0=arr(m['f0'][use]),ax=arr(m['ax'][:,use]),candidate=arr(use))
def synthetic_poses(w):
    # Pose interpolation in SE(3) without any evaluation-view metadata.
    K,E=w['K'],w['E'];_,h,b=w['z'].shape
    for j,l in [(0,1),(1,2),(2,0)]:
        rot=Slerp([0.,1.],Rotation.from_matrix(np.stack([E[v,:3,:3] for v in (j,l)])))
        c,d=[-E[v,:3,3]@E[v,:3,:3] for v in (j,l)]
        for a in (.5,.2,.8):
            k=(1.-a)*K[j]+a*K[l]
            e=np.eye(4);e[:3,:3]=rot(a).as_matrix();e[:3,3]=-e[:3,:3]@((1.-a)*c+a*d)
            yield j,l,a,calibration(k,e,h,b),k,e
@torch.enable_grad()
def influence(cam,g,gap=None):
    c=g[3].detach().requires_grad_(True);col=render(cam,*set_rgb(g,c))['rgb']
    d=torch.ones_like(col)
    if gap is not None:d[:,:,1]=gap
    v,=torch.autograd.grad(col,c,d.contiguous())
    return v
def weights(n,w,model,bank,history):
    x=model['extra'][0];nc=len(x);z=x.new_zeros(nc)
    risk=z.clone();seen=z.clone();gain=z.clone();single=z.clone();proj=z.clone()
    for kind,grids in bank.items():
        for i,(cam,im) in enumerate(grids):
            full=query(cam,model)
            r=influence(cam,full)[-nc:,0]
            # Integrated responsibility in units of an original source pixel.
            factor=672*504/(im.shape[0]*im.shape[1])
            risk+=r*factor
            history.append(dict(scan=n,category=kind,view=i,second=i,fraction=0.,covered=int((r>0).sum()),
                 total=float(r.sum()),gap=None))
    for i,(j,l,a,cam,k,e) in enumerate(synthetic_poses(w)):
        full=query(cam,model);base=query(cam,model['parent'])
        cov=render(cam,*base)['alpha'];gap=(1.-cov).clamp(0.,1.).square()
        op=influence(cam,full,gap)[-nc:]
        assert op[:,0].min()>=-1.e-5 and (op[:,1]-op[:,0]).max()<.0002
        seen+=op[:,0];gain+=op[:,1]
        if i==0:single+=op[:,1]
        p=(x@T(e[:3,:3]).T+T(e[:3,3]))@T(k).T
        uv=p[:,:2]/p[:,2:].clamp_min(1.e-5)
        vis=(p[:,2]>.2)&(uv>=0).all(1)&(uv<T([672,504])).all(1)
        proj+=vis.float()
        history.append(dict(scan=n,category='novel',view=j,second=l,fraction=a,
             covered=int((op[:,0]>0).sum()),total=float(op[:,0].sum()),gap=float(op[:,1].sum())))
    return dict(risk=risk,seen=seen,gain=gain,single=single,proj=proj)
def decisions(n,dist,score,fraction):
    g=torch.Generator(device='cuda').manual_seed(33301+n)
    r=torch.rand(dist.shape,device=dist.device,generator=g)
    risk=score['risk'];coverage=score['seen'];gap=score['gain']
    eligible=risk<.01
    def top(x):
        k=int(round(len(x)*fraction))
        assert x.isfinite().all() and 0<k<len(x)
        return torch.argsort(x,descending=True,stable=True)[:k].sort().values
    # Ratios with a positive offset give a deterministic, comparison-ready score.
    # Add random jitter only within the integer tiers for count and radius controls.
    return dict(full=torch.arange(len(dist),device=dist.device),
        guard=torch.where(eligible)[0],
        random=top(r),close=top(-dist+.0001*r),risk=top(-risk+.0000001*r),
        projection=top(score['proj']+.01*r),extent=top(coverage),
        one=top(score['single']/(.5+risk)),
        gaps=top(gap),active=top(gap/(.5+risk)),
        strict=top(torch.where(eligible,gap+.000001*r,-risk)))
@torch.no_grad()
def run(n,stage,src,base,arms,lock,fraction):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if (scene(n,stage)/'sealed.json').exists():
        d,q,h=receipt(n,stage)
        assert q['lock']==lock and q['arms']==arms and q['fraction']==fraction
        for name,h in q['files'].items():io.verified(d/name,h)
        return
    d=out(n,stage);files={};rows=[];rates=[];states={};history=[]
    assert receipt(n,src)[2]==lock[str(n)]
    w,M,ids=load_light(n,src,base);ref=get(n,src,base)
    assert tuple(w['ids'])==SOURCES
    bank,hs=capture(n,w);m,tags,dist=ring(w,M);score=weights(n,w,m,bank,history)
    table(d/'simulations.csv',history)
    archive(d,files,'ranking',**{k:arr(v) for k,v in score.items()},distance=arr(dist),tags=arr(tags))
    chosen=decisions(n,dist,score,fraction)
    print('QUERIES',n,len(dist),len(chosen['guard']),round(time.monotonic()-t,2),flush=True)
    def indicators(mask):
        return {k:float(s[mask].sum()) for k,s in score.items()}
    for k in arms:
        tic=time.monotonic();ii=chosen.get(k,chosen['full'])
        if k=='expand':
            y,x=torch.meshgrid(torch.arange(504,device='cuda'),torch.arange(672,device='cuda'),indexing='ij')
            boundary=(x<3)|(y<3)|(x>668)|(y>500)
            data=dict(mul=arr(torch.where(boundary,5.,1.).flatten().repeat(3)))
            ii=ii[:0]
        elif k=='flat':
            a,f,_=ring(w,M,flat=True);data=subset(a,f,ii)
        else:data=subset(m,tags,ii)
        current,index=extension(M,data,ids)
        a,pack=replay_cam(w,current,index,n,k)
        before=ref['z'];now=pack['z']
        row=dict(scan=n,arm=k,total=len(index),extra=len(ii),replaced=int(np.count_nonzero(abs(now-before)>.005)),
          added=int(np.count_nonzero((before<=0)&(now>0))),lost=int(np.count_nonzero((before>0)&(now<=0))),
          moved=int(np.count_nonzero(abs(pack['rgb'].astype('i2')-ref['rgb'].astype('i2')).max(-1)>5)),
          **indicators(ii),seconds=time.monotonic()-tic)
        archive(d,files,k,**pack,**data)
        states[k]=dict(digest=signature33(data),fields=sorted(data))
        rates.append(row);rows+=a
        table(d/'rates.csv',rates);table(d/'source.csv',rows)
        print('ADD',n,k,row['extra'],row['replaced'],row['moved'],round(row['gain']),round(row['risk']),
              round(time.monotonic()-t,2),flush=True)
    finish(n,stage,d,files,__file__,type='ring',parent=src,base_arm=base,states=states,arms=arms,
            fraction=fraction,lock=lock,photos=hs,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(arms),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--src',default='33E1');p.add_argument('--out',required=True)
    p.add_argument('--base',default='bothrgb');p.add_argument('--fraction',type=float,default=.20)
    p.add_argument('--arms',nargs='+',choices=F1,default=F1);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:run(n,a.out,a.src,a.base,a.arms,lock,a.fraction)

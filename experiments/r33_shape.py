"""R33D1. Commit competing displacements to every part of a consistent surface Gaussian.
No image from a side or reference-depth evaluation is used here.
"""
from .r33_adapt import *
D1='middle open raw split cycle triple simple reverse added known'.split()
def proposals(n,w,a,src):
    s=source(n)[2];_,r,_=receipt(n,src)
    assert r['parent']==s and r['reference']==receipt(n,s)[2]
    x=get(n,src,'panel')
    p={k:T(u,torch.bool if u.dtype==np.bool_ else torch.float32) for k,u in x.items()}
    on=T(get(n,source(n)[1],'anchors')['keep'],torch.bool)
    p['added']=p['cycle']*(~on)
    p['known']=p['cycle']*on
    p['reverse']=-p['cycle']
    p['simple']=p['open']*p['cycle_valid']
    p['middle']=torch.zeros_like(p['cycle'])
    return p,on
def shape(w,a,dz):
    z=T(a['z'])+.001*dz
    return z,build(w,z,T(a['rgb']))
def shapesig(G):
    return digest(G) if not isinstance(G,dict) else axes_digest(G)
def load_shape(n,tag,k):
    _,r,_=receipt(n,tag)
    if r['type']!='move':
        from .r33_refit import reload_fit
        return reload_fit(n,tag,k)
    assert r['base']==receipt(n,r['parent'])[2]
    w,a,G=payload(n,r['parent'],'middle')
    x=get(n,tag,k);z,M=shape(w,a,T(x['delta']))
    if 'color' in x:M=set_rgb(M,T(x['color']))
    if 'axis' in x:M=make(M,reference_cam(w,M),T(x['axis']),M[3])
    assert shapesig(M)==r['states'][k]['digest']
    return w,M,idmap(z)
def move_metrics(n,key,dz,on,G,A):
    moved=dz.abs()>.25
    rot=abs((A[1]*G[1]).sum(1)).clamp(0.,1.)
    X=1000.*(A[0]-G[0]).norm(dim=-1)
    return dict(scan=n,arm=key,mean=float(dz.abs().mean()),motion=float(X.mean()),active=int(moved.sum()),
      rot_deg=float((2.*torch.acos(rot)*180./math.pi).mean()),over10=int((rot<math.cos(math.pi/36)).sum()),
      anchor=int((moved&on).sum()),new=int((moved&~on).sum()),other=int(((rot<math.cos(math.pi/36))&~moved.flatten()).sum()))
@torch.no_grad()
def emit(n,tag,src,keys,lock):
    precise();d=out(n,tag);files={};t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    s=source(n)[2];w,a,G=payload(n,s,'middle')
    assert receipt(n,src)[2]==lock[str(n)]
    p,on=proposals(n,w,a,src);ids=idmap(on)
    rows=[];stats=[];states={}
    for k in keys:
        dz=p[k];z,H=shape(w,a,dz)
        if k=='middle':assert digest(H)==digest(G)
        m=move_metrics(n,k,dz,on,G,H)
        r,pack=replay33(w,H,ids,n,k)
        rows+=r;stats.append(m)
        archive(d,files,k,**pack,delta=arr(dz))
        states[k]=dict(digest=digest(H),count=len(ids))
        table(d/'source.csv',rows);table(d/'move.csv',stats)
        print('MOVE',n,k,m['active'],m['over10'],round(np.mean([x['psnr'] for x in r]),5),
              round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,type='move',parent=s,base=receipt(n,s)[2],panel=src,lock=lock,
       arms=keys,states=states,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(keys),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--src',default='33D0r');p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=D1,default=D1);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:emit(n,a.out,a.src,a.arms,lock)
"""44G3c. Sparse disocclusion donors from the adjoint of a matched SH3 field.
No held-out cameras or images. Selection is independent from the guard passes.
"""
from . import r44_lattices as A
from .r44_lattices import R,L,P,sh,eq,rec,torch,np,Path,DEV,time,gc,csv,argparse
PIN='844df6bfaf417fcd3b0390c3cc87305a8b0e6fa79ded374cb507d0e11c82ca04'
ORDERS=('Adjoint','Random','Median','Clear')
SEED=448599
K=25401
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-sparse'/t)
def request(n,t):
    return dict(tag=t,scan=n,training=PIN,orders=list(ORDERS),budget=K,seed=SEED,
                **R.meta(__file__,A.__file__,A.F.__file__))
@torch.enable_grad()
def vote(obj,v,mask,ref):
    cam,(x,q,s,c,o)=R.forward(obj,v)
    col=c.detach().requires_grad_(True)
    y,_,stats=cam(means3D=x,means2D=torch.zeros_like(x),scales=s,rotations=q,opacities=o,colors_precomp=col)
    assert torch.equal(y.permute(1,2,0),ref['rgb']) and torch.equal(stats[1],ref['alpha'])
    g=torch.stack([mask,torch.ones_like(mask),ref['id']>=0]).to(y)
    z,=torch.autograd.grad(y,col,g.contiguous())
    z=z.detach()
    assert z.shape==c.shape and torch.isfinite(z).all() and float(z.min())>=-1.e-6
    sums=z.double().sum(0);truth=(stats[1].double()[None]*g).sum((1,2))
    err=float(((sums-truth).abs()/truth.clamp_min(1.)).max())
    assert err<1.e-4 and (z[:,0]<=z[:,2]*1.0001+1.e-5).all() and (z[:,2]<=z[:,1]*1.0001+1.e-5).all()
    return z.clamp_min(0.),err
def orders(mass,med,safe,n,k):
    def top(score,mask):
        i=np.flatnonzero(mask)
        a=np.argsort(-score[i],kind='stable')[:k]
        return np.sort(i[a]).astype('i8')
    ok=mass>0
    rng=np.random.default_rng(SEED+n)
    return dict(Adjoint=top(mass,ok),Random=top(rng.random(len(ok)),ok),
                Median=top(med,med>0),Clear=top(mass,ok&safe))
def test():
    a=np.array([1.,0.,3.,7.,1.]);b=np.array([0,0,3,1,2])
    q=orders(a,b,np.array([True,True,True,False,False]),24,2)
    assert all(q[k].tolist()==i for k,i in zip(('Adjoint','Median','Clear'),([2,3],[2,4],[0,2])))
    assert not 1 in q['Random'] and len(q['Random'])==2
    print('SPARSE_RANK_TEST',K,flush=True)
def select(n,t):
    tm=R.now();torch.cuda.reset_peak_memory_stats()
    d=root(t)/'selection'/f'scan{n}';req=request(n,t)
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req)
    X,obj,u=A.load(n,'pair1',PIN);m=len(obj['xyz']);assert sh.degree(obj)==sh.degree(X.obj)==3
    weights=torch.zeros((m,3),dtype=torch.float64,device='cuda')
    freq=torch.zeros(m,dtype=torch.long,device='cuda');med=freq.clone()
    views=[];rows=[]
    for v in X.virtual:
        a=R.render(X.obj,v);b=R.render(obj,v)
        z=(a['id']<0)&(b['id']>=0)
        h=torch.bincount(b['id'][z].long(),minlength=m)
        w,err=vote(obj,v,z,b)
        med+=h;weights+=w;freq+=w[:,0]>0
        views.append(dict(view=v.key,role=v.role,holes=int(z.sum()),rays=int((a['id']<0).sum()),
            voters=int((w[:,0]>0).sum()),medians=int((h>0).sum()),error=err))
        del a,b,w,h,z
    assert len(views)==72
    s=sh.numpy(weights);c=sh.numpy(med);f=sh.numpy(freq);q=u['Crop']
    mass=s[:,0];rank=orders(mass,c,q['safe'],n,K)
    assert list(rank)==list(ORDERS) and mass.sum()>0 and c.sum()==sum(v['holes'] for v in views)
    for key,i in rank.items():
        assert len(i)>0 and len(np.unique(i))==len(i)<=K and np.all(np.diff(i)>0)
        rows.append(dict(scan=n,arm=key,count=len(i),pool=int((mass>0).sum()),med_pool=int((c>0).sum()),
            med=int(c[i].sum()),med_share=float(c[i].sum()/max(1,c.sum())),
            adjoint=float(mass[i].sum()),share=float(mass[i].sum()/mass.sum()),mean_views=float(f[i].mean()),
            all_credit=float(s[i,1].sum()),safe=int(q['safe'][i].sum()),strong=int((q['strong'][i]>0).sum()),
            conflict=int((q['cross_free'][i]|q['own_free'][i]).sum()),lock=R.digest(i)))
    files=[d/'request.json']
    for name,r in [('views',views),('orders',rows)]:
        p=d/(name+'.csv');rec.table(p,r);files.append(p)
    p=d/'rank.npz';files.append(p)
    with rec.produce(p) as fp:np.savez_compressed(fp,**rank)
    with np.load(p,allow_pickle=False) as z:
        for key in ORDERS:assert np.array_equal(z[key],rank[key])
    rec.seal(d,req,files,elapsed=R.now()-tm,peak=torch.cuda.max_memory_allocated(),
            mass=R.digest(mass.copy()),medians=R.digest(c))
    rec.verify(d,req);print('SPARSE_PICK',n,[r['count'] for r in rows],[round(r['share'],4) for r in rows],flush=True)
def load(n,t):
    d=root(t)/'selection'/f'scan{n}';q=rec.verify(d)['request']
    assert q['scan']==n and q['training']==PIN and q['orders']==list(ORDERS) and q['tag']==t
    for k,h in q['code'].items():rec.match(Path(__file__).parent/k,h)
    with np.load(d/'rank.npz',allow_pickle=False) as f:a=dict(f)
    b=A.table(d/'orders.csv')
    assert len(b)==len(a)==len(ORDERS)
    for r in b:
        k=r['arm'];assert k in ORDERS and r['lock']==R.digest(a[k]) and len(a[k])==int(r['count'])<=K
    return a,rec.sha(d/'verified.json')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('step',choices=('test','select'))
    p.add_argument('--tag',default='rank1');p.add_argument('--scan',nargs='+',choices=DEV,type=int,default=list(DEV))
    a=p.parse_args();assert __debug__
    if a.step=='test':test()
    else:
        R.setup();R.renderer.check_id()
        for n in a.scan:select(n,a.tag);gc.collect();torch.cuda.empty_cache()

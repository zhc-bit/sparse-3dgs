"""Give each competitive parent an independent, equal-size extension under its own ray allowances."""
from .r33_bound import *
@torch.no_grad()
def nearest(n,stage,src,base,lock,budget=11760):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    assert receipt(n,src)[2]==lock[str(n)]
    if (scene(n,stage)/'sealed.json').exists():
        d,q,h=receipt(n,stage);assert q['lock']==lock and q['base_arm']==base
        for p,h in q['files'].items():io.verified(d/p,h)
        return
    d=out(n,stage);files={};eng=Device(d,BOUND,('budgets',))
    w,P,ids,views,hs=bankdata(n,src,base);ref=get(n,src,base)
    m,tags,dist,flag,peak,q=obtain(n,w,P,views,eng,'slant',False,.0058)
    table(d/'limits.csv',q);archive(d,files,'sets',slant=arr(flag),slant_peak=arr(peak))
    gen=torch.Generator(device='cuda').manual_seed(3305+n)
    v=-dist+.00001*torch.rand(dist.shape,device='cuda',generator=gen)
    safe=flag==0;assert safe.sum()>=budget
    chosen=torch.argsort(torch.where(safe,v,-torch.inf),descending=True,stable=True)[:budget].sort().values
    data=subset(m,tags,chosen)
    H,J=extension(P,data,ids);checks=[]
    replay_all(n,'near',views,H,checks);table(d/'replay.csv',checks)
    assert sum(z['bad'] for z in checks)==0
    r,pack=replay_cam(w,H,J,n,'near')
    np.testing.assert_array_equal(pack['z'],ref['z'])
    table(d/'source.csv',r);archive(d,files,'near',**data,**pack)
    states=dict(near=dict(digest=signature33(data),fields=sorted(data)))
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    finish(n,stage,d,files,__file__,type='ring',parent=src,base_arm=base,states=states,arms=['near'],
        budget=budget,pool=int(safe.sum()),lock=lock,photos=hs,ptx=eng.sha,
        seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,stage,base,len(chosen),int(safe.sum()),round(time.monotonic()-t,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--src',default='33TLight')
    p.add_argument('--base',required=True);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:nearest(n,a.out,a.src,a.base,lock)

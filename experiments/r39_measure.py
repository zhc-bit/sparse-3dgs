"""R39C. Revisit true photo correspondence for each independently estimated geometry.
Only measured cycles can create new support. No score or external geometry is used.
"""
from .r39_motion import *
from .r39_input import prepare39,pixels39,permutations
from .r34_photo import sweep
from .r33_challenge import cycle,stack_33
from .r33_refit import solve_chart
from .r33_joint import goals33
def load39photos(n,src):
    q=receipt39(n,src)[1]
    trip=prepare39(raw(n,SOURCES),q['policy'])
    assert trip[3]==q['raw'] and pixels39(trip)==q['pixels']
    np.testing.assert_array_equal(trip[0],q['K'])
    return trip
def measure39(n,w,K,im,z,steps=49,width=7):
    bank={(i,j):sweep(n,w,K,im,z,i,j,steps,width) for i,j in permutations(range(3),2)}
    for i,j in bank:cycle(z,bank,i,j)
    return stack_33(w,bank)
def refine39(n,w,a,p,trace):
    z=T(a['z']);m=T(w['keep'],torch.bool)
    Y=T(w['z'])*torch.exp(T(w['delta'])*.001)*1000.
    goals,counts=goals33(w,a,p,m,Y)
    y,mask=goals['combined']
    v=solve_chart(n,w,a,p['cycle'],p['cycle_valid'].float(),False,trace)
    new=z+.001*v[0]
    assert torch.isfinite(new).all() and torch.isfinite(y).all() and new.min()>.01
    assert int(mask.sum())==counts['original']+counts['extra']
    return new,y,mask,counts
@torch.no_grad()
def run39c(n,tag,src,parent,arms,lock):
    if saved39(n,tag,lock,arms):return
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    d=out39(n,tag);files={};rows=[];alltr=[]
    w=get39(n,src,'evidence');trip=load39photos(n,src)
    K=T(trip[0]);im=T(np.stack(trip[2]))/255.
    for key in arms:
        a=state39(n,w,parent,key);z=T(a['z'])
        torch.cuda.synchronize();t0=time.monotonic()
        p=measure39(n,w,K,im,z);torch.cuda.synchronize();t1=time.monotonic()
        tr=[];new,y,mask,counts=refine39(n,w,a,p,tr)
        torch.cuda.synchronize();t2=time.monotonic()
        archive(d,files,key,z=arr(new),target=arr(y),mask=arr(mask))
        alltr.extend([dict(arm=key,**v) for v in tr])
        dv=(new-z).abs()*1000.
        rows.append(dict(scan=n,arm=key,measure=t1-t0,solve=t2-t1,save=time.monotonic()-t2,**counts,
            cycles=int(p['cycle_valid'].sum()),total=int(mask.sum()),mean=float(dv.mean()),p95=float(dv.quantile(.95))))
        table(d/'solver.csv',alltr);table(d/'measured.csv',rows)
        print('MEASURE39',n,key,int(mask.sum()),counts['extra'],round(t2-t0,2),flush=True)
    finish39(n,tag,d,files,__file__,t,arms=arms,lock=lock,src=src,parent=parent,steps=49,width=7)
if __name__=='__main__':
    a,ns=args39(['parent']);torch.set_num_threads(2);cv2.setNumThreads(1)
    r=receipt39(ns[0],a.parent)[1];src=r['src']
    lock=freeze39([src,a.parent],ns)
    for n in a.scan:run39c(n,a.out,src,a.parent,r['arms'],lock)

"""32C1. Independent diagnosis of matching after all observations and response maps are sealed.
No oracle masks or label images leave this process.
"""
from .r32_response import *
from .r32_restore import referee
def reference32(n,w):
    p=uvgrid(*w['z'].shape[-2:]);truth=[];sig={};cams=[]
    for i,v in enumerate(SOURCES):
        q,h=referee(n,v);sig[str(v)]=h;k,e=camera(n,[v])
        np.testing.assert_allclose(e[0],w['E'][i],atol=1.e-6)
        xy=(p@torch.linalg.inv(T(w['K'][i])).T@T(k[0]).T)[...,:2]
        x,y=xy.round().long().unbind(-1);assert x.min()>=0 and x.max()<1600 and y.min()>=0 and y.max()<1200
        truth.append(T(q)[y,x]);cams.append((T(k[0]),T(e[0]),T(q)))
    return torch.stack(truth),cams,sig
def top(mask,score,k):
    keep=torch.zeros_like(mask);idx=mask.flatten().nonzero().flatten()
    if k:
        assert k<=len(idx)
        keep.view(-1)[idx[torch.topk(score.flatten()[idx],k,sorted=False).indices]]=True
    return keep
def strata(n,i,j,w,truth,cams):
    y=truth[i];p=uvgrid(*y.shape)
    k,e,image=cams[j]
    q,t=transfer(w['K'][i],w['E'][i],k,e,p,y*.001)
    valid=inside(q,1200,1600,2)&(t>.1)&(y>0)
    d=sample(image,q,'nearest')
    seen=valid&(d>0)&(abs(d-t*1000.)<=5.)
    back=valid&(d>0)&(t*1000.>d+5.)
    return dict(all=y>0,seen=seen,behind=back,other=(y>0)&~seen&~back)
def audit_pair(n,i,j,w,truth,cams,m):
    y=truth[i];z=T(w['z'][i]);part=strata(n,i,j,w,truth,cams)
    base=abs(z*1000-y)
    sel=m['support']&m['same'];trust=m['trust']
    count=int(sel.sum())//2
    policies=dict(cycle=m['cycle_score'],variance=m['scatter_score'],response=m['rank'],linear=m['linear'],
                  reverse=-m['rank'],random=torch.rand_like(z))
    groups={k:top(sel,u,count) for k,u in policies.items()}
    assert all(int(g.sum())==count for g in groups.values())
    common=sel&m['direct_ok']
    full=sel&m['plane_ok']&m['direct_ok']
    arms=['zero','avg','fix','anti','roll','shrink']
    tests=[('all','initial','initial',torch.ones_like(sel)),('natural','direct','direct',m['direct_ok']),
          ('natural','zero','zero',m['neutral']),('natural','plane','plane',m['plane_ok'])]
    for k in arms:
        for area,x in [('same',sel),('trusted',trust)]:tests.append((area,k,k,x))
    for k in ['zero','direct','avg','fix']:
        tests.append(('direct_overlap',k,k,common));tests.append(('plane_overlap',k,k,full))
    tests.append(('plane_overlap','plane','plane',full))
    for key,pick in groups.items():
        for k in ['zero','avg','fix']:tests.append(('equal',key,k,pick))
    for lo,up in [(-9999.,-.3),(-.3,-.1),(-.1,.1),(.1,.3),(.3,.6),(.6,.9),(.9,9999.)]:
        a=sel&(m['slope']>=lo)&(m['slope']<up)
        for k in ['zero','fix']:tests.append(('slope',str(lo),k,a))
    rows=[];total=int((y>0).sum());eps=z.new_zeros(())
    for experiment,key,k,g in tests:
        err=base if k=='initial' else abs(1000*m[k]-y)
        stay=base.clamp_max(20);e=err.clamp_max(20)
        for region,p in part.items():
            mask=p&g;ns=int(mask.sum())
            def avg(x):return float(x[mask].double().mean()) if ns else None
            def cnt(x):return int((x&mask).sum())
            rows.append(dict(scan=n,i=i,j=j,experiment=experiment,policy=key,arm=k,part=region,
                  N=total,submitted=int(g.sum()),m=ns,old20=avg(stay),L20=avg(e),L5=avg(err.clamp_max(5)),
                  gain=float((stay[mask]-e[mask]).double().sum())/total,
                  correct=cnt(err<=1),within=cnt(err<=5),bad=cnt(err>20),saved=cnt((base>5)&(err<=5)),
                  hurt=cnt((base<=5)&(err>5)),h20=cnt((base<=20)&(err>20)),seen=cnt(part['seen']),slope=avg(m['slope'])))
    return rows
@torch.no_grad()
def run(n,src,stage,lock):
    d=out(n,stage);precise();t=time.monotonic();torch.manual_seed(3201+n)
    r,q,h=receipt(n,src);assert h==lock[str(n)];w=get(n,q['inputs'],q['initial'])
    truth,cams,sig=reference32(n,w);rows=[]
    for i,j in permutations(range(3),2):
        m=paired(n,src,i,j)
        rows.extend(audit_pair(n,i,j,w,truth,cams,m));table(d/'effects.csv',rows)
        print('AUDIT',n,i,j,len(rows),round(time.monotonic()-t,1),flush=True)
    finish(n,stage,d,{},__file__,inputs=src,lock=lock,truth=sig,rows=len(rows),seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();lock=freeze(a.src,DEV)
    for n in a.scan:run(n,a.src,a.out,lock)

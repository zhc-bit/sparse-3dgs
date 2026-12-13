"""21B3. Actual edits and per-ray optimistic bounds, post-freeze evaluation only."""
from .r21_ribbon import *
from .r20_contrast import saved,check
from .r18_matcheval import regions,summaries,rays
from .r17_direct import score_groups
import open3d as o
def evaluate(n,d):
    data,h=saved(n,'R20','20D2');A=data['both_buffer']
    R,y,weak,_,held=rays(n);y=y.astype(float);Y=to(y);X=A.cpu().numpy()
    groups,metadata=regions(n,d,R,y,weak,X)
    more,_=score_groups(n,R,y,weak,X)
    groups.update(hidden=more['robust_all3']&groups['object'],other=~groups['object'])
    parts={k:to(v) for k,v in groups.items()}
    return A,R,Y,parts,dict(parent=h,held=held,groups=metadata)
def eval_pair(n,key,Z,Y,A,parts):
    data=summaries(n,key,Z,Y,A,parts);base=abs(A-Y).clamp_max(200)
    for row in data:
        w=parts[row['part']]
        b=float(base[w].mean()) if row['m'] else None
        row.update(baseline=b,rel=1.-row['L']/b if b else None,net5=row['save5']-row['hurt5'])
    return data
def allhits(R,X,p,k):
    x,f=strips(X,p,k,4.);S=geometry(x,f)
    u=S.list_intersections(o.core.Tensor(np.ascontiguousarray(R,'f4')),nthreads=2)
    i=to(u['ray_ids'].numpy().astype('i8'));h=to(u['primitive_ids'].numpy().astype('i8'));e=h//2
    z=to(u['t_hit'].numpy()).double()*1000.
    uv=to(u['primitive_uvs'].numpy()).double()
    # triangles [0,2,1] and [1,2,3], vertices 2 and 3 are outer.
    width=4.*torch.where((h%2)==0,uv[:,0],uv.sum(1))
    assert bool(torch.isfinite(z).all()) and bool((z>0).all())
    pos=to(R).double();a=pos[i,:3]*1000.+pos[i,3:]*z[:,None]
    off=a-to(X[p['ids'][:,0]])[e]*1000.;u=dot(off,to(p[k])[e])
    return i,z,width,to(p['source'])[e],(u-width).abs()
def bound(n,key,e,A,Y,parts):
    base=abs(A-Y).clamp_max(200.);rows=[]
    for part,w in parts.items():
        m=int(w.sum());b=base[w];cost=e[w]
        rows.append(dict(scan=n,arm=key,part=part,m=m,base=float(b.mean()) if m else None,L=float(cost.mean()) if m else None,
            mass=float((b-cost).sum()/len(e)),rel=float(1-cost.sum()/b.sum()) if m else None,
            net5=int((cost<=5.).sum()-(b<=5.).sum()),rescue=int((cost<=20.).sum()-(b<=20.).sum())))
    return rows
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    A,R,Y,parts,meta=evaluate(n,d);(X,_),p,tag,h=load21(n)
    scores,h2=saved(n,'R21','21B2');assert set(scores)==set(STATIC)
    rows=[];audit=[];bounds=[];history=[]
    for key,Z in scores.items():rows.extend(eval_pair(n,key,Z,Y,A,parts))
    table(d/'pair.csv',rows)
    base=abs(A-Y).clamp_max(200.);best={}
    for k in KINDS:
        i,z,width,source,delta=allhits(R,X,p,k);good=z<A[i]
        history.append(dict(scan=n,arm=k,count=len(i),earlier=int(good.sum()),negative=int((width<-.0001).sum()),large=int((width>4.0001).sum()),
            maxdiff=float(delta.max()),p999=float(torch.quantile(delta,.999)),wrong=int((delta>.01).sum())))
        for label,tau in WIDTH.items():
            name=k+'_'+label;ok=(width<=tau+1.e-6)&good
            first=A.clone();first.scatter_reduce_(0,i[ok],z[ok],reduce='amin')
            audit.append(check(n,name,first,scores[name]))
            for part,s in [('all',ok),('center',ok&(source==0)),('tail',ok&(source==1)),('add',ok&(source==2))]:
                e=base.clone();e.scatter_reduce_(0,i[s],abs(z[s]-Y[i[s]]),reduce='amin')
                bounds.extend(bound(n,name+'_'+part,e,A,Y,parts))
                best[label,part]=torch.minimum(e,best.get((label,part),base))
            print('BOUND',n,name,audit[-1]['miss'],audit[-1]['wrong'],round(time.monotonic()-t,2),flush=True)
        table(d/'status.csv',audit);table(d/'width.csv',history)
    for (label,part),e in best.items():bounds.extend(bound(n,'both_'+label+'_'+part,e,A,Y,parts))
    table(d/'bounds.csv',bounds)
    io.put(d/'sealed.json',dict(scan=n,source=h,reference=h2,meta=meta,files={k:io.sha(d/k) for k in [
        'pair.csv','status.csv','width.csv','bounds.csv','knn-cost.json']},code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),len(bounds),len(audit),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='21B3');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

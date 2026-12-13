"""21B4. Re-build each physical finite-width bank to check 4mm prefix estimates."""
from .r21_bound import *
import csv
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);st=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    A,R,Y,parts,meta=evaluate(n,d);(X,_),p,tag,h=load21(n)
    scores,h2=saved(n,'R21','21B2');assert set(scores)==set(STATIC)
    old=folder('R21')/'21B3'/d.name;s=io.read(old/'sealed.json');assert s['source']==h and s['reference']==h2
    q=io.verified(old/'bounds.csv',s['files']['bounds.csv'])
    with q.open(encoding='utf-8-sig') as f:ref={(x['arm'],x['part']):x for x in csv.DictReader(f)}
    audit=[];bounds=[];best={}
    base=abs(A-Y).clamp_max(200.)
    for k in KINDS:
        for label,tau in WIDTH.items():
            name=k+'_'+label;x,f=strips(X,p,k,tau);S=geometry(x,f)
            u=S.list_intersections(o.core.Tensor(np.ascontiguousarray(R,'f4')),nthreads=2)
            i=to(u['ray_ids'].numpy().astype('i8'));e=to(u['primitive_ids'].numpy().astype('i8'))//2
            z=to(u['t_hit'].numpy()).double()*1000.;source=to(p['source'])[e];ok=z<A[i]
            first=A.clone();first.scatter_reduce_(0,i,z,reduce='amin')
            a=check(n,name,first,scores[name]);a['hits']=len(i);audit.append(a)
            for part,mask in [('all',ok),('center',ok&(source==0)),('tail',ok&(source==1)),('add',ok&(source==2))]:
                loss=base.clone();loss.scatter_reduce_(0,i[mask],abs(z[mask]-Y[i[mask]]),reduce='amin')
                bounds.extend(bound(n,name+'_'+part,loss,A,Y,parts))
                best[label,part]=torch.minimum(loss,best.get((label,part),base))
            table(d/'proof.csv',audit);del S,u,x,f
            print('WIDTH',n,name,len(i),a['miss'],a['wrong'],round(time.monotonic()-st,1),flush=True)
    for (label,part),v in best.items():bounds.extend(bound(n,'both_'+label+'_'+part,v,A,Y,parts))
    for x in bounds:
        old0=ref[x['arm'],x['part']];x['change']=float(x['L'])-float(old0['L']) if x['m'] else None
        x['net_change']=x['net5']-int(old0['net5'])
    table(d/'bounds.csv',bounds)
    io.put(d/'sealed.json',dict(scan=n,source=h,reference=h2,meta=meta,previous=io.sha(old/'sealed.json'),
      files={k:io.sha(d/k) for k in ['proof.csv','bounds.csv','knn-cost.json']},code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(bounds),len(audit),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='21B4');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

"""19C4. Direct independent casts for complete phase grids. Diagnostic only."""
from .r19_stress import *
import csv
ARMS='combined_raw combined_phase combined_cont combined_meet combined_matchphase combined_matchcont quad_raw quad_cont allthree_raw allthree_phase allthree_cont allthree_meet allthree_ratio allthree_matchphase allthree_matchcont allthree_large'.split()
def summarize(A,z):
    B=to(z)
    hit=B.isfinite();good=A.isfinite()&hit
    gap=torch.where(good,A-B,0.)
    vals=[hit,~A.isfinite()&hit,gap>.25,gap>5.,gap>20.,gap>50.,good&(gap.abs()<=5.),gap< -5.,gap.clamp(0.,200.),gap.clamp(0.,50.)]
    total=torch.stack([x.sum(dtype=torch.float64) for x in vals]).cpu().numpy()
    data={k:float(w) if k in ['gain','risk50'] else int(w) for k,w in zip(COLS,total)}
    excess=gap[gap>5]
    data['maxgap']=float(gap.max());data['q95bad']=float(torch.quantile(excess,.95)) if len(excess) else None
    return data
@torch.no_grad()
def run(n,source,ref,out):
    torch.set_num_threads(2);t=time.monotonic()
    d=folder('R19')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,M,tag,h=masks19(n,source)
    p=folder('R19')/ref/d.name;a=io.read(p/'sealed.json')
    assert a['inputs']==h and a['phases']==list(map(list,PHASES))
    path=io.verified(p/'stress.csv',a['files']['stress.csv'])
    with path.open() as f:prev={(x['parent'],x['arm'],int(x['phase_id']),int(x['cam'])):x for x in csv.DictReader(f)}
    bank={k:tri(tag['parents'][k])[1] for k in PARENTS}
    X,F=v['X'],v['F']
    cams=list(cameras(n,'native'));inputs=[];rows=[];known={}
    for j,(u,w) in enumerate(PHASES):
        q=grid('native',u,w)
        for i,cam in enumerate(cams):
            R=io.raw_rays(cam,q)
            inputs.append((j,i,R,{k:to(cast(bank[k],R)) for k in PARENTS}))
        print('RAYS',n,j,round(time.monotonic()-t,2),flush=True)
    for key in ARMS:
        for k in PARENTS:
            mask=M[k][key]
            shared=(M['pair'][key]==M['flat'][key]).all()
            if k=='flat' and shared:depths=known.pop(key)
            else:
                S=geometry(*compact(X,F[mask]));depths=[cast(S,q[2]) for q in inputs];del S
                if shared:known[key]=depths
            before=len(rows)
            for (phase,i,R,par),z in zip(inputs,depths):
                B=prev[k,key,phase,i];assert int(B['n'])==len(R)
                A=par[k];valid=int(A.isfinite().sum());assert int(B['valid'])==valid
                u,w=PHASES[phase]
                row=dict(scan=n,parent=k,arm=key,phase_id=phase,du=u,dv=w,cam=i,n=len(R),valid=valid,faces=int(mask.sum()))
                row.update(summarize(A,z))
                for name in ['hit','new','early5','early20','early50']:row['delta_'+name]=row[name]-int(B[name])
                rows.append(row)
            table(d/'direct.csv',rows)
            print('DIRECT',n,k,key,*[sum(x[y] for x in rows[before:]) for y in ['early5','early20','delta_early5','delta_hit']],round(time.monotonic()-t,1),flush=True)
            del depths
    assert not known and len(rows)==len(PARENTS)*len(ARMS)*len(inputs)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,reference=io.sha(p/'sealed.json'),arms=ARMS,files={'direct.csv':io.sha(d/'direct.csv')},
       code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19C4');p.add_argument('--source',default='19C1')
    p.add_argument('--ref',default='19C3');p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.ref,a.out)

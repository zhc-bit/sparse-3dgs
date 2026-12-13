"""19C2: paired first-hit evaluation of committed submeshes. No selection here."""
from .r19_select import *
from .r18_interact import replay
from .r18_matcheval import cleanref,rays,regions,summaries
def score_one(n,name,par,z,truth,P,A,parts,rows):
    for key,ref in [('original',A),('parent',P)]:
        a=summaries(n,name,z,truth,ref,parts)
        for row in a:row.update(parent=par,ref=key,net5=row['save5']-row['hurt5'])
        rows.extend(a)
    return a[0]
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();d=folder('R19')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,M,tag,h=masks19(n,src)
    B,hb=replay(n,'18C2');D,hd=replay(n,'18D')
    R,y,weak,_,held=rays(n);y=y.astype(float);N=len(R)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix'];A=to(old);Y=to(y)
    np.testing.assert_array_equal(ref['gt'],y)
    groups,meta=regions(n,d,R,y,weak,old);parts={k:to(f) for k,f in groups.items()}
    records=[];audit=[];rows=[];files={}
    for par in PARENTS:
        P=B['flat'] if par=='flat' else A
        row=score_one(n,'parent',par,P,Y,P,A,parts,rows)
        records={};checks={}
        for name,mask in M[par].items():
            key=np.packbits(mask).tobytes()
            if key not in checks:
                if not mask.any():z=P
                else:
                    S=geometry(*compact(v['X'],v['F'][mask]))
                    z=torch.minimum(P,to(cast(S,R)));del S
                checks[key]=z
            else:z=checks[key]
            if name.endswith('_raw'):
                q=D[par+'_'+name.rsplit('_',1)[0]];valid=z.isfinite()&q.isfinite()
                dt=(z[valid]-q[valid]).abs()
                audit.append(dict(scan=n,arm=name,parent=par,N=N,status=int((z.isfinite()!=q.isfinite()).sum()),
                   wrong=int((dt>.1).sum()),maximum=float(dt.max()),mean=float(dt.mean())))
            a=score_one(n,name,par,z,Y,P,A,parts,rows)
            records[name]=z.cpu().numpy()
            print('REPLAY',n,par,name,int(mask.sum()),round(a['L'],6),a['net5'],a['hurt'],flush=True)
            if len(records)%10==0:table(d/'paired.csv',rows)
        save19(d,par+'.npz',files,**records)
        table(d/'paired.csv',rows);table(d/'checks.csv',audit)
    for x in ['paired.csv','checks.csv','knn-cost.json']:files[x]=io.sha(d/x)
    io.put(d/'sealed.json',dict(scan=n,inputs=h,parent=hb,compare=hd,held=held,source=sha,checks=meta,files=files,
        code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),sum(a['status']+a['wrong'] for a in audit),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19C2');p.add_argument('--source',default='19C1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)

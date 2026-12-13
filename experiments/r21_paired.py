"""Pair each previously sealed policy to the fixed parent and fixed axial one-millimetre control."""
from .r21_bound import *
from .r21_decisions import decisions,parts21
@torch.no_grad()
def run(n,src,out):
    t=time.monotonic();torch.set_num_threads(2);d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    (X,_),p,tag,h=load21(n);w,a,info=decisions(n,src);assert a['pool']==h
    A,R,Y,parts,meta=evaluate(n,d);data,ref=saved(n,'R21','21B2');B=data['axial_10']
    rows=[];history={};cache={}
    for k in a['arms']:
        ext=parts21(X,p,w[k],a['arms'][k]);Z=A.clone()
        for x,f in ext:Z=torch.minimum(Z,to(cast(geometry(x,f),R)).double())
        q=eval_pair(n,k,Z,Y,A,parts)
        e=eval_pair(n,k,Z,Y,B,parts)
        for u,v in zip(q,e):
            assert u['part']==v['part']
            for name in ['rel','gain','net5','hurt','H','rescue','positive','negative','gain5','gain20']:
                u[name+'_axial']=v[name]
        rows.extend(q);cache[k]=Z.cpu().numpy();table(d/'pair.csv',rows)
        print('PAIR',n,k,*[round(q[0][v],6) for v in ['L','rel','H','net5']],round(time.monotonic()-t,1),flush=True)
    io.npz_atomic(d/'hits.npz',**cache)
    io.put(d/'sealed.json',dict(scan=n,source=info,stage=src,reference=ref,meta=meta,files={k:io.sha(d/k) for k in [
        'pair.csv','hits.npz','knn-cost.json']},code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a.add_argument('--out',default='21C3c')
    a.add_argument('--src',default='21C3b');b=a.parse_args()
    for n in b.scan:run(n,b.src,b.out)

"""Audit antipodal point displacements after freezing the whole cohort."""
from .r28_score import *

def evaluate(n,out,src,hashes):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1);t=time.monotonic();unit28c()
    d=out28(n,out);sc=geom28(n);y,inner,sig=truth28(n)
    cm=rows(verified28(n,src,'selection.csv'));L=[];z=sc['Z']*1000.
    assert sc['base']==b28(n,src)[1]['base']
    for i in range(0,len(cm),10):
        X=cm[i:i+10]
        delta,state,_=[torch.stack(m) for m in zip(*(maps28(n,src,j) for j in range(i,i+len(X))))]
        keys,r,den=score28(z,y,inner,delta,state)
        for j,v in enumerate(X):
            for b,cam in enumerate(IDS):
                for l,row in enumerate(r[j,b]):
                    L.append(dict(**v,cam=int(cam),part=['all','inner'][l//3],level=['raw','admit','sound'][l%3],
                         denominator=int(den[l//3,b]),**{k:round(float(x),6) for k,x in zip(keys,row)}))
    table(d/'audit.csv',L)
    io.put(d/'sealed.json',dict(scan=n,files={'audit.csv':io.sha(d/'audit.csv')},lock=hashes,stage=src,
                  truth=sig,code=io.sha(Path(__file__)),rows=len(L),seconds=time.monotonic()-t))
    print('DONE',n,len(L),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();hashes=lock28(a.src)
    for n in a.scan:evaluate(n,a.out,a.src,hashes)


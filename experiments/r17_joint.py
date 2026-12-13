"""17D1. Combine independently reconstructed subsets on exactly the same rays."""
from .r17_direct import *
PAIR={k:(k,k) for k in ['real','request','cautious','stable','agree','demand','net','tilt']}
PAIR['hybrid']=('request','tilt')
def read(n,k):
    d=folder('R17')/k/f'scan{n}'
    tag=io.read(d/'sealed.json')
    import csv
    aa={r['arm']:float(r['area']) for r in csv.DictReader(open(io.verified(d/'direct.csv',tag['files']['direct.csv'])))}
    def data(key):
        name=key+'.npz'
        with np.load(io.verified(d/name,tag['files'][name])) as v:return v['depth']
    return {key:data(key) for key in aa},aa,io.sha(d/'sealed.json')
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2)
    r=folder('R17');d=r/'17D1'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    B,mb,bsha=read(n,'17C4');C,mc,csha=read(n,'17C3')
    ref,sha=cleanref(n,parent(n)[0])
    test,y,weak,_,held=rays(n);gt=y.astype(float)
    np.testing.assert_array_equal(ref['gt'],gt)
    train,z=evidence(n,io.sha(r/'17B1'/d.name/'sealed.json'))
    sets,checks=score_groups(n,test,gt,weak,ref['x_pair_mix'])
    Y=to(gt);Z=to(ref['x_pair_mix']);N=len(gt)
    values={};clip=[];mass={};rows=[]
    def loss(x):return (torch.minimum(Z,x)-Y).abs().clamp_max(200)
    for k,(a,b) in PAIR.items():
        L=to(B[a]);R=to(C[b])
        assert L.shape==R.shape==(len(test)+len(train),)
        A=torch.minimum(L,R)
        values[k]=A.cpu().numpy();mass[k]=mb[a]+mc[b]
        base=loss(torch.full_like(Y,torch.inf));left=loss(L[:N]);right=loss(R[:N]);joint=loss(A[:N])
        clip.append(capscore(n,k,A[:N],Z,Y))
        rows.append(dict(scan=n,arm=k,front=a,back=b,left=float((base-left).mean()),right=float((base-right).mean()),
            actual=float((base-joint).mean()),from_left=float((left-joint).mean()),from_right=float((right-joint).mean()),
            interaction=float((left+right-joint-base).mean())))
    stats,region=report(n,values,ref,gt,weak,z,mass,sets)
    files={}
    for nm,tab in [('metrics',stats),('regions',region),('caps',clip),('overlap',rows)]:
        name=nm+'.csv';table(d/name,tab);files[name]=io.sha(d/name)
    io.put(d/'sealed.json',dict(scan=n,B=bsha,C=csha,reference=sha,checks=checks,held=held,files=files,pairs=PAIR,code=io.sha(Path(__file__)),
         peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,*[round(x['L'],5) for x in stats],round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    for n in a.parse_args().scan:run(n)

"""18D. Cross fixed input-only action sets with independent frozen displacements.
Audit the original and moved parents without refitting the face sets.
"""
from .r18_guard import *
from .r17_export import base,original,write_mesh
from .r18_phase import counts
COMBO=dict(pair='quad combined checked allthree stable',flat='quad combined checked allthree stable',
           one='quad combined stable',joint='quad combined')
def trace(mesh,R):
    S=geometry(*mesh)
    t=io.cast(S,R,2)[0]
    return np.where(np.isfinite(t),t*1000.,np.inf)
@torch.no_grad()
def run(n,out):
    t=time.monotonic();torch.set_num_threads(2)
    r=folder('R18');d=r/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    src=r/'6F18C2'/'frozen.json';b=io.read(src)[d.name];bank=base(n)
    assert all(b[k]==v for k,v in bank.items())
    m,tag,h=get(n,'18B3');X,F=full(n);assert tag['inputs']==bank['x_pair_mix']
    R,Z,lab=real(n);tails={};depth={};rows=[];arms={}
    for k in COMBO['pair'].split():
        take=m[tag['final'][k]]
        tails[k]=compact(X,F[take])
        depth[k]=trace(tails[k],R)
        print('TAIL',n,k,len(tails[k][1]),round(time.monotonic()-t,2),flush=True)
    for label,opts in COMBO.items():
        key='x_pair_mix' if label=='pair' else label
        parent0=original(b[key]);v,f=parent0
        zz=Z if label=='pair' else trace(parent0,R)
        for k in opts.split():
            name=label+'_'+k;tail=tails[k]
            arms[name]=[key,tag['final'][k]]
            bank[name]=write_mesh(d/(name+'.ply'),[parent0,tail])
            assert bank[name]['faces']==len(f)+len(tail[1])
            mm,S=tri(bank[name]);del S
            a=np.asarray(mm.vertices);faces=np.asarray(mm.triangles)
            assert np.array_equal(a[:len(v)],v) and np.array_equal(faces[:len(f)],f)
            assert np.array_equal(a[len(v):],tail[0].astype(a.dtype)) and np.array_equal(faces[len(f):]-len(v),tail[1])
            del a,faces,mm
            for group,which in [('work',~lab),('native',lab)]:
                rec=counts(n,name,group,0.,0.,zz[which],depth[k][which])
                rec['base5']=int((which&np.isfinite(Z)&(depth[k]+5<Z)).sum())
                rec['faces']=len(tail[1]);rows.append(rec)
            table(d/'training.csv',rows);io.put(d/'progress.json',bank)
            print('EXPORT',n,name,rows[-2]['over5'],rows[-1]['over5'],round(time.monotonic()-t,2),flush=True)
    assert len(arms)==15
    io.put(d/'sealed.json',dict(scan=n,source=h,parents=io.sha(src),files={'training.csv':io.sha(d/'training.csv')},
           bank=bank,arms=arms,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(arms),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--out',default='18D');a=p.parse_args()
    for n in a.scan:run(n,a.out)

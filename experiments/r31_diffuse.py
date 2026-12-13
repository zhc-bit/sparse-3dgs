"""31D1. Real-scene image-prior test. No withheld poses, GT, or model fitting.
Reference swaps, shared generator seeds, scale-only controls, protected composites.
"""
from .r25_synthetic import load,produce,io,table,Path,cv2,torch,np,time,hashlib,argparse,PROMPT,REV,DEST
import os,csv
ROOT=Path(os.environ['R31']).resolve()
assert ROOT==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round31/job-13132146')
SEEDS=(310601,310607)
TREATMENTS=('near','self','misalign','paint')
def frame(n,stage,key):
    d=ROOT/stage/f'scan{n}';q=io.read(d/'sealed.json')
    return io.verified(d/key,q['files'][key])
def choices(n):
    with open(frame(n,'31A1','choices.csv')) as f:a=list(csv.DictReader(f))
    decisions={k:sorted([int(x['view']) for x in a if x['region']=='all' and x['score']==k and int(x['rank'])<=4])
                  for k in ('expected','coverage')}
    assert all(len(v)==4 for v in decisions.values())
    return decisions,sorted(set(sum(decisions.values(),[])))
def pad(a):
    assert a.shape==(504,672,3) and a.dtype==np.uint8
    return cv2.copyMakeBorder(cv2.resize(a,(512,384),interpolation=cv2.INTER_AREA),64,64,0,0,cv2.BORDER_REFLECT_101)
def undo(a):return cv2.resize(a[64:448],(672,504),interpolation=cv2.INTER_CUBIC)
def center(e):return -e[:3,:3].T@e[:3,3]
def pixel(a):return hashlib.sha256(a.tobytes()).hexdigest()
def input_d(n,i):
    with np.load(frame(n,'31C1','full.npz')) as q:
        assert list(q['ids'])==[22,25,28];refs=q['rgb'];C=np.stack([center(e) for e in q['E']])
    with np.load(frame(n,'31A1',f'view{i}.npz')) as f:
        raw=f['raw'];p=f['fill'];alpha=f['alpha'];uncertain=f['uncertain'];c=center(f['E'])
    assert np.array_equal(uncertain,alpha<.97)
    j=int(np.linalg.norm(C-c,axis=1).argmin())
    ref=refs[j]
    return (raw,p,ref,uncertain,(22,25,28)[j])
def solve(model,n,out):
    t=time.monotonic();d=ROOT/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    assert not (d/'sealed.json').exists()
    decisions,views=choices(n);rows=[];files={};code=io.sha(Path(__file__))
    model_sha=io.sha(DEST/'verified.json')
    for i in views:
        raw,paint,ref,u,j=input_d(n,i)
        for s in SEEDS:
            for kind in TREATMENTS:
                image=paint if kind=='paint' else raw
                other=raw if kind=='self' else np.roll(ref,(71,43),axis=(0,1)) if kind=='misalign' else ref
                x,y=pad(image),pad(other)
                tag=f'{kind}_{s}_{i}';f=tag+'.npz';r=tag+'.json'
                value=dict(scan=n,view=i,kind=kind,seed=s,ref=j,code=code,model=model_sha,input=pixel(x),
                           guide=pixel(y),mask=pixel(u),raw=pixel(raw),file=f)
                if (d/r).exists():
                    rec=io.read(d/r);assert all(rec[k]==a for k,a in value.items());io.verified(d/f,rec['sha'])
                else:
                    out512,elapsed,mem=produce(model,x,y,s)
                    full=undo(out512);masked=np.where(u[...,None],full,raw)
                    assert np.array_equal(masked[~u],raw[~u])
                    same=undo(x);err=np.abs(full.astype(float)-same).mean(-1)
                    io.npz_atomic(d/f,raw512=out512,full=full,masked=masked,resize=same)
                    rec=dict(**value,sha=io.sha(d/f),generated=pixel(full),secs=elapsed,peak=mem,
                        delta=float(err.mean()),known=float(err[~u].mean()) if (~u).any() else 0.,
                        unknown=float(err[u].mean()) if u.any() else 0.,changed=int(u.sum()))
                    io.put(d/r,rec)
                files[f]=rec['sha'];files[r]=io.sha(d/r);rows.append(rec)
            table(d/'samples.csv',rows);io.put(d/'progress.json',dict(scan=n,completed=len(rows),files=files,seconds=time.monotonic()-t))
            print('DIFFUSE',n,i,s,len(rows),round(time.monotonic()-t,1),flush=True)
    assert len(rows)==len(views)*8
    files['samples.csv']=io.sha(d/'samples.csv')
    io.put(d/'sealed.json',dict(scan=n,views=views,choices=decisions,files=files,code=code,model=model_sha,revision=REV,
        seeds=SEEDS,count=len(rows),prompt=PROMPT,steps=[199],seconds=time.monotonic()-t,peak=max(r['peak'] for r in rows),
        parents={k:io.sha(ROOT/k/f'scan{n}'/'sealed.json') for k in ['31A1','31C1']}))
    print('DONE',n,len(views),len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31D1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=(24,37,40,106));a=p.parse_args()
    assert a.out.isalnum() and a.out.startswith('31D')
    torch.set_num_threads(2);cv2.setNumThreads(1);model=load()
    for n in a.scan:solve(model,n,a.out)
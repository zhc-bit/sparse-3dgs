"""25C2. Audit causal template choice before dense calibrated stereo evaluation."""
from .r25_synthetic import *
import csv
from collections import defaultdict
def synpath(src,n):
    assert src.isalnum() and n in ALL
    return BASE/src/f'syn{n}'
def sealed(src,n):
    d=synpath(src,n);s=io.read(d/'sealed.json')
    assert s['scene']==n and not s['smoke'] and s['count']==128 and s['ref']==REV
    for f,h in s['files'].items():io.verified(d/f,h)
    return io.sha(d/'sealed.json')
def outputs(src,n):
    d=synpath(src,n)
    with open(d/'outputs.csv') as f:items=list(csv.DictReader(f))
    files={(int(q['v']),int(q['seed']),q['condition'],q['reference']):q for q in items}
    assert len(files)==len(items)==128
    for v,x in enumerate(SHIFTS):
        with np.load(d/f'input{v}.npz') as z:arr={k:z[k] for k in z.files}
        for seed in SEEDS:
            for j,c in enumerate(LAYER):
                for h,r in enumerate(REF):
                    row=files[v,seed,c,r]
                    with np.load(io.verified(d/row['file'],row['sha'])) as f:y=f['pic']
                    assert hashlib.sha256(y.tobytes()).hexdigest()==row['pixel']
                    yield v,seed,j,h,row,arr,y
def stat(y,clean,M,original):
    pix=y.astype(np.float32)
    err=np.abs(pix[M][None]-clean[:3,M].astype(np.float32))
    mae=err.mean((1,2));win=int(mae.argmin());sq=(err*err).mean((1,2))
    change=np.abs(pix-original.astype(np.float32))
    return dict(choice=win,**{f'e{i}':float(v) for i,v in enumerate(mae)},
          **{f'mse{i}':float(v) for i,v in enumerate(sq)},
          inside=float(change[M].mean()),outer=float(change[~M].mean()))
def score(n,src):
    D=[];t=time.monotonic();pc={}
    for v,seed,j,h,row,x,y in outputs(src,n):
        vid=dict(scene=n,v=v,seed=seed,cond=j,src=h,prompt=(1 if j==3 else j))
        M=(x['z'][1]!=x['z'][0])|(x['z'][2]!=x['z'][0])
        for k in ('raw','simple','diffusion'):
            key=v,j,k;raw=x['raw'][j]
            if k=='diffusion':q=stat(y,x['clean'],M,raw)
            else:
                if key not in pc:pc[key]=stat(x[k][j],x['clean'],M,raw)
                q=pc[key]
            D.append(dict(**vid,arm=k,pixels=int(M.sum()),secs=float(row['secs']) if k=='diffusion' else 0.,**q))
    print('TEMPLATE',n,len(D),round(time.monotonic()-t,2),flush=True)
    return D
def groups(D,keys):
    a=defaultdict(list)
    for r in D:a[tuple(r[k] for k in keys)].append(r)
    return a
def cluster(D,cols,count):
    rows=[]
    for idx,A in groups(D,cols).items():
        assert len(A)==count
        f=lambda k:float(np.mean([r[k] for r in A]))
        e=[f('e'+str(i)) for i in range(3)];best=int(np.argmin(e))
        r=dict(zip(cols,idx));target=r['src']-1;prompt=r['prompt']
        truth=target if target>=0 else prompt
        rows.append(dict(**r,choice=best,agree=int(best==prompt),accuracy=int(best==target) if target>=0 else 1./3,
           agree_frames=float(np.mean([u['choice']==prompt for u in A])),
           correct_frames=float(np.mean([u['choice']==target for u in A])) if target>=0 else 1./3,
           true_mae=e[truth],margin=sorted(e)[1]-min(e),within=f('inside'),outside=f('outer'),
           mae0=e[0],mae1=e[1],mae2=e[2],secs=sum(x['secs'] for x in A)))
    return rows
def overview(D):
    out=[]
    for (method,),A in groups(D,['arm']).items():
        for include in (3,4):
            for use in [False,True]:
                a=[r for r in A if (r['src']>0)==use and r['cond']<include]
                pos=[r for r in a if r['src']-1==r['prompt']];neg=[r for r in a if r['src']-1!=r['prompt']]
                share=lambda k:float(np.mean([r[k] for r in a]))
                out.append(dict(arm=method,prompts=include,visible=int(use),N=len(a),copy=share('agree'),
                 rec=share('accuracy'),frame=share('correct_frames'),frame_copy=share('agree_frames'),mae=share('true_mae'),
                 correct_prompt=len(pos),harm=sum(1-r['accuracy'] for r in pos),bad=len(neg) if use else None,
                 fix=sum(r['accuracy'] for r in neg) if use else None,change=share('within'),far=share('outside')))
    return out
def run(src,out):
    d=BASE/out;d.mkdir(parents=True,exist_ok=True);assert not (d/'verified.json').exists()
    A=[];prior={};st=time.monotonic()
    for n in ALL:
        prior[str(n)]=sealed(src,n);A.extend(score(n,src))
        io.put(d/'progress.json',dict(done=n,prior=prior));table(d/'images.csv',A)
    G=cluster(A,['scene','seed','cond','src','prompt','arm'],4)
    assert len(A)==3072 and len(G)==768
    Z=overview(G);table(d/'states.csv',G);table(d/'summary.csv',Z)
    table(d/'seeds.csv',[dict(seed=s,**r) for s in SEEDS for r in overview([x for x in G if x['seed']==s])])
    table(d/'scenes.csv',[dict(scene=s,**r) for s in ALL for r in overview([x for x in G if x['scene']==s])])
    # Reference sensitivity with identical input, random draws and geometry.
    extra=[]
    for idx,x in groups(A,['arm','scene','cond','seed','v']).items():
        k={x1['src']:x1 for x1 in x}
        assert set(k)==set(range(4))
        extra.append(dict(arm=idx[0],scene=idx[1],cond=idx[2],seed=idx[3],v=idx[4],
              changes=sum(k[t]['choice']!=k[0]['choice'] for t in (1,2,3)),
              gain=np.mean([k[0]['e'+str(t-1)]-k[t]['e'+str(t-1)] for t in (1,2,3)])))
    table(d/'effects.csv',extra)
    files={p.name:io.sha(p) for p in d.glob('*.csv')}
    io.put(d/'verified.json',dict(prior=prior,files=files,code=io.sha(Path(__file__)),images=len(A),states=len(G),seconds=time.monotonic()-st))
    for row in Z:
        if row['prompts']==3:print('MAIN',row['arm'],row['visible'],*[row[x] for x in ['copy','rec','mae','fix','harm']])
    print('DONE',len(A),len(G),len(Z),sum(x['secs'] for x in A),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--src',default='25C1');p.add_argument('--out',default='25C2')
    a=p.parse_args();run(a.src,a.out)

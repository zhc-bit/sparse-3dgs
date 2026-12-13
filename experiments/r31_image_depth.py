"""31D2. Process paired diffusion and non-diffusion images through one geometry estimator.
Calibration and normalization are shared with 31A2. No reference or synthetic supervision.
"""
from .r31_depth import *
import os
SEEDS_D=(310601,310607)
MOD_D=('near','self','misalign','paint')
def variants():
    return [('resize',0,'resize'),('paintresize',0,'resize')]+[(k,s,m) for s in SEEDS_D for k in MOD_D for m in ['full','masked']]
def name_d(k,s,m):return (k+str(s)+'_'+m) if s else k
def source_d(n,i,k,s,m,stage):
    ks=('near' if k=='resize' else 'paint') if not s else k
    with np.load(verified31(n,stage,f'{ks}_{s or SEEDS_D[0]}_{i}.npz')) as f:return f[m]
def run_d(n,out,stage,sign,model,api):
    t=time.monotonic();d=out31(n,out);ref,hashes,h=original31(n)
    p,u,b=b31(n,stage);assert sign[str(n)]==b and u['parents']['31A1']==b31(n,'31A1')[2]
    code=io.sha(Path(__file__));files={};records=[];pairs=[];mem={};views=u['views']
    for i in views:
        with np.load(verified31(n,'31A1',f'view{i}.npz')) as q:
            K,E,raw,fill,uncertain=[q[x] for x in ('K','E','raw','fill','uncertain')]
        with np.load(verified31(n,'31A2',f'raw{i}.npz')) as a:z0=a['z']
        with np.load(verified31(n,'31A2',f'fill{i}.npz')) as a:zf=a['z']
        for k,s,m in variants():
            y=source_d(n,i,k,s,m,stage);arm=name_d(k,s,m);tag=f'{arm}_{i}';fn=tag+'.npz';jj=tag+'.json'
            if m=='masked':assert np.array_equal(y[~uncertain],raw[~uncertain])
            sig=hashlib.sha256(y.tobytes()).hexdigest();old=mem.get((i,sig))
            if (d/jj).exists():
                rec=io.read(d/jj);assert rec['input']==sig and rec['code']==code and rec['source']==b
                io.verified(d/fn,rec['sha'])
                with np.load(d/fn) as a:z=a['z']
            else:
                if old is None:
                    a,info=infer(n,model,api,ref,(K,E,y))
                    z=a['z'];archive31(d,fn,files,z=z,confidence=a['confidence'],K=a['K'],E=a['E'],rgb=a['rgb'])
                    alias=tag
                else:
                    with np.load(d/(old+'.npz')) as a:
                        z=a['z'];archive31(d,fn,files,**dict(a))
                    info=dict(secs=0.,peak=0,fit=None,joint=None,scale_error_pct=None);alias=old
                rec=dict(scan=n,view=i,kind=k,seed=s,region=m,arm=arm,canonical=alias,code=code,source=b,
                     input=sig,sha=files[fn],**info)
                io.put(d/jj,rec)
            mem[(i,sig)]=rec['canonical'];files[fn]=rec['sha'];files[jj]=io.sha(d/jj)
            records.append(rec)
            for key,X,Y in [('raw',raw,z0),('paint',fill,zf)]:
                rgb=np.abs(y.astype(float)-X).mean(-1)
                delta=(z-Y)*1000.;q=delta[-1]
                for label,a in [('all',np.ones_like(uncertain)),('uncertain',uncertain),('known',~uncertain)]:
                    v=np.abs(q[a]);assert v.size>0
                    pairs.append(dict(scan=n,view=i,arm=arm,ref=key,part=label,num=v.size,
                        dcolor=float(rgb[a].mean()),mean=float(v.mean()),median=float(np.median(v)),over5=int((v>5.).sum()),
                        signed=float(q[a].mean()),source=float(abs(delta[:3]).mean())))
        table(d/'records.csv',records);table(d/'shifts.csv',pairs)
        io.put(d/'progress.json',dict(files=files,last=i,seconds=time.monotonic()-t))
        print('DEPTH',n,i,len(records),len(mem),round(time.monotonic()-t,1),flush=True)
    assert len(records)==len(views)*len(variants()) and len(pairs)==6*len(records)
    for fn in ('records.csv','shifts.csv'):files[fn]=io.sha(d/fn)
    io.put(d/'sealed.json',dict(scan=n,views=views,choices=u['choices'],files=files,code=code,model=base.FILES,upstream=base.UPSTREAM_SHA,
        seeds=SEEDS_D,source=sign,stage=stage,prior=h,images=hashes,calls=len(mem),seconds=time.monotonic()-t,peak=max(r['peak'] for r in records)))
    print('DONE',n,len(records),len(mem),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31D2');p.add_argument('--src',default='31D1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    sign=lock31(a.src);model,api,_=setup();precision();torch.set_num_threads(2)
    for n in a.scan:run_d(n,a.out,a.src,sign,model,api)
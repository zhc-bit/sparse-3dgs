"""25B2. Test all locked reconstructions, no point choices after opening the reference."""
from .r25_joint import *
from .r23_evaluate import external,score_render
from .r21_bound import eval_pair
def prior_hits(n):
    result={}
    for model,(stage,name) in zip(PARENTS,[('23A2Eval','half'),('23B1aEval','unsigned_reg')]):
        d,q,s=bundle23(n,stage)
        with np.load(io.verified(d/'hits.npz',q['files']['hits.npz'])) as x:
            result[model]={k:T(x[k+'_'+name],torch.float64) for k in ('median','expected')}
    return result
def reproduce(n,src):
    d,q,h=b25(n,src)
    w,M,s,G,A=pool25(n,q['src']);assert q['upstream']==s
    with np.load(verified25(n,src,'pool.npz')) as u:
        assert all(np.array_equal(u[k],v) for k,v in A.items())
    by=rows(verified25(n,src,'states.csv'));assert len(by)==q['states']
    known={};last=-1
    for rec in by:
        tag=rec['tag'];f=rec['canonical'];i=int(rec['idx']);key=rec['arm']
        if i!=last:
            with np.load(verified25(n,src,f'insert{i}.npz')) as z:idx={k:z[k] for k in z.files}
            assert list(idx)==list(RULES)
            last=i
        selection=idx[key] if i>=0 else np.array([],np.int64)
        assert hashlib.sha256(selection.astype('i8').tobytes()).hexdigest()==rec['selection']
        method=rec['parent'];base=M[method]
        assert len(selection)==int(rec['added']) and len(base[0])+len(selection)==int(rec['N'])
        if f==tag:
            g=fuse([base,crop(G,selection)]) if len(selection) else base
            assert tag not in known and digest(g)==rec['state']
            known[tag]=(rec['selection'],method,rec['state'])
        else:
            assert known[f]==(rec['selection'],method,rec['state'])
            g=None
        yield rec,g
    assert len(known)==q['unique']
def measurements(n,d,prior,ref,sides,keep,P,Y,stream,checkpoint=48):
    recs=[];rgb=[];seen={};files={};base={};t=time.monotonic()
    for x,G in stream:
        tag=x['tag'];can=x['canonical'];parent=x['parent']
        extra={k:x[k] for k in ('idx','budget','parent','arm','tag','canonical','added','safe')}
        if can==tag:
            res,z,e=score_render(n,tag,G,sides,keep,d)
            files[tag+'.npz']=io.sha(d/(tag+'.npz'))
            psnr=float(np.mean([r['psnr_db'] for r in res]));ssim=float(np.mean([r['ssim_rgb'] for r in res]))
            if x['arm']=='hold':base[parent]=(psnr,ssim)
            metrics=[]
            for kind,depth1 in [('median',z),('expected',e)]:
                Z=ref[parent][kind]
                if x['arm']=='hold':assert torch.equal(depth1,Z)
                for row in eval_pair(n,tag,depth1,Y,Z,P):
                    b=P[row['part']];assert row['m']>0
                    row.update(kind=kind,delta=row['baseline']-row['L'],db=psnr-base[parent][0],
                      ds=ssim-base[parent][1],psnr=psnr,ssim=ssim,within=int((b&((depth1-Y).abs()<=5)).sum()),
                      miss=int((b&~depth1.isfinite()).sum()))
                    metrics.append(row)
            seen[can]=(res,metrics)
        res,metrics=seen[can]
        rgb.extend([dict(r,**extra) for r in res]);recs.extend([dict(r,**extra) for r in metrics])
        if len(rgb)%(checkpoint*4)==0:
            for name,r in [('rgb',rgb),('pair',recs)]:table(d/(name+'.csv'),r)
            io.put(d/'progress.json',dict(last=tag,files=files,prior=prior))
            print('EVAL',n,tag,len(seen),len(rgb)//4,round(time.monotonic()-t,1),flush=True)
    table(d/'rgb.csv',rgb);table(d/'pair.csv',recs)
    for f in ['rgb.csv','pair.csv','knn-cost.json']:files[f]=io.sha(d/f)
    return files,len(rgb),len(recs),len(seen)
@torch.no_grad()
def run(n,src,out,prior):
    precision();torch.set_num_threads(2);t=time.monotonic();d=out25(n,out)
    a,q,h=b25(n,src);assert prior[str(n)]==h
    ref=prior_hits(n)
    R,A,Y,m,metadata,sides,keep=external(n,d)
    P={k:m[k] for k in ['all','object','hidden','other']}
    files,nimg,npair,count=measurements(n,d,prior,ref,sides,keep,P,Y,reproduce(n,src))
    assert nimg==q['states']*4 and npair==q['states']*8 and count==q['unique']
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),prior=prior,src=src,ref=metadata,
         seconds=time.monotonic()-t,unique=count,states=q['states'],peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,nimg,npair,count,round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25B1');p.add_argument('--out',default='25B2');a=p.parse_args()
    prior=lock25(a.src)
    for n in a.scan:run(n,a.src,a.out,prior)

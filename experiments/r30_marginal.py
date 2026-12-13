"""30D5. Single addition, leave-one-out and matched count evaluations after input-only freeze."""
from .r30_dtest import *
def measure30(G,cams,sides,keep):
    rgb=[];Z=[]
    for v,c,t in sides:
        a=render0(c,G);z=a['depth']
        Z.append(torch.where((z>.01)&(a['alpha']>=.5),z*1000.,0.).cpu().numpy())
        pred=a['rgb'].cpu().numpy().clip(0.,1.);mse=np.mean((pred-t)**2)
        rgb.append(-10.*np.log10(max(float(mse),1.e-12)))
    return np.stack(Z).ravel()[keep],np.stack([zmm(c,G) for c in cams]),float(np.mean(rgb))
@torch.no_grad()
def audit(n,out,src,locks):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);p,q,h=b30(n,src);assert locks[str(n)]==h
    raw,bases,proof=parents(n);assert q['proof']==proof and q['source']==b30(n,'30D1')[2]
    base=bases['prior'];R,A,Y,P,meta,sides,keep=external(n,d)
    cams,Y8,M8,truth=physical30(n)
    M4={k:P[k].cpu().numpy().astype(bool) for k in ('all','weak','object','hidden')}
    ref=[(Y.cpu().numpy(),M4),(Y8,M8)];names=['external','poses']
    store={};obs={};events=[];summary=[];files={};idx={}
    for k,r in q['states'].items():
        if k!=r['canonical']:continue
        with np.load(verified30(n,src,k+'.npz')) as f:
            B=tuple(T(f[v]) for v in 'XQSCA')
        G=fuse([base,B]) if len(B[0]) else base
        assert r['state']==digest(G)
        z=measure30(G,cams,sides,keep)
        store[k]=z
        save30(d,k+'.npz',files,external=z[0],poses=z[1])
        io.put(d/'progress.json',dict(last=k,files=files,seconds=time.monotonic()-t))
        print('TEST',n,k,r['count'],round(z[2],6),round(time.monotonic()-t,1),flush=True)
    def result(k):return store[q['states'][k]['canonical']]
    for k,r in q['states'].items():
        tag=r['canonical'];before=k.startswith('minus')
        a,b=(result(k),result('safe')) if before else (result('hold'),result(k))
        for u,(Y,M) in enumerate(ref):
            spec=dict(scan=n,arm=k,domain=names[u],steps=r['steps'],gauss=r['count'],canonical=tag,
                  relative='marginal' if before else 'direct',dpsnr=b[2]-a[2])
            for v in classify(a[u],b[u],Y,M):
                gain=v['gain']/v['denom'] if v['denom'] else None
                data=dict(**spec,**v,mean=gain)
                events.append(data)
                if v['part']=='all':
                    summary.append(data);idx[k,names[u],v['region']]=data
    prior=[x for x in read30(n,'30D2','events.csv') if x['parent']=='prior' and x['method'] in ('hold','safe','admit') and x['part']=='all']
    for x in prior:
        y=idx[x['method'],x['domain'],x['region']]
        for k in ('gain','net5','rescue','hurt','num','denom'):
            assert abs(float(x[k])-y[k])<.01,(x['method'],x['domain'],k,x[k],y[k])
    assert len(events)==40*len(q['states']) and len(store)==q['unique']
    table(d/'events.csv',events);table(d/'pair.csv',summary)
    for f in ['pair.csv','events.csv','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),reference=meta,poses=truth,
         locks=locks,seconds=time.monotonic()-t,unique=len(store),checks=len(prior)))
    print('DONE',n,len(summary),len(store),len(prior),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    p.add_argument('--src',default='30D4');p.add_argument('--out',default='30D5');a=p.parse_args();pre=lock30(a.src)
    for n in a.scan:audit(n,a.out,a.src,pre)
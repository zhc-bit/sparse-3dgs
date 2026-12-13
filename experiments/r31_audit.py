"""31B3. Read-only cross-camera audit after every single-camera treatment is frozen."""
from .r31_single import *
from .r30_marginal import measure30
from .r30_dtest import physical30,external,classify
from .r30_axis import verified30
def evalset31(n,d,G):
    R,A,Y,P,meta,sides,keep=external(n,d)
    cams,y8,m8,truth=physical30(n)
    m4={k:P[k].cpu().numpy().astype(bool) for k in ('all','weak','object','hidden')}
    ref=[(Y.cpu().numpy(),m4),(y8,m8)]
    before=measure30(G,cams,sides,keep)
    return ref,before,(cams,sides,keep),meta,truth
def compare31(before,after,ref):
    out=[]
    for i,part in enumerate(['external','poses']):
        y,m=ref[i]
        for x in classify(before[i],after[i],y,m):
            out.append(dict(domain=part,mean=x['gain']/x['denom'] if x['denom'] else None,**x))
    return out
def loadstate31(n,src,tag,base):
    with np.load(verified31(n,src,tag+'.npz')) as f:
        B=tuple(T(f[k]) for k in 'XQSCA')
    return fuse([base,B]) if len(B[0]) else base
@torch.no_grad()
def audit(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);_,u,h=b31(n,src);assert sign[str(n)]==h
    w,par,sig=parent31(n,arms=('prior',));G=par['prior']
    assert u['parent']==sig and u['restore']==digest(G)
    ref,before,cameras,meta,truth=evalset31(n,d,G)
    with np.load(verified30(n,'30C2Eval','hits.npz')) as f:
        old=f['median_prior']
        same=np.isfinite(old);assert np.array_equal(same,before[0]>.0)
        err=float(np.abs(old[same]-before[0][same]).max())
        assert err<.01,err
    files={};cache={};rows0=[];summary=[];tests=[];audit=[]
    archive31(d,'unmodified.npz',files,external=before[0],poses=before[1],psnr=before[2])
    for i in range(16):
        for mode in ARMS:
            tag=f'{mode}_{i}';a=u['states'][tag];key=a['canonical']
            if key not in cache:
                active=loadstate31(n,src,key,G)
                assert digest(active)==a['state']
                if a['state']==u['restore']:z=before
                else:z=measure30(active,*cameras)
                archive31(d,key+'.npz',files,external=z[0],poses=z[1],psnr=z[2])
                res=compare31(before,z,ref);assert len(res)==40
                cache[key]=(z[2],res)
            p,change=cache[key]
            for r in change:
                r0=dict(**a,psnr=p,dpsnr=p-before[2],**r);rows0.append(r0)
                if r['part']=='all':summary.append(r0)
                if a['count']==0:assert abs(r['gain'])<1.e-5
        table(d/'pairs.csv',summary);table(d/'events.csv',rows0)
        io.put(d/'progress.json',dict(scan=n,last=i,files=files,seconds=time.monotonic()-t))
        print('AUDIT',n,i,len(cache),len(rows0),round(time.monotonic()-t,2),flush=True)
    assert len(cache)==u['unique'] and len(summary)==16*len(ARMS)*8
    for p in read31(n,src,'pairs.csv'):
        if not int(p['geometry']):continue
        v=p['view'];k1=u['states'][p['left']+'_'+v]['canonical'];k2=u['states'][p['right']+'_'+v]['canonical']
        for domain in ('external','poses'):
            with np.load(d/(k1+'.npz')) as f,np.load(d/(k2+'.npz')) as b:
                e=np.abs(f[domain]-b[domain])
            audit.append(dict(scan=n,view=v,domain=domain,left=k1,right=k2,maximum=float(e.max()),changed=int((e>.01).sum())))
    if audit:table(d/'identity.csv',audit)
    tags=read31(n,'31A1','choices.csv');lookup={(v['view'],v['rule'],v['domain'],v['region']):v for v in summary}
    for x in tags:
        if x['region']!='all':continue
        for mode in ARMS:
            for domain in ('external','poses'):
                for region in ('all','hidden'):
                    p=lookup[int(x['view']),mode,domain,region]
                    tests.append(dict(**p,policy=x['score'],rank=int(x['rank']),score=float(x['value'])))
    table(d/'policies.csv',tests)
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')});files['knn-cost.json']=io.sha(d/'knn-cost.json')
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),locks=sign,source=src,
            reference=meta,poses=truth,unique=len(cache),error=err,base_psnr=before[2],seconds=time.monotonic()-t))
    print('DONE',n,len(cache),len(rows0),len(tests),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B3');p.add_argument('--src',default='31B2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:audit(n,a.out,a.src,sign)
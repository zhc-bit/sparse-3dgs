"""25D. Keep identities and footprints fixed. Compare a stability prior to permutation controls.
Solo inverse-only commits never open any blind scores until all states are fixed.
"""
from .r25_joint import *
RULES_D=('all','stable','constant_tau','constant_alpha','reverse','random','inverse','confidence','support','half','double')
def assign(A,n,alpha):
    x=A['sens'].astype(np.float64);stable=5./(5.+x)
    assert np.isfinite(x).all() and np.min(x)>=0
    refs={k:np.empty_like(stable) for k in ('constant_tau','random','inverse','confidence','support')}
    logt=np.log1p(-alpha.astype(float).reshape(-1));thin=-np.expm1(logt*stable)
    const=np.empty_like(thin)
    for v in TARGETS:
        idx=np.flatnonzero(A['cam']==v)
        if not len(idx):continue
        rng=np.random.default_rng(2504100+100*n+v);r=rng.permutation(idx)
        const[idx]=thin[idx].mean();refs['constant_tau'][idx]=stable[idx].mean()
        refs['random'][idx]=stable[r]
        for k,y in [('inverse',-stable),('confidence',A['confidence']),('support',A['support'])]:
            seq=r[np.argsort(y[r],kind='stable')]
            refs[k][seq]=np.sort(stable[idx])
            assert np.array_equal(np.sort(refs[k][idx]),np.sort(stable[idx]))
    weights=dict(stable=stable,reverse=1.-stable,half=stable*.5,double=stable*2.,**refs)
    result={k:(-np.expm1(logt*a)).astype(np.float32) for k,a in weights.items()}
    result['constant_alpha']=const.astype(np.float32)
    result['all']=alpha.reshape(-1)
    for k in RULES_D:
        a=result[k];assert a.min()>=0 and a.max()<=1 and np.isfinite(a).all()
    return {k:result[k] for k in RULES_D}
def obj(G,L,ix,opacity):
    return fuse([G,(*crop(L[:4],ix),T(opacity[ix,None]))])
def baseline_index(n,src):
    return {(int(r['idx']),r['parent']):r['state'] for r in rows(verified25(n,src,'states.csv')) if r['arm'] in ('all','hold')}
def assemble(n,src):
    d,q,h=b25(n,src)
    w,M,s,L,A=pool25(n,q['src'])
    assert q['upstream']==s
    with np.load(verified25(n,src,'pool.npz')) as f:assert all(np.array_equal(A[k],f[k]) for k in f.files)
    return w,M,L,A
def groups_d(n,src,A):
    for i,g in enumerate(GROUPS):
        if len(g)!=4:continue
        with np.load(verified25(n,src,'insert'+str(i)+'.npz')) as z:ix=z['all']
        assert np.array_equal(ix,np.flatnonzero(np.isin(A['cam'],g)))
        yield i,ix
@torch.no_grad()
def commit(n,out,src,prior):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,out);w,M,L,A=assemble(n,src)
    weights=assign(A,n,L[4].cpu().numpy())
    io.npz_atomic(d/'opacity.npz',**weights)
    old=baseline_index(n,src);C={k:frame_sources(w,G) for k,G in M.items()}
    traces=[];records=[]
    def test(i,m,key,ix):
        G=M[m] if i<0 else obj(M[m],L,ix,weights[key])
        tag=f'{m}_{i}_{key}';sig=digest(G)
        if key in ('all','hold'):assert sig==old[i,m]
        risk=source_risk(n,0,C[m],G);count=0 if i<0 else len(ix)
        common=dict(scan=n,idx=i,budget=0 if i<0 else 4,parent=m,arm=key,tag=tag,canonical=tag)
        a=weights[key][ix].astype(float) if i>=0 else np.array([],float)
        records.append(dict(**common,state=sig,N=len(G[0]),added=count,safe=int(good_source(risk)),
            opacity=float(a.sum()),thickness=float(-np.log1p(-a).sum()),effective=int((a>=.5).sum())))
        for row in risk:traces.append(dict(**common,**{k:v for k,v in row.items() if k not in ('scan','task')}))
    for m in M:test(-1,m,'hold',None)
    for i,ix in groups_d(n,src,A):
        for m in M:
            for k in RULES_D:test(i,m,k,ix)
            bank={r['arm']:r for r in records[-len(RULES_D):]}
            for field,k in [('opacity','constant_alpha'),('thickness','constant_tau')]:
                np.testing.assert_allclose(bank['stable'][field],bank[k][field],rtol=2e-6)
            for k in ('random','inverse','confidence','support'):
                assert abs(bank[k]['opacity']-bank['stable']['opacity'])<1.e-6
        table(d/'states.csv',records);table(d/'source.csv',traces)
        io.put(d/'progress.json',dict(scan=n,last=i,prior=prior))
        print('WRITE',n,i,len(records),round(time.monotonic()-t,2),flush=True)
    assert len(records)==354 and len(traces)==1062
    files={f:io.sha(d/f) for f in ['states.csv','source.csv','opacity.npz']}
    io.put(d/'sealed.json',dict(scan=n,src=src,prior=prior,files=files,code=io.sha(Path(__file__)),rules=RULES_D,
          states=len(records),unique=len(records),seconds=time.monotonic()-t))
    print('DONE',n,len(records),flush=True)
def restored(n,src):
    d,q,h=b25(n,src);w,M,L,A=assemble(n,q['src'])
    with np.load(verified25(n,src,'opacity.npz')) as z:weights={k:z[k] for k in z.files}
    group=dict(groups_d(n,q['src'],A))
    for r in rows(verified25(n,src,'states.csv')):
        i,m,k=int(r['idx']),r['parent'],r['arm']
        G=M[m] if i<0 else obj(M[m],L,group[i],weights[k])
        assert digest(G)==r['state']
        yield r,G
@torch.no_grad()
def measure(n,out,src,prior):
    from .r25_jeval import external,prior_hits,measurements
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,out);a,q,h=b25(n,src);assert h==prior[str(n)]
    R,A,Y,m,metadata,sides,keep=external(n,d)
    P={k:m[k] for k in ['all','object','hidden','other']}
    files,nimg,npair,count=measurements(n,d,prior,prior_hits(n),sides,keep,P,Y,restored(n,src))
    assert nimg==1416 and npair==2832 and count==354
    old={(r['parent'],r['idx'],r['part'],r['kind']):r for r in rows(verified25(n,'25B2','pair.csv')) if r['arm']=='all'}
    for r in rows(d/'pair.csv'):
        if r['arm']=='all':
            r0=old[r['parent'],r['idx'],r['part'],r['kind']]
            for key in ['L','H','psnr','net5','miss']:assert r[key]==r0[key],(r[key],r0[key])
    io.put(d/'sealed.json',dict(scan=n,src=src,prior=prior,files=files,code=io.sha(Path(__file__)),
        ref=metadata,seconds=time.monotonic()-t,states=count,anchor=b25(n,'25B2')[2]))
    print('DONE',n,nimg,npair,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25B1');p.add_argument('--out',default='25D1')
    p.add_argument('--eval',action='store_true');a=p.parse_args();prior=lock25(a.src)
    for n in a.scan:(measure if a.eval else commit)(n,a.out,a.src,prior)

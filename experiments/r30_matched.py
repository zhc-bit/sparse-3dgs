"""30B9. Rotate the same motion shape around the reference optical axis.
Every segment has exactly the same length and relative angle. No fitting to external labels.
"""
from .r30_whole import *
from scipy.spatial.transform import Rotation
def motion(P):
    inv=np.linalg.inv(P)
    lengths=np.linalg.norm(np.diff(inv[:,:3,3],axis=0),axis=-1)
    rel=(P[1:]@inv[:-1])[:,:3,:3]
    return lengths,Rotation.from_matrix(rel).magnitude()
def matched(n):
    m=b30(n,'30B6')[1];anchor=int(m['routes']['contrast'])
    with np.load(verified30(n,'30B6',f'route{anchor}.npz')) as f:
        K=f['K'];P=f['E'];C=f['C_ask']
    u0,a0=motion(P);E=[];err=[]
    for i in range(8):
        r=np.eye(4);r[:3,:3]=Rotation.from_rotvec([0.,0.,i*np.pi/4]).as_matrix()
        v=r@C@r.T@P[0] if i else P.copy()
        v[0]=P[0];np.testing.assert_array_equal(v[0],P[0])
        z,a=motion(v);np.testing.assert_allclose(z,u0,rtol=1.e-7,atol=2.e-8)
        np.testing.assert_allclose(a,a0,rtol=1.e-7,atol=2.e-8)
        E.append(v);err.append(dict(anchor=anchor,turn=45*i,length=1000.*float(z.sum()),baseline=1000.*float(z[10:].sum()),
            speed_mm=1000.*float(np.abs(z-u0).max()),angle_rad=float(np.abs(a-a0).max())))
    return K,np.stack(E),err,anchor
@torch.no_grad()
def prepare(n,out):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    t=time.monotonic();d=out30(n,out);w,F,ids,proof=states30(n);K,E,R,anchor=matched(n)
    proof.update({s:b29(n,s)[2] for s in ('29A1','29A2')})
    meta=b30(n,'30B6');proof['30B6']=meta[2]
    with np.load(verified28(n,'28A1','sources.npz')) as f:ref=f['rgb'][1].copy()
    assert hashlib.sha256(ref.tobytes()).hexdigest()==meta[1]['reference']
    table(d/'native.csv',ids)
    table(d/'inputs.csv',observe(n,w,F));rs=[];snap=[];files={};clips=[]
    for i,path in enumerate(E):
        a=[]
        for j in (5,10,15):
            x=measure(calibration(K,path[j],256,256),F)
            a.append(x);snap.append(dict(scan=n,route=i,frame=j,**x))
        rs.append(dict(scan=n,route=i,**R[i],
            **{k:float(np.mean([z[k] for z in a])) for k in a[0]}))
        if i%2==1:
            table(d/'probes.csv',snap);table(d/'routes.csv',rs)
            print('PROBE',n,i,len(snap),round(time.monotonic()-t,2),flush=True)
    assert len(rs)==8
    best=lambda k:max(rs,key=lambda x:(x[k],-x['length'],-x['route']))['route']
    picks=dict(contrast=best('diag'),coverage=best('support'),active=best('matched'),opposite=4,original=0)
    table(d/'chosen.csv',[dict(rule=k,**rs[i]) for k,i in picks.items()])
    for i in dict.fromkeys(picks.values()):
        movies={};Z={};M={}
        for key,field in F.items():
            v,z,m=sequence(K,E[i],field,ref)
            movies['v_'+key]=v
            clips.append(dict(scan=n,route=i,field=key,**stats(v)))
            k=key[:-1]
            if k in Z:
                np.testing.assert_array_equal(Z[k],z);np.testing.assert_array_equal(M[k],m)
            else:Z[k]=z;M[k]=m
        active=M['paintonly']&M['prior']&(np.abs(Z['paintonly']-Z['prior'])>=.003)
        active[0]=False;assert active.sum()>0
        cmd=family30(E[i]);np.testing.assert_allclose(cmd['ask']@E[i,0],E[i],atol=1.e-6)
        save30(d,f'route{i}.npz',files,mask=active,reference=ref,K=K,E=E[i],
            **movies,**{'C_'+k:v for k,v in cmd.items()},**{'z_'+k:x for k,x in Z.items()},**{'m_'+k:x for k,x in M.items()})
        if not i:
            with np.load(verified30(n,'30B6',f'route{anchor}.npz')) as f:
                for k,v in {**movies,'mask':active,'K':K,'E':E[i],'reference':ref,**{'C_'+k:v for k,v in cmd.items()}}.items():
                    np.testing.assert_array_equal(f[k],v)
        table(d/'movies.csv',clips);io.put(d/'progress.json',dict(scan=n,route=i,files=files,seconds=time.monotonic()-t))
        print('CHOICE',n,i,[k for k,r in picks.items() if r==i],int(active.sum()),round(time.monotonic()-t,2),flush=True)
    files.update({p.name:io.sha(p) for p in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,geometry=STRUCT,colours=COLOR,routes=picks,proof=proof,anchor=anchor,
        reference=meta[1]['reference'],code=io.sha(Path(__file__)),states={k:digest(v) for k,v in F.items()},
        peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(clips),picks,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='30B9');a=p.parse_args()
    for n in a.scan:prepare(n,a.out)

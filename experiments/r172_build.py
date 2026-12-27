"""R172 direct-chart field products on a frozen three-view field. No ground truth imports here."""
import os,sys,time,json,gc,hashlib,math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np, torch
from experiments import r43_record as R,r7_mesh as M
from experiments.r43_record import match,sha,read
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
sys.path[:0]=[str(J/'src'/p) for p in ['112bde666f5bd1d27f26719e0c703b152e1f5682','323fa01e4156d32cddd84845be9d7f9863e427f0','85aed87753b87457989cad9a706496b758b38ae9']]
import r171_surface as U,r171_tetra as C,r169_archive as Z
assert U.P=='aa85c29fbf542dbbe14e103609003a42bde0b132bf3bb3405217c39271098359'
assert C.P=='500fef2de1e2e0466a9e55b17cb0eaad813788668af413ebe6e4a166e210c461'
assert Z.CODE=='4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3'
P=sha(Path(__file__).resolve())
STORE=J/'results/R171'
ROOT=STORE/'chart'/P[:12]
TAGS=('T','L','F','P')
SCANS=U.SCANS
def safequota(extra=0):
    f=J/'logs/171duA.log'
    assert f.with_suffix('.rc').read_text().strip()=='0'
    b=int(f.read_text().split()[0])
    use=sum(x.stat().st_blocks*512 for p in (STORE,J/'reports/171') for x in p.rglob('*') if x.is_file())
    reserve=1450000000
    bound=b+use+reserve+extra
    print('SPACE171',b,use,extra,bound,flush=True)
    assert bound<1024000000000
def cell(t,n):return ROOT/t/f'scan{n}'
def verify(t,n):
    d=cell(t,n)
    a=R.verify(d)
    q=a['request']
    assert q['tag']==t and q['scan']==n and q['program']==P and q['source']==U.PIN
    assert q['readout']==U.P and q['tetra']==C.P
    b=read(U.ROOT/f'scan{n}/sealed.json',read(U.ROOT/'all-sealed.json',U.PIN)[str(n)])
    s=read(U.ROOT/f'scan{n}/Pile/verified.json',b['cells']['Pile'])
    assert q['seal']==b['cells']['Pile'] and q['model']==s['field']['sha'] and q['median']==s['files']['median.npz']
    if t=='A':assert s['mesh']['sha']==a['mesh']['sha']==sha(U.ROOT/f'scan{n}/Pile/surface.ply')
    else:assert (d/'surface.kply').is_file()
    return a
def unpack(t,n,f):
    a=verify(t,n)
    if t=='A':
        raw=(U.ROOT/f'scan{n}/Pile/surface.ply').read_bytes()
    else:raw=Z.decode_ply((cell(t,n)/'surface.kply').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==a['mesh']['sha']
    with R.produce(f) as out:out.write(raw)
    match(f,a['mesh']['sha'])
    return f
def require(s,t):
    return dict(scan=s['n'],tag=t,source=U.PIN,program=P,readout=U.P,tetra=C.P,seal=s['seal'],model=s['field'],
       median=s['med'],views=U.VIEWS,mask=False,refit=False)
def commit(s,t,w,pair,info):
    n=s['n'];d=cell(t,n);req=require(s,t)
    if (d/'verified.json').is_file():
        assert verify(t,n)['request']==req
        return
    files=[]
    tmp=w/(t+'.ply')
    if t=='A':rec=U.baseline(s,tmp)
    else:
        x,f=pair
        assert x.ndim==f.ndim==2 and x.shape[1]==f.shape[1]==3 and f.min()>=0 and f.max()<len(x)
        assert np.isfinite(x).all() and f.dtype.kind in 'iu'
        need=24*x.shape[0]+13*f.shape[0]+4096
        assert need<500000000
        safequota(need)
        rec=M.write_mesh(tmp,[(x.astype('f8',copy=False),f.astype('i4',copy=False))])
        raw=tmp.read_bytes();encoded=Z.encode_ply(raw)
        assert Z.decode_ply(encoded)==raw
        packed=d/'surface.kply'
        with R.produce(packed) as fd:fd.write(encoded)
        assert Z.decode_ply(packed.read_bytes())==raw
        files.append(packed)
    rec={k:rec[k] for k in ('vertices','faces','sha')}
    rec['bytes']=tmp.stat().st_size
    assert sha(tmp)==rec['sha'] and rec['vertices']>0 and rec['faces']>0
    R.put(d/'readout.json',info)
    files.append(d/'readout.json')
    R.seal(d,req,files,mesh=rec,gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),peak=int(torch.cuda.max_memory_allocated()))
    verify(t,n)
    print('BUILT172',t,n,rec['vertices'],rec['faces'],sum(f.stat().st_size for f in files),sha(d/'verified.json'),flush=True)
def keep_large(f):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    nv=int(f.max())+1;n=len(f)
    i=f.ravel();j=f[:,[1,2,0]].ravel()
    k=np.minimum(i,j).astype('i8')*nv+np.maximum(i,j)
    order=np.argsort(k);rep=k[order][1:]==k[order][:-1]
    assert not (rep[1:]&rep[:-1]).any()
    x=order[:-1][rep]//3;y=order[1:][rep]//3
    graph=csr_matrix((np.ones(len(x),'u1'),(x,y)),shape=(n,n))
    nc,lab=connected_components(graph,directed=False)
    counts=np.bincount(lab,minlength=nc)
    return counts[lab]>2
def chart(k,e,med):
    # Freeze the exact r7_mesh diagonals and the raw depth-jump test.
    h,w=med.shape
    ix=np.arange(med.size,dtype=np.int32).reshape(h,w)
    a,b,c,d=(x.ravel() for x in (ix[:-1,:-1],ix[:-1,1:],ix[1:,:-1],ix[1:,1:]))
    z=med.ravel()
    def dist(u,v):return np.where((z[u]>0)&(z[v]>0),abs(z[u]-z[v]),np.inf)
    diag=dist(a,d)<=dist(b,c)
    f=np.concatenate([np.stack(t,1) for t in ((a[diag],c[diag],d[diag]),(a[diag],d[diag],b[diag]),
                           (a[~diag],c[~diag],b[~diag]),(b[~diag],c[~diag],d[~diag]))],0)
    dep=z[f];f=f[(dep.min(1)>0)&(np.ptp(dep,1)<=.006*(512/h))]
    v=dict(K=k,w2c=e)
    xyz,faces=M.grid_mesh(v,med)
    ids,ren=np.unique(f,return_inverse=True)
    assert np.array_equal(ren.reshape(-1,3),faces) and np.array_equal(M.points(v,med)[ids],xyz)
    keep=keep_large(f)
    assert keep.sum()>.98*len(f)
    ids,ren=np.unique(f[keep],return_inverse=True)
    return v,ids,ren.reshape(-1,3).astype('i4'),int((~keep).sum())
def spatial(m,d):
    a=d.clone();norm=torch.ones_like(m)
    for i,j in [(0,1),(1,0),(1,1),(1,-1)]:
        b=torch.roll(m,(i,j),(1,2));c=torch.roll(m,(-i,-j),(1,2))
        q=torch.maximum((b-m).abs(),(c-m).abs())
        good=(b>0)&(c>0)&(m>0)&(q<=2.6)
        if i:good[:,[0,-1],:]=False
        if j:good[:,:,[0,-1]]=False
        w=torch.where(good,torch.exp(-.5*(q/1.3)**2),0.)
        a+=w*.5*(torch.roll(d,(i,j),(1,2))+torch.roll(d,(-i,-j),(1,2)))
        norm+=w
    return a/norm
def chart_values(s,eng):
    (mass,ptr,z,p),info=U.events(s,eng)
    m=U.tensor(s['z']).double()*1000.;v=m.reshape(-1)
    assert len(ptr)==len(v)+1
    # CSR sum in float64 avoids scatter order dependence. Large residuals receive zero.
    mid=torch.repeat_interleave(v,ptr.diff().long(),output_size=len(z))
    delta=z.double()-mid
    w=p.double()*(1.-(delta/2.6).square()).clamp_min(0.).square()
    sums=torch.cat([w.new_zeros(1),torch.cumsum(w*delta,0)])[ptr.long()].diff()
    shift=torch.where(v>0,sums/mass.double().clamp_min(1.e-8),0.).reshape_as(m)
    assert torch.isfinite(shift).all() and shift.abs().max()<2.60
    plane=torch.arange(81,device='cuda').reshape(1,9,9).double()*.04+500.
    assert (spatial(plane,plane)-plane).abs().max()<1.e-7
    which={'T':m,'L':spatial(m,m),'F':m+shift,'P':spatial(m,m+shift)}
    for key,d in which.items():
        corr=torch.where(m>0,(d-m).clamp(-.65,.65),0.)
        out=U.arr((m+corr)*.001).astype(s['z'].dtype)
        if key=='T':assert np.array_equal(out,s['z'])
        assert np.array_equal(out>0,s['z']>0) and np.max(abs(out-s['z']))<.000651
        yield key,out,dict(inputs=info,avg_mm=float(corr[m>0].abs().mean()),signed=float(corr[m>0].mean()),
            clipped=float((corr[m>0].abs()>=.65).double().mean()),peak_mm=float(corr.abs().max()))
def build(n,targets):
    safequota();s=U.get(n)
    todo=[t for t in targets if not (cell(t,n)/'verified.json').exists()]
    if todo:
        torch.cuda.reset_peak_memory_stats()
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='chart172-') as tmp:
            start=U.timepoint()
            w=Path(tmp);engine=U.engine(w)
            test=np.array([[0,1,2],[0,2,3],[3,2,4],[5,6,7],[5,7,8],[1,9,10]],'i4')
            assert np.array_equal(keep_large(test),np.array([1,1,1,0,0,0],bool))
            charts=[chart(k,e,z) for k,e,z in zip(s['k'],s['e'],s['z'])]
            removed=sum(z[-1] for z in charts)
            for t,z,note in chart_values(s,engine):
                if t not in todo:continue
                x,f=M.merge([(M.points(v,depth)[ids],tri) for (v,ids,tri,_),depth in zip(charts,z)])
                conn=hashlib.sha256(np.ascontiguousarray(f,'<i4').tobytes()).hexdigest()
                print('CHART172',n,t,len(x),len(f),removed,conn,note['avg_mm'],note['signed'],note['clipped'],flush=True)
                commit(s,t,w,(x,f),dict(note,removed=removed,connectivity=conn,elapsed=U.timepoint()-start))
                del x,f
    for t in targets:verify(t,n)
    assert len(set(read(cell(t,n)/'readout.json')['connectivity'] for t in targets))==1
    print('DONE172',n,*targets,flush=True)
def main(group,slot,tasks):
    assert group in ('dev','more','all') and slot in (0,1)
    assert slot==int(os.environ['CUDA_VISIBLE_DEVICES']) and torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    todo=tasks.split(',') if tasks!='all' else list(TAGS)
    assert set(todo)<=set(TAGS) and len(set(todo))==len(todo)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    scans=(SCANS[:4] if group=='dev' else SCANS[4:] if group=='more' else SCANS)[slot::2]
    marks={}
    for n in scans:
        build(n,todo)
        marks[str(n)]={t:sha(cell(t,n)/'verified.json') for t in todo}
    path=ROOT/f'{group}-{slot}-{"_".join(todo)}.json'
    R.put(path,marks);print('SEALED172',group,slot,sha(path),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        U.check()
    else:main(sys.argv[1],int(sys.argv[2]),sys.argv[3])

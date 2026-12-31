"""R190. Native triangle selection. No reference geometry or alignment is read."""
from pathlib import Path
import numpy as np
import os,sys,json,hashlib,time
R=Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(ok,why):
    if not ok:raise ValueError(why)
def publish(p,v):
    if p.exists():check(p.read_bytes()==v,'drift '+str(p))
    else:
        tmp=p.with_name(p.name+'.'+str(time.time_ns())+'.tmp')
        with tmp.open('xb') as f:
            f.write(v);f.flush();os.fsync(f.fileno())
        os.replace(tmp,p)
def select(tri,lab,sz,has,contra,anchors):
    ok=has[tri].sum(1)>=2
    judge=(has|contra)[tri].sum(1)>=2
    supported=np.bincount(lab[ok],minlength=len(sz))
    counted=np.bincount(lab[judge],minlength=len(sz))
    weak=(2*counted>=sz)&(10*supported<counted)
    b=sz[lab]>16
    c=b&~weak[lab]
    protected=anchors[tri].any(1)
    d=c|protected
    return b,c,d,int(weak[sz>16].sum()),int(((~b)&protected).sum()),int(((b&~c)&protected).sum())
def classify(y,i,mat,Z,target,mask):
    import torch
    n=len(y)
    p=torch.as_tensor(y,device='cuda',dtype=torch.float64)
    h,w=Z.shape[-2:]
    flags=torch.zeros((3,n),dtype=torch.bool,device='cuda')
    for j,P in enumerate(mat):
        xyz=p@P[:,:3].T+P[:,3]
        d=xyz[:,2]
        uv=xyz[:,:2]/d[:,None].clamp(min=.001)
        u,v=uv.round().long().T
        ok=(d>.01)&(u>=0)&(v>=0)&(u<w)&(v<h)
        q=Z[j,v.clamp(0,h-1),u.clamp(0,w-1)]
        ok&=q>.01
        tol=.004+.003*d.clamp(0,2)
        if i==j:
            pix=float((uv-uv.round()).abs().max())
            dz=float((q-d).abs().max())
            check(bool(ok.all()) and pix<.01 and dz<1e-4,('reprojection',i,pix,dz,float(ok.double().mean())))
            iu=u.cpu().numpy();iv=v.cpu().numpy()
            check(len(np.unique(iv*w+iu))==n,'duplicate source pixel')
            anchor=mask[i,iv,iu]&(np.abs(target[i,iv,iu]*.001-d.cpu().numpy())<=tol.cpu().numpy())
            flags[2]=torch.as_tensor(anchor,device='cuda')
        else:
            flags[0]|=ok&((q-d).abs()<=tol)
            flags[1]|=ok&(q-d>2*tol)
    return flags.cpu().numpy(),pix,dz
def main(s):
    check(s in ('Barn','Truck','Caterpillar','Ignatius') and Path(os.environ['R'])==R==R.resolve()==Path(__file__).resolve().parent,'path')
    out=R/'r190'/s
    check(out.resolve()==out,'unsafe output')
    out.mkdir(parents=True,exist_ok=True)
    for k in ('HOME','TMPDIR','TORCH_HOME','XDG_CACHE_HOME','CUDA_CACHE_PATH','MPLCONFIGDIR'):os.environ[k]=str(out)
    import torch,open3d as o,r189_fragments as F
    print('DEVICE',s,torch.cuda.get_device_name(),flush=True)
    source=read(R/'video189/v3'/s/'preview.json')['identity']['source']
    src=Path(source['mesh'])
    job=src.parents[1]
    check(R in src.parents and src.resolve()==src and job.parent==R/'out/R189'/s,'source')
    fp=read(job/'complete.json')['files']
    files={}
    for f in ('targets.npz','observations.json','inputs.json','Pile/surface_world.ply','Pile/verification.json','Pile/median.npz'):
        p=job/f
        check(p==p.resolve() and sha(p)==fp[f],f)
        files[f]=fp[f]
    check(fp['Pile/surface_world.ply']==source['mesh_sha256'],'native sha')
    blocks=read(src.parent/'verification.json')['mesh']['sources']
    g=read(job/'inputs.json')['gauge']
    d=np.load(job/'targets.npz',allow_pickle=False)
    target=d['target'];mask=d['mask'].astype(bool)
    direct=read(job/'observations.json')['direct']
    check(int(mask.sum())==direct and np.isfinite(target[mask]).all(),'direct')
    data=np.load(src.parent/'median.npz',allow_pickle=False)
    z,K,E=[data[k] for k in ('z','K','E')]
    check(z.shape==mask.shape==target.shape==(20,504,672) and len(blocks)==20,'size')
    Z=torch.as_tensor(z,device='cuda',dtype=torch.float64)
    M=torch.as_tensor(K.astype('f8')@E[:,:3,:4].astype('f8'),device='cuda')
    obj=o.io.read_triangle_mesh(str(src))
    x=np.asarray(obj.vertices);f=np.asarray(obj.triangles)
    u=t=0;rows=[];allm={k:[] for k in 'BCD'}
    for i,block in enumerate(blocks):
        n,m=block['vertices'],block['faces']
        tri=f[t:t+m]-u
        check(i==block['camera'] and n>0 and m>0 and tri.min()>=0 and tri.max()<n,'blocks')
        y=(x[u:u+n]-g['origin'])/g['scale']
        flags,pix,dz=classify(y,i,M,Z,target,mask)
        labels,sizes=F.components(m,*F.edge_pairs(tri))
        b,c,d,weak,res_b,res_c=select(tri,labels,sizes,*flags)
        for k,v in zip('BCD',(b,c,d)):allm[k].append(v)
        row=dict(camera=i,n=n,m=m,pix=pix,dz=dz,anchors=int(flags[2].sum()),weak=weak,from_small=res_b,from_weak=res_c,
                 B=int(b.sum()),C=int(c.sum()),D=int(d.sum()))
        rows.append(row)
        print('VIEW',s,i,m,row['B'],row['C'],row['D'],weak,flush=True)
        u+=n;t+=m
    check(u==len(x) and t==len(f),'counts')
    info=dict(n=len(f),scene=s,mesh=source['mesh_sha256'],direct=direct,script=sha(Path(__file__).resolve()),inputs=files,rows=rows,items={})
    for k in 'BCD':
        keep=np.concatenate(allm[k]);p=out/(k+'.bits')
        publish(p,np.packbits(keep).tobytes())
        info['items'][k]=[sha(p),int(keep.sum())]
        if k=='B' and s=='Caterpillar':
            check(sha(p)==sha(R/'video189/native-clean1'/s/'small16.bits'),'B differs from R189')
    publish(out/'frozen.json',json.dumps(info,sort_keys=True,indent=2,allow_nan=False).encode())
    print('FROZEN190',s,len(f),*[info['items'][k][1] for k in 'BCD'],direct,*[sum(r[k] for r in rows) for k in ('anchors','weak','from_small','from_weak')],flush=True)
if __name__=='__main__':main(sys.argv[1])

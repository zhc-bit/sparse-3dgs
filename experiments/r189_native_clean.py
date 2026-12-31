"""Native Pile at R189: remove faces only, single-scene, no GT until readout."""
from pathlib import Path
import os,sys,json,hashlib,gc
from types import SimpleNamespace
import numpy as np
R=Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330')
X=R/'protocol183'
s='Caterpillar'
B=R/'video189/v3'/s
O=R/'video189/native-clean1'/s
def need(b):
    if not b:raise RuntimeError('identity/shape error')
def load(p):
    return json.loads(p.read_bytes())
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def save(p,item):
    with p.open('x') as f:json.dump(item,f,indent=2,allow_nan=False)
def masks(x,f,src):
    import r189_fragments as F
    job=src.parents[1]
    pins=load(job/'complete.json')['files']
    for fn in ('inputs.json','Pile/median.npz','Pile/verification.json','Pile/surface_world.ply'):
        need(digest(job/fn)==pins[fn])
    b=load(src.parent/'verification.json')['mesh']['sources']
    a=load(job/'inputs.json')['gauge']
    y=((x-a['origin'])/a['scale']).astype('f4')
    dat=np.load(src.parent/'median.npz')
    z,K,E=[dat[k] for k in ('z','K','E')]
    need(len(b)==len(z)==20)
    h,w=z.shape[1:]
    small=[];free=[];u0=t0=0
    for i,rec in enumerate(b):
        n=rec['vertices'];m=rec['faces']
        tri=f[t0:t0+m]-u0
        need(rec['camera']==i and len(tri)==m and tri.min()>=0 and tri.max()<n)
        labels,sizes=F.components(m,*F.edge_pairs(tri))
        small.append(sizes[labels]>16)
        pts=y[u0:u0+n]
        support=np.zeros(n,'i2')
        conflict=support.copy()
        for j in range(len(z)):
            if i==j:continue
            P=K[j]@E[j,:3,:4]
            d=pts@P[:,:3].T+P[:,3]
            q=d[:,2]
            u,v=np.rint(d[:,:2]/np.maximum(.001,q[:,None])).astype('i8').T
            ok=(q>.01)&(u>=0)&(u<w)&(v>=0)&(v<h)
            target=z[j,v.clip(0,h-1),u.clip(0,w-1)]
            ok&=target>.01
            tol=.004+.003*q.clip(0.,2.)
            support+=ok&(np.abs(target-q)<=tol)
            conflict+=ok&(target-q>2*tol)
        bad=(support==0)&(conflict>=2)
        free.append(bad[tri].sum(1)<2)
        u0+=n;t0+=m
        print('SOURCE',i,n,m,int(bad.sum()),flush=True)
    need(u0==len(x) and t0==len(f))
    info=dict(mesh=digest(src),script=digest(Path(__file__)),n=len(f),items={})
    for name,ls in [('small16',small),('conflict',free)]:
        keep=np.concatenate(ls)
        dst=O/(name+'.bits')
        with dst.open('xb') as fp:fp.write(np.packbits(keep).tobytes())
        info['items'][name]=[digest(dst),int(keep.sum())]
    save(O/'frozen.json',info)
    print('FROZEN',info,flush=True)
def variants(f,src):
    info=load(O/'frozen.json')
    need(info['mesh']==digest(src) and len(f)==info['n'] and info['script']==digest(Path(__file__)))
    yield 'native',np.ones(len(f),bool)
    for name,(pin,num) in info['items'].items():
        p=O/(name+'.bits')
        need(digest(p)==pin)
        k=np.unpackbits(np.fromfile(p,'u1'))[:len(f)].astype(bool)
        need(int(k.sum())==num)
        yield name,k
def show(obj,meta,src):
    import cv2 as cv,r189_fusion_probe as F
    a=SimpleNamespace(**meta['identity']['params'])
    x,tri,n,inside,stat=F.display(obj,meta,{},True)
    images=[];diag={}
    for name,k in variants(np.asarray(obj.triangles),src):
        mask=k[inside]
        rec=dict(visible=int(mask.sum()))
        img,model=F.row(meta,a,x,tri[mask],n,rec)
        del model
        gc.collect()
        diag[name]=rec
        label={'native':'Original Pile mesh','small16':'Remove components with 16 faces or fewer','conflict':'Remove faces with free-space conflicts'}[name]
        band=np.full((54,img.shape[1]),234,'u1')
        cv.putText(band,'Pile   /   '+label,(16,36),cv.FONT_HERSHEY_DUPLEX,.83,48,2,cv.LINE_AA)
        cv.putText(band,'Caterpillar   /   20 views',(1900,35),cv.FONT_HERSHEY_SIMPLEX,.83,66,1,cv.LINE_AA)
        images.extend([band,img])
    F.V.jpeg(O/'compare.jpg',np.vstack(images))
    save(O/'display.json',diag)
    print('DISPLAY',diag,flush=True)
def score(o,x,f,src):
    import r189_score as S
    d=R/'eval/R182'/s
    z=list((R/'r186').glob('zones-*/zones.json'))
    need(len(z)==1)
    rec=load(z[0])
    need(rec['upstream']==S.code_hashes(X))
    native=list((X/'out/R189-Pile'/s).glob('eval-*/receipt.json'))
    need(len(native)==1 and digest(native[0])==rec['R189-Pile']['sha'])
    a=load(native[0])
    need(S.truth(d,s)==a['truth_sha256'] and a['mesh']==str(src))
    T=np.asarray(a['original_to_official_colmap'])
    C=np.asarray(rec['icp'])
    vol=o.visualization.read_selection_polygon_volume(str(d/(s+'.json')))
    gt=o.io.read_point_cloud(str(d/(s+'.ply')))
    gt=vol.crop_point_cloud(gt).voxel_down_sample(.0025)
    y=x@T[:3,:3].T+T[:3,3]
    log=dict(note='Native ICP held fixed; fixed 2.5mm grid, full mesh, 5mm diagnostic only',source=digest(z[0]),frozen=digest(O/'frozen.json'),rows=[])
    for name,k in variants(f,src):
        ref=np.zeros(len(x),bool)
        ref[f[k]]=True
        p=o.geometry.PointCloud()
        p.points=o.utility.Vector3dVector(y[ref])
        p.transform(C)
        pts=np.asarray(vol.crop_point_cloud(p).points).copy()
        if name=='native': origin=pts.min(axis=0)-.00125
        ids=np.floor((pts-origin)/.0025).astype('i8')
        need(ids.min()>=0 and ids.max()<2**20)
        key=(ids[:,0]<<40)+(ids[:,1]<<20)+ids[:,2]
        _,inv,num=np.unique(key,return_inverse=True,return_counts=True)
        ctr=np.stack([np.bincount(inv,weights=v)/num for v in pts.T],1)
        p.points=o.utility.Vector3dVector(ctr)
        hit=np.asarray(p.compute_point_cloud_distance(gt))<.005
        covered=np.asarray(gt.compute_point_cloud_distance(p))<.005
        if name=='native': old=covered.copy()
        P=float(hit.mean());H=float(covered.mean())
        row=dict(name=name,faces=int(k.sum()),vertices=int(ref.sum()),samples=len(hit),correct=int(hit.sum()),reference=len(old),lost=int((old&~covered).sum()),gained=int((~old&covered).sum()),P=P,R=H,F1=2*P*H/(P+H))
        print('READOUT',row,flush=True)
        if name=='native':need(abs(P-a['precision'])<.0002 and abs(H-a['recall'])<.0002)
        log['rows'].append(row)
        save(O/(name+'.json'),row)
        del p,ids,pts,key,ctr,inv,num
        gc.collect()
    log['origin']=origin.tolist()
    save(O/'summary.json',log)
    print('COMPLETE',digest(O/'summary.json'),flush=True)
def main():
    need(R==Path(os.environ['R'])==R.resolve()==Path(__file__).resolve().parent and O.resolve()==O)
    O.mkdir(parents=True,exist_ok=True)
    for key in ('TMPDIR','HOME','CUDA_CACHE_PATH','TORCH_HOME','MPLCONFIGDIR','XDG_CACHE_HOME'):
        os.environ[key]=str(O)
    import open3d as o
    meta=load(B/'preview.json')
    src=Path(meta['identity']['source']['mesh'])
    need(src.resolve()==src and R in src.parents and digest(src)==meta['identity']['source']['mesh_sha256'])
    obj=o.io.read_triangle_mesh(str(src))
    x=np.asarray(obj.vertices);f=np.asarray(obj.triangles)
    if sys.argv[1]=='masks':masks(x,f,src)
    elif sys.argv[1]=='show':show(obj,meta,src)
    elif sys.argv[1]=='score':score(o,x,f,src)
    else:raise ValueError()
if __name__=='__main__':main()

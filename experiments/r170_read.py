"""R170C adapters for the locked R52 protocol and the R170 paired DTU comparison.
Convert source DP mesh and grid before reading held targets. Record failures explicitly.
No R46Q fitted mesh or point cloud is used by this reader.
"""
import sys,os,hashlib,csv,math,gc,time,json
from types import SimpleNamespace
from statistics import mean
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2,numpy as np
from experiments import r43_record as R
from experiments.r43_record import sha,read,match
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
sys.path.insert(0,str(J/'src/85aed87753b87457989cad9a706496b758b38ae9'))
import r169_archive as Z
assert Z.CODE=='4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3'
P=sha(Path(__file__).resolve())
L=J/'results/52'
D=J/'results/R170DP'
PC=J/'results/R170PC'
BASE=J/'results/R170Eval'
GATE='cb41d38c04a0b1e3d4409604792f775a9003a83c40ba07b2d8879da1711c7dc8'
PRED=read(L/'build/all-sealed.json',GATE)['dtu']
SPEC=read(L/'selection/protocol.json','e20c43bc0bec4a02624940d0c03f585ea11679219b88e58c259e6ef0977e37ab')['dtu']
SCANS=SPEC['scans']
VIEWS=(22,25,28)
HELD=SPEC['test']
SIX=(55,63,65,69,83,97)
OLD=(55,63)
assert len(SCANS)==len(set(SCANS))==15 and SPEC['inputs']==list(VIEWS) and len(HELD)==len(set(HELD))==25 and set(HELD).isdisjoint(VIEWS)
DPPLAN='2ca4ce0bbb32ef1ac9dee6fe3ed43f115e1f53869d9a6504bd789f532bd6a7a3'
PLAN=read(D/'plan.json',DPPLAN)
assert PLAN['program']=='5cea2fdf4b039e4aff708a91026fad8f95ed5bb1d265d2b63645257b19c14d2f' and set(PLAN['rows'])==set(PRED)==set(map(str,SCANS))
CENTER=J/'data/52/centered'
RIG=read(CENTER/'sealed.json','33a0fbec9938164ea2da94268a57fe8a706fffc7c6c7af038b47c8e7b95ca008')
KEYS=['psnr','ssim','L5','L200','hit5','miss_rate']
def guard():
    f=J/'logs/170pduA.log'
    assert f.with_suffix('.rc').read_text().strip()=='0'
    b=int(f.read_text().split()[0])
    use=sum(x.stat().st_blocks*512 for sub in (D,PC,BASE) for x in sub.rglob('*') if x.is_file())
    bound=b+use+2*825000000+490000000
    print('STORAGE170C',b,use,bound,flush=True)
    assert bound<1024000000000
def dp(n,early=False):
    assert n in SCANS
    q=PLAN['rows'][str(n)]
    root=(L/'build/DPGS' if n in OLD else D)/'r1'
    d=root/f'receipt/scan{n}';m=root/f'output/DTU/scan{n}_mast3r_sfm_small_overlap'
    assert str(m.relative_to(R.ROOT))==q['model'] and str(d.relative_to(R.ROOT))==q['receipt']
    if not early:
        audit=read(D/'sealed.json')
        assert audit['plan']==DPPLAN and audit['program']==PLAN['program']
        assert set(audit['scans'])==set(PRED)
        h=audit['scans'][str(n)]
    else:
        assert n in OLD
        h=q['prior']
    s=read(d/'sealed.json',h)
    req=read(d/'request.json',s['req'])
    assert req==q['request'] and req['scan']==n and req['repeat']==1 and req['source']=='dc1ce835ea3c6bb7887333c50df7a13497a45c09'
    pc=match(m/'point_cloud/iteration_10000/point_cloud.ply',s['model'])
    y=match(m/'train/ours_10000/fuse_post.ply',s['post']['sha'])
    if n in OLD:
        assert h==q['prior'] and s['model']==PRED[str(n)]['fields']['DPGS']['sha']
    return h,pc,y,s
def rig(n):
    a=R.ROOT/'sparse-round46/job-18193332/results/46Q-author/release' if n in SIX else J/'data/52/author'
    def source(k):
        s=f'small_overlap/scan{n}/'+k
        size,h,crc=PLAN['rows'][str(n)]['request']['release'][s]
        p=match(a/s,h);assert p.stat().st_size==size
        return p
    ck=read(CENTER/f'handoff/inputs/scan{n}.checks.json',RIG['checks'][str(n)])
    assert ck['scan']==n and [v['camera'] for v in ck['views']]==list(VIEWS)
    note=dict(unit=ck['unit'],origin=ck['origin'])
    with np.load(source('cameras.npz'),allow_pickle=False) as a0:
        mat=a0['scale_mat_0'].astype('f4')
        assert all(np.array_equal(a0[f'scale_mat_{i}'].astype('f4'),mat) for i in VIEWS)
    assert abs(mat[0,0]/1000.-note['unit'])<1.e-6 and abs(mat[:3,3]/1000.-note['origin']).max()<1.e-6
    masks=[]
    for idx,q in zip(VIEWS,ck['views']):
        f=match(source(f'images/{idx:04d}.png'),q['hash'])
        im=cv2.imread(str(f),cv2.IMREAD_UNCHANGED)
        assert im.shape==(1162,1554,4)
        masks.append(cv2.resize(im[:,:,3].astype('f4')/255.,(672,504),interpolation=cv2.INTER_AREA)>=.5)
    mask=np.stack(masks)
    a=PRED[str(n)]
    f=match(R.ROOT/a['fields']['K5Center']['path'],a['fields']['K5Center']['sha'])
    d=f.parent;assert d==L/f'build/K5Center/r1/fixed-{n}-c1/cold/products'
    with np.load(d/'median.npz',allow_pickle=False) as ar:ks,es,zz=[ar[k] for k in ('K','E','z')]
    assert zz.shape==(3,504,672) and np.isfinite(zz).all() and mask.shape==zz.shape
    return note,mat,ks,es,zz,mask,sha(d/'median.npz')
def scaled(y,out,mat):
    import open3d as o,trimesh
    mesh=trimesh.load(str(y));mesh.vertices=mesh.vertices*mat[0,0]+mat[:3,3][None]
    mm=out/'author-mm.ply';world=out/'world.ply'
    with R.produce(mm) as h:h.write(mesh.export(file_type='ply'))
    a=o.io.read_triangle_mesh(str(mm));x=np.asarray(a.vertices).copy()
    assert np.isfinite(x).all() and len(a.triangles)>0 and len(x)==len(mesh.vertices)
    assert abs(x-np.asarray(mesh.vertices)).max()<.0002
    a.scale(.001,center=(0.,0.,0.))
    assert o.io.write_triangle_mesh(str(world),a)
    b=o.io.read_triangle_mesh(str(world))
    assert np.array_equal(np.asarray(b.triangles),np.asarray(a.triangles))
    diff=float(abs(np.asarray(b.vertices)*1000.-x).max());assert diff<1.e-8
    return world,dict(sha=sha(world),vertices=len(x),faces=len(a.triangles),max_error_mm=diff,intermediate=sha(mm),trimesh=trimesh.__version__)
def grid(f,ks,es,z):
    from experiments import r7_mesh as M
    assert z.shape==(3,504,672) and np.isfinite(z).all()
    cell=M.write_mesh(f,[M.grid_mesh(dict(K=ki,w2c=ei),zi) for ki,ei,zi in zip(ks,es,z)])
    assert cell['vertices']>0 and cell['faces']>0
    return {k:cell[k] for k in ('sha','vertices','faces')}
def preflight():
    guard()
    for n in SCANS:
        note,mat,ks,es,zz,mask,h=rig(n)
        a=PRED[str(n)]['meshes']
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='dp170-test-') as tmp:
            d=Path(tmp)
            if n in OLD:
                _,pc,y,s=dp(n,True)
                world,r=scaled(y,d,mat)
                assert r['sha']==a['DPGS']['sha'],(n,r,a['DPGS'])
                assert grid(d/'ksil.ply',ks,es,np.where(mask,zz,0))['sha']==a['K5sil']['sha']
                print('HISTORY170',n,r,flush=True)
            assert grid(d/'k.ply',ks,es,zz)['sha']==a['K5Center']['sha']
        print('CAMERA170',n,h,float(mask.mean()),flush=True)
    print('PRE170_OK',flush=True)

def dpframe(A,g,i,k,e,m,h,w):
    # Exact DPP readout without diagnostics, CPU copy or hashing inside clock.
    from gaussian_renderer import render
    from diff_plane_rasterization import GaussianRasterizer
    cam=A.C.photo(i,A.units(e,m),k,w,h,True)
    opt=SimpleNamespace(convert_SHs_python=False,compute_cov3D_python=False,debug=False)
    forward=GaussianRasterizer.forward
    al=[]
    def keep(self,*a,**kw):
        out=forward(self,*a,**kw);al.append(out[3][3]);return out
    with patch.object(GaussianRasterizer,'forward',keep):
        z=render(cam,g,opt,A.C.tensor([0.,0.,0.]),return_plane=True,return_depth_normal=False)
    return dict(rgb=z['render'].permute(1,2,0).contiguous(),alpha=al[0].contiguous(),z=(z['plane_depth'].reshape(h,w)*m['unit']).contiguous())
def check(x):
    import torch
    assert {a:tuple(x[a].shape) for a in ('rgb','z','alpha')}==dict(rgb=(1200,1600,3),z=(1200,1600),alpha=(1200,1600))
    assert all(torch.isfinite(x[a]).all() for a in ('rgb','z','alpha'))
def parse(d,n):
    with (d/'metrics.csv').open() as f:rows=list(csv.DictReader(f))
    assert len(rows)==50
    summary={}
    for part in ('whole','fg'):
        x=[r for r in rows if r['part']==part]
        assert len(x)==25 and {int(a['camera']) for a in x}==set(HELD)
        for key in KEYS:
            a=[float(v[key]) for v in x];assert all(map(math.isfinite,a))
            summary[part+'_'+key]=mean(a)
        if part=='whole':assert all(int(v['pixels'])==1920000 for v in x)
    return summary,rows
def setup():
    import torch
    from experiments import r46_dpviews as A
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and 'gaussian_renderer' not in sys.modules
    torch.set_num_threads(2);cv2.setNumThreads(1)
    cal=A.HOME/'calcheck/b/DPP'
    R.match(cal/'verified.json',A.T.CAL['DPP'])
    v=R.verify(cal)['request'];assert v['code']==sha(Path(A.C.__file__)) and v['dll']==A.C.LIB['DPP']
    A.C.launch('DPP',False)
    return A
def predict(n,A):
    sign,pc,y,s=dp(n)
    m,mat,ks,es,zz,mask,kh=rig(n)
    d=BASE/f'pred/scan{n}'
    req=dict(scan=n,plan=DPPLAN,seal=sign,pose=m,k5planes=kh,center=RIG['checks'][str(n)],
        post=s['post']['sha'],cloud=s['model'],program=P,adapter=sha(Path(A.__file__)),dll=A.C.LIB['DPP'])
    if (d/'verified.json').exists():return R.verify(d,req)
    guard()
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='dp170-read-') as tmp:
        w=Path(tmp)
        world,rec=scaled(y,w,mat)
        pack=d/'world.kply';x=world.read_bytes()
        with R.produce(pack) as f:f.write(Z.encode_ply(x))
        assert Z.decode_ply(pack.read_bytes())==x and sha(world)==rec['sha']
        cells={'DPGS':rec,'K5Center':grid(w/'K5Center.ply',ks,es,zz),'K5sil':grid(w/'K5sil.ply',ks,es,np.where(mask,zz,0))}
        assert cells['K5Center']['sha']==PRED[str(n)]['meshes']['K5Center']['sha']
        arr=dict(K=ks,E=es,mask=mask)
        if s['nonfinite']==0:
            g=A.load_model(pc,s['count']);z=[];rows=[]
            for idx,k,e in zip(VIEWS,ks,es):
                p,meta=A.render(g,idx,k,e,m,672,504)
                depth=A.C.cpu(p['z'])
                assert tuple(depth.shape)==(504,672) and np.isfinite(depth).all()
                z.append(depth);rows.append(dict(scan=n,**meta));del p
            del g
            z=np.stack(z);arr['z']=z
            R.table(d/'centers.csv',rows)
            for t,v in [('DPgrid',z),('DPsil',np.where(mask,z,0))]:
                cells[t]=grid(w/(t+'.ply'),ks,es,v)
        with R.produce(d/'plane.npz') as f:np.savez_compressed(f,**arr)
        if n in OLD:
            for t,row in cells.items():assert row['sha']==PRED[str(n)]['meshes'][t]['sha'],(n,t,row['sha'],PRED[str(n)]['meshes'][t])
        files=[pack,d/'plane.npz']+([d/'centers.csv'] if not s['nonfinite'] else [])
        R.seal(d,req,files,cells=cells,invalid=s['nonfinite'],model=s['count'],faults=s['log_faults'],mask=list(map(float,mask.mean(axis=(1,2)))))
    print('DPREAD170',n,sign,s['nonfinite'],pack.stat().st_size,rec['faces'],sha(d/'verified.json'),flush=True)
    return R.verify(d,req)
def views(n,A,t):
    import torch
    from experiments import r46_fifteen_eval as E,r33_full as V
    sign,pc,y,s=dp(n)
    pred=BASE/f'pred/scan{n}'
    assert t==R.verify(pred) and t['request']['seal']==sign
    dest=BASE/f'views/scan{n}'
    req=dict(scan=n,program=P,prediction=sha(pred/'verified.json'),cloud=s['model'],metric=sha(Path(V.measure.__code__.co_filename)),camera=HELD,truth=sha(E.HERE))
    if (dest/'verified.json').is_file():return R.verify(dest,req)
    if t['invalid']:
        R.put(dest/'invalid.json',dict(reason='author cloud has non-finite fields',counts=s['bad_fields'],invalid=t['invalid']))
        return R.seal(dest,req,[dest/'invalid.json'],valid=False)
    g=A.load_model(pc,s['count'])
    m=t['request']['pose']
    with patch.object(E.L,'BASE',E.TRUTH.parent):b,proof=E.bank(n)
    assert len(b)==25 and set(v[0] for v in b)==set(HELD)
    rows=[];digests=[]
    for v,k,e,im,y,masks in b:
        r=dpframe(A,g,v,k,e,m,1200,1600)
        check(r)
        digests.append(dict(scan=n,tag='DPGS',camera=v,**{key:V.msha(r[key]) for key in ['z','alpha','rgb']}))
        stats=V.measure(n,'DPGS',v,0.,r['rgb'],r['z'],r['alpha'],im,y,masks)
        for u in stats:u.update(hit5=u['within5']/u['n'],miss_rate=u['miss']/u['n'])
        rows+=stats
        del r
    assert len(rows)==50 and len(digests)==25
    R.table(dest/'metrics.csv',rows);R.table(dest/'hash.csv',digests)
    R.put(dest/'truth.json',proof)
    means,_=parse(dest,n)
    R.put(dest/'summary.json',means)
    replay={}
    if n in OLD:
        prev=L/f'score/views/DPGS/scan{n}/details'
        old=R.verify(prev);o,_=parse(prev,n)
        replay=dict(errors={k:means[k]-o[k] for k in means},old=sha(prev/'verified.json'))
        prior={int(u['camera']):u for u in csv.DictReader((prev/'hash.csv').open())}
        replay['same']={k:sum(prior[x['camera']][k]==x[k] for x in digests) for k in ('z','alpha','rgb')}
        print('VIEWS_RECHECK170',n,replay['same'],max(map(abs,replay['errors'].values())),flush=True)
    R.seal(dest,req,[dest/f for f in ('metrics.csv','hash.csv','truth.json','summary.json')],valid=True,recheck=replay)
    print('DPVIEWS170',n,means['fg_psnr'],means['whole_psnr'],means['fg_L200'],sha(dest/'verified.json'),flush=True)
    return R.verify(dest,req)
def run():
    import torch
    assert set(d['scan'] for d in [row['request'] for row in PLAN['rows'].values()])==set(SCANS)
    A=setup()
    print('LOAD170',P,SCANS,HELD,flush=True)
    rows={}
    with torch.no_grad():
        for n in list(OLD)+[k for k in SCANS if k not in OLD]:
            p=predict(n,A)
            gc.collect();torch.cuda.empty_cache()
            v=views(n,A,p)
            gc.collect();torch.cuda.empty_cache()
            rows[str(n)]=dict(pred=sha(BASE/f'pred/scan{n}/verified.json'),view=sha(BASE/f'views/scan{n}/verified.json'),valid=v['valid'])
    R.put(BASE/'all.json',dict(program=P,plan=DPPLAN,gate=sha(D/'sealed.json'),rows=rows))
    print('ALL170READ',sha(BASE/'all.json'),flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ('preflight','read')
    if sys.argv[1]=='preflight':preflight()
    else:run()

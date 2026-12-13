"""Freeze whole-camera depth surfaces and evaluate Gaussian/triangle endpoints separately.
Construction never imports reference images, depth labels, or reference scanner data.
"""
from .r22_surfel import *
from .r23_state import precision
from .r31_cameras import verified31
def scene31(n,stage):
    with np.load(verified31(n,stage,'full.npz')) as q:
        return dict(ids=q['ids'],K=q['K'],E=q['E'],rgb=q['rgb'],Z={k[2:]:q[k] for k in q if k.startswith('z_')})
precision()
from .r7_mesh import grid_mesh,write_mesh
def export(n,out,src):
    t=time.monotonic();root=folder('R31');d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    w=scene31(n,src)
    lock=root/src/f'scan{n}'/'sealed.json'
    assert list(w['ids'])==list(IDS);bank={}
    for k,z in w['Z'].items():
        blocks=[grid_mesh(dict(K=K,w2c=E),Z) for K,E,Z in zip(w['K'],w['E'],z)]
        bank[k]=write_mesh(d/(k+'.ply'),blocks)
        print('MESH',n,k,bank[k]['faces'],round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,source=io.sha(lock),stage=src,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(bank),flush=True)
def seal(out):
    root=folder('R31');dst=root/('6F'+out)/'frozen.json'
    assert not dst.exists();pool={}
    for n in NS:
        k=f'scan{n}';d=root/out/k;q=io.read(d/'sealed.json')
        assert q['scan']==n and q['source']==io.sha(root/q['stage']/k/'sealed.json')
        bank=q['bank']
        for x in bank.values():io.verified(scoped(x['path']),x['sha'])
        if pool:assert set(bank)==set(next(iter(pool.values())))
        pool[k]=bank
        dst0=root/'controls'/k/'registered.json'
        old=io.read(folder('R6')/'controls'/k/'registered.json')
        if not dst0.exists():io.put(dst0,old)
        assert old==io.read(dst0)
    io.put(dst,pool)
    print('SEALED',out,io.sha(dst),list(bank),flush=True)
def external(n,d):
    from .r4_heldout_rgb import heldout_inputs
    from .heldout_mesh_first_hit import camera,HELD,SIZE
    from .r21_bound import evaluate,rays
    import cv2
    cv2.setNumThreads(1)
    _,a=heldout_inputs(folder('R1'),folder('R2')/'heldout',n)
    _,_,_,keep,sig=rays(n)
    A,R,Y,P,meta=evaluate(n,d)
    assert Y.numel()==int(keep.sum()) and keep.shape==(4*SIZE*SIZE,)
    uv=np.indices((SIZE,SIZE))[::-1].reshape(2,-1).T
    records=[];sides=[]
    for v in HELD:
        b=a[v];cam=camera(folder('R1')/f'data/scan{n}/cameras.npz',n,v)
        for k in ('K','w2c'):np.testing.assert_allclose(cam[k],b[k],atol=1.e-6)
        records.append(io.raw_rays(cam,uv))
        assert b['rgb'].shape==(SIZE,SIZE,3) and b['rgb'].dtype==np.uint8
        sides.append((v,calibration(b['K'],b['w2c'],SIZE,SIZE),b['rgb'].astype(float)/255.))
    np.testing.assert_allclose(R,np.vstack(records)[keep],atol=1.e-7,rtol=0.)
    meta['sides']={int(k):a[k]['raw_rgb_sha256'] for k in HELD}
    return R,A,Y,P,meta,sides,keep
def make(w,record):
    K,E=w['K'],w['E'];rgb=T(w['rgb'])/255.;z=T(w['Z'][record['z']])
    return fuse([form(z[j],K[j],E[j],rgb[j],record['foot'],record['flat'])[0] for j in range(len(K))])
def score_render(n,k,G,sides,keep,d):
    from .r4_heldout_rgb import metrics
    raw=[];alpha=[];median=[];ex=[];rows=[]
    for v,r,target in sides:
        o=render(r,*G);pred=o['rgb'].cpu().numpy().clip(0.,1.)
        a=o['alpha'].cpu().numpy();z=o['depth'].cpu().numpy()*1000.;e=o['expected'].cpu().numpy()*1000.
        assert np.isfinite(pred).all() and np.isfinite(a).all()
        rows.append(dict(scan=n,arm=k,view=int(v),alpha=float(a.mean()),valid=int((a>=.5).sum()),**metrics(target,pred)))
        raw.append(np.rint(255*pred).astype('u1'))
        alpha.append(a);median.append(z);ex.append(e)
    alpha=np.stack(alpha);median=np.stack(median);ex=np.stack(ex)
    io.npz_atomic(d/(k+'.npz'),rgb=np.stack(raw),alpha=alpha,median=median,expected=ex)
    def togt(x):
        ok=(alpha>=.5)&np.isfinite(x)&(x>0)
        return T(np.where(ok,x,np.inf).ravel()[keep],torch.float64)
    return rows,togt(median),togt(ex)
def post(n,data,Y,parts,refs):
    from .r21_bound import eval_pair
    rows=[]
    for (kind,k),Z in data.items():
        ref=refs[kind]
        for v in eval_pair(n,k,Z,Y,ref,parts):
            m=parts[v['part']]
            v.update(kind=kind,miss=int((m&~Z.isfinite()).sum()),within=int((m&((Z-Y).abs()<=5.)).sum()))
            rows.append(v)
    return rows
@torch.no_grad()
def run(n,out,src):
    st=time.monotonic();root=folder('R31');d=root/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    freeze=root/('6F'+src)/'frozen.json';bank=io.read(freeze)[f'scan{n}']
    lock=io.read(root/src/f'scan{n}'/'sealed.json');b=lock['stage']
    par=root/b/f'scan{n}'/'sealed.json';reg=io.read(par);w=scene31(n,b)
    assert lock['bank']==bank and lock['source']==io.sha(par)
    assert reg.get('surfel',reg['code'])==io.sha(Path(__file__).with_name('r22_surfel.py'))
    R,A,Y,P,meta,sides,keep=external(n,d);data={};rgb=[];files={}
    cache={}
    from .r22_binding import reconstruct
    for key,rule in reg['states'].items():
        if not key.startswith('full_'):continue
        k=key[5:];G=reconstruct(w,rule,par.parent,cache);assert digest(G)==rule['state'],key
        r,z,e=score_render(n,k,G,sides,keep,d);rgb.extend(r);del G
        data['median',k]=z;data['expected',k]=e;files[k+'.npz']=io.sha(d/(k+'.npz'))
        table(d/'rgb.csv',rgb)
        print('RENDER',n,k,round(np.mean([p['psnr_db'] for p in r]),4),round(float((Y-z).abs().clamp_max(200).mean()),4),flush=True)
    for k,rec in bank.items():
        mesh,S=io.mesh_scene(io.verified(scoped(rec['path']),rec['sha']),2)
        z=io.cast(S,R,2)[0].astype(float)*1000.;del mesh,S
        data['mesh',k]=T(np.where(np.isfinite(z)&(z>0),z,np.inf),torch.float64)
        print('CAST',n,k,round(float((Y-data['mesh',k]).abs().clamp_max(200).mean()),4),flush=True)
    refs={k:data[k,'std'] for k in ('median','expected','mesh')}
    rows=post(n,data,Y,P,refs);table(d/'pair.csv',rows)
    if ('mesh','fix25') in data:
        alt={k:data[k,'fix25'] for k in ('median','expected','mesh')}
        table(d/'fixed.csv',post(n,data,Y,P,alt));files['fixed.csv']=io.sha(d/'fixed.csv')
    io.npz_atomic(d/'hits.npz',**{k+'_'+v:z.cpu().numpy() for (k,v),z in data.items()})
    for f in ['pair.csv','rgb.csv','hits.npz','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,reference=meta,source=io.sha(par),mesh=io.sha(freeze),
         code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(rgb),len(rows),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS)
    a.add_argument('--mode',choices=['build','seal','eval'],required=True)
    a.add_argument('--out',default='31C1Mesh');a.add_argument('--src',default='31C1')
    b=a.parse_args()
    if b.mode=='seal':seal(b.out)
    else:
        for n in b.scan:(export if b.mode=='build' else run)(n,b.out,b.src)


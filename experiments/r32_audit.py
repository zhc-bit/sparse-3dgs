"""32C0+ post-lock evaluation. Recreate all four held-out images identically across DTU splits.
Measured depth is only allowed here. The diagnostic fitted scales never pass back to the builder.
"""
from .r32_fit import *
from .r32_restore import referee
from .r32_formal import historical,dataset
from .r4_heldout_rgb import SIDES,SIDE_HASH,metrics,calibrated_camera,PIN,raster_self_check,model_config
from .r6_weak_fast import domain
from .r6_dtu_nvrtc import Engine
from .r7_score import rays
from .r10_strata import classify as oldgroups
from .r23_evaluate import score_render
from .r18_matcheval import summaries
from .r32_sources import _calibration,_read
from e1.prepare import _resize,_roi
from scipy.io import loadmat
from scipy.spatial import cKDTree
import open3d as o3d
from types import SimpleNamespace
import subprocess,sys
def classify(n,xyz):
    checks={}
    count={key:np.zeros(len(xyz),np.int8) for key in
             'inside inhidden invisible valid full hidden visible outside rescued front clean robust'.split()}
    with np.load(io.verified(openroot(n)/f'scan{n}/cameras.npz',HASHES[n][0])) as cam:
        for c in SOURCES:
            z,h=referee(n,c);checks[c]=h
            K,E,_,_=_calibration(dict(camera_id=int(c),size=[1600,1200]),cam)
            P=(xyz*1000.)@E[:3,:3].T+E[:3,3];q=P@K.T
            u=q[:,:2]/np.maximum(q[:,2:],1.e-7);x,y=np.rint(u).astype('i8').T
            full=(P[:,2]>0)&(x>=0)&(x<1600)&(y>=0)&(y<1200)
            inside=full&(x>=200)&(x<1400)
            x=x.clip(0,1599);y=y.clip(0,1199)
            t=z[y,x];ok=full&np.isfinite(t)&(t>0)
            vis=ok&(np.abs(t-P[:,2])<=5)
            occ=ok&(P[:,2]>t+5)
            i,j=np.floor(u).astype('i8').T
            good=full&(i>=0)&(j>=0)&(i<1599)&(j<1199)
            i=i.clip(0,1598);j=j.clip(0,1198)
            four=np.stack([z[j+u0,i+v0] for u0 in [0,1] for v0 in [0,1]])
            strong=good&np.all((four>0)&np.isfinite(four),axis=0)
            for k,b in dict(inside=inside,invisible=inside&vis,inhidden=inside&occ,valid=ok,full=full,hidden=occ,visible=vis,
                  outside=full&~inside,rescued=vis&~inside,front=ok&(P[:,2]<t-5),
                  clean=strong&np.all(np.abs(four-P[:,2])<=5,axis=0),
                  robust=strong&np.all(P[:,2]>four+5,axis=0)).items():count[k]+=b
    a=count;inside=a['inside'];full=a['full'];vis=a['invisible']>0;new=a['rescued']>0
    old=(inside>0)&(a['inhidden']==inside)
    hide=(full>0)&(a['hidden']==full)
    # A partition by native input-depth visibility + explicitly overlapping diagnostic subsets.
    u={'crop_visible':vis,'new_visible':~vis&new,'full_out':full==0,
       'full_occ':hide,'uncertain':(full>0)&~vis&~new&~hide}
    assert np.all(np.stack(list(u.values())).sum(0)==1)
    u.update(all=np.ones(len(xyz),bool),old_occ=old,old_occ_seen=old&new,old_occ_occ=old&hide,
       occ_all3=(a['hidden']==3),robust_all3=(a['robust']==3),true_rim=(~vis&new&(a['clean']>0)),
       crop_out=inside==0,before=(a['front']>0),full_missing=(a['valid']<full))
    u['single']=a['visible']==1;u['multi']=a['visible']>=2
    return u,{str(k):v for k,v in checks.items()}
def images(n):
    records={};gt=[];ray=[];proof={};uv=np.indices((256,256))[::-1].reshape(2,-1).T
    ix=np.floor((np.arange(256)+.5)*1200/256.).astype(int)
    cam=io.verified(scoped(openroot(n)/f'scan{n}/cameras.npz'),HASHES[n][0])
    with np.load(cam) as cams:
        for i,v in enumerate(SIDES):
            if n in DEV:
                f=folder('R2')/f'heldout/side_inputs/scan{n}/{v:06d}.png';h=SIDE_HASH[n][i]
            else:
                f=home()/f'audit/scan{n}/{v:06d}.png'
                u=io.read(f.with_suffix('.json'));h=u['sha256'];assert u['view']==v and u['scan']==n
            im=_read(io.verified(scoped(f),h),3);assert im.shape==(1200,1600,3)
            sp=dict(camera_id=v,size=[1600,1200])
            k,e,p,_=_calibration(sp,cams);e[:3,3]*=.001
            roi,m=_roi(sp,im.shape);assert roi==[200,0,1200]
            r=dict(K=m@k,w2c=e,rgb=_resize(im,roi));records[v]=r
            raw,h1=referee(n,v);z=raw[np.ix_(ix,ix+200)].astype(float);gt.append(z.ravel())
            ray.append(io.raw_rays(r,uv))
            proof[str(v)]=dict(rgb=h,depth=h1)
    y=np.concatenate(gt);keep=y>0
    return records,keep,np.vstack(ray)[keep],y[keep],proof
def cohort(n,d):
    records,keep,r,y,proof=images(n)
    sides=[(v,calibration(c['K'],c['w2c'],256,256),c['rgb'].astype(float)/255.) for v,c in records.items()]
    xyz=r[:,:3]+r[:,3:]*y[:,None]*.001
    groups,h=classify(n,xyz)
    x=r[:,:3].astype(float)*1000+r[:,3:].astype(float)*y[:,None]
    b=dataset(n)
    fs=[scoped(b/k) for k in (f'ObsMask/ObsMask{n}_10.mat',f'ObsMask/Plane{n}.mat',f'Points/stl/stl{n:03d}_total.ply')]
    obs=loadmat(fs[0]);plane=loadmat(fs[1])['P'].reshape(4)
    cloud=np.asarray(o3d.io.read_point_cloud(str(fs[2])).points).copy()
    D=Engine('cuda',d).fit(cloud).kneighbors(x,1,True)[0][:,0]
    assert abs(cKDTree(cloud).query(x[::151])[0]-D[::151]).max()<1.e-7
    obj=np.logical_and(*domain(x,obs,plane))&(D<=5)
    parts=dict(all=groups['all'],object=obj,hidden=obj&groups['robust_all3'],visible=groups['multi']|groups['single'],
               single=groups['single'],multi=groups['multi'],occluded=groups['robust_all3'],object_single=obj&groups['single'])
    if n in DEV:
        R,Y,weak,U,_=rays(n)
        for a,z in zip([r,y,keep],[R,Y,U]):np.testing.assert_array_equal(a,z)
        ref,_=oldgroups(n,xyz)
        for key in ref:np.testing.assert_array_equal(ref[key],groups[key])
        parts['weak']=weak
    proof.update(source=h,geometry={p.name:io.sha(p) for p in fs},counts={k:int(v.sum()) for k,v in parts.items()})
    return r,T(y,torch.float64),{k:T(v,torch.bool) for k,v in parts.items()},sides,keep,records,proof
def mesh32(m,R):
    mesh,S=io.mesh_scene(io.verified(scoped(m['path']),m['sha']),2)
    a=io.cast(S,R,2)[0].astype(float)*1000.
    return T(np.where(np.isfinite(a)&(a>0),a,np.inf),torch.float64)
def matcha(n,d,records,keep):
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel,render as splat
    info=historical(n);p=Path(info['path']).parents[2]/'models'/info['name']
    cfg=model_config(io.verified(p/'cfg_args',info['config']));assert cfg.sh_degree==3 and not cfg.white_background
    raster_self_check(torch);pc=GaussianModel(cfg.sh_degree)
    pc.load_ply(str(io.verified(p/'point_cloud/iteration_7000/point_cloud.ply',info['ckpt'])))
    bg=T([0.,0.,0.]);pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.,debug=False)
    rows=[];rgb=[];alpha=[];med=[];ex=[]
    for v,r in records.items():
        cam=calibrated_camera(r,torch,256,256)
        pipe.depth_ratio=1.;q=splat(cam,pc,pipe,bg)
        pipe.depth_ratio=0.;t=splat(cam,pc,pipe,bg)
        a=arr(q['rend_alpha'][0]);x=arr(q['render'].permute(1,2,0)).clip(0,1)
        np.testing.assert_allclose(arr(t['rend_alpha'][0]),a,atol=1.e-6)
        rgb.append(np.rint(255*x).astype('u1'));alpha.append(a)
        med.append(arr(q['surf_depth'][0])*1000);ex.append(arr(t['surf_depth'][0])*1000)
        rows.append(dict(scan=n,arm='matcha',view=int(v),alpha=float(a.mean()),valid=int((a>=.5).sum()),
                         **metrics(r['rgb'].astype(float)/255.,x)))
    io.npz_atomic(d/'matcha.npz',rgb=np.stack(rgb),alpha=np.stack(alpha),median=np.stack(med),expected=np.stack(ex))
    def valid(z):
        w=np.stack(z)
        return T(np.where((np.stack(alpha)>=.5)&(w>0)&np.isfinite(w),w,np.inf).ravel()[keep],torch.float64)
    return rows,valid(med),valid(ex),info
def attribution(n,k,w,b):
    out=[];p=uvgrid(*b['z'].shape[-2:]);truth=[];pred=[];cams=[];fields=[]
    for j,v in enumerate(SOURCES):
        y,_=referee(n,v);K,E=camera(n,[v]);a=p@torch.linalg.inv(T(w['K'][j])).T@T(K[0]).T
        uv=a[...,:2].round().long();u,x=uv.unbind(-1)
        good=(u>=0)&(x>=0)&(u<1600)&(x<1200)
        t=T(y)[x.clamp(0,1199),u.clamp(0,1599)];g=good&(t>.01)
        truth.append(t[g]);pred.append(T(b['z'][j])[g]*1.e3);cams.append(torch.full_like(truth[-1],v))
    Y,Z,C=map(torch.cat,[truth,pred,cams])
    ratio=(Y/Z).log();common=ratio.median().exp();sep=torch.empty_like(Z)
    for v in SOURCES:sep[C==v]=ratio[C==v].median().exp()
    for v in (0,)+SOURCES:
        where=(C==v) if v else C>0
        row=dict(scan=n,arm=k,view=v,m=int(where.sum()),common=float(common),camera=float(sep[where].median()))
        for name,z in [('actual',Z),('fit_one',Z*common),('fit_each',Z*sep)]:
            e=abs(z-Y)[where];row[name]=float(e.median());row[name+'_L20']=float(e.clamp_max(20).mean())
            row[name+'_L200']=float(e.clamp_max(200).mean());row[name+'_a5']=float((e<=5).float().mean())
        out.append(row)
    return out

def details(n,k,kind,z,y,parts,old):
    rs=summaries(n,k,z,y,old,parts);e=abs(z-y);pr=abs(old-y);change=pr.clamp_max(200)-e.clamp_max(200)
    ok=z.isfinite();was=old.isfinite()
    def total(x,sel):return float((x*sel).sum())
    for r in rs:
        mask=parts[r['part']];both=mask&ok&was;new=mask&ok&(~was);count=r['m']
        r.update(kind=kind,miss=int((mask&~ok).sum()),within=int((mask&(e<=5)).sum()),net5=r['save5']-r['hurt5'],
          L20=float(e[mask].clamp_max(20).mean()) if count else None,L5=float(e[mask].clamp_max(5).mean()) if count else None,
          gt20=int((mask&(e>20)).sum()),common=int(both.sum()),new5=int((new&(e<=5)).sum()),new20=int((new&(e<=20)).sum()),
          newgain=total(change,new)/count if count else None,commongain=total(change,both)/count if count else None,
          lostgain=total(change,mask&was&~ok)/count if count else None,
          q50=float(e[mask&ok].median()) if (mask&ok).any() else None)
        if count:
            assert abs((r['newgain']+r['commongain']+r['lostgain'])*count-r['gain']*len(y))<1.e-4
    return rs
@torch.no_grad()
def run_eval(n,stage,src,lock,keys,base,native):
    precise();torch.manual_seed(601);t=time.monotonic()
    assert receipt(n,src)[2]==lock[str(n)]
    d=out(n,stage);files={};rows=[];rgb=[];scales=[];maps={};marks={};refs={}
    R,Y,parts,sides,keep,records,proof=cohort(n,d)
    print('EVAL',n,proof['counts'],flush=True)
    if not keys:keys=list(receipt(n,src)[1]['states'])
    assert base in keys and len(keys)==len(set(keys)) and 'matcha' not in keys
    order=[base]+(['matcha'] if native else [])+[v for v in keys if v!=base]
    for k in order:
        if k=='matcha':
            a,z,e,m=matcha(n,d,records,keep);marks[k]=m
        else:
            w,b,G=payload(n,src,k);m=receipt(n,src)[1]['states'][k]['mesh']
            a,z,e=score_render(n,k,G,sides,keep,d)
            scales.extend(attribution(n,k,w,b));del G
        files[k+'.npz']=io.sha(d/(k+'.npz'));rgb.extend(a)
        data=dict(median=z,expected=e,mesh=mesh32(m,R))
        if k==base:refs=data
        for kind,x in data.items():
            maps[kind+'_'+k]=arr(x)
            rows.extend(details(n,k,kind,x,Y,parts,refs[kind]))
        table(d/'pair.csv',rows);table(d/'rgb.csv',rgb);table(d/'scale.csv',scales)
        print('REAL',n,k,*[round(float(abs(x-Y).clamp_max(200).mean()),5) for x in data.values()],
            round(np.mean([u['psnr_db'] for u in a]),5),round(time.monotonic()-t,2),flush=True)
    archive(d,files,'hits',**maps)
    if (d/'knn-cost.json').is_file():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,stage,d,files,__file__,inputs=src,lock=lock,base=base,arms=order,proof=proof,history=marks,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(order),len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+');p.add_argument('--base',default='raw');p.add_argument('--native',action='store_true')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:run_eval(n,a.out,a.src,lock,a.arms,a.base,a.native)

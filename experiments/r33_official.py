"""Rescore independently regenerated, paired MAtCha controls with full SH and original meshes.
Separately export the same depth-grid as all other methods. No image label enters training.
"""
from .r33_eval import *
from .r33_scale import lattice,same_rays
from .r32_audit import calibrated_camera,model_config,PIN,raster_self_check
from .r32_equal import resample
from . import r32_native,matcha_stage as official
from types import SimpleNamespace
from unittest.mock import patch
import json,subprocess,sys
def identification(n,tag):
    root=base=scoped(home()/'33M'/f'scan{n}');front=root/'native'
    align=io.read(scoped(front/'round2-align.json'))
    assert align['fingerprint']['official']==official.OFFICIAL_SHA
    charts=io.sha(scoped(front/'charts_data.npz'));cameras=io.sha(scoped(front/'cameras.json'))
    assert charts==align['artifacts']['charts_data.npz']

    pairs={};file='point_cloud/iteration_7000/point_cloud.ply';info={}
    for path,k in [(root,'native'),(base,'shared_native')]:
        model=path/'models'/k;mesh=path/'final_meshes'/k
        rec=io.read(scoped(model/'round2-refine.json'));fp=rec['fingerprint']
        assert fp['charts']==charts and fp['cameras']==cameras
        assert fp['initial_count']==(100000 if k=='shared_native' else None)
        assert fp['official']==official.OFFICIAL_SHA and fp['adapter']==io.sha(Path(official.__file__))
        chk=io.verified(scoped(model/file),rec['artifacts'][file])
        cmd=next(x['argv'] for x in map(json.loads,(model/'round2-refine.jsonl').read_text().splitlines()) if 'argv' in x)
        assert cmd[1].endswith('train_with_charts.py') and cmd[cmd.index('--iterations')+1]=='7000'
        assert '--use_mip_filter' in cmd
        meta=io.read(scoped(mesh/'round2-mesh.json'));fn='tetra_mesh_binary_search_7.ply'
        src=io.verified(scoped(mesh/fn),meta['artifacts'][fn])
        assert meta['fingerprint']['cloud']==rec['artifacts'][file]
        assert meta['fingerprint']['official']==official.OFFICIAL_SHA
        config=scoped(model/'cfg_args')
        data=dict(path=str(src),sha=meta['artifacts'][fn],ckpt=rec['artifacts'][file],config=io.sha(config),name=k,steps=7000)
        with chk.open('rb') as f:
            number=int(next(l for l in f if l.startswith(b'element vertex ')).split()[-1])
        info[k]=dict(**data,count=number,command=cmd,charts=charts,cameras=cameras,initial=fp['initial_count'],
               recipe=io.sha(model/'round2-refine.json'),mesh_recipe=io.sha(mesh/'round2-mesh.json'))
        pairs[k]=data
    assert set(info)=={'native','shared_native'}
    assert info['native']['command'][6:]==info['shared_native']['command'][6:]
    return root,info


def photometric(k,e,h,b,pc,s):
    from gaussian_renderer import render as splat
    same_rays(k,h,b,s)
    cam=calibrated_camera(dict(K=lattice(k,s),w2c=e),torch,b*s,h*s)
    pipe=SimpleNamespace(compute_cov3D_python=False,convert_SHs_python=False,depth_ratio=1.,debug=False)
    bg=T([0.,0.,0.])
    torch.cuda.synchronize();tic=time.monotonic()
    r=splat(cam,pc,pipe,bg)
    torch.cuda.synchronize();dt=time.monotonic()-tic
    a=r['rend_alpha'][0];z=r['surf_depth'][0];c=r['render'].permute(1,2,0).clamp(0,1)
    z=torch.where((a>=.5)&(z>.01)&z.isfinite(),z,0.)
    pick=lambda x:x[s//2::s,s//2::s]
    return pick(z),pick(c),c.reshape(h,s,b,s,3).mean((1,3)),pick(a),dt
def origin33(n):
    if n in DEV:return identification(n,None)
    root=scoped(folder('R2')/'e2/e2'/f'scan{n}')
    info=receipt(n,'32FTwinT')[1]['models']
    assert set(info)=={'native','shared_native'}
    return root,info
@torch.no_grad()
def compare(n,outname):
    precise();torch.cuda.reset_peak_memory_stats()
    root,info=origin33(n)
    if (scene(n,outname)/'sealed.json').exists():
        assert receipt(n,outname)[1]['models']==info
        for name in ['sources','targets','scope']:sealed(n,outname,name+'.csv')
        return
    with patch.object(r32_native,'previous',lambda n:root):
        trip,checks=r32_native.matched(n,SOURCES)
    assert trip[3]==receipt(n,source(n)[0])[1]['native_sha']
    d=out(n,outname);files={};t=time.monotonic();cnt=[];bank={}
    table(d/'camera.csv',checks)
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    raster_self_check(torch)
    keys=['native','shared']
    w=get(n,source(n)[0],'full_std');_,h,b=w['z'].shape
    Y,_,H=reference32(n,w)
    R,y,part,sides,keep,records,proof=cohort(n,d)
    M=get(n,'32FTwinCheck' if n in DEV else '32FTwinTCheck','positions')
    masks={k:T(M[k],torch.bool) for k in ['all','object','common_object','opaque_object','common_single']}
    masks['hidden']=part['hidden']
    truth=T(np.stack([im for v,cam,im in sides]),torch.float64)
    rows=[];src_rows=[];costs=[];ptr=[]
    for k in keys:
        key='native' if k=='native' else 'shared_native'
        rec0=info[key];p=scoped(Path(rec0['path']).parents[2]/'models'/rec0['name'])
        io.verified(scoped(Path(rec0['path'])),rec0['sha'])
        cfg=model_config(io.verified(p/'cfg_args',rec0['config']))
        assert cfg.sh_degree==3 and not cfg.white_background
        pc=GaussianModel(cfg.sh_degree)
        pc.load_ply(str(io.verified(p/'point_cloud/iteration_7000/point_cloud.ply',rec0['ckpt'])))
        x=pc.get_xyz;assert len(x)==rec0['count']
        G=(x,pc.get_rotation,pc.get_scaling,x*0.+.5,pc.get_opacity)
        ref=dict(path=rec0['path'],sha=rec0['sha'])
        bank[k]=ref
        cams=[calibration(K,E,h,b) for K,E in zip(w['K'],w['E'])]
        normal,scope=resample(n,k,G,cams,'depth');cnt+=scope
        gridk='grid'+k[0].upper();mesh=gridk+'.ply'
        bank[gridk]=r7_mesh.write_mesh(d/mesh,grid(w,normal));files[mesh]=bank[gridk]['sha']
        archive(d,files,gridk,z=normal)
        print('FITTED',n,k,len(x),bank[gridk]['faces'],flush=True)
        for s in [1,3,5]:
            t0=time.monotonic();buf=[];rf=0.
            for i,(v,cam,im) in enumerate(sides):
                rec=records[v];z,col,area,alpha,dt=photometric(rec['K'],rec['w2c'],256,256,pc,s)
                rf+=dt
                buf.append(dict(z=arr(z),rgb=byte(col),area=byte(area),alpha=arr(alpha.half())))
            p={j:np.stack([o[j] for o in buf]) for j in buf[0]}
            archive(d,files,k+'_'+str(s),**p)
            pred=depths(T(p['z'].ravel()[keep]))
            for kind in ['rgb','area']:
                x=T(p[kind],torch.float64)/255.;mse=(x-truth).square().mean(-1)
                E=mse.flatten()[T(keep,torch.bool)]
                rgb=float(-10*torch.log10(mse.mean((1,2))).mean())
                for name,m in masks.items():
                    u=stats(n,k,name,m,y,pred,E)
                    rows.append(dict(**u,scale=s,channel=kind,full=rgb))
            srcdt=0.
            if s!=5:
                images=[]
                for i,(K,E) in enumerate(zip(w['K'],w['E'])):
                    z,col,area,alpha,dt=photometric(K,E,h,b,pc,s)
                    srcdt+=dt
                    if s==1:
                        np.testing.assert_allclose(arr(z),normal[i],rtol=1.e-5,atol=.00001)
                    images.append([z,col])
                archive(d,files,k+'_inputs_'+str(s),z=arr(torch.stack([x[0] for x in images])),
                        rgb=byte(torch.stack([x[1] for x in images])))
                z=depths(torch.stack([x[0] for x in images]))
                err=(torch.stack([x[1] for x in images])-T(w['rgb'])/255.).square().mean(-1)
                on=T(get(n,source(n)[1],'anchors')['keep'],torch.bool)
                for name,sel in dict(all=Y>0,on=(Y>0)&on,off=(Y>0)&~on).items():
                    src_rows.append(dict(**stats(n,k,name,sel,Y.double(),z,err),scale=s))
            costs.append(dict(scan=n,arm=k,scale=s,side_seconds=rf,input_seconds=srcdt,wall=time.monotonic()-t0))
            for f,v in [('targets',rows),('sources',src_rows),('time',costs)]:table(d/(f+'.csv'),v)
            obj=masks['common_object']
            print('SCALE',n,k,s,round(float(abs(pred-y).clamp_max(200).mean()),4),
                round(float(abs(pred[obj]-y[obj]).clamp_max(5).mean()),4),
                round(rf,4),round(time.monotonic()-t,2),flush=True)
    if (d/'knn-cost.json').exists():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    table(d/'scope.csv',cnt)
    finish(n,outname,d,files,__file__,arms=keys,models=info,bank=bank,proof=proof,truth=H,
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated(),photo=trip[3])
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:compare(n,a.out)
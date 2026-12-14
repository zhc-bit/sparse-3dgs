"""Worker loads only the pinned Sparse2DGS repository + separately compiled 11-channel op.
Hooks only mirror data for audit, restrict checkpoint loading, and disable the viewer.
"""
import argparse,sys,hashlib,json,time,csv,math
from pathlib import Path
import numpy as np
import torch

def sha(p):
    with Path(p).open('rb') as f:return hashlib.sha256(f.read()).hexdigest()
def cpu(x):return x.detach().cpu().contiguous().numpy()
@torch.no_grad()
def cross(pc,k,e,i):
    from diff_surfel_rasterization import GaussianRasterizationSettings,GaussianRasterizer
    T=lambda x:torch.as_tensor(x,dtype=torch.float32,device='cuda').contiguous()
    h,w=576,768
    p=np.zeros((4,4));p[0,:3]=2*k[0]/w;p[1,:3]=2*k[1]/h
    p[0,2]+=1/w-1;p[1,2]+=1/h-1;p[2,2]=100/99.99;p[2,3]=-1/99.99;p[3,2]=1.
    spec=GaussianRasterizationSettings(image_height=h,image_width=w,
        tanfovx=float(w/(2*k[0,0])),tanfovy=float(h/(2*k[1,1])),
        bg=T([0.]*11),scale_modifier=1.,viewmatrix=T(e.T),projmatrix=T((p@e).T),
        sh_degree=0,campos=T(-e[:3,3]@e[:3,:3]),prefiltered=False,debug=False)
    x=pc.get_xyz
    im,_,m=GaussianRasterizer(raster_settings=spec)(means3D=x,means2D=torch.zeros_like(x),
         colors_precomp=pc.pre_all.contiguous(),opacities=pc.get_opacity.contiguous(),
         scales=pc.get_scaling.contiguous(),rotations=pc.get_rotation.contiguous())
    z=torch.where((m[5]>.01)&(m[1]>=.5),m[5],0.)
    np.savez(f'replay{i}.npz',rgb=cpu(im[:3].permute(1,2,0)),alpha=cpu(m[1]),z=cpu(z))
def main():
    n,base,ck,ext=sys.argv[1:];base=Path(base).resolve()
    import train
    from diff_surfel_rasterization import _C
    assert Path(train.__file__).resolve()==base/'upstream/train.py'
    assert Path(_C.__file__).resolve().parent.parent==base/'cudaops' and sha(_C.__file__)==ext
    d=Path.cwd().resolve()
    assert d.parent.parent==base.parent and d.name=='scan'+n
    load=torch.load
    def only(name,*a,**kw):
        assert Path(name).resolve()==d/'model_clmvsnet.ckpt' and sha(name)==ck
        kw['weights_only']=True
        return load(name,*a,**kw)
    torch.load=only
    train.network_gui.try_connect=lambda *a:None
    train.network_gui.conn=None;train.TENSORBOARD_FOUND=False
    parser=argparse.ArgumentParser()
    lp=train.ModelParams(parser);op=train.OptimizationParams(parser);pp=train.PipelineParams(parser)
    a=parser.parse_args(['-s',str(d/'DTU_Sparse'/('scan'+n)),'-m',str(d/'model'),'-r','768',
        '--depth_ratio','1','--lambda_dist','1000'])
    assert a.iterations==7000 and not a.eval and not a.white_background
    train.safe_state(False)
    settings=dict(args=vars(a),torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
        train=sha(train.__file__),extension=ext,native=True,checkpoint=ck)
    Path('settings.json').write_text(json.dumps(settings,indent=2))
    print('PROTOCOL',settings,flush=True)
    with np.load('protocol.npz',allow_pickle=False) as f:K,E,names=f['K'],f['E'],list(f['names'])
    init=train.Scene.__init__;save=train.Scene.save;log=train.training_report
    tic=time.monotonic()
    def inspect(scene,*args,**kwargs):
        init(scene,*args,**kwargs)
        cams=scene.getTrainCameras();assert not scene.getTestCameras()
        assert [c.image_name for c in cams]==names
        data={}
        for k,field in [('K','K'),('E','w2c'),('z','depth'),('confidence','photometric_confidence'),
                        ('rgb','original_image'),('hypotheses','init_depth_hypotheses')]:
            data[k]=np.stack([cpu(getattr(c,field)).squeeze() for c in cams])
            assert np.isfinite(data[k]).all()
        data['rgb']=data['rgb'].transpose(0,2,3,1).copy()
        np.testing.assert_allclose(data['K'],K,atol=.0004,rtol=1.e-6)
        np.testing.assert_allclose(data['E'],E,atol=.000003,rtol=0.)
        assert data['z'].shape==(3,576,768)
        np.savez('prior.npz',**data)
        print('MVS',[(k,v.shape,float(v.min()),float(v.max())) for k,v in data.items()],flush=True)
    @torch.no_grad()
    def export(scene,it):
        pc=scene.gaussians
        x=dict(X=pc.get_xyz,S=pc.get_scaling,A=pc.get_opacity,Q=pc.get_rotation,C=pc.pre_all[:,:3])
        assert all(torch.isfinite(v).all() for v in x.values())
        np.savez('s2.npz',**{k:cpu(v) for k,v in x.items()})
        for i,(k,e) in enumerate(zip(K,E)):cross(pc,k,e,i)
        save(scene,it)
        print('SAVED',it,len(x['X']),flush=True)
    def report(*v,**kw):
        it=v[1]
        if it==1 or it%100==0:
            loss=float(v[3].detach());assert math.isfinite(loss)
            with open('progress.csv','a',newline='') as fp:
                w=csv.writer(fp)
                if it==1:w.writerow(('scan','step','L1','image_loss','points','seconds','peak'))
                w.writerow((n,it,float(v[2]),loss,len(v[7].gaussians.get_xyz),time.monotonic()-tic,
                    torch.cuda.max_memory_allocated()))
        return log(*v,**kw)
    # The vendor's opacity reset creates an extra parameter and leaves detached
    # optimizer keys. Snapshot only the active groups using the usual positional
    # PyTorch state indices. Never modify the optimizer or its live parameter list.
    capture=train.GaussianModel.capture
    def checkpoint(pc):
        from types import SimpleNamespace
        opt=pc.optimizer
        groups=[];mapping={};states={}
        for g in opt.param_groups:
            keys=[]
            for p in g['params']:
                assert id(p) not in mapping
                j=len(mapping);mapping[id(p)]=j;keys.append(j)
                if p in opt.state:states[j]=opt.state[p]
            groups.append(dict(g,params=keys))
        assert len(mapping)==6
        discarded=sum(id(p) not in mapping for p in opt.state)
        assert len(states)+discarded==len(opt.state)
        pack=dict(state=states,param_groups=groups)
        proxy=SimpleNamespace(**vars(pc))
        proxy.spatial_lr_scale=float(pc.spatial_lr_scale)
        proxy.optimizer=SimpleNamespace(state_dict=lambda:pack)
        bundle=capture(proxy)
        assert len(bundle)==12 and bundle[10] is pack
        print('NONMUTATING_SNAPSHOT',len(states),discarded,flush=True)
        return bundle
    train.GaussianModel.capture=checkpoint
    train.Scene.__init__=inspect;train.Scene.save=export;train.training_report=report
    train.training(lp.extract(a),op.extract(a),pp.extract(a),[7000],[7000],[1500,3500,5500],None)
    print('DONE',n,round(time.monotonic()-tic,2),flush=True)
if __name__=='__main__':main()
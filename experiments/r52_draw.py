"""R52 measured off-axis readout. Camera parameters only. No truth, adaptation or optimisation."""
import gc,time,sys,math,os
from types import SimpleNamespace
import numpy as np
import torch,cv2
import r52_grids as G
from r52_products import *
ROOT=PAPER/'fps'
SELF=sha(Path(__file__))
def cameras(n):
    from experiments import r32_sources as V
    if n in K.NEW:
        p=match(K.IN/f'scan{n}/cameras.npz',read(K.SRC/f'scan{n}.checks.json')['camera'])
    else:p=match(V.openroot(n)/f'scan{n}/cameras.npz',V.HASHES[n][0])
    seq=[]
    with np.load(p,allow_pickle=False) as a:
        for v in HELD:
            k,e,_,_=V._calibration(dict(camera_id=v,size=[1600,1200]),a);e[:3,3]*=.001
            seq.append((v,k,e))
    assert len(seq)==25 and not set(HELD).intersection(VIEWS)
    return seq,sha(p)
def start(mode):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    torch.set_num_threads(2);cv2.setNumThreads(1)
    assert torch.cuda.get_device_name().startswith('NVIDIA A100')
    if mode=='dp':return G.setup()
    from experiments import r42_clock as C
    repo=str(C.REPO/'2d-gaussian-splatting')
    if repo not in sys.path:sys.path.insert(0,repo)
    C.k.precise()
    return None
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
def reader(method,n,A=None,r=1):
    if method=='DPGS':
        assert r==1
        m=G.rig(n)[1];_,pc,_,q,_=dp(n);assert q['nonfinite']==0
        g=A.load_model(pc,q['count'])
        return (lambda v,k,e:dpframe(A,g,v,k,e,m,1200,1600)),q['model'],(A,g,m)
    if method in ('K5','K5Center'):
        from experiments import r46_rowengine as M
        a,d=kpath(method,n,r)
        obj=M.fetched(d,a['model'])
        return (lambda v,k,e:M.rays(obj,k,e,1200,1600)),a['model'],obj
    assert r==1
    from experiments import r42_serve as B0
    from gaussian_renderer import GaussianModel
    b,pc,mesh,q,arm=ma(method,n)
    u=q['result']
    g=GaussianModel(3);g.load_ply(str(pc))
    assert len(g.get_xyz)==u['points'] and g.active_sh_degree==3
    obj=(arm,g,u['model'],u['points'])
    return (lambda v,k,e:B0.image(obj,k,e,ids=False)),u['model'],obj
def now():
    torch.cuda.synchronize()
    return time.perf_counter()
def check(x):
    assert {a:tuple(x[a].shape) for a in ('rgb','z','alpha')}==dict(rgb=(1200,1600,3),z=(1200,1600),alpha=(1200,1600))
    assert all(torch.isfinite(x[a]).all() for a in ('rgb','z','alpha'))
@torch.no_grad()
def once(method,n,A):
    dest=ROOT/method/f'scan{n}';cams,pin=cameras(n)
    gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    renderer,h,obj=reader(method,n,A)
    req=dict(n=n,arm=method,source=h,script=SELF,cameras=pin,order=list(HELD),scope=L.verify(),gpu=torch.cuda.get_device_name(),resolution=[1600,1200],
             readout='calibrated including camera construction, RGB, alpha and depth, synchronize each frame. No truth, CPU copy, scoring, initialisation, warmup or disk I/O included. Author-specific depth definition and extra renderer products retained.')
    if (dest/'verified.json').is_file():R.verify(dest,req);return
    for view in cams[:2]:
        x=renderer(*view);check(x)
        if A:
            a,g,scale=obj
            y,_=a.render(g,*view,scale,1600,1200)
            assert all(torch.equal(y[k],x[k]) for k in ('z','rgb','alpha'))
            del y
        del x
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    rows=[];means=[]
    for rep in range(1,4):
        sec=0.
        for cam in cams:
            t=now();z=renderer(*cam);elapsed=now()-t
            assert elapsed>0
            sec+=elapsed
            rows.append(dict(arm=method,scan=n,rep=rep,camera=cam[0],time_s=elapsed))
            del z
        means.append(sec/len(cams))
    fps=1./float(np.mean(means))
    sample=dict(fps=fps,peak=int(torch.cuda.max_memory_allocated()),seconds=means)
    R.table(dest/'render.csv',rows)
    R.seal(dest,req,[dest/'render.csv'],**sample);R.verify(dest,req)
    print('FPS52',n,method,round(fps,3),sample['peak'],flush=True)
def run(mode):
    assert mode in ['main','dp']
    api=start(mode)
    for n in ALL:
        if mode=='main':
            for method in (('K5Center','K5') if ALL.index(n)%2 else ('K5','K5Center')):once(method,n,None)
            if n in L.COMPARE:
                for method in ('MAtCha','MAtChaDA3'):once(method,n,None)
        elif n in L.COMPARE:once('DPGS',n,api)
    print('FPS52_DONE',mode,flush=True)
if __name__=='__main__':run(sys.argv[1])

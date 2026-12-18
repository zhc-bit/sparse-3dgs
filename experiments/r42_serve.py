"""Read-only K/M renderers, native median contributor extraction and a common mesher.
The median contributor is one-based within a 16x16 tile, not a global Gaussian ID.
"""
from pathlib import Path
from unittest.mock import patch
import os,sys,subprocess,cv2,torch,numpy as np,argparse
from .r32_sources import io,folder,DEV,scoped,table
from .r32_motion import T,arr,precise
from . import r34_points as pts,r33_order as order,r33_official as ma,r7_mesh
from .r22_surfel import calibration,render
from .r32_equal import resample
from .r32_fit import grid
from . import r42_geo as geo

def src(n,key):
    assert n in DEV
    result=folder('W')/'results';b=result/'42B';f=f'scan{n}'
    if key=='K':return result/'42A/independent'/f/'K'
    if key in ('Native','Corrected'):return b/'main'/key/f/'K'
    if key=='Masked':return b/'mask2'/key/f/'K'
    if key in ('Fit696','Both696'):return b/'density'/key/f/'K'
    raise ValueError(key)

def load(n,key):
    assert n in DEV
    if key in ('M0','M1'):
        d=folder('C')/f'scan{n}/models'/key
        q=io.read(d/'r42-done.json')
        assert q['scan']==n and q['arm']==key and q['stage']=='refine'
        repo=folder('R2')/'src/MAtCha-official'
        assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==ma.PIN
        if str(repo/'2d-gaussian-splatting') not in sys.path:sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
        from gaussian_renderer import GaussianModel
        cfg=ma.model_config(d/'cfg_args')
        assert cfg.sh_degree==3 and not cfg.white_background
        pc=GaussianModel(3)
        item,=q['artifacts'].items()
        pc.load_ply(str(io.verified(d/item[0],item[1])))
        assert len(pc.get_xyz)==q['vertices'] and pc.active_sh_degree==3
        return key,pc,item[1],q['vertices']
    d=src(n,key);q=io.read(d/'complete.json')
    assert q['mode']=='K' and q['video']==0
    h=q['files']['field.npz'];assert q['field']['sha']==h
    a=pts.cuda(pts.read(io.verified(d/'field.npz',h)))
    assert len(a['xyz'])==q['field']['count']
    return key,a,h,len(a['xyz'])

def extract(buff,h,w,n,z,alpha):
    m,_,aux,_,_,bb,ib=buff
    tiles=((w+15)//16)*((h+15)//16);pixels=w*h
    img=dict(order.views_of(ib,[('acc',pixels*3,4,torch.float32),('n',pixels*2,4,torch.int32),('range',tiles*2,4,torch.int32)]))
    ids=dict(order.views_of(bb,[('list',m,4,torch.int32)]))['list']
    coords=img['range'].view(-1,2)
    offset=img['n'][pixels:].reshape(h,w)
    v,u=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    tile=(v//16)*((w+15)//16)+u//16
    hit=z>.01
    assert torch.equal(hit,(alpha>=.5)&(aux[5]>.01)) and torch.equal(aux[1],alpha)
    r=coords[tile[hit]]
    index=r[:,0]+offset[hit]-1
    assert (offset[hit]>0).all() and (index<r[:,1]).all() and (index>=0).all() and (index<m).all()
    q=torch.full((h,w),-1,dtype=torch.int32,device='cuda')
    q[hit]=ids[index.long()]
    assert ((q>=0)==hit).all() and (q<n).all()
    return q

def capture(fn,h,w,n):
    from diff_surfel_rasterization import _C
    real=_C.rasterize_gaussians;buffers=[]
    def observed(*a,**kw):
        out=real(*a,**kw);buffers.append(out);return out
    with patch.object(_C,'rasterize_gaussians',observed):r=fn()
    assert len(buffers)==1
    r['id']=extract(buffers[0],h,w,n,r['z'],r['alpha'])
    return r

@torch.no_grad()
def check_id():
    K=np.array([[63.,0,19],[0,57.,18],[0,0,1.]])
    h,w=36,44;cam=calibration(K,np.eye(4),h,w)
    x=T([[0,0,.9],[0,0,.7],[0,0,.8]])
    c=T(np.eye(3));s=T(np.full((3,2),.009));q=T([[1,0,0,0]]*3)
    result=[]
    for alpha,expected in [([.8,.20,.71],2),([.8,.6,.3],1),([.72,.20,.2],0),([.03,.02,.16],-1)]:
        def draw():
            r=render(cam,x,q,s,c,T(alpha)[:,None])
            return dict(z=torch.where((r['alpha']>=.5)&(r['depth']>.01),r['depth'],0.),alpha=r['alpha'])
        p=capture(draw,h,w,3)
        actual=int(p['id'][18,19]);assert actual==expected,(expected,actual)
        result.append(actual)
    print('ID42',result,flush=True);return result

@torch.no_grad()
def image(model,k,e,h=1200,w=1600,ids=True):
    key,obj,_,n=model
    def draw():
        if key in ('M0','M1'):
            z,c,_,a,dt=ma.photometric(k,e,h,w,obj,1)
            return dict(z=z,rgb=c,alpha=a)
        return pts.rays(obj,k,e,h,w)
    return capture(draw,h,w,n) if ids else draw()

@torch.no_grad()
def export_grid(n,key):
    assert n in DEV and key in ('M0','M1')
    d=folder('C')/f'scan{n}/common_grid'/key
    d.mkdir(exist_ok=True,parents=True)
    base=src(n,'K');q=io.read(base/'complete.json')
    with np.load(io.verified(base/'median.npz',q['files']['median.npz'])) as a:
        w={l:a[l] for l in ['K','E']}
    load_key,pc,h,c=load(n,key)
    if (d/'mesh.json').exists():
        v=io.read(d/'mesh.json');assert v['model']==h;io.verified(d/'surface.ply',v['sha']);return
    g=(pc.get_xyz,pc.get_rotation,pc.get_scaling,pc.get_xyz*0.+.5,pc.get_opacity)
    cameras=[calibration(k,e,504,672) for k,e in zip(w['K'],w['E'])]
    z,counts=resample(n,key,g,cameras,'depth')
    assert z.shape==(3,504,672)
    table(d/'counts.csv',counts)
    io.npz_atomic(d/'median.npz',z=z,**w)
    m=r7_mesh.write_mesh(d/'surface.ply',grid(w,z))
    io.put(d/'mesh.json',dict(**m,model=h,coordinates=q['files']['median.npz'],depth=io.sha(d/'median.npz'),
      code=io.sha(Path(__file__)),count=c))
    print('GRID42',n,key,c,m['vertices'],m['faces'],flush=True)

def extended(n,key):
    if key not in ('Fit696','Both696'):return branch0(n,key)
    d=src(n,key);q=io.read(d/'complete.json')
    assert q['name']==f'scan{n}' and q['field']['count']==3*696*522
    return io.verified(d/'surface.ply',q['mesh']['sha']),geo.root()/f'scan{n}'/key/'output'
branch0=geo.branch

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=DEV)
    p.add_argument('--grid',action='store_true')
    p.add_argument('--score',nargs='+')
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1);precise();check_id()
    for n in a.scan:
        if a.grid:
            for key in ('M0','M1'):export_grid(n,key)
        if a.score:
            zones=geo.Zones(n)
            with patch.object(geo,'branch',extended):
                for key in a.score:
                    assert key.replace('-','').isalnum()
                    geo.evaluate(n,key,zones)

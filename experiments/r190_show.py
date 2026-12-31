"""Render frozen native Pile face selections, with no mesh or score changes.
$MP -Bu "$R/r190_show.py" Caterpillar [--movie]
"""
import argparse, gc, hashlib, json, os, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import r189_video as V
import r189_fusion_probe as F

W,H=800,600
LABELS={'A':'Original Pile mesh','B':'Remove small components',
        'C':'B + weak support filter','D':'C + anchor protection'}
need=V.need
load=lambda p: json.loads(p.read_bytes())

class CudaHits(V.CudaRenderer):
    # The v3 shade launcher receives the unmodified raster buffer as argument 5.
    # Equal gray values can occur on background and foreground. Use depth hits.
    capture=False
    def launch(self,name,total,*args):
        if name=='shade' and self.capture:
            self.hit=(args[4] != 2**63-1).cpu().numpy()
        return super().launch(name,total,*args)

class RayHits:
    def __init__(self,ray):
        self.ray=ray
        self.parts=[]
    def cast_rays(self,*a,**kw):
        data=self.ray.cast_rays(*a,**kw)
        self.parts.append(np.isfinite(data['t_hit'].numpy()))
        return data

def frame(ren,meta,i):
    if isinstance(ren,CudaHits):
        ren.hit=None
        ren.capture=True
        img,frac=F.render(ren,meta,i,W,H,1)
        ren.capture=False
        mask=ren.hit
    else:
        old=ren.ray
        tap=RayHits(old)
        ren.ray=tap
        try:img,frac=F.render(ren,meta,i,W,H,1)
        finally:ren.ray=old
        mask=np.vstack(tap.parts)
    need(mask is not None and mask.shape==img.shape==(H,W) and
         abs(mask.mean()-frac)<1e-6 and np.all(img[~mask]==ren.a.bg),'raw silhouette mismatch')
    return img,mask

def measure(cv,mask,base):
    _,_,stats,_=cv.connectedComponentsWithStats(mask.astype('u1'),connectivity=8)
    sizes=stats[1:,cv.CC_STAT_AREA]
    small=sizes[sizes<=64]
    n=int(mask.sum());a=int(base.sum())
    lost=int((base&~mask).sum())
    need(a>0 and n==int(sizes.sum()) and n+lost==a,'unexpected coverage gain')
    return dict(hit_px=n,baseline_px=a,lost_px=lost,loss_pct=100*lost/a,
                islands64_px=int(small.sum()),islands64=len(small),
                hit_sha256=hashlib.sha256(np.packbits(mask).tobytes()).hexdigest())

def selection(out,frozen,key):
    n=frozen['n']
    if key=='A':return np.ones(n,bool)
    p=V.path(out,key+'.bits')
    digest,count=frozen['items'][key]
    need(V.sha(p)==digest and p.stat().st_size==(n+7)//8,'mask hash/length')
    m=np.unpackbits(np.fromfile(p,dtype='u1'))[:n].astype(bool)
    need(int(m.sum())==count,'mask count')
    return m

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scene',choices=V.SCENES)
    parser.add_argument('--movie',action='store_true')
    a=parser.parse_args()
    root=Path(os.environ['R'])
    need(root.resolve()==root==Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330'),'unexpected workdir')
    out=V.path(root,root/'r190'/a.scene)
    need(out.is_dir(),'missing masks directory')
    for k in ('TMPDIR','HOME','CUDA_CACHE_PATH','TORCH_HOME','MPLCONFIGDIR','XDG_CACHE_HOME','IMAGEIO_USERDIR'):
        os.environ[k]=str(out)
    os.environ['CUDA_CACHE_DISABLE']='1'
    import cv2 as cv, open3d as o
    cv.setNumThreads(1)
    base=V.path(root,root/'video189/v3'/a.scene/'preview.json')
    meta=load(base)
    src=meta['identity']['source']
    params=SimpleNamespace(**meta['identity']['params'])
    need(meta['identity']['scene']==a.scene and
         (params.width,params.height,params.fps,len(meta['world_to_camera']))==(1600,1200,30,300),'v3 identity')
    mesh=V.path(root,src['mesh'])
    lock=V.path(out,'frozen.json')
    frozen=load(lock)
    need(V.sha(mesh)==frozen['mesh']==src['mesh_sha256'] and
         frozen['n']==meta['source_triangles'],'mesh identity')
    pin=dict(scene=a.scene,mesh=frozen['mesh'],frozen=V.sha(lock),v3=V.sha(base),
             script=V.sha(Path(__file__)),renderer=V.sha(Path(V.__file__)),camera=V.sha(Path(F.__file__)),
             open3d=o.__version__,cv=cv.__version__)
    sheet=V.path(out,'compare.jpg')
    receipt=V.path(out,'display.json')
    video=V.path(out,'D.mp4')
    movie_info=V.path(out,'D-video.json')
    prior=load(receipt) if receipt.exists() else None
    if prior:
        need(prior['identity']==pin and V.sha(sheet)==prior['jpeg'],'previous run mismatch')
        for k in 'BCD':selection(out,frozen,k)
        if not a.movie or movie_info.exists():
            if a.movie:
                info=load(movie_info)
                need(info['display']==V.sha(receipt) and info['video']['sha256']==V.sha(video),'video mismatch')
            print('DISPLAY_REUSED',a.scene,str(sheet),flush=True)
            return
    raw=o.io.read_triangle_mesh(str(mesh))
    x,f,n,inside,_=F.display(raw,meta,{},True)
    del raw
    need(len(inside)==frozen['n'],'face count')
    model=CudaHits if meta['renderer']['renderer']=='cuda' else V.CpuRenderer
    ref={};rows={};strips=[]
    for key in ('D' if prior else LABELS):
        full=selection(out,frozen,key)
        keep=full[inside]
        need(keep.any(),'empty view mesh')
        ren=model(x,f[keep],n,params)
        if prior:break
        images=[];angles=[]
        for i in F.ANGLES:
            _,m=frame(ren,meta,i)
            if key=='A':ref[i]=m
            angles.append(dict(frame=i,**measure(cv,m,ref[i])))
            im,_=F.render(ren,meta,i,W,H,min(params.aa,2))
            images.append(im)
        losses=[q['loss_pct'] for q in angles]
        lost=sum(q['lost_px'] for q in angles)
        total=sum(q['baseline_px'] for q in angles)
        tiny=sum(q['islands64_px'] for q in angles)
        rows[key]=dict(label=LABELS[key],faces=int(full.sum()),shown=int(keep.sum()),angles=angles,
                       lost_px=lost,baseline_px=total,loss_pct=100*lost/total,mean_loss_pct=float(np.mean(losses)),
                       max_loss_pct=max(losses),islands64_px=tiny,islands64=sum(q['islands64'] for q in angles))
        print('R190_SHOW',a.scene,key,'visible_faces',int(keep.sum()),'islands64_px',tiny,
              'loss_pct',round(100*lost/total,5),'per_view',[round(v,5) for v in losses],flush=True)
        band=np.full((60,4*W),params.bg,'u1')
        cv.putText(band,key+'   /   '+LABELS[key],(22,42),cv.FONT_HERSHEY_DUPLEX,1,42,2,cv.LINE_AA)
        cv.putText(band,a.scene+'   /   Pile   /   20 input views',(4*W-646,41),cv.FONT_HERSHEY_SIMPLEX,.96,58,1,cv.LINE_AA)
        strips.extend((band,np.hstack(images)))
        if key!='D':
            del ren
            gc.collect()
    need(V.sha(lock)==pin['frozen'] and V.sha(mesh)==pin['mesh'],'source changed')
    if not prior:
        V.jpeg(sheet,np.vstack(strips))
        need(cv.imread(str(sheet),0).shape==(4*(60+H),4*W),'invalid contact sheet')
        V.dump(receipt,dict(identity=pin,jpeg=V.sha(sheet),rows=rows,frames=list(F.ANGLES),size=[W,H],
               renderer=ren.info,background=params.bg,
               note='Silhouette uses pre-shading hits at 800x600 AA1. Loss is A pixels no longer hit, divided by A hits. '
               'Total is pooled across 4 views. Islands use 8-connectivity and <=64 pixels, including border islands. '
               'Display cylinder only. Occluded geometry, detached real objects and artifacts cannot be distinguished by this proxy.'))
        print('DISPLAY_OK',a.scene,str(sheet),V.sha(receipt),flush=True)
    if a.movie:
        def frames():
            for i in range(300):
                im,frac=F.render(ren,meta,i,params.width,params.height,params.aa)
                if i%50==0:print('D_FRAME',i,frac,flush=True)
                yield im
        info=V.write_movie(video,frames(),params.width,params.height,params.fps,300)
        V.dump(movie_info,dict(display=V.sha(receipt),video=info,selection='D'))
        print('MOVIE_OK',a.scene,info,flush=True)

if __name__=='__main__':main()

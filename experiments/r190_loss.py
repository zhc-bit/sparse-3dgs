"""Post hoc attribution of the same 4 frozen silhouettes. No scoring or selection."""
from r190_show import *
import sys

def audit(s):
    root=Path(os.environ['R'])
    need(root==root.resolve()==Path('/UNICOMFS/sysu_xdliang_5/VRLab/final-31184330') and s in ('Caterpillar','Barn'),'identity')
    out=V.path(root,root/'r190'/s)
    for k in ('TMPDIR','HOME','CUDA_CACHE_PATH','TORCH_HOME','MPLCONFIGDIR','XDG_CACHE_HOME'):
        os.environ[k]=str(out)
    os.environ['CUDA_CACHE_DISABLE']='1'
    import cv2 as cv, open3d as o
    cv.setNumThreads(1)
    ref=load(out/'display.json')
    need(V.sha(out/'frozen.json')==ref['identity']['frozen'],'frozen')
    base=V.path(root,root/'video189/v3'/s/'preview.json')
    need(V.sha(base)==ref['identity']['v3'],'path')
    meta=load(base)
    src=V.path(root,meta['identity']['source']['mesh'])
    frozen=load(out/'frozen.json')
    need(V.sha(src)==frozen['mesh'],'mesh')
    x,f,n,inside,_=F.display(o.io.read_triangle_mesh(str(src)),meta,{},True)
    params=SimpleNamespace(**meta['identity']['params'])
    model=CudaHits if meta['renderer']['renderer']=='cuda' else V.CpuRenderer
    baselines={}; rows={}; sheets=[]
    for k in 'ABCD':
        keep=selection(out,frozen,k)[inside]
        ren=model(x,f[keep],n,params)
        imgs=[]; rows[k]=[]
        for i,idx in enumerate(F.ANGLES):
            im,m=frame(ren,meta,idx)
            if k=='A':
                _,lab,stats,_=cv.connectedComponentsWithStats(m.astype('u1'),connectivity=8)
                sz=stats[:,cv.CC_STAT_AREA]
                baselines[i]=(m,sz[lab]<=64,lab==(1+sz[1:].argmax()))
            a,small,large=baselines[i]
            q=measure(cv,m,a)
            need(q['hit_sha256']==ref['rows'][k]['angles'][i]['hit_sha256'],'raster changed')
            lost=a&~m
            other=lost&~small&~large
            counts=[int(y.sum()) for y in (lost&small,other,lost&large)]
            need(sum(counts)==q['lost_px'],'sum')
            rows[k].append(counts)
            tile=cv.cvtColor(im,cv.COLOR_GRAY2BGR)
            tile[lost&small]=(210,116,0)
            tile[other]=(0,164,233)
            tile[lost&large]=(50,52,210)
            imgs.append(tile)
        del ren
        gc.collect()
        band=np.full((56,4*W,3),245,'u1')
        cv.putText(band,k+'  /  '+LABELS[k]+'     '+s+'   |   20 views',(20,38),cv.FONT_HERSHEY_DUPLEX,.94,(35,35,35),2,cv.LINE_AA)
        for xx,clr,lab in [(1550,(210,116,0),'Small islands'),(2000,(0,164,233),'Other components'),(2540,(50,52,210),'Largest component')]:
            cv.rectangle(band,(xx,16),(xx+24,40),clr,-1)
            cv.putText(band,lab,(xx+40,38),cv.FONT_HERSHEY_DUPLEX,.92,(35,35,35),1,cv.LINE_AA)
        sheets.extend([band,np.hstack(imgs)])
        print('LOSS190',s,k,*np.array(rows[k]).sum(0).tolist(),flush=True)
    path=out/'loss.jpg'
    need(not path.exists() and not (out/'loss.json').exists(),'already saved')
    V.jpeg(path,np.vstack(sheets))
    V.dump(out/'loss.json',dict(rows=rows,frames=list(F.ANGLES),display=V.sha(out/'display.json'),
        code=V.sha(Path(__file__)),image=V.sha(path),columns=['small_le64','other','largest'],
        note='Lost A foreground pixels grouped by the original 2D silhouette, not semantic surface labels.'))

if __name__=='__main__':audit(sys.argv[1])

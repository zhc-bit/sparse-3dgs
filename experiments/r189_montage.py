"""Stream two R189 montages. No output frames or raw video are staged on disk.

PYTHONPATH="$R/r189lib:$PYTHONPATH" "$MP" -Bu "$R/r189_montage.py" --root "$R" compare
PYTHONPATH="$R/r189lib:$PYTHONPATH" "$MP" -Bu "$R/r189_montage.py" --root "$R" gallery
Default: both. Verify source seals and the common camera path before decoding.
No cropping, interpolation in time, per-scene gain or background replacement.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from contextlib import ExitStack
os.environ['OPENCV_FFMPEG_THREADS']='2'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import r189_video as V
import numpy as np
need,sha,path=V.need,V.sha,V.path
SIZE=(1920,1584)
SOURCE=(1600,1200)
W,H=920,690
FPS,COUNT=30,300
BOXES=((30,130),(970,130),(30,874),(970,874))
BG=234
PANELS=dict(
    compare=[(s,k) for s in ('Truck','Caterpillar') for k in ('v3','two')],
    gallery=[(s,'two') for s in ('Truck','Caterpillar','Barn','Ignatius')])
HEAD='Pile   /   Tanks and Temples'
DETAIL=dict(compare='20 input views   /   Matched camera paths',
            gallery='20 input views   /   Filtered for display')
STATUS=dict(v3='Original display',two='Depth support filter (display only)')

def read(root,p):
    return json.loads(path(root,p).read_bytes())

def record(root,scene,mode):
    base=path(root,root/'video189'/'v3'/scene)
    pre=path(root,base/'preview.json')
    pm=read(root,pre)
    need(pm['identity']['scene']==scene and len(pm['world_to_camera'])==COUNT,'bad path')
    params=pm['identity']['params']
    need([params[k] for k in ('width','height','fps','frames')]==[1600,1200,FPS,COUNT],'preview settings')
    if mode=='v3':
        meta=path(root,base/'complete.json')
        src=path(root,base/(scene+'.mp4'))
        s=read(root,meta)
        for k in ('identity','K','world_to_camera','display_face_ids_sha256','display_triangles','pivot','focal_px'):
            need(pm[k]==s[k],('path mismatch',scene,k))
        kept=pm['display_triangles']
    else:
        other=path(root,root/'video189'/'support1'/scene)
        meta=path(root,other/'two.json')
        src=path(root,other/'two.mp4')
        s=read(root,meta)
        need(s['base']==sha(pre),('different camera path',scene))
        stats=path(root,other/'stats.json')
        need(sha(stats)==s['statistics'],('stats source',scene))
        diag=read(root,stats)
        need(diag['source']==pm['identity']['source'] and diag['triangles']==pm['display_triangles'],'source identity')
        kept=diag['kept']['two']
        bits=path(root,other/'two.bits')
        if bits.is_file():
            need(sha(bits)==s['mask'],'display mask drift')
    info=s['video']
    need(sha(src)==info['sha256'] and info['size']==list(SOURCE) and info['fps']==FPS
        and info['frames']==info['decoded']==COUNT,('wrong movie',scene,mode))
    return dict(scene=scene,mode=mode,source=str(src),sha256=info['sha256'],seal=sha(meta),
                preview=sha(pre),mesh_sha256=pm['identity']['source']['mesh_sha256'],
                display_triangles=pm['display_triangles'],shown=kept,display_mask=s.get('mask'))

def typography(im,root=None):
    """Use an installed font, with no downloads or platform font lookup."""
    try:
        from PIL import Image, ImageDraw, ImageFont
        assets=[Path(p)/'matplotlib/mpl-data/fonts/ttf' for p in sys.path if p]
        if root is not None:
            assets=[q for q in assets if any(b in q.resolve().parents for b in V.ALLOWED)]
        folder=next(q for q in assets if (q/'DejaVuSans.ttf').is_file() and (q/'DejaVuSans-Bold.ttf').is_file())
        surface=Image.fromarray(im)
        pen=ImageDraw.Draw(surface)
        def label(txt,x,y,size,bold,color,align):
            name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
            font=ImageFont.truetype(str(folder/name),size)
            l,t,r,b=font.getbbox(txt) if hasattr(font,'getbbox') else (0,0,*font.getsize(txt))
            left=x if align=='left' else x-(r-l)
            top=y-(b-t)//2
            pen.text((left-l,top-t),txt,font=font,fill=color)
            return left,top,left+(r-l),top+b-t
        return label,lambda:np.array(surface),'DejaVu Sans'
    except (ImportError,StopIteration,OSError):
        import cv2 as cv
        def label(txt,x,y,size,bold,color,align):
            face=cv.FONT_HERSHEY_DUPLEX if bold else cv.FONT_HERSHEY_SIMPLEX
            thickness=2 if bold else 1
            scale=size/31.
            (w,h),base=cv.getTextSize(txt,face,scale,thickness)
            left=x if align=='left' else x-w
            top=y-h//2-2
            cv.putText(im,txt,(left,top+h),face,scale,color,thickness,cv.LINE_AA)
            return left,top,left+w,top+h+base
        return label,lambda:im,'OpenCV Hershey'

def canvas(kind,root):
    im=np.full(SIZE[::-1],BG,np.uint8)
    im[76:78,30:1890]=187
    label,done,font=typography(im,root)
    left=label(HEAD,30,38,36,True,44,'left')
    right=label(DETAIL[kind],1890,39,25,False,74,'right')
    need(left[2]+30<right[0] and min(left[1],right[1])>0 and max(left[3],right[3])<76,'header overlap')
    for (x,y),(scene,mode) in zip(BOXES,PANELS[kind]):
        a=label(scene,x,y-26,28,True,49,'left')
        need(a[1]>=y-51 and a[3]<=y-4,'scene bounds')
        if kind=='compare':
            b=label(STATUS[mode],x+W,y-26,23,False,74,'right')
            need(a[2]+30<b[0] and b[1]>=y-51 and b[3]<=y-4,'tag overlap')
    page=done()
    for x,y in BOXES:
        need(np.all(page[y:y+H,x:x+W]==BG),'label occludes frame')
    return page,font

def streams(root,sources,stack):
    import imageio_ffmpeg as ff
    readers=[]
    for item in sources:
        reader=ff.read_frames(str(path(root,item['source'])),pix_fmt='gray',bits_per_pixel=8,
                              input_params=['-threads','2'],output_params=['-threads','1'])
        stack.callback(reader.close)
        meta=next(reader)
        need(tuple(meta['size'])==SOURCE and abs(meta['fps']-FPS)<.001,'source decoder')
        readers.append(reader)
    return readers

def movie(root,out,kind):
    import cv2 as cv
    src=[record(root,s,k) for s,k in PANELS[kind]]
    template,font=canvas(kind,root)
    identity=dict(kind=kind,sources=src,editor=sha(Path(__file__)),renderer=sha(Path(V.__file__)),
                  panel_size=[W,H],positions=[list(b) for b in BOXES],font=font,heading=HEAD,detail=DETAIL[kind],
                  designation=STATUS if kind=='compare' else dict(two='Filtered for display'),
                  note='Original display uses the fixed viewing volume. Filtered panels apply the existing two-view depth support and largest spatial group display mask. Geometry and evaluation files are unchanged.')
    dest=path(root,out/(kind+'.mp4'))
    jpg=path(root,out/(kind+'.jpg'))
    report=path(root,out/(kind+'.json'))
    if report.exists():
        old=read(root,report)
        need(old['identity']==identity and old['video']['sha256']==sha(dest) and old['first_frame_jpg']==sha(jpg),'output drift')
        print('REUSED',dest,flush=True)
        return
    need(not dest.exists(),'existing movie without receipt; choose a fresh --output')
    print('VERIFIED INPUTS',kind,font,flush=True)
    with ExitStack() as stack:
        readers=streams(root,src,stack)
        def frames():
            for i in range(COUNT):
                frame=template.copy()
                for reader,(x,y) in zip(readers,BOXES):
                    b=next(reader,None)
                    need(b is not None and len(b)==SOURCE[0]*SOURCE[1],('source truncated',i))
                    im=np.frombuffer(b,np.uint8).reshape(SOURCE[::-1])
                    frame[y:y+H,x:x+W]=cv.resize(im,(W,H),interpolation=cv.INTER_AREA)
                if i==0:V.jpeg(jpg,frame)
                if i%50==0:print('MONTAGE',kind,i,COUNT,flush=True)
                yield frame
            need(all(next(reader,None) is None for reader in readers),'unexpected trailing frames')
        video=V.write_movie(dest,frames(),*SIZE,FPS,COUNT)
    need(video['decoded']==COUNT and video['codec']=='libx264','encoding')
    for r in src:
        need(sha(path(root,r['source']))==r['sha256'],'source changed')
    V.dump(report,dict(identity=identity,video=video,first_frame_jpg=sha(jpg)))
    print('COMPLETE',dest,video,flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('kind',nargs='?',choices=['compare','gallery','both'],default='both')
    p.add_argument('--root',default=os.environ.get('R'))
    p.add_argument('--output',default='video189/delivery')
    p.add_argument('--self-test',action='store_true')
    a=p.parse_args()
    if a.self_test:
        need(W*SOURCE[1]==H*SOURCE[0],'aspect')
        for k in PANELS:
            t,font=canvas(k,None)
            mask=np.zeros(t.shape,bool)
            for x,y in BOXES:
                mask[y:y+H,x:x+W]=True
            need(int(mask.sum())==4*W*H and t.min()<74 and t.shape==SIZE[::-1],'layout')
            print('PASS',k,font,t.shape)
        return
    need(a.root,'set R or --root')
    root=Path(a.root)
    need(root==root.resolve() and root.is_dir() and any(v in root.parents or v==root for v in V.ALLOWED),'unsafe root')
    out=path(root,a.output)
    out.mkdir(exist_ok=True,parents=True)
    for k in ('TMPDIR','HOME','IMAGEIO_USERDIR','MPLCONFIGDIR','XDG_CACHE_HOME'):
        os.environ[k]=str(out)
    import cv2 as cv
    cv.setNumThreads(2)
    for k in (PANELS if a.kind=='both' else [a.kind]):
        movie(root,out,k)

if __name__=='__main__':
    main()

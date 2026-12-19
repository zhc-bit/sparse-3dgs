"""Six-scene figures with camera- and pixel-identity checks. Raw RGB and 24-bit IDs stay unchanged.
This evaluation module opens no training data and runs on the CPU.
"""
from . import r46_transfer as G,r46_moveseal as S
from .r46_transfer import R,F,rec,SIX,PARENTS,cv2,np,Path,argparse
import csv,time
PINS={'Krebuild':'8831d4b4dda60fa4f081804cd49e8d701705ebc85d0993bc7419e4eb542ce3c1','Native':'beb2954dd7a6894da3037c57514cdb177408d44997e4fa5775d5be96eb7a2328'}
PANELS=[1,29,47]
KEYS=['K','M0','M1','Krebuild','Native','B-match','B-full']
GRID=['real','M0','M1','K','Krebuild','B-match','Native','B-full']
LABELS=['Photograph','MAtCha','MAtCha + DA3','K41','K matched','B matched','K full sensor','B full sensor']
# BGR code. Miss, insufficient opacity, within 5, early/late by 5..20, early/late by >20.
PAL=np.array([[19,15,13],[215,58,215],[183,107,163],[115,171,46],[46,180,251],[239,169,102],[69,75,236],[218,87,36]],np.uint8)
DIF=np.array([[21,19,18],[71,65,57],[106,225,82],[60,64,245],[114,103,93]],np.uint8)
LAY=np.array([[19,15,13],[85,78,71],[247,175,78],[80,201,253]],np.uint8)
BG=(28,25,22)
def image(f,digest):
    y=cv2.imread(str(rec.match(f,digest)),cv2.IMREAD_UNCHANGED)
    assert y is not None and y.shape[:2]==(1200,1600)
    return y
def put(p,data):
    with rec.produce(p) as stream:stream.write(data)
def savepng(p,y):
    ok,a=cv2.imencode('.png',y,[cv2.IMWRITE_PNG_COMPRESSION,4]);assert ok
    put(p,a.tobytes());assert np.array_equal(cv2.imread(str(p),cv2.IMREAD_UNCHANGED),y)
def savejpg(p,y,quality):
    ok,a=cv2.imencode('.jpg',y,[cv2.IMWRITE_JPEG_QUALITY,quality]);assert ok
    put(p,a.tobytes());assert cv2.imread(str(p)).shape==y.shape
def frame(d,h,v,new=False):
    q=rec.read(d/'verified.json',h)
    f=d/f'v{v:02d}';z=rec.read(f/'verified.json',q['files'][f'v{v:02d}/verified.json'])
    assert q['views']==25 and z['view']==v
    r=[x for x in z['metrics'] if x['part']=='fg'][0]
    rgb,ids,err=[image(f/k,z['files'][k]) for k in ('rgb.png','id.png','error.png')]
    assert rgb.dtype==ids.dtype==err.dtype==np.uint8 and err.ndim==2 and err.max()<=7
    i=ids[:,:,2].astype('i4')+256*ids[:,:,1].astype('i4')+65536*ids[:,:,0].astype('i4')-1
    m=err>0;assert m.sum()==r['n'] and ((err[m]>=3)==(i[m]>=0)).all()
    a=None
    if new:
        with np.load(rec.match(f/'evidence.npz',z['files']['evidence.npz']),allow_pickle=False) as u:
            assert np.array_equal(u['error'],err)
            a=np.rint(np.clip(u['alpha'],0.,1.)*65535.).astype('u2')
            assert a.shape==m.shape
    return dict(rgb=rgb,idx=i,error=err,alpha=a,metrics=r,digest=rec.sha(f/'verified.json'),path=str(f.relative_to(rec.ROOT)))
def text(img,s,x,y,sz=.56,c=(239,238,231),weight=1):
    cv2.putText(img,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,sz,c,weight,cv2.LINE_AA)
def mosaic(n,v,h,a,w=496):
    cols=4;rows=len(a)//cols;assert len(a)==cols*rows
    xpad=16;gap=12;ht=w*3//4;pitch=ht+52
    canvas=np.full((84+rows*pitch+24,2*xpad+cols*w+(cols-1)*gap,3),BG,np.uint8)
    text(canvas,f'DTU   /   SCAN {n:03d}     VIEW {v:02d}      {h}',xpad,32,.82,(239,243,242),2)
    text(canvas,'Sources 22, 25, 28     |     common 1600 x 1200 sensor     |     matched and full-sensor inputs kept separate',xpad,61,.55,(176,178,171))
    for j,(k,im,note) in enumerate(a):
        x=xpad+(j%cols)*(w+gap);y=86+(j//cols)*pitch
        assert im.shape==(1200,1600,3) and im.dtype==np.uint8
        canvas[y:y+ht,x:x+w]=cv2.resize(im,(w,ht),interpolation=cv2.INTER_AREA)
        text(canvas,k,x,y+ht+23,.54,(237,233,225),1)
        if note:text(canvas,note,x,y+ht+42,.44,(183,186,181))
    return canvas
def gray(a):
    return cv2.cvtColor(np.rint(a.astype(float)*(255./65535.)).astype(np.uint8),cv2.COLOR_GRAY2BGR)
def render(n,v,origin,panels,early,locks,stable,d):
    folders=origin/'panels'/f'v{v:02d}'
    data=panels['files'][str(v)];real=image(folders/'real'/'photo.png',data['real']['photo.png'])
    photos={'real':real};models={};masks={};checks=[];baseline=[];files=[]
    def save(label,y):
        p=d/(label+'.png');savepng(p,y);files.append(p)
    for key in KEYS[:5]:
        g=frame(origin/key,early['files'][key+'/verified.json'],v)
        g['alpha']=image(folders/key/'alpha16.png',data[key]['alpha16.png'])
        models[key]=g
    for arm,k in zip(PARENTS,KEYS[5:]):
        folder=rec.base(46)/'results'/'46A-views2'/arm/'move1'/f'scan{n}'
        q=rec.read(folder/'verified.json');assert q['request']['seal']==PINS[arm]
        b=frame(folder/'CapLive',q['files']['CapLive/verified.json'],v,True)
        models[k]=b;u=models[arm];ix=u['idx'];iy=b['idx'];s=stable[arm]
        assert ix.max()<len(s)==1016064 and iy.max()<len(s)+locks[arm]['branches']['CapLive']['count']
        isnew=iy>=len(s);m=u['error']>0;assert np.array_equal(m,b['error']>0)
        before=u['error']==3;after=b['error']==3;repair=~before&after;harm=before&~after
        blocked=(ix>=0)&s[np.maximum(ix,0)]
        layer=np.where(isnew,3,np.where(iy<0,0,np.where(s[iy.clip(0,len(s)-1)],2,1))).astype('u1')
        change=np.where(~m,0,np.where(repair,2,np.where(harm,3,np.where(ix!=iy,4,1)))).astype('u1')
        protect=np.where(~blocked,0,np.where(ix!=iy,3,np.where((u['rgb']!=b['rgb']).any(2),2,1))).astype('u1')
        assert int(harm.sum())==b['metrics']['H5']
        old20=(u['error']>=3)&(u['error']<=5);now20=(b['error']>=3)&(b['error']<=5)
        assert int((old20&~now20).sum())==b['metrics']['H20']
        save(k+'-layer',layer);save(k+'-change5',change);save(k+'-stable',protect);save(k+'-alpha16',b['alpha'])
        masks[k]=layer,change,protect
        checks.append(dict(scan=n,view=v,arm=arm,valid=int(m.sum()),first=int((isnew&m).sum()),
          within5=int((isnew&after).sum()),other=int((isnew&m&~after).sum()),repair=int(repair.sum()),harm=int(harm.sum()),
          newrepair=int((repair&isnew).sum()),newharm=int((harm&isnew).sum()),stable=int(blocked.sum()),
          idchange=int((blocked&(ix!=iy)).sum()),rgb8=int((blocked&(u['rgb']!=b['rgb']).any(2)).sum()),
          repaired20=int((~old20&now20).sum()),harmed20=int((old20&~now20).sum())))
    metrics=[]
    for k,b in models.items():
        photos[k]=b['rgb'];r=b['metrics']
        metrics.append(dict(scan=n,view=v,model=k,receipt=b['digest'],directory=b['path'],n=r['n'],psnr=r['psnr'],L200=r['L200'],ssim=r['ssim']))
    rgb=[];dep=[];alpha=[]
    for k,label in zip(GRID,LABELS):
        if k=='real':
            for a in [rgb,dep,alpha]:a.append((label,real,'Held out from reconstruction'))
        else:
            g=models[k];r=g['metrics']
            rgb.append((label,g['rgb'],f"FG {r['psnr']:.2f} dB    SSIM {r['ssim']:.4f}"))
            dep.append((label,PAL[g['error']],f"L200 {r['L200']:.3f} mm"))
            alpha.append((label,gray(g['alpha']),'0 transparent   /   1 opaque'))
    surf=[]
    for arm,k,label in zip(PARENTS,KEYS[5:],['Matched','Full sensor']):
        ids,ch,pr=masks[k]
        surf.extend([(label,photos[k],'Black background'),('Median identity',LAY[ids],'Blue stable   /   yellow added   /   gray other'),
         ('5 mm status',DIF[ch],'Green repaired   /   red damaged'),('Stable-ID reference',DIF[pr],'Red ID change   /   green RGB8-only change')])
    for name,title,tiles in [('rgb','RGB  -  black background',rgb),('depth','DEPTH  -  green within 5 mm, warm early, cool late, purple miss',dep),
      ('alpha','ACCUMULATED OPACITY',alpha),('identity','MEDIAN LAYER AND CHANGE  -  held-out rays',surf)]:
        y=mosaic(n,v,title,tiles);p=d/(name+'.jpg');savejpg(p,y,94);files.append(p)
        if name=='rgb':
            f=d/'preview.jpg';savejpg(f,cv2.resize(y,(1120,round(1120*y.shape[0]/y.shape[1])),interpolation=cv2.INTER_AREA),82);files.append(f)
    return files,metrics,checks
def run(n,t):
    st=time.monotonic()
    d=F.path(n,t,'46D-panels')
    origin=rec.base(42)/'results/42E/views'/f'scan{n}';early=rec.read(origin/'readback.json')
    panels=rec.read(origin/'panels.json',early['files']['panels.json'])
    assert panels['lock']==early['lock']==G.ROOT and early['exact']==50
    locks={};stable={}
    for arm in PARENTS:
        r=S.verify(arm,'move1',PINS[arm])['scenes'][str(n)];locks[arm]=r
        p=G.place(n,arm,'move1');q=rec.read(p/'verified.json',r['source'])
        with np.load(rec.match(p/'source.npz',q['files']['source.npz']),allow_pickle=False) as f:stable[arm]=f['stable2']
    req=dict(scan=n,tag=t,views=PANELS,parents=PINS,first=G.ROOT,panels=early['files']['panels.json'],
        **G.protocol(__file__,S.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);files=[d/'request.json'];stats=[];items=[]
    for v in PANELS:
        f,a,b=render(n,v,origin,panels,early,locks,stable,d/f'v{v:02d}')
        files+=f;stats+=a;items+=b
        print('FIGURE',n,v,b[0]['first'],b[1]['first'],flush=True)
    for k,v in [('metrics',stats),('changes',items)]:
        p=d/(k+'.csv');rec.table(p,v);files.append(p)
    rec.seal(d,req,files,seconds=time.monotonic()-st);rec.verify(d,req)
    print('FIGURE_CLOSED',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--scan',nargs='+',type=int,choices=SIX,required=True)
    a=p.parse_args();cv2.setNumThreads(1)
    for n in a.scan:run(n,a.tag)

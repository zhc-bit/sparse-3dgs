"""Scan 69 display comparison. Left is the original flat render.
Right is Phong with a fixed two-view override on original triangle visibility.
Uses the pinned shading comparison and the previously reviewed selection.
Run make and verify with --mode two --out "$J/out/snowreel-two-r1".
"""
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import ModuleType
import argparse
import hashlib
import os
import sys
import tempfile
import time

HERE = Path(__file__).absolute()
REEL = 'd7478c09fb04dfcecca372a3916be96ec20e1b57578a4c9f5724ec95ec350b21'
CLIP = 'scan69-p1-v100widecleana'
CHUNK = 30
STARTS = tuple(range(0,240,CHUNK))
RECT = {'single':[(360,120,1200,900)],'comparison':[(0,180,960,720),(960,180,960,720)]}


def load(key,pin,j=None):
    p = Path(os.environ[key]).absolute()
    if p.resolve()!=p or (j is not None and j not in p.parents):
        raise ValueError('unsafe module path '+key)
    code = p.read_bytes()
    if hashlib.sha256(code).hexdigest()!=pin:
        raise ValueError('wrong module digest '+key)
    m = ModuleType(p.stem)
    m.__file__ = str(p)
    sys.modules[p.stem] = m
    exec(compile(code,str(p),'exec'),vars(m))
    return m


R = load('REEL',REEL)
np,cv,C = R.np,R.cv2,R.C
safe,need,sha,sig,read,save = R.safe,R.need,R.sha,R.sig,R.read,R.save


@contextmanager
def lock(root,name):
    with safe(root,name+'.lock').open('a+b') as f:
        if os.name=='nt':
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        yield


def check_pins(j,pins):
    need(pins,'no renderer pins')
    for name,h in pins.items():
        need(not Path(name).is_absolute() and sha(safe(j,name))==h,('changed renderer input',name))


def inputs(j,scene,mode):
    root = safe(j,'out/video-v100/'+CLIP)
    need(Path(scene.root)==root,'same original shot required')
    src,_ = R.inputs(root,None)
    proof = read(safe(root,'deliver/verified.json'))
    camera = read(safe(root,'cameras/local.json'))
    old = read(safe(root,'manifest/v100.json'))
    cams = scene.frames
    need(src['scan']==69 and 'V100' in src['gpu'] and old['trial']=='p1'
         and old['clip']=='v100widecleana' and len(cams)==240 and
         sig(cams)==sig(camera['frames'])==src['pose_list']==proof['cameras'],'camera identity')
    pins = {Path(p).as_posix():h for p,h in scene.pins.items()}
    check_pins(j,pins)
    rows,thumbs,keys = [],[],{}
    need(len(proof['segment_records'])==4,'original segment receipts')
    for start,h in zip(range(0,240,60),proof['segment_records']):
        folder = safe(root,f'segments/{start:03d}')
        done = safe(folder,'complete.json')
        need(sha(done)==h,'original segment')
        meta = read(done)
        bank = safe(folder,'samples.npz')
        need(meta['request']['token']==proof['token'] and meta['request']['start']==start
             and meta['request']['camera']==list(map(sig,cams[start:start+60])) and
             sha(bank)==meta['samples'] and len(meta['frames'])==60,'original samples')
        with np.load(bank,allow_pickle=False) as f:
            x = f['mesh']
            need(x.shape==(60,24,32,3) and x.dtype==np.uint8,'original thumbnails')
            thumbs.extend(x)
        rows.extend(meta['frames'])
    need(sig(rows)==proof['frames'],'source frames')
    for i,row in enumerate(rows):
        need(row['frame']==i and row['camera']==sig(cams[i]),'original pose order')
        if i in C.KEYS:
            filename = f'mesh_{i:03d}.png'
            h = row['keyframes'][filename]
            need(sha(safe(root,'review/'+filename))==h,'original mesh keyframe')
            keys[filename] = h
    request = dict(schema='R173-69-two-v1',script=sha(HERE),renderer=os.environ['SNOW_SHA'],
                   reel=REEL,codec=R.CODEC,mode=mode,source=src,segments=proof['segment_records'],
                   pins=pins,keyframes=keys,chunk=CHUNK,size=list(R.HD),fps=30,rect=RECT,
                   versions=dict(av=R.av.__version__,pillow=R.PIL.__version__,cv=cv.__version__,numpy=np.__version__),
                   options=C.PARAMS,scope='Display-only two-view override and vertex normals on original faces.')
    return C.json.loads(C.canonical(request)),thumbs


def selection(r,s,j):
    cv,np=r.cv,r.np
    h,c=r.module(j,'HOUSE',r.HOUSE),r.module(j,'CLEAN',r.CLEAN)
    # Recover exact double coordinates from the previously verified scored PLY.
    inv=json.loads((s.root/'manifest/inventory.json').read_bytes())
    ply=r.safe(j,Path(inv['field'])/'surface.ply')
    assert r.sha(ply)==inv['files']['surface.ply']
    with ply.open('rb') as fp:
        for _ in range(32):
            if fp.readline().strip()==b'end_header':
                break
        x=np.fromfile(fp,dtype='<f8',count=s.x.size).reshape(s.x.shape)
    assert np.array_equal(x.astype('f4'),s.x)
    fg=json.loads((s.root/'manifest/build.json').read_bytes())['foreground']
    cfg=fg['vertices']['config']
    obs=json.loads((s.root/'review/projection.json').read_bytes())
    votes=np.zeros(len(x),'i4')
    margin=np.zeros(len(x))
    for n in r.VIEWS:
        img=j/f'data/small_overlap/scan69/images/{n:04d}.png'
        assert r.sha(img)==fg['sources'][str(n)]['sha256']
        q=cv.resize(cv.imread(str(img),-1)[:,:,3],(1600,1200))>=128
        assert h.digest(q)==fg['sources'][str(n)]['support']
        dist=cv.distanceTransform((~q).astype('u1'),cv.DIST_C,3)
        K,E=(np.array(obs[str(n)][k]) for k in ['K','E'])
        loc=x@E[:3,:3].T+E[:3,3]
        p=loc@K.T
        u,v=np.rint(p[:,:2]/np.maximum(p[:,2:],.001)).astype('i4').T
        ok=(u>=0)&(u<1600)&(v>=0)&(v<1200)&(loc[:,2]>.01)
        votes[ok]+=q[v[ok],u[ok]]
        margin[ok]=np.maximum(margin[ok],dist[v[ok],u[ok]])
    assert fg['recipe']['tolerance_px']==4 and cfg['minimum']==12
    policies={'original':(4,False,12),'pad8':(8,False,12),'pad12':(12,False,12),
              'two':(4,True,12),'two6':(4,True,6)}
    def change(tol,majority,dense):
        keep=(votes>0)&(margin<=tol)
        if majority:
            keep|=votes>=2
        mask=keep[s.f].all(1)
        ids=np.unique(s.f[mask])
        accepted,_=c.support(x[ids],cfg['cell_mm'],dense)
        keep[:]=False
        keep[ids[accepted]]=True
        faces=keep[s.f].all(1)
        tri=s.f[faces]
        a,b,cc=x[tri].transpose(1,0,2)
        n=np.cross(b-a,cc-a)
        v=np.zeros_like(x)
        for t in range(3):
            for k in range(3):
                v[:,k]+=np.bincount(tri[:,t],weights=n[:,k],minlength=len(x))
        v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-16)
        return r.NS(**dict(vars(s),normal=v.astype('f4'),stage=mask.astype('u1')+faces.astype('u1')))
    
    alt=change(*policies['two'])
    need(np.all(alt.stage[s.stage==2]==2),'missing original face')
    checkdir=safe(j,'out/snowrules-r1')
    evidence=safe(checkdir,'summary.json')
    expected=read(evidence)
    target=expected['records']['two']
    need(expected['script']=='0e50ed038fbe84c360870eb74713bc066970e661e6f3d41b1939e33436bf60e5' and expected['renderer']==os.environ['SNOW_SHA']
         and expected['pins']==s.pins and target['face_set']==h.digest(alt.stage==2)
         and target['added_faces']==int((alt.stage==2).sum()-(s.stage==2).sum()),'selection proof')
    prior=safe(j,'out/snowreel-phong-r1')
    m=read(safe(prior,'deliver/manifest.json'))
    rows=[]
    for start,pin in zip(STARTS,m['segments']):
        file=safe(prior,f'segments/{start:03d}/complete.json')
        need(sha(file)==pin,'original diagnostic segment')
        rows.extend(read(file)['frames'])
    need(len(rows)==240 and sig(rows)==m['frames'] and m['pose_list']==sig(s.frames),'same poses')
    alt.prior_rows=rows
    s.selected=alt
    return dict(rule='two',record=target,summary_sha=sha(evidence),previous_digest=m['frames'])

def labels(mode):
    name = 'Phong  /  Two-view support'
    result = {}
    for tag in RECT:
        image = R.Image.new('RGB',R.HD,'white')
        draw = R.ImageDraw.Draw(image)
        def title(x,y,text,size,bold=False):
            draw.text((x,y),text,font=R.ImageFont.load_default(size=size),anchor='ms',
                      fill=(48,48,50) if bold else (85,85,90),stroke_width=int(bold))
        if tag=='single':
            title(960,85,'DTU 69    /    '+name,56,True)
            title(960,1060,'Original mesh    /    Source silhouettes used for display only',25)
        else:
            title(960,74,'DTU 69    /    Mesh display',52,True)
            title(480,147,'Flat shading    /    CPU replay',38)
            title(1440,147,name,38)
            title(960,1000,'Same camera and original mesh    /    Shading and foreground selection vary',29)
        result[tag] = np.array(image)
    return result


def compare(scene,i,flat,ref,keys):
    thumb = C.sample(cv.cvtColor(flat,cv.COLOR_GRAY2RGB))
    mae = float(np.abs(thumb.astype('i2')-ref).mean())
    need(mae<1,('V100 thumbnail mismatch',i,mae))
    result = dict(thumb_mae=mae)
    if i in C.KEYS:
        name = f'mesh_{i:03d}.png'
        path = safe(Path(scene.root),'review/'+name)
        need(sha(path)==keys[name],'reference changed')
        image = R.bgr(path)
        need(image.shape==(1200,1600,3) and np.all(image==image[:,:,:1]),'grayscale keyframe')
        old = image[:,:,0]
        diff = np.abs(flat.astype('i2')-old)
        mismatch = float(((flat==255)!=(old==255)).mean())
        result.update(mae=float(diff.mean()),max=int(diff.max()),different=int((diff>0).sum()),
                      over2=int((diff>2).sum()),coverage_disagreement=mismatch)
        need(result['mae']<.04 and mismatch<.01,('V100 full keyframe mismatch',i,result))
        print('FLAT_REPLAY',i,result,flush=True)
    return result


def samples(x,tag):
    # Measure both panels independently, including the full labelled canvas.
    return np.stack([cv.resize(q,(64,36),interpolation=cv.INTER_AREA) for q in
                     [x]+[x[y:y+h,u:u+w] for u,y,w,h in RECT[tag]]])


def encode(module,scene,req,refs,stage,start,token):
    mode = req['mode']
    panels = labels(mode)
    expected = {k:[] for k in RECT}
    t0,rows = time.monotonic(),[]
    with ExitStack() as stack:
        writers = {k:C.Writer(stack,stage/(k+'.mp4'),R.HD) for k in RECT}
        for i in range(start,start+CHUNK):
            cam = sig(scene.frames[i])
            data = module.render(scene,i)
            flat,st = data['flat'],data['stats']
            prior=scene.selected.prior_rows[i]
            need(prior['flat']==R.digest(np.ascontiguousarray(flat)) and prior['camera']==cam,'previous flat')
            alt=module.render(scene.selected,i)
            new=alt['phong']
            need(alt['stats']['camera']==cam and (alt['z']<=data['z']).all(),'new camera or lost ray')
            st.update(candidate=alt['stats'],added=int(((alt['mask']==3)&(data['mask']!=3)).sum()))
            if i==0:
                ref=R.bgr(safe(scene.root.parent.parent,'snowrules-r1/two.png'))[:,:,0]
                need(np.array_equal(ref,new),'reviewed frame changed')
            need(st.get('camera',cam)==cam and st.get('frame',i)==i,'renderer pose')
            need(cam==sig(scene.frames[i]) and all(q.dtype==np.uint8 and q.shape==(1200,1600)
                 for q in (flat,new)) and not np.any((flat!=255)&(new==255)),('camera changed or lost visible sample',i))
            test = compare(scene,i,flat,refs[i],req['keyframes'])
            rows.append(dict(frame=i,camera=cam,flat=R.digest(np.ascontiguousarray(flat)),
                             candidate=R.digest(np.ascontiguousarray(new)),comparison=test,stats=st))
            for tag,planes in [('single',[new]),('comparison',[flat,new])]:
                x = panels[tag]
                for q,(u,v,w,h) in zip(planes,RECT[tag]):
                    x[v:v+h,u:u+w] = cv.resize(q,(w,h),interpolation=cv.INTER_AREA)[:,:,None]
                expected[tag].append(samples(x,tag))
                writers[tag].write(x)
            if i%5==0:
                print('RENDER',mode,i,round(time.monotonic()-t0,2),flush=True)
        for writer in writers.values():
            writer.flush()
    outputs = {}
    for tag in RECT:
        got = []
        proof = R.inspect(stage/(tag+'.mp4'),[CHUNK],size=R.HD,consume=lambda x:got.append(samples(x,tag)))
        err = np.abs(np.stack(expected[tag]).astype('i2')-np.stack(got)).mean((2,3,4)).max(0)
        need(float(err.max())<6,('encode mismatch',tag,err))
        outputs[tag] = dict(proof=proof,max_mae=err.tolist(),samples=R.digest(np.stack(expected[tag])))
    save(stage/'complete.json',dict(token=token,start=start,frames=rows,outputs=outputs))


def chunk(out,start,module,scene,req,refs,write):
    folder = safe(out,f'segments/{start:03d}')
    token = sig(req)
    if not folder.exists():
        need(write,'incomplete segment set')
        with tempfile.TemporaryDirectory(dir=out,prefix=f'.part{start}-') as tmp:
            stage = Path(tmp)/'ready'
            stage.mkdir()
            encode(module,scene,req,refs,stage,start,token)
            stage.rename(folder)
    m = read(safe(folder,'complete.json'))
    frames = m['frames']
    need(m['start']==start and m['token']==token and len(frames)==CHUNK and
         all(r['frame']==i and r['camera']==sig(scene.frames[i]) for i,r in enumerate(frames,start)),
         'changed segment request')
    for k in RECT:
        q = m['outputs'][k]
        need(sha(safe(folder,k+'.mp4'))==q['proof']['sha256'] and max(q['max_mae'])<6,'changed segment')
    print('CHECKED_SEGMENT',start,flush=True)
    return folder,m


def finish(dest,parts,req,write):
    records = [r for _,m in parts for r in m['frames']]
    keys = {str(r['frame']):r['comparison'] for r in records if 'mae' in r['comparison']}
    need(list(map(int,keys))==list(C.KEYS) and all(r['comparison']['thumb_mae']<1 for r in records)
         and all(q['mae']<.04 and q['coverage_disagreement']<.01 for q in keys.values()),'replay record')
    products = {}
    for tag in RECT:
        name = (req['mode'] if tag=='single' else tag)+'.mp4'
        path = safe(dest,name)
        if write:
            R.copy_blocks([(folder/(tag+'.mp4'),CHUNK) for folder,_ in parts],path,size=R.HD)
        proof = R.inspect(path,[CHUNK]*len(parts),size=R.HD)
        expected = [m['outputs'][tag]['proof']['blocks'][0] for _,m in parts]
        need(proof['blocks']==expected and proof['seconds']==8 and proof['frames']==240,'joined video changed')
        products[name] = proof
        print('ACCEPT',name,proof['bytes'],proof['sha256'],flush=True)
    manifest = dict(request=sig(req),scan=69,mode=req['mode'],pose_list=req['source']['pose_list'],
                    mesh=req['source']['mesh'],flat_keyframes=keys,frames=sig(records),
                    max_thumbnail_mae=max(r['comparison']['thumb_mae'] for r in records),
                    segments=[sha(p/'complete.json') for p,_ in parts],products=products)
    mp = safe(dest,'manifest.json')
    if write:
        save(mp,manifest)
    need(read(mp)==manifest,'delivery changed')
    return sha(mp)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument('phase',choices=('make','verify'))
    p.add_argument('--mode',choices=('two',),required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--part',type=int,choices=range(len(STARTS)))
    a = p.parse_args(argv)
    write = a.phase=='make'
    v,j,out = Path(os.environ['V']),Path(os.environ['J']),a.out.absolute()
    need(v.name=='VRLab' and j.parent==v and v.resolve()==v and j.resolve()==j and
         (v.drive.upper()=='D:' if os.name=='nt' else Path('/XYAIFS00/HOME') in v.parents) and
         out.parent==safe(j,'out') and out.resolve()==out and out.name.startswith('snowreel-'),'scope')
    need(write or a.part is None,'verify checks the full delivery')
    cv.setNumThreads(1)
    module = load('SNOW',os.environ['SNOW_SHA'],j)
    scene = module.load_scene(j)
    req,refs = inputs(j,scene,a.mode)
    req['selection']=selection(module,scene,j)
    request = safe(out,'request.json')
    dest = safe(out,'deliver')
    if write:
        out.mkdir(exist_ok=True)
        with lock(out,'request'):
            save(request,req)
            safe(out,'segments').mkdir(exist_ok=True)
    need(read(request)==req,'different run or mode')
    parts = []
    for start in (STARTS if a.part is None else (STARTS[a.part],)):
        with lock(out,f'chunk-{start}'):
            parts.append(chunk(out,start,module,scene,req,refs,write and not dest.exists()))
    need(sig(scene.frames)==req['source']['pose_list'] and read(request)==req,'source or pose drift')
    check_pins(j,req['pins'])
    if a.part is not None:
        return
    with lock(out,'delivery'):
        if write and not dest.exists():
            with tempfile.TemporaryDirectory(dir=out,prefix='.deliver-') as tmp:
                stage = Path(tmp)/'ready'
                stage.mkdir()
                pin = finish(stage,parts,req,True)
                stage.rename(dest)
        else:
            pin = finish(dest,parts,req,False)
    print(a.phase.upper(),a.mode,'MANIFEST',pin,flush=True)
    return pin


if __name__=='__main__':
    main()

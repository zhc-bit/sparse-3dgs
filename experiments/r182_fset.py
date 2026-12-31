"""Prepare GOF T&T inputs for the FatesGS ten-view driver, with no scan points or held-out images.

  python -Bu r182_fset.py "$R/gof/tnt/Barn/input.json" prepare
  python -Bu r182_fset.py "$R/gof/tnt/Barn/input.json" depth [--views 0 1 2]
  python -Bu r182_fset.py "$R/gof/tnt/Barn/input.json" verify
'depth' can run as soon as prepare emits RGB182_GOF. Use disjoint view lists on multiple GPUs.
"""
import argparse
import io
import json
from pathlib import Path
import time

import r182_fates as ad
import r181_marigold as mg
from r181_marigold import safe, need, write, encode, sha
from r182_frun import SCENES, OFFICIAL, digest

HERE = Path(__file__).absolute()
REV = '0c977df91a2cf3a456ee4e84036893a9fd9979aa'
GOF = 'ZehaoYu/gaussian-opacity-fields'
DIRECTORY = 'd90b678a4c608962a5487b52cc0a780469e65af6de91d209693d28d67bad7cee'


def read(root, inp):
    import numpy as np
    safe(root,inp)
    name = inp.parent.name
    need(name in SCENES and inp==root/'gof/tnt'/name/'input.json','GOF manifest')
    data = json.loads(inp.read_bytes())
    photos = data['photos']
    n = SCENES[name]
    need(data['scene']==name and data['convention']=='colmap' and data['extrinsic']=='world_to_camera'
         and data['calibration_source']==GOF+'@'+REV and len(photos)==10 and
         [p['name'] for p in photos]==[f'{k+1:06d}.jpg' for k in range(0,n,n//9)],'GOF ten frames')
    receipt = json.loads(safe(inp.parent,inp.parent/'source.json').read_bytes())
    need(receipt['central_sha256']==DIRECTORY and receipt['source']==
         '/datasets/'+GOF+'/resolve/'+REV+'/TNT_GOF.zip','different GOF archive')
    expected = dict(data['calibration_sha256'])
    expected.update({p['file']:p['sha256'] for p in photos})
    need(len(expected)==12 and {v['name']:v['sha256'] for v in receipt['records']}==
         {'TNT_GOF/TrainingSet/'+name+'/'+k:v for k,v in expected.items()},'GOF metadata digests')
    centers = []
    for p in photos:
        need(p['file']=='images/'+p['name'] and digest(safe(inp.parent,inp.parent/p['file']))==p['sha256'],
             'original photo')
        e = np.array(p['E'],dtype=float)
        need(e.shape==(4,4) and np.isfinite(e).all() and np.allclose(e[3],[0,0,0,1]) and
             np.linalg.det(e[:3,:3])>0 and np.allclose(e[:3,:3].T@e[:3,:3],np.eye(3),rtol=0,atol=1.e-7),
             'bad extrinsics')
        centers.append(-e[:3,:3].T@e[:3,3])
    c = np.stack(centers)
    radius = float(np.max(np.linalg.norm(c-np.mean(c,axis=0),axis=1)))
    need(radius>1.e-6 and np.isfinite(radius),'camera baseline')
    # Leave ordinary COLMAP units untouched. Only rescale extremes to keep
    # the fixed near/far (0.01,100) well outside the camera trajectory.
    scale = 1. if .5<=radius<=10 else radius
    out = safe(root,root/'fates182-gof'/name)
    return photos,out,dict(scale=scale,camera_radius=radius,
          rule='training_xyz=original_xyz/scale; scale=radius only if radius outside [0.5,10]')


def camera(p, scale):
    import cv2, numpy as np
    K, E = np.array(p['K'],float),np.array(p['E'],float)
    w,h = p['width'],p['height']
    need(np.isfinite(K).all() and min(K[0,0],K[1,1])>0 and K[0,1]==K[1,0]==0. and
         np.allclose(K[2],[0,0,1]) and
         np.allclose(K,np.diag([w/p['calibration_width'],h/p['calibration_height'],1.]) @
                     np.array(p['K_original']),atol=1.e-7,rtol=1.e-9),'bad intrinsics')
    cx,cy = K[:2,2]
    rw,rh = min(cx,w-cx),min(cy,h-cy)
    need(min(rw,rh)>0,'principal point outside camera')
    sx,sy = 800/rw,600/rh
    matrix = np.array([[sx,0.,800.-sx*cx],[0.,sy,600.-sy*cy],[0.,0.,1.]])
    target = matrix@K
    probes = np.array([[.5,.5,1],[800.,600.,1],[1599.5,1199.5,1]]).T
    need(np.max(abs(np.linalg.solve(target,probes)-np.linalg.solve(K,np.linalg.solve(matrix,probes))))<
         1.e-10,'ray consistency after recentering')
    E[:3,3] /= scale
    axis = cv2.Rodrigues(E[:3,:3])[0].ravel()
    a = np.linalg.norm(axis)
    qt = np.r_[np.cos(a/2),axis*np.sinc(a/(2*np.pi))/2,E[:3,3]]
    proxy = np.diag([979/1600,546/1200,1.])@target
    note = dict(name=p['name'],retained_fraction=float(4*rw*rh/(w*h)),
                crop_edges=[float(cx-rw),float(cy-rh),float(cx+rw),float(cy+rh)],
                K=target.tolist(),E=E.tolist(),source_to_train=matrix.tolist())
    return (proxy@E[:3],-E[:3,:3].T@E[:3,3],target,qt),note


def photo(base, p, note, w, h):
    import cv2, numpy as np
    data = safe(base,base/p['file']).read_bytes()
    need(sha(data)==p['sha256'],p['name'])
    img = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    need(img is not None and img.shape==(p['height'],p['width'],3),p['name'])
    if abs(note['retained_fraction']-1.)<1.e-10:
        return cv2.resize(img,(w,h),interpolation=cv2.INTER_LINEAR)
    # K is in the COLMAP corner convention. cv2.remap uses integer pixel centers.
    x0,y0,x1,y1 = note['crop_edges']
    u = x0+(np.arange(w,dtype=np.float32)+.5)*((x1-x0)/w)-.5
    v = y0+(np.arange(h,dtype=np.float32)+.5)*((y1-y0)/h)-.5
    x,y = np.meshgrid(u.astype(np.float32),v.astype(np.float32))
    return cv2.remap(img,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def rgb(root,inp,make):
    import cv2
    cv2.setNumThreads(1)
    photos,out,gauge = read(root,inp)
    scene = safe(out,out/'source')
    if make:
        safe(out,scene/'depth_npy').mkdir(exist_ok=True,parents=True)
    geo,notes,files = [],[],{}
    for i,p in enumerate(photos):
        g,note = camera(p,gauge['scale'])
        im = photo(inp.parent,p,note,1600,1200)
        ok,b = cv2.imencode('.png',im,[cv2.IMWRITE_PNG_COMPRESSION,1])
        need(ok,p['name'])
        key = f'images/{i:04d}.png'
        path = safe(out,scene/key)
        if make:
            write(out,path,b.tobytes())
        need(digest(path)==sha(b.tobytes()),'RGB mismatch')
        files[key] = digest(path)
        geo.append(g)
        notes.append(note)
    print('RGB182_GOF',inp,scene,digest(inp),gauge,flush=True)
    return photos,out,scene,gauge,geo,notes,files


def prepare(root,inp):
    import cv2, numpy as np
    photos,out,scene,gauge,geo,notes,files = rgb(root,inp,True)
    cv2.setRNGSeed(182)
    sift = cv2.SIFT_create(nfeatures=5000,contrastThreshold=.025)
    feats,cams,extr,stats,points = [],[],[],{},[]
    for i,(p,g) in enumerate(zip(photos,geo)):
        feats.append(ad.feature(photo(inp.parent,p,notes[i],979,546),sift))
        cams.append(f'{i+1} PINHOLE 1600 1200 {g[2][0,0]:.17g} {g[2][1,1]:.17g} 800 600')
        extr.append(f'{i+1} '+' '.join(f'{a:.17g}' for a in g[3])+f' {i+1} {i:04d}.png\n')
    counts = np.zeros((10,10),int)
    for i in range(10):
        for j in range(i+1,10):
            x,note = ad.triangulate(feats[i],feats[j],geo[i],geo[j])
            stats[f'{i}-{j}']=note
            points.append(x)
            counts[i,j]=counts[j,i]=len(x)
    pairs = ['10']
    for i in range(10):
        order = sorted((j for j in range(10) if i!=j),key=lambda j:(-counts[i,j],j))[:2]
        print('PAIR182_GOF',i,counts[i].tolist(),order,flush=True)
        need(counts[i,order[1]]>0,('no second supported source for',i))
        pairs.extend([str(i),'2 '+' '.join(f'{j} {counts[i,j]}' for j in order)])
    allpts = np.concatenate(points)
    _, keep = np.unique(allpts[:,:3].astype('<f4'),axis=0,return_index=True)
    cloud = allpts[np.sort(keep)]
    need(len(cloud)>=32 and np.isfinite(cloud).all(),'initialization')
    rows = np.zeros(len(cloud),dtype=[('xyz','<f4',(3,)),('n','<f4',(3,)),('rgb','u1',(3,))])
    rows['xyz'],rows['rgb']=cloud[:,:3],cloud[:,3:]
    header = ['ply','format binary_little_endian 1.0',f'element vertex {len(rows)}'] + [
        'property float '+f for f in 'x y z nx ny nz'.split()] + [
        'property uchar '+f for f in 'red green blue'.split()] + ['end_header','']
    payload = {'dense/fused.ply':'\n'.join(header).encode()+rows.tobytes(),
               'sparse/0/points3D.txt':b'# Sparse SIFT triangulation exported directly as PLY.\n'}
    for key,lines in [('sparse/0/cameras.txt',cams),('sparse/0/images.txt',extr),('pair.txt',pairs)]:
        payload[key] = ('\n'.join(lines)+'\n').encode('ascii')
    for key,data in payload.items():
        files[key] = write(out,scene/key,data)
    note = dict(scene=inp.parent.name,input=digest(inp),files=files,adapter=digest(HERE),
         triangulator=digest(ad.HERE),upstream=OFFICIAL,opencv=cv2.__version__,
         preprocessing='largest centered ray rectangle; 1600x1200 then -r 2; SIFT proxy 979x546',
         initialization='sparse calibrated triangulation only, no GT or additional photos',
         points=len(cloud),pair_counts=counts.tolist(),stats=stats,gauge=gauge,cameras=notes,
         features=[len(f[0]) for f in feats],before_dedup=len(allpts))
    print('GOF182_INITIALIZED',len(cloud),write(out,out/'dataset.json',encode(note)),flush=True)


def depth(root,model,inp,views):
    import cv2,torch,numpy as np
    photos,out,scene,_,_,_,files = rgb(root,inp,False)
    proof = mg.model(model,False,1)
    need(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0)
         and 'V100' in torch.cuda.get_device_name(),'one V100')
    torch.set_num_threads(1)
    with torch.inference_mode():
        net = mg.load(model,torch)
        for i in views:
            t = time.monotonic()
            data = safe(out,scene/f'images/{i:04d}.png').read_bytes()
            image = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            image = cv2.resize(image,(800,600),interpolation=cv2.INTER_AREA)
            seeds = [453001+182*100+i*10+j for j in range(4)]
            dest = safe(out,out/f'marigold/view{i:02d}')
            request = dict(scene=inp.parent.name,manifest=digest(inp),index=i,name=photos[i]['name'],
                source=photos[i]['sha256'],photo=sha(data),rgb=sha(image.tobytes()),resize='INTER_AREA 800x600',
                model=mg.NAME,revision=mg.REV,proof=proof,seeds=seeds,script=digest(HERE),
                inference=net[-1],r181=digest(mg.HERE),aggregate='median of four DDIM draws')
            lock = write(out,dest/'request.json',encode(request))
            def save(seed,z,noise,latent):
                buf=io.BytesIO()
                np.save(buf,z,allow_pickle=False)
                h = write(out,dest/f'{seed}.npy',buf.getvalue())
                write(out,dest/f'{seed}.json',encode(dict(request=lock,seed=seed,noise=noise,
                                                            latent=latent,depth=h)))
                print('DRAW182_GOF',i,seed,h,round(time.monotonic()-t,2),flush=True)
            missing = [s for s in seeds if not safe(out,dest/f'{s}.json').exists()]
            if missing:
                mg.infer(torch,net,image,missing,save)
            draws,checks = [],[]
            for s in seeds:
                q = json.loads(safe(out,dest/f'{s}.json').read_bytes())
                raw = safe(out,dest/f'{s}.npy').read_bytes()
                need(q['request']==lock and q['seed']==s and q['depth']==sha(raw),s)
                draws.append(np.load(io.BytesIO(raw),allow_pickle=False))
                checks.append(q['depth'])
            z = np.median(np.stack(draws),axis=0).astype(np.float32)
            need(z.shape==(600,800) and np.isfinite(z).all() and
                 0<=z.min()<z.max()<=1 and z.std()>.001,'relative depth')
            buf=io.BytesIO()
            np.save(buf,z,allow_pickle=False)
            h=write(out,scene/f'depth_npy/{i:04d}_pred.npy',buf.getvalue())
            write(out,dest/'complete.json',encode(dict(request=lock,draws=checks,depth=h)))
            print('MARI182_GOF_OK',i,h,round(time.monotonic()-t,2),flush=True)


def verify(root,inp):
    import numpy as np
    photos,out,scene,gauge,_,notes,files = rgb(root,inp,False)
    proof = safe(out,out/'dataset.json')
    record = json.loads(proof.read_bytes())
    need(record['adapter']==digest(HERE) and record['triangulator']==digest(ad.HERE) and
         record['input']==digest(inp) and record['gauge']==gauge and record['cameras']==notes,
         'changed assembly')
    for k,h in record['files'].items():
        need(digest(safe(scene,scene/k))==h==files.get(k,h),k)
    for i in range(10):
        d = safe(out,out/f'marigold/view{i:02d}')
        req = json.loads(safe(d,d/'request.json').read_bytes())
        fin = json.loads(safe(d,d/'complete.json').read_bytes())
        path = safe(scene,scene/f'depth_npy/{i:04d}_pred.npy')
        z = np.load(path,allow_pickle=False)
        need(fin['request']==digest(d/'request.json') and fin['depth']==digest(path)
             and req['manifest']==digest(inp) and req['index']==i and req['revision']==mg.REV
             and req['photo']==files[f'images/{i:04d}.png'] and len(fin['draws'])==4
             and all(digest(safe(d,d/f'{s}.npy'))==h for s,h in zip(req['seeds'],fin['draws']))
             and z.dtype==np.float32 and z.shape==(600,800) and 0<=z.min()<z.max()<=1 and z.std()>.001,
             'invalid Marigold depth '+str(i))
    print('GOF182_FATES_OK',scene,record['points'],flush=True)
    return scene,proof,gauge['scale']


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input',type=Path)
    cli.add_argument('mode',choices=['images','prepare','depth','verify'])
    cli.add_argument('--views',nargs='+',type=int,choices=range(10),default=list(range(10)))
    args = cli.parse_args()
    need(len(set(args.views))==len(args.views),'duplicate index')
    root, model = ad.setup()
    safe(root,HERE)
    inp = args.input/'input.json' if args.input.is_dir() else args.input
    if args.mode=='prepare':
        prepare(root,inp)
    elif args.mode=='depth':
        depth(root,model,inp,args.views)
    elif args.mode=='verify':
        verify(root,inp)
    else:
        rgb(root,inp,True)

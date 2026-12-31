"""Adapt the frozen Truck ten views to FatesGS. No full-scene tracks or geometry.

images: make the ten RGBs, allowing Marigold to start while prepare runs.
prepare: also triangulate the sparse initialization, choose feature pairs and seal.
verify / check-depth: validate the initialization and optionally all 10 priors.
Run beside the original r181_marigold.py inside the V100 allocation.
"""
import argparse
import io
import json
from pathlib import Path

import r181_marigold as mg
from r181_marigold import need, safe, sha, write, encode

HERE = Path(__file__).absolute()
MARI = '9640d492806ffeb395f587ae5644743fc0d3c8d9fa4a6eb7ba05adb57785fd91'
IMAGES = 'eac885ccabe04f20a4cde698f38d885e1a4438e6ed18cacc2454ac253be82330'
N = 10


def setup():
    root, model = mg.setup()
    need(safe(root, HERE).is_file() and Path(mg.__file__).resolve() == HERE.with_name('r181_marigold.py')
         and sha(HERE.with_name('r181_marigold.py').read_bytes()) == MARI, 'R181 version')
    return root, model


def original(root):
    base = safe(root, root/'tnt/Truck')
    data = safe(base, base/'input.json').read_bytes()
    info = json.loads(data)
    need(info['scene'] == 'Truck' and info['extrinsic'] == 'world_to_camera' and
         info['convention'] == 'colmap' and info['calibration_source'] == 'nvs-bench' and
         info['source_revision'] == 'f5c9529539ab3e93dc33362f84034c6704bd7256' and
         info['calibration_sha256'] == {
           'sparse/0/cameras.bin': 'f183f5e1a0ddbca7bb4e1e12c74ee2939069ea69929710a5af0692d3f53e3ac5',
           'sparse/0/images.bin': '437cdb07de6e45ecb4bdf986f7faa0017148879437b66497145ecdb7ec31403e'},
         'frozen calibration')
    photos = info['photos']
    need(len(photos) == N and sha(''.join(p['sha256'] for p in photos).encode()) == IMAGES,
         'ten original frames')
    for i,p in enumerate(photos):
        name = f'{1+27*i:06d}.jpg'
        need(p['name'] == name and p['file'] == 'images/'+name and
             (p['width'], p['height']) == (979,546) and
             (p['calibration_width'], p['calibration_height']) == (1957,1091), name)
    return base, photos, sha(data)


def source(base, p):
    import cv2
    import numpy as np
    data = safe(base, base/p['file']).read_bytes()
    need(sha(data) == p['sha256'], p['name'])
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    need(bgr is not None and bgr.shape == (546,979,3), p['name'])
    return bgr


def images(root, base, photos, pin, make):
    import cv2
    cv2.setNumThreads(1)
    scene = safe(root, root/'fates182/Truck')
    hashes = {}
    if make:
        safe(root, scene/'depth_npy').mkdir(exist_ok=True, parents=True)
    for i,p in enumerate(photos):
        im = source(base, p)
        im = cv2.resize(im, (1600,1200), interpolation=cv2.INTER_LINEAR)
        ok, b = cv2.imencode('.png', im, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        need(ok, p['name'])
        key = f'images/{i:04d}.png'
        dest = safe(root, scene/key)
        if make:
            write(root, dest, b.tobytes())
        need(sha(dest.read_bytes()) == sha(b.tobytes()), key)
        hashes[key] = sha(b.tobytes())
    need({f.name for f in (scene/'images').iterdir()} == {f'{i:04d}.png' for i in range(N)}, 'images')
    print('RGB182_OK', scene, pin, flush=True)
    return scene, hashes


def geometry(p):
    import numpy as np
    import cv2
    K, E = np.array(p['K'],dtype=float), np.array(p['E'],dtype=float)
    expected = np.diag([979/1957,546/1091,1.]) @ np.array(p['K_original'])
    need(np.isfinite(E).all() and np.allclose(K,expected,rtol=0,atol=1.e-8) and
         np.allclose(K[:2,2], [489.5,273.],rtol=0,atol=1.e-8) and
         np.allclose(K,[[K[0,0],0,489.5],[0,K[1,1],273],[0,0,1]]) and min(K[0,0],K[1,1])>0 and
         np.allclose(E[3],[0,0,0,1]) and np.allclose(E[:3,:3].T@E[:3,:3],np.eye(3),atol=1.e-7),
         p['name'])
    D = np.diag([1600/979,1200/546,1.])
    target = D @ K
    probes = np.array([[.5,.5,1.],[489.5,273.,1.],[978.5,545.5,1.]]).T
    need(np.max(abs(np.linalg.solve(target,D @ probes)-np.linalg.solve(K,probes))) < 1.e-11,
         'ray calibration')
    axis = cv2.Rodrigues(E[:3,:3])[0].ravel()
    angle = np.linalg.norm(axis)
    quat = np.r_[np.cos(angle/2),axis*np.sinc(angle/(2*np.pi))/2]
    q = quat[1:]
    cross = np.array([[0.,-q[2],q[1]],[q[2],0.,-q[0]],[-q[1],q[0],0.]])
    rot = np.eye(3)+2*(quat[0]*cross + cross@cross)
    need(np.max(abs(rot-E[:3,:3])) < 1.e-6, 'rotation')
    return K@E[:3], -E[:3,:3].T@E[:3,3], target, np.r_[quat,E[:3,3]]


def feature(bgr, sift):
    import cv2
    import numpy as np
    kp, desc = sift.detectAndCompute(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY), None)
    need(desc is not None and len(kp)>=2, 'not enough SIFT features')
    # SIFT uses integer pixel centers. K comes from COLMAP (corner convention).
    xy = np.array([x.pt for x in kp],np.float64)+.5
    ij = np.clip(np.floor(xy).astype(int), 0, [bgr.shape[1]-1,bgr.shape[0]-1])
    rgb = bgr[ij[:,1],ij[:,0],::-1].astype(float)
    return xy, desc, rgb


def triangulate(a, b, ca, cb):
    import cv2
    import numpy as np
    def matches(x,y):
        m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(x,y,k=2)
        return {(u.queryIdx,u.trainIdx) for u,v in m if u.distance < .80*v.distance}
    mutual = sorted(matches(a[1],b[1]) & {(j,i) for i,j in matches(b[1],a[1])})
    if not mutual:
        return np.empty((0,6)), dict(mutual=0,accepted=0)
    i,j = np.asarray(mutual).T
    A,B = a[0][i], b[0][j]
    X = cv2.triangulatePoints(ca[0],cb[0],A.T.copy(),B.T.copy()).T
    ok = np.abs(X[:,3])>1.e-9
    X /= np.where(ok, X[:,3],1.)[:,None]
    errs = []
    for P,xy in [(ca[0],A),(cb[0],B)]:
        Y = X @ P.T
        z = Y[:,2]
        err = np.linalg.norm(Y[:,:2]/np.where(z>.01,z,1.)[:,None]-xy,axis=1)
        ok &= (z>.01) & (z<100.) & (err<=1.25)
        errs.append(err)
    u,v = X[:,:3]-ca[1], X[:,:3]-cb[1]
    angle = np.rad2deg(np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.sum(u*v,axis=1)))
    ok &= (angle>=1.5) & (angle<=120.)
    result = np.c_[X[:,:3],np.rint(.5*(a[2][i]+b[2][j]))][ok]
    return result,dict(mutual=len(mutual),accepted=len(result),
                       median_px=float(np.median(np.stack(errs)[:,ok])) if ok.any() else None)


def build(root, base, photos, pin, scene, hashes):
    import cv2
    import numpy as np
    cv2.setRNGSeed(182)
    sift = cv2.SIFT_create(nfeatures=5000,contrastThreshold=.025)
    cams, extr, geo, feats = [], [], [], []
    for i,p in enumerate(photos):
        g = geometry(p)
        geo.append(g)
        feats.append(feature(source(base,p),sift))
        cams.append(f'{i+1} PINHOLE 1600 1200 {g[2][0,0]:.17g} {g[2][1,1]:.17g} 800 600')
        extr.append(f'{i+1} '+' '.join(f'{a:.17g}' for a in g[3])+f' {i+1} {i:04d}.png\n')
    stats, points, counts = {}, [], np.zeros((N,N),int)
    for i in range(N):
        for j in range(i+1,N):
            x, note = triangulate(feats[i],feats[j],geo[i],geo[j])
            stats[f'{i}-{j}'] = note
            points.append(x)
            counts[i,j] = counts[j,i] = len(x)
    pairs = [str(N)]
    for i in range(N):
        order = sorted((j for j in range(N) if i!=j),key=lambda j:(-counts[i,j],j))[:2]
        print('PAIR182',i,counts[i].tolist(),order,flush=True)
        need(counts[i,order[1]]>0, ('no second supported source for',i))
        pairs.extend([str(i),'2 '+' '.join(f'{j} {counts[i,j]}' for j in order)])
    allpts = np.concatenate(points)
    _, keep = np.unique(allpts[:,:3].astype('<f4'),axis=0,return_index=True)
    cloud = allpts[np.sort(keep)]
    need(len(cloud)>=32 and np.isfinite(cloud).all(), 'no usable initialization')
    # The official reader opens dense/fused.ply first. This PLY contains *only*
    # the sparse triangulated matches, with zero normals like its sparse fallback.
    rows = np.zeros(len(cloud),dtype=[('xyz','<f4',(3,)),('n','<f4',(3,)),('rgb','u1',(3,))])
    rows['xyz'] = cloud[:,:3]
    rows['rgb'] = cloud[:,3:]
    header = ['ply','format binary_little_endian 1.0',f'element vertex {len(rows)}'] + [
        'property float '+f for f in 'x y z nx ny nz'.split()] + [
        'property uchar '+f for f in 'red green blue'.split()] + ['end_header','']
    payload = {'dense/fused.ply':'\n'.join(header).encode()+rows.tobytes(),
               'sparse/0/points3D.txt':b'# Sparse SIFT triangulation was exported directly as PLY.\n'}
    for key, lines in [('sparse/0/cameras.txt',cams),('sparse/0/images.txt',extr),('pair.txt',pairs)]:
        payload[key] = ('\n'.join(lines)+'\n').encode('ascii')
    for key, data in payload.items():
        hashes[key] = write(root,scene/key,data)
    note = dict(scene='Truck',input=pin,files=hashes,adapter=sha(HERE.read_bytes()),
        upstream='a721d3181ace57f79e3e65db4a45b7501a21798e',opencv=cv2.__version__,
        frame='original COLMAP units',views=[p['name'] for p in photos],size=[1600,1200],
        preprocessing='anisotropic bilinear, full frame, sx and sy applied to K; train -r 2',
        initialization='Sparse SIFT triangulation from ten listed photos only. No COLMAP dense points.',
        filters='mutual ratio <0.80, both z in (0.01,100), reprojection <=1.25 px, angle [1.5,120] deg',
        features=[len(f[0]) for f in feats],pair_counts=counts.tolist(),stats=stats,
        before_dedup=len(allpts),points=len(cloud),neighbors='top two accepted pair counts per reference')
    seal = write(root,root/'fates182/Truck.json',encode(note))
    print('TRIANGULATED182',len(cloud),seal,flush=True)


def verify(root, scene, hashes, pin, depth):
    import numpy as np
    note = json.loads(safe(root,root/'fates182/Truck.json').read_bytes())
    need(note['input']==pin and note['adapter']==sha(HERE.read_bytes()),'record')
    for k,digest in note['files'].items():
        need(sha(safe(scene,scene/k).read_bytes())==digest==hashes.get(k,digest),k)
    allowed = set(note['files']) | {f'depth_npy/{i:04d}_pred.npy' for i in range(N)}
    for f in scene.rglob('*'):
        safe(scene,f)
        need(f.relative_to(scene).as_posix() in (allowed if f.is_file() else
             {'images','depth_npy','sparse','sparse/0','dense'}), f)
    if depth:
        for i in range(N):
            data = safe(scene,scene/f'depth_npy/{i:04d}_pred.npy').read_bytes()
            z = np.load(io.BytesIO(data),allow_pickle=False)
            d = safe(root,root/f'fates182/marigold/view{i:02d}')
            q = safe(d,d/'request.json').read_bytes()
            req = json.loads(q)
            fin = json.loads(safe(d,d/'complete.json').read_bytes())
            need(fin['request']==sha(q) and fin['depth']==sha(data) and req['manifest']==pin and
                 req['photo']==hashes[f'images/{i:04d}.png'] and req['revision']==mg.REV and
                 len(fin['draws'])==4 and z.shape==(600,800) and z.dtype==np.float32 and
                 np.isfinite(z).all() and 0<=z.min()<z.max()<=1 and z.std()>.001, i)
            print('DEPTH182_OK',i,sha(data),flush=True)
    print('FATES182_OK',scene,note['points'],'depth_checked',depth,flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['images','prepare','verify','check-depth'])
    mode = parser.parse_args().mode
    r, _ = setup()
    src, views, key = original(r)
    out, files = images(r,src,views,key,mode in ('images','prepare'))
    if mode=='prepare':
        build(r,src,views,key,out,files.copy())
    if mode!='images':
        verify(r,out,files,key,mode=='check-depth')

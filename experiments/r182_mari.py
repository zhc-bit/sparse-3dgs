"""Four Marigold v1.0 DDIM samples per Truck frame, as used in R181.
Run after r182_fates.py images (or its prepare mode prints RGB182_OK).
Split disjoint --views 0 1 2 etc. across GPUs. Omitting --views runs all ten.
"""
import argparse
import io
import json
from pathlib import Path
import time

import r182_fates as ad
from r181_marigold import need, safe, sha, write, encode

HERE = Path(__file__).absolute()


def run(views):
    root, model = ad.setup()
    safe(root, HERE)
    need(Path(ad.__file__).resolve()==HERE.with_name('r182_fates.py'), 'adapter')
    base, photos, pin = ad.original(root)
    scene, hashes = ad.images(root, base, photos, pin, False)
    proof = ad.mg.model(model,False,1)
    import cv2
    import torch
    import numpy as np
    need(torch.cuda.device_count()==1 and torch.cuda.get_device_capability()==(7,0) and
         'V100' in torch.cuda.get_device_name() and 'sm_70' in torch.cuda.get_arch_list(),
         'expose a single V100')
    torch.set_num_threads(1)
    with torch.inference_mode():
        net = ad.mg.load(model,torch)
        for i in views:
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            key = f'images/{i:04d}.png'
            data = safe(scene, scene/key).read_bytes()
            need(sha(data)==hashes[key],key)
            rgb = cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)[:,:,::-1]
            rgb = cv2.resize(rgb,(800,600),interpolation=cv2.INTER_AREA)
            seeds = [453001+182*100+i*10+j for j in range(4)]
            d = safe(root,root/f'fates182/marigold/view{i:02d}')
            req = dict(scene='Truck',manifest=pin,index=i,name=photos[i]['name'],
                       source=photos[i]['sha256'],photo=hashes[key],rgb=sha(rgb.tobytes()),
                       resize='INTER_AREA 800x600',model=ad.mg.NAME,revision=ad.mg.REV,
                       proof=proof,seeds=seeds,script=sha(HERE.read_bytes()),
                       adapter=sha(ad.HERE.read_bytes()),inference=net[-1],r181=ad.MARI,
                       aggregate='median of four independent DDIM relative depths')
            lock = write(root,d/'request.json',encode(req))
            def save(seed,depth,noise,latent):
                buf = io.BytesIO()
                np.save(buf,depth,allow_pickle=False)
                digest = write(root,d/f'{seed}.npy',buf.getvalue())
                write(root,d/f'{seed}.json',encode(dict(request=lock,seed=seed,noise=noise,
                                                          latent=latent,depth=digest)))
                print('DRAW182',i,seed,digest,round(time.monotonic()-start,2),flush=True)
            missing = [s for s in seeds if not safe(root,d/f'{s}.json').exists()]
            if missing:
                ad.mg.infer(torch,net,rgb,missing,save)
            draws, checks = [], []
            for s in seeds:
                q = json.loads(safe(root,d/f'{s}.json').read_bytes())
                draw = safe(root,d/f'{s}.npy').read_bytes()
                need(q['request']==lock and q['seed']==s and q['depth']==sha(draw),s)
                draws.append(np.load(io.BytesIO(draw),allow_pickle=False))
                checks.append(q['depth'])
            z = np.median(np.stack(draws),axis=0).astype(np.float32)
            need(z.shape==(600,800) and np.isfinite(z).all() and
                 0<=z.min()<z.max()<=1 and z.std()>.001,'relative depth')
            buf = io.BytesIO()
            np.save(buf,z,allow_pickle=False)
            h = write(root,scene/f'depth_npy/{i:04d}_pred.npy',buf.getvalue())
            write(root,d/'complete.json',encode(dict(request=lock,draws=checks,depth=h)))
            print('MARI182_OK',i,h,round(time.monotonic()-start,2),
                  torch.cuda.max_memory_allocated(),flush=True)
    print('MARI182_FINISHED',views,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--views',type=int,nargs='+',choices=range(10),default=list(range(10)))
    args = p.parse_args()
    need(len(set(args.views))==len(args.views),'duplicate views')
    run(args.views)

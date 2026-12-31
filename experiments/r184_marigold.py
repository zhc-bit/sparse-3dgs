"""R184 DTU Marigold. Restore missing weights via r181_marigold.py fetch.
Read and verify the existing model proof, and retain the four R181 DDIM draws
per camera with identical settings. Supports only the remaining thirteen scenes.
"""
import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import time

HERE = Path(__file__).absolute()
ADAPTER = "8898e45c0fa8c1a70cf32801f2d24a40aa0f0aceda570073c7bd133a31e182bb"
ADAPTER110 = "f32035caecd214354291a48170e1b227d2029a751d465b059e7f96913e7ec734"
BASELINE = "9640d492806ffeb395f587ae5644743fc0d3c8d9fa4a6eb7ba05adb57785fd91"


def dependency(name, pin):
    path = HERE.with_name(name+".py")
    if path.resolve() != path or not path.is_file():
        raise ValueError(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != pin:
        raise ValueError(("version", name))
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    exec(compile(data, str(path), "exec"), vars(module))
    return module


m = dependency("r181_marigold", BASELINE)
a = dependency("r184_fates", ADAPTER)
a110 = dependency("r184b_fates", ADAPTER110)
load, infer = m.load, m.infer
NAME, REV = m.NAME, m.REV
need, safe, sha, encode, write = m.need, m.safe, m.sha, m.encode, m.write


def predict(r, root, proof, scans):
    import torch, cv2, numpy as np
    need(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (7,0)
         and 'V100' in torch.cuda.get_device_name() and 'sm_70' in torch.cuda.get_arch_list(), 'one V100')
    src, out = a.roots()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with torch.inference_mode():
        netpack = load(root, torch)
        for n in scans:
            module, pin = (a110, ADAPTER110) if n == 110 else (a, ADAPTER)
            dest = module.prepare(src, out, n, False)
            for b, v in enumerate(a.IDS):
                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                path = safe(out, dest.parent/f'images/{b:04d}.png')
                photo = path.read_bytes()
                rgb = cv2.imdecode(np.frombuffer(photo,np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1]
                rgb = cv2.resize(rgb, (800,600), interpolation=cv2.INTER_AREA)
                seeds = [453001+n*100+b*10+i for i in range(4)]
                d = safe(out, out/f'marigold/scan{n}/view{v}')
                req = dict(scene=n, camera=v, index=b, photo=sha(photo), rgb=sha(rgb.tobytes()),
                           resize='INTER_AREA 800x600', model=NAME, revision=REV, proof=proof, seeds=seeds,
                           script=sha(HERE.read_bytes()), adapter=pin, inference=netpack[-1],
                           aggregate='median of four independent DDIM relative depths')
                runhash = write(out, d/'request.json', encode(req))
                def save_draw(seed, depth, noise, latent):
                    buf = io.BytesIO()
                    np.save(buf, depth, allow_pickle=False)
                    h = write(out, d/f'{seed}.npy', buf.getvalue())
                    write(out, d/f'{seed}.json', encode(dict(request=runhash, seed=seed, noise=noise, latent=latent, depth=h)))
                    print('DRAW', n, v, seed, h, round(time.monotonic()-start,2), flush=True)
                missing = [s for s in seeds if not safe(out, d/f'{s}.json').exists()]
                if missing:
                    infer(torch, netpack, rgb, missing, save_draw)
                draws, hashes = [], []
                for seed in seeds:
                    q = json.loads(safe(out, d/f'{seed}.json').read_bytes())
                    data = safe(out, d/f'{seed}.npy').read_bytes()
                    need(q['request'] == runhash and q['seed'] == seed and sha(data) == q['depth'], seed)
                    draws.append(np.load(io.BytesIO(data), allow_pickle=False))
                    hashes.append(q['depth'])
                depth = np.median(np.stack(draws), axis=0).astype(np.float32)
                need(depth.shape == (600,800) and 0 <= depth.min() < depth.max() <= 1 and depth.std() > .001, 'depth')
                buf = io.BytesIO()
                np.save(buf, depth, allow_pickle=False)
                h = write(out, dest/f'{b:04d}_pred.npy', buf.getvalue())
                write(out, d/'complete.json', encode(dict(request=runhash, draws=hashes, depth=h)))
                print('DEPTH_OK', n, v, h, round(time.monotonic()-start,2), torch.cuda.max_memory_allocated(), flush=True)
            print('SCAN_OK', n, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("verify", "predict"))
    p.add_argument("--scans", nargs="+", type=int, choices=a.SCANS, default=list(a.SCANS))
    args = p.parse_args()
    need(len(set(args.scans)) == len(args.scans), "duplicate scene")
    r, root = m.setup()
    a.roots()
    proof = m.model(root, False, 1)
    if args.mode == "predict":
        predict(r, root, proof, args.scans)
    print("MARIGOLD184_OK", args.mode, args.scans, proof, flush=True)


if __name__ == "__main__":
    main()

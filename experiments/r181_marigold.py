"""Marigold v1.0 for R181 FatesGS. Run fetch, then predict --scans 24 40.
R45C1 model, DDIM schedule and seeds. Adaptation: 800 x 600 RGB and four
sequential draws per view on V100; pixelwise median supplies one relative map.
No cross-view calibration or alternative depth source.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time

BASE = Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab')
HERE = Path(__file__).absolute()
ADAPTER = 'f44f2b472b28413db68955b7971c8714c71a9947562b79f13aa0a13e960cddf8'
NAME = 'prs-eth/marigold-depth-v1-0'
REV = 'f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c'
# Original R45C1 listing, regular Git blobs and LFS payloads, respectively.
FILES = [
    ["LICENSE.txt",10173,"4947287f7b5ccb5d1e8b7b2d3aa5d89f322c160d"],
    ["README.md",6131,"0f989ab44c4e2ac40552a97d90674f60c69b3dbf"],
    ["model_index.json",535,"79e7d868fa27af0a6ea5469eaae4ca9ca24fbb75"],
    ["scheduler/scheduler_config.json",345,"536b82b4e3c62c4898b4ac8725bc514f2a98f5de"],
    ["text_encoder/config.json",633,"9c60528fdcb99a7caf834426a94ea13c56cf422b"],
    ["text_encoder/model.fp16.safetensors",680820392,"bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f"],
    ["tokenizer/merges.txt",524619,"76e821f1b6f0a9709293c3b6b51ed90980b3166b"],
    ["tokenizer/special_tokens_map.json",460,"ae0c5be6f35217e51c4c000fd325d8de0294e99c"],
    ["tokenizer/tokenizer_config.json",824,"f4fe219b936c0e171504b4bba0c33c7bef6ea211"],
    ["tokenizer/vocab.json",1059962,"469be27c5c010538f845f518c4f5e8574c78f7c8"],
    ["unet/config.json",888,"fbcb96cf8b837e0c0278b05358f130270034a578"],
    ["unet/diffusion_pytorch_model.fp16.safetensors",1731927776,"da9c13e214461c2cf82e4a0f125d914976522e53806a54d508e30ea5b8cd67f2"],
    ["vae/config.json",611,"f97af6a6a8235236b1346312f328569ce2d70f81"],
    ["vae/diffusion_pytorch_model.fp16.safetensors",167335342,"3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"],
]


def need(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def safe(root, p):
    need(p.is_absolute() and root in p.parents and p.resolve() == p
         and '..' not in p.parts and not p.is_symlink(), p)
    return p


def setup():
    v, j, r = (Path(os.environ[k]) for k in ('V', 'J', 'R'))
    need(v == BASE if os.name != 'nt' else v.drive.upper() == 'D:' and v.name == 'VRLab', 'workspace')
    need(__debug__ and v.resolve(strict=True) == v and safe(v, j) == v/'r173-2915348'
         and safe(v, r) == v/'final-31184735' and r.is_dir() and j.is_dir(), 'allocation')
    need(j in HERE.parents or r in HERE.parents, 'script location')
    safe(v, HERE)
    cache = safe(r, r/'marigold-runtime')
    for k in ('TMPDIR', 'HOME', 'CUDA_CACHE_PATH', 'HF_HOME', 'XDG_CACHE_HOME', 'TORCH_HOME',
              'MPLCONFIGDIR', 'TORCH_EXTENSIONS_DIR', 'XDG_CONFIG_HOME'):
        p = safe(r, cache/k)
        p.mkdir(exist_ok=True, parents=True)
        os.environ[k] = str(p)
    tempfile.tempdir = os.environ['TMPDIR']
    os.environ.update(TMP=tempfile.tempdir, TEMP=tempfile.tempdir, HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', OMP_NUM_THREADS='1',
                      OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUBLAS_WORKSPACE_CONFIG=':4096:8')
    os.chdir(cache)
    return r, safe(r, r/'models'/('marigold-10-'+REV[:9]))


def sha(b):
    return hashlib.sha256(b).hexdigest()


def write(root, path, b):
    safe(root, path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.r181-', delete=False) as f:
            tmp = Path(f.name)
            f.write(b)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
    need(path.read_bytes() == b, ('stale file', path))
    return sha(b)


def encode(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False).encode()+b'\n'


def check(p, n, pin):
    need(p.is_file() and p.stat().st_size == n, ('size', p))
    h = hashlib.sha256()
    g = hashlib.sha1(('blob '+str(n)+'\0').encode())
    with p.open('rb') as f:
        for block in iter(lambda: f.read(4 << 20), b''):
            h.update(block)
            if len(pin) == 40:
                g.update(block)
    need((g if len(pin) == 40 else h).hexdigest() == pin, ('official digest', p))
    return h.hexdigest()


def fetch_one(root, item):
    rel, n, pin = item
    p = safe(root, root/rel)
    tmp = safe(root, root/(rel+'.part'))
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        check(p, n, pin)
        print('PRESENT', rel, flush=True)
        return
    for attempt in range(8):
        size = tmp.stat().st_size if tmp.exists() else 0
        need(size <= n, ('oversize partial', rel))
        if size == n:
            break
        host = ['hf-mirror.com', 'hf-mirror.net'][attempt % 2]
        suffix = '?download=true' if attempt % 4 >= 2 else ''
        url = f'https://{host}/{NAME}/resolve/{REV}/{rel}{suffix}'
        cmd = ['curl', '-q', '--proto', '=https', '--proto-redir', '=https', '--max-redirs', '6',
               '--connect-timeout', '12', '--speed-limit', '16384', '--speed-time', '45',
               '--max-time', '600', '-fLsS', '--max-filesize', str(n), '--output', str(tmp)]
        if size:
            cmd += ['--continue-at', '-']
        print('GET', rel, attempt, host, size, n, flush=True)
        proc = subprocess.run(cmd+[url], capture_output=True)
        have = tmp.stat().st_size if tmp.exists() else 0
        print('FETCH', rel, host, proc.returncode, have, n, flush=True)
        if have == n:
            break
        time.sleep(attempt+1)
    digest = check(tmp, n, pin)
    os.link(tmp, p)
    tmp.unlink()
    print('VERIFIED', rel, digest, flush=True)


def model(root, download, jobs):
    need(len(FILES) == 14 and sum(q[1] for q in FILES) == 2581688691, 'release size')
    print('MODEL', NAME, REV, root, flush=True)
    if download:
        with ThreadPoolExecutor(jobs) as pool:
            list(pool.map(lambda q: fetch_one(root, q), sorted(FILES, key=lambda q: -q[1])))
    proof = [dict(file=k, bytes=n, official=h, sha256=check(safe(root, root/k), n, h)) for k,n,h in FILES]
    expected = {x[0] for x in FILES} | {'source-proof.json'}
    for path in root.rglob('*'):
        safe(root, path)
        need(path.is_dir() or path.relative_to(root).as_posix() in expected, ('unexpected model file', path))
    seal = encode(dict(repo=NAME, revision=REV, files=proof))
    if download:
        write(root, root/'source-proof.json', seal)
    need(safe(root, root/'source-proof.json').read_bytes() == seal, 'proof mismatch')
    print('MODEL_OK', sha(seal), flush=True)
    return sha(seal)


def load(root, torch):
    import transformers, diffusers
    from transformers import CLIPTextModel, CLIPTokenizer
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDIMScheduler
    versions = [diffusers.__version__, transformers.__version__]
    need(versions == ['0.30.3', '4.44.2'], ('R45C1 versions', versions))
    def component(cls, name, dtype):
        module, info = cls.from_pretrained(str(root/name), torch_dtype=dtype, variant='fp16',
            use_safetensors=True, local_files_only=True, output_loading_info=True, low_cpu_mem_usage=False)
        for key in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'):
            bad = [s for s in info.get(key, []) if str(s) != 'text_model.embeddings.position_ids']
            need(not bad, (name, key, str(bad)[:160]))
        return module.requires_grad_(False).eval().cuda()
    txt = component(CLIPTextModel, 'text_encoder', torch.float32)
    tok = CLIPTokenizer.from_pretrained(str(root/'tokenizer'), local_files_only=True)
    ids = tok('', padding='do_not_pad', truncation=True, return_tensors='pt').input_ids.cuda()
    embed = txt(ids)[0].half()
    need(tuple(embed.shape) == (1,2,1024), 'text')
    del txt
    vae = component(AutoencoderKL, 'vae', torch.float32)
    net = component(UNet2DConditionModel, 'unet', torch.float16)
    need(net.config.in_channels == 8 and net.config.out_channels == 4
         and abs(float(vae.config.scaling_factor)-.18215) < 1.e-6, 'latent layout')
    scheduler = DDIMScheduler.from_pretrained(str(root/'scheduler'), local_files_only=True,
                                              timestep_spacing='trailing')
    scheduler.set_timesteps(50, device='cuda')
    steps = scheduler.timesteps.tolist()
    need(steps == list(range(999,0,-20)) and scheduler.config.prediction_type == 'v_prediction'
         and not scheduler.config.clip_sample, 'DDIM')
    meta = dict(diffusers=versions[0], transformers=versions[1], torch=str(torch.__version__),
                device=torch.cuda.get_device_name(), cuda=str(torch.version.cuda),
                timesteps=steps, eta=0, tokens=ids.tolist(), embed=sha(embed.cpu().numpy().tobytes()))
    return vae, net, scheduler, embed, meta


def infer(torch, netpack, rgb, seeds, save_draw):
    import numpy as np
    vae, net, scheduler, embed, _ = netpack
    x = torch.from_numpy(np.ascontiguousarray(rgb)).cuda().float().permute(2,0,1)[None]/127.5-1.
    zx = vae.encode(x).latent_dist.mode()*vae.config.scaling_factor
    need(tuple(zx.shape) == (1,4,75,100) and torch.isfinite(zx).all(), 'encoder')
    for seed in seeds:
        noise = torch.randn(zx.shape, device='cuda', generator=torch.Generator(device='cuda').manual_seed(seed))
        z = noise
        for step in scheduler.timesteps:
            v = net(torch.cat([zx,z],1).half(), step, encoder_hidden_states=embed, return_dict=False)[0].float()
            z = scheduler.step(v, step, z, eta=0.).prev_sample
        y = vae.decode(z.float()/vae.config.scaling_factor, return_dict=False)[0]
        depth = ((y.mean(dim=1).clamp(-1.,1.)+1.)*.5)[0].cpu().numpy()
        need(depth.shape == (600,800) and np.isfinite(depth).all() and depth.std() > .01, ('invalid', seed))
        save_draw(seed, depth, sha(noise.cpu().numpy().tobytes()), sha(z.cpu().numpy().tobytes()))


def predict(r, root, proof, scans):
    import importlib.util
    import torch, cv2, numpy as np
    need(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (7,0)
         and 'V100' in torch.cuda.get_device_name() and 'sm_70' in torch.cuda.get_arch_list(), 'one V100')
    f = safe(HERE.parent, HERE.with_name('r181_fates.py'))
    need(sha(f.read_bytes()) == ADAPTER, 'input adapter version')
    spec = importlib.util.spec_from_file_location('r181_fates', str(f))
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    src, out = a.roots()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    with torch.inference_mode():
        netpack = load(root, torch)
        for n in scans:
            dest = a.prepare(src, out, n, False)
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
                           script=sha(HERE.read_bytes()), adapter=ADAPTER, inference=netpack[-1],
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
    p.add_argument('mode', choices=('fetch', 'verify', 'predict'))
    p.add_argument('--scans', nargs='+', type=int, choices=(24,40), default=[24,40])
    p.add_argument('--jobs', type=int, choices=(1,2,3,4), default=3)
    a = p.parse_args()
    need(len(set(a.scans)) == len(a.scans), 'duplicate scene')
    r, root = setup()
    proof = model(root, a.mode == 'fetch', a.jobs)
    if a.mode == 'predict':
        predict(r, root, proof, a.scans)
    print('MARIGOLD181_OK', a.mode, flush=True)


if __name__ == '__main__':
    main()

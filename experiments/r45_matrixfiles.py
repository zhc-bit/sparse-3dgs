"""45G0. Pull only the checkpoint and non-text inference assets. Keep every input inside the existing VRLab job."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,subprocess,hashlib,time
REV="d5ced6d33385cd5bb16496de3bfba41d521a184d"
NAME="apple-aiml-research/ml-matrix3d"
FILES=[["hunyuan/scheduler/scheduler_config.json",571,"2757b5d31882a9a9a4d82fc3bdbeb4e3d2246d22","https://hf-mirror.com/Tencent-Hunyuan/HunyuanDiT-Diffusers/resolve/014d2051e135a784ff7f62737d264acc85e762a3/scheduler/scheduler_config.json"],["hunyuan/vae/config.json",654,"bf297667ef167407c90475add2396ac049c4f70a","https://hf-mirror.com/Tencent-Hunyuan/HunyuanDiT-Diffusers/resolve/014d2051e135a784ff7f62737d264acc85e762a3/vae/config.json"],["hunyuan/vae/diffusion_pytorch_model.safetensors",334643268,"98a14dc6fe8d71c83576f135a87c61a16561c9c080abba418d2cc976ee034f88","https://hf-mirror.com/Tencent-Hunyuan/HunyuanDiT-Diffusers/resolve/014d2051e135a784ff7f62737d264acc85e762a3/vae/diffusion_pytorch_model.safetensors"],["hunyuan/README.md",3760,"5a1f1017fca128bd8e1671e34652748fc5f9bf34","https://hf-mirror.com/Tencent-Hunyuan/HunyuanDiT-Diffusers/resolve/014d2051e135a784ff7f62737d264acc85e762a3/README.md"],["hunyuan/transformer/config.json",493,"00c7c7456a75cb68c792d6fa4db0e3a225a45f66","https://hf-mirror.com/Tencent-Hunyuan/HunyuanDiT-Diffusers/resolve/014d2051e135a784ff7f62737d264acc85e762a3/transformer/config.json"],["dinov2/config.json",548,"5df0129f878aa42d71fa74d27a50f382d13ed71e","https://hf-mirror.com/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/config.json"],["dinov2/model.safetensors",346345912,"d73036b56966966d07975d696bde331762f37297e2f095de8cea0040c3aa0841","https://hf-mirror.com/facebook/dinov2-base/resolve/f9e44c814b77203eaa57a6bdbbd535f21ede1415/model.safetensors"],["diffusers-0.31.0-py3-none-any.whl",2873496,"cbc498ae63f4abfc7c3a07649cdcbee229ef2f9a9a1f0d19c9bbaf22f8d30c1f","https://files.pythonhosted.org/packages/07/7f/53828ff41b86c3274099327627ff5cb7581a2cc9db3bcb39e5212c4140b7/diffusers-0.31.0-py3-none-any.whl"],["matrix3d_512.pt",3723941044,"36a92b1cb0b1c1f10341fd6ea9f54467-56","https://ml-site.cdn-apple.com/models/matrix3d/matrix3d_512.pt"]]
SOURCE={"LICENSE":"716004851cd9e96b93f78247fdc15c66a0194fb0","configs/config_stage3.yaml":"16122d138ba480478db4f10eeda9678a5de23a52","model/dit.py":"63ca5ab56981ee6da9f8a6b1f84e2fb71052476d","model/hunyuan.py":"205e0ce23d153d6686751227d0c413d7242dd00e","model/utils/nn.py":"aa5834d5ddd3f1259ff5566906d910a1801a3e1e","model/utils/pos_encoder.py":"18e463899f53b649413564d5a81efa045a4a1e89","model/utils/rays.py":"0ad39b5bbeb2459b4fddbebebfc37de63c609cfb","model/utils/normalize.py":"4412dabf44250ea4007877228d3c999f63854887","model/inference/ddpm.py":"780d944a8372468caa0ddd99c07fcd1426a623c7","model/feature_extractors.py":"ee4926c08464a48fa9e2c37510b0fb7fcff7cf02","data/data_preprocessor.py":"6bbedfecd8f9e83fe74426f20bfcb6caa80f6bbe","utils/train_utils.py":"885d6de6bc66bc273dd81a47acae30831429d90a","utils/data_utils.py":"6f68aee9ed72703a15c8a99ea9f85e9b347f0fcf","pipeline_novel_view_synthesis.py":"8b3cc07b8a9afb2fbe88cd9b6c7b969f482a7a07","pipeline_depth_prediction.py":"2991192b41045339fe4bc1a1c229729f82efc7a4","model/load.py":"6cfaa21bff38830c3b8f988d92e951782e9b2c5d"}
TOTAL=4407809746
HOME=Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332')
ROOT=HOME/"models"/("matrix3d-"+REV[:9])
CODE=HOME/"external"/("matrix3d-"+REV[:9])
def source():
    assert CODE.resolve(strict=True)==CODE and HOME.resolve()==HOME
    assert (CODE/"source-commit.txt").read_text().strip()==REV
    for name,h in SOURCE.items():
        p=CODE/name
        assert p.resolve(strict=True)==p and CODE in p.parents
        x=p.read_bytes()
        assert hashlib.sha1(("blob "+str(len(x))+"\0").encode()+x).hexdigest()==h
        if name.endswith(".py"):compile(x,str(p),"exec")
def path(rel):
    p=ROOT/rel
    assert ROOT in p.parents and p.resolve()==p and not p.is_symlink() and HOME.resolve()==HOME
    return p
def check(p,n,h):
    assert p.is_file() and p.stat().st_size==n,(p.name,p.stat().st_size,n)
    sha=hashlib.sha256()
    if h.endswith("-56"):
        assert n==3723941044 and h=="36a92b1cb0b1c1f10341fd6ea9f54467-56"
        parts=[]
        with p.open("rb") as f:
            for block in iter(lambda:f.read(64*1024**2),b""):
                sha.update(block);parts.append(hashlib.md5(block).digest())
        assert hashlib.md5(b"".join(parts)).hexdigest()+"-"+str(len(parts))==h,"APPLE_MULTIPART_CHECK"
        return sha.hexdigest()
    git=hashlib.sha1(('blob '+str(n)+'\0').encode())
    with p.open('rb') as f:
        while True:
            b=f.read(2**20)
            if not b:break
            sha.update(b)
            if len(h)==40:git.update(b)
    assert (git if len(h)==40 else sha).hexdigest()==h,(p.name,'OFFICIAL_DIGEST_MISMATCH')
    return sha.hexdigest()
def fetch(t):
    r,n,h,uri=t;p=path(r);p.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    tmp=path(r+'.part')
    if not p.exists():
        for i in range(6):
            if tmp.exists() and tmp.stat().st_size>=n:
                try:check(tmp,n,h);break
                except AssertionError:
                    if tmp.stat().st_size>n:raise
                    # Preserve any corrupt download for explicit review.
                    bad=path(r+'.bad'+str(time.time_ns()))
                    os.rename(tmp,bad);raise
            url=uri+("?download=true" if i%2 and "hf-mirror.com" in uri else "")
            cmd=['curl','-q','--proto','=https','--proto-redir','=https','--connect-timeout','12','--speed-limit','16384',
                 '--speed-time','45','--max-time','3200','--fail','--silent','--show-error','--location','--output',str(tmp)]
            cmd+=['--max-filesize',str(n)]
            if tmp.exists() and tmp.stat().st_size>0:cmd+=['--continue-at','-']
            q=subprocess.run(cmd+[url],capture_output=True)
            have=tmp.stat().st_size if tmp.exists() else 0
            print('FETCH',r,i,q.returncode,have,n,round(time.monotonic()-start,2),flush=True)
            if have==n:break
            if q.returncode:print("TRANSFER_FAILURE",r,q.returncode,flush=True)
            if q.returncode in (6,22,33,63) and i>=2:break
            time.sleep(i+1)
        assert tmp.is_file() and tmp.stat().st_size==n,r
        check(tmp,n,h)
        assert not p.exists()
        os.rename(tmp,p)
    digest=check(p,n,h);print('VERIFIED',r,digest,flush=True)
    return dict(file=r,bytes=n,official=h,sha256=digest)
def manifest():
    return [dict(file=r,bytes=n,official=h,sha256=check(path(r),n,h)) for r,n,h,uri in FILES]
def run():
    assert __debug__ and Path(os.environ['W45'])==HOME and Path.cwd().resolve().is_relative_to(HOME)
    assert sum(x[1] for x in FILES)==TOTAL
    print('R45_MULTIMODAL',NAME,REV,len(FILES),TOTAL,flush=True)
    source()
    failed=[]
    with ThreadPoolExecutor(max_workers=3) as exe:
        jobs={exe.submit(fetch,t):t[0] for t in FILES}
        for j in as_completed(jobs):
            try:j.result()
            except Exception as e:
                failed.append(jobs[j]);print('FAILED',jobs[j],str(e)[:140],flush=True)
    if failed:raise RuntimeError(failed)
    f=path('source-proof.json')
    data=json.dumps(dict(repo=NAME,revision=REV,files=manifest()),sort_keys=True,indent=2).encode()+b'\n'
    if not f.exists():
        with f.open('xb') as z:z.write(data)
    assert f.read_bytes()==data
    print('CLOSED_MODEL',len(FILES),hashlib.sha256(data).hexdigest(),flush=True)
if __name__=='__main__':run()

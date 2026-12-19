"""Pinned offline components for R45. This script performs no model import.
All temporary and final artifacts are scoped to the active R45 job.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,subprocess,hashlib,time
REV='8a4288a76071f7280aedbdb3253bdb9e9d5d84bb'
NAME='stable-diffusion-v1-5/stable-diffusion-inpainting'
FILES=[["README.md",15107,"65e886af144b9d8bb5bbb4ca040d2b013fd45f12"],["config.json",748,"432f2ef043de459ffb66e7e49d22131fc596a5d5"],["feature_extractor/preprocessor_config.json",342,"5294955ff7801083f720b34b55d0f1f51313c5c5"],["model_index.json",548,"1dda6689b6bed16a8b69f3df22fdc06983de68da"],["safety_checker/config.json",4777,"9cfcfb854009626cec64993a947316d42eb255ea"],["safety_checker/model.fp16.safetensors",608018440,"08902f19b1cfebd7c989f152fc0507bef6898c706a91d666509383122324b511"],["scheduler/scheduler_config.json",313,"3a6a9a51b8ea8eb2b0c55e2811e608f2eca3ffd2"],["text_encoder/config.json",617,"4d3e873ab5086ad989f407abd50fdce66db8d657"],["text_encoder/model.fp16.safetensors",246144864,"77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e"],["tokenizer/merges.txt",524619,"76e821f1b6f0a9709293c3b6b51ed90980b3166b"],["tokenizer/special_tokens_map.json",472,"2c2130b544c0c5a72d5d00da071ba130a9800fb2"],["tokenizer/tokenizer_config.json",806,"5ba7bf706515bc60487ad0e1816b4929b82542d6"],["tokenizer/vocab.json",1059962,"469be27c5c010538f845f518c4f5e8574c78f7c8"],["unet/config.json",748,"432f2ef043de459ffb66e7e49d22131fc596a5d5"],["unet/diffusion_pytorch_model.fp16.safetensors",1719154104,"24b788b4a777748377cc20364eea4ae113c8c42f4468c16bc8c02fdae5492af9"],["vae/config.json",552,"25c63fb3a9303446a3c9bae3a90afc818641984f"],["vae/diffusion_pytorch_model.fp16.safetensors",167335342,"4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c"]]
HOME=Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332')
ROOT=HOME/'models'/('sd15-inpaint-'+REV[:9])
def path(rel):
    p=ROOT/rel
    assert ROOT in p.parents and p.resolve()==p and not p.is_symlink() and HOME.resolve()==HOME
    return p
def check(p,n,h):
    assert p.is_file() and p.stat().st_size==n,(p.name,p.stat().st_size,n)
    sha=hashlib.sha256()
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
    r,n,h=t;p=path(r);p.parent.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    tmp=path(r+'.part')
    if not p.exists():
        for i in range(4):
            if tmp.exists() and tmp.stat().st_size>=n:
                try:check(tmp,n,h);break
                except AssertionError:
                    if tmp.stat().st_size>n:raise
                    # Preserve any corrupt download for explicit review.
                    bad=path(r+'.bad'+str(time.time_ns()))
                    os.rename(tmp,bad);raise
            url='https://hf-mirror.com/'+NAME+'/resolve/'+REV+'/'+r+('' if not i%2 else '?download=true')
            cmd=['curl','-q','--proto','=https','--proto-redir','=https','--connect-timeout','12','--speed-limit','16384',
                 '--speed-time','45','--max-time','600','--fail','--silent','--show-error','--location','--output',str(tmp)]
            if tmp.exists() and tmp.stat().st_size>0:cmd+=['--continue-at','-']
            q=subprocess.run(cmd+[url],capture_output=True)
            have=tmp.stat().st_size if tmp.exists() else 0
            print('FETCH',r,i,q.returncode,have,n,round(time.monotonic()-start,2),flush=True)
            if have==n:break
            if q.returncode:print('TRANSFER_ERROR',r,q.stderr.decode(errors='replace')[:140],flush=True)
            time.sleep(i+1)
        assert tmp.is_file() and tmp.stat().st_size==n,r
        check(tmp,n,h)
        assert not p.exists()
        os.rename(tmp,p)
    digest=check(p,n,h);print('VERIFIED',r,digest,flush=True)
    return dict(file=r,bytes=n,official=h,sha256=digest)
def manifest():
    return [dict(file=r,bytes=n,official=h,sha256=check(path(r),n,h)) for r,n,h in FILES]
def run():
    assert __debug__ and Path(os.environ['W45'])==HOME and Path.cwd().resolve().is_relative_to(HOME)
    assert sum(x[1] for x in FILES)==2742262361
    print('R45_SD15',NAME,REV,len(FILES),2742262361,flush=True)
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

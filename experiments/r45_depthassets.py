"""Pin the Marigold real-photo depth checkpoint in an independent root. This script performs no model import.
All temporary and final artifacts are scoped to the active R45 job.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,subprocess,hashlib,time
REV='f4fc453d7d217cbe30ddcad3eb311d1ad9a11c4c'
NAME='prs-eth/marigold-depth-v1-0'
FILES=[["LICENSE.txt",10173,"4947287f7b5ccb5d1e8b7b2d3aa5d89f322c160d"],["README.md",6131,"0f989ab44c4e2ac40552a97d90674f60c69b3dbf"],["model_index.json",535,"79e7d868fa27af0a6ea5469eaae4ca9ca24fbb75"],["scheduler/scheduler_config.json",345,"536b82b4e3c62c4898b4ac8725bc514f2a98f5de"],["text_encoder/config.json",633,"9c60528fdcb99a7caf834426a94ea13c56cf422b"],["text_encoder/model.fp16.safetensors",680820392,"bc1827c465450322616f06dea41596eac7d493f4e95904dcb51f0fc745c4e13f"],["tokenizer/merges.txt",524619,"76e821f1b6f0a9709293c3b6b51ed90980b3166b"],["tokenizer/special_tokens_map.json",460,"ae0c5be6f35217e51c4c000fd325d8de0294e99c"],["tokenizer/tokenizer_config.json",824,"f4fe219b936c0e171504b4bba0c33c7bef6ea211"],["tokenizer/vocab.json",1059962,"469be27c5c010538f845f518c4f5e8574c78f7c8"],["unet/config.json",888,"fbcb96cf8b837e0c0278b05358f130270034a578"],["unet/diffusion_pytorch_model.fp16.safetensors",1731927776,"da9c13e214461c2cf82e4a0f125d914976522e53806a54d508e30ea5b8cd67f2"],["vae/config.json",611,"f97af6a6a8235236b1346312f328569ce2d70f81"],["vae/diffusion_pytorch_model.fp16.safetensors",167335342,"3e4c08995484ee61270175e9e7a072b66a6e4eeb5f0c266667fe1f45b90daf9a"]]
HOME=Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332')
ROOT=HOME/'models'/('marigold-10-'+REV[:9])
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
    assert sum(x[1] for x in FILES)==2581688691
    print('R45_MARIGOLD10',NAME,REV,len(FILES),2581688691,flush=True)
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

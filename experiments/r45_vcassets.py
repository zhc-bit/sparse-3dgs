"""Pinned offline components for R45. This script performs no model import.
All temporary and final artifacts are scoped to the active R45 job.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import os,sys,json,subprocess,hashlib,time
REV='c89ced4a6d256429d7ab7a5907c838160388266f'
NAME='Drexubery/ViewCrafter_16'
FILES=[["model.ckpt",10437386879,"d6f46e70d0297e510352d899a280dd7d805261dd6fdd5305306dec2149a76753"]]
HOME=Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round45/job-18193332')
ROOT=HOME/'models'/('vc16-'+REV[:9])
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
        for i in range(6):
            if tmp.exists() and tmp.stat().st_size>=n:
                try:check(tmp,n,h);break
                except AssertionError:
                    if tmp.stat().st_size>n:raise
                    # Preserve any corrupt download for explicit review.
                    bad=path(r+'.bad'+str(time.time_ns()))
                    os.rename(tmp,bad);raise
            url='https://hf-mirror.com/'+NAME+'/resolve/'+REV+'/'+r+('' if not i%2 else '?download=true')
            cmd=['curl','-q','--proto','=https','--proto-redir','=https','--connect-timeout','12','--speed-limit','16384',
                 '--speed-time','45','--max-time','3200','--fail','--silent','--show-error','--location','--output',str(tmp)]
            cmd+=['--max-filesize',str(n)]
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
    assert sum(x[1] for x in FILES)==10437386879
    print('R45_VC16',NAME,REV,len(FILES),10437386879,flush=True)
    failed=[]
    with ThreadPoolExecutor(max_workers=1) as exe:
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

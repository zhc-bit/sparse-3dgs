"""Post-timing identity check shared by 46D and 46H. No process is touched
except this process's active CUDA context. Never infer identity from PID alone.
"""
import os,subprocess,time,gc,json
from pathlib import Path
def symbols():
    import ctypes as c
    lib=c.CDLL('libcuda.so.1')
    for name,params in {
      'cuCtxGetCurrent':[c.POINTER(c.c_void_p)],
      'cuMemAlloc_v2':[c.POINTER(c.c_uint64),c.c_size_t],
      'cuMemsetD8_v2':[c.c_uint64,c.c_ubyte,c.c_size_t],
      'cuMemFree_v2':[c.c_uint64],
    }.items():
        f=getattr(lib,name);f.argtypes=params;f.restype=c.c_int
    return lib
def report(gpu):
    value=subprocess.check_output(['nvidia-smi','-i',gpu,'--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True,timeout=12)
    a=[tuple(map(int,row.strip().split(','))) for row in value.splitlines() if row.strip()]
    assert len(a)==1,a
    return a[0]
def challenge(size):
    import ctypes as c
    import torch
    assert size in (259,325)
    gpu=os.environ['CUDA_VISIBLE_DEVICES'];assert gpu in ('0','1') and torch.cuda.device_count()==1
    lo,hi={259:(252,268),325:(320,336)}[size]
    def sample():
        torch.cuda.synchronize()
        pid,used=report(gpu)
        return dict(driver=pid,used=used,alloc=torch.cuda.memory_allocated(),reserve=torch.cuda.memory_reserved(),
             free=int(torch.cuda.mem_get_info()[0]),mono=time.monotonic())
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    lib=symbols();ctx=c.c_void_p()
    def check(rc):assert rc==0,('CUDA driver API',rc)
    check(lib.cuCtxGetCurrent(c.byref(ctx)));assert ctx.value
    time.sleep(.2)
    # Reproduce the old measurement as a diagnostic. Tensor accounting must
    # demonstrate that it existed even if all pages were already reserved.
    before=sample();num=size*1048576
    tmp=torch.empty(num,device='cuda',dtype=torch.uint8).fill_(17)
    torch.cuda.synchronize();time.sleep(.15);middle=sample()
    assert middle['alloc']-before['alloc']>=num
    del tmp;torch.cuda.empty_cache();torch.cuda.synchronize();time.sleep(.2)
    after=sample();assert after['alloc']==before['alloc']
    assert before['driver']==middle['driver']==after['driver']
    # Only this separate allocation establishes the identity. Fail closed if
    # actual growth is not observed, or the driver's PID set changes.
    addr=c.c_uint64()
    check(lib.cuMemAlloc_v2(c.byref(addr),num));assert addr.value
    def poll(lower,upper):
        for i in range(21):
            s=sample();assert s['driver']==after['driver']
            if lower<=s['used']-after['used']<=upper:return s
            time.sleep(.075)
        raise AssertionError((after,s,lower,upper))
    try:
        check(lib.cuMemsetD8_v2(addr,37,num));torch.cuda.synchronize()
        high=poll(lo,hi)
    finally:
        check(lib.cuMemFree_v2(addr));torch.cuda.synchronize()
    end=poll(-2,2)
    for obs in (high,end):assert obs['alloc']==after['alloc'] and obs['reserve']==after['reserve']
    assert lo*1048576<=after['free']-high['free']<=hi*1048576
    assert abs(end['free']-after['free'])<=2097152
    return dict(driver=after['driver'],process=os.getpid(),prefree=after['used'],challenge=high['used'],post=end['used'],
        requested=size,tensor=[before,middle,after],native=[after,high,end],gpu=gpu)
def verify(a,size):
    lo,hi={259:(252,268),325:(320,336)}[size];b,x,c=a['tensor'];d,y,z=a['native']
    assert c==d and all(r['driver']==a['driver'] for r in (b,x,c,y,z)) and size==a['requested']
    assert [d['used'],y['used'],z['used']]==[a['prefree'],a['challenge'],a['post']]
    assert lo<=y['used']-d['used']<=hi and abs(z['used']-d['used'])<=2
    assert lo*1048576<=d['free']-y['free']<=hi*1048576 and abs(z['free']-d['free'])<=2097152
    assert x['alloc']-b['alloc']>=size*1048576 and b['alloc']==c['alloc']==y['alloc']==z['alloc']
    assert c['reserve']==y['reserve']==z['reserve']
    assert b['mono']<x['mono']<c['mono']<y['mono']<z['mono']
    return True
def record(folder):
    r=challenge(259);assert verify(r,259)
    p=Path(folder)
    assert p==p.resolve() and p.parent==Path(os.environ['W46'])/'results/46D-clock'
    with (p/'driver-memory.json').open('x') as f:json.dump(r,f,sort_keys=True,indent=2)
    with (p/'driver-check.txt').open('x') as f:
        f.write(' '.join(str(r[k]) for k in ('process','driver','prefree','challenge','post'))+'\n')
if __name__=='__main__':
    import sys
    assert __debug__
    if sys.argv[1:]==['--symbols']:
        lib=symbols()
        print('CUDA_DRIVER_SYMBOLS_OK',flush=True)
    elif sys.argv[1:]==['--trial']:
        import torch
        torch.cuda.init();torch.ones(2,device='cuda').sum().item()
        for size in (259,325):
            a=challenge(size);assert verify(a,size)
            print('CHECK_ALLOC',json.dumps(a,sort_keys=True),flush=True)
    else:raise ValueError('use --symbols or --trial')

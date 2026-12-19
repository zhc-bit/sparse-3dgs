"""46G. Child process: compute time of the first scored frame in a new process,
or paired replay on exactly the same 25 views. Validate pixels after measuring.
"""
from . import r46_liveinput as B
from .r46_liveinput import D,A,Q,K,H,R,G,rec,sh,SIX,torch,np,cv2,Path,argparse,gc,csv,C,V,io,arr,time
import os,subprocess,statistics as st
from . import r46_livewatch as W
def report():
    v=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    a=[tuple(map(int,row.split(','))) for row in v.splitlines() if row];assert len(a)==1,a
    return a[0]
def verify():
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    time.sleep(.12);i,m=report()
    block=torch.empty(325*1048576,device='cuda',dtype=torch.uint8).fill_(11);torch.cuda.synchronize()
    for j in range(20):
        k,r=report()
        if 320<=r-m<=336:break
        time.sleep(.04)
    del block;torch.cuda.empty_cache();torch.cuda.synchronize()
    for j in range(20):
        l,s=report()
        if abs(s-m)<=2:break
        time.sleep(.04)
    assert i==k==l and 320<=r-m<=336 and abs(s-m)<=2,(i,m,k,r,l,s)
    return dict(driver=i,process=os.getpid(),prefree=m,challenge=r,post=s)
def bind(n,h):
    p,q=B.inputs(n,h);v=B.cams(p,q);assert tuple(sorted(x for x,_ in v))[0]==1
    return p,q,v
def render(obj,runner,center,cam):
    return R.render(A.uniform(obj,runner(center)),cam)
def reduce(o):return V.msha(o['rgb'])
def cold(n,h,name,start):
    p,q,views=bind(n,h);v,=([v for k,v in views if k==1])
    lib=Q.load();t0=time.monotonic()
    g,stream=B.read(p,n,name,q['request']['geometry'])
    inst=Q.runner(lib,g['xyz'],stream);c=A.center(v);t1=R.now()
    torch.cuda.reset_peak_memory_stats()
    out=render(g,inst,c,v);t2=R.now()
    val=dict(scan=n,arm=name,total=t2-start,imports=t0-start,read=t1-t0,first=t2-t1,
         bytes=Q.nbytes(stream),allocated=torch.cuda.max_memory_allocated(),rgb=reduce(out))
    B.check(n,q,name,{1:val['rgb']})
    print('COLD_OK',n,name,t2-start,val['read'],flush=True)
    return [val]
def live(n,h):
    p,q,views=bind(n,h);lib=Q.load();runners={};opts={}
    root0=D.folder(A.TAG)/f'scan{n}'
    g=D.geometry(root0,q['request']['geometry']);xyz=g['xyz']
    for name in B.NAMES:
        other,stream=B.read(p,n,name,q['request']['geometry'])
        for k in sh.GEOMETRY:assert torch.equal(g[k],other[k])
        runners[name]=Q.runner(lib,xyz,stream);opts[name]=stream
        del other
    ref={k:{} for k in B.NAMES};camera={k:A.center(v) for k,v in views};order=B.NAMES
    dest=torch.empty_like(xyz)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for ev in events:ev.record()
    # One full pass for warm-up & recorded pixel integrity in advance.
    for j,(idx,v) in enumerate(views):
        for key in (order if j%2==0 else order[::-1]):
            output=render(g,runners[key],camera[idx],v)
            ref[key][idx]=reduce(output)
            del output
    for key in order:B.check(n,q,key,ref[key])
    for key in order:
        for _ in range(100):runners[key](camera[1],dest)
    torch.cuda.synchronize()
    rows=[];start=R.now()
    for rep in range(6):
        for it in range(25):
            j=(it+7*rep)%25;idx,v=views[j];c=camera[idx]
            seq=order if (rep+j+SIX.index(n))%2==0 else order[::-1]
            for first,key in enumerate(seq):
                f=runners[key];a,b,r,t=events
                a.record()
                for _ in range(100):f(c,dest)
                b.record();b.synchronize();colour=a.elapsed_time(b)*10.
                w=time.monotonic();r.record()
                pic=render(g,f,c,v)
                t.record();torch.cuda.synchronize();wall=(time.monotonic()-w)*1000.
                frame=r.elapsed_time(t)
                digest=reduce(pic);assert digest==ref[key][idx]
                del pic
                assert min(colour,wall,frame)>0.
                rows.append(dict(scan=n,round=rep,view=idx,arm=key,which=first,us_shade=colour,ms_frame=frame,
                    ms_wall=wall,rgb=digest))
    assert len(rows)==300
    print('LIVE_OK',n,len(rows),R.now()-start,flush=True)
    return rows
@torch.no_grad()
def execute():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);p.add_argument('start',type=float)
    p.add_argument('seal');p.add_argument('n',type=int,choices=SIX);p.add_argument('mode',choices=(*B.NAMES,'Paired'))
    a=p.parse_args()
    d=rec.checked(a.folder);assert d.is_dir() and W.BASE in d.parents and d==d.resolve() and __debug__
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.get_device_name(0).startswith('NVIDIA A100')
    R.setup();cv2.setNumThreads(1)
    rows=live(a.n,a.seal) if a.mode=='Paired' else cold(a.n,a.seal,a.mode,a.start)
    rec.table(d/'records.csv',rows);rec.put(d/'identity.json',verify())
if __name__=='__main__':execute()

"""R52 locked DP-GS author training/extraction. No scoring or target imagery.
The published precomputed upstream products are inputs; never report as raw-photo end-to-end.
"""
import sys,os,time,subprocess,hashlib,re,json,contextlib,csv
from pathlib import Path
from unittest.mock import patch
J=Path(os.environ['J']);ROOT=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
assert J.resolve()==J and ROOT in J.parents and __debug__
sys.path.insert(0,str(Path(os.environ['EV'])/'experiments'))
import r46_dpauthor as q
D=J/'results/52';HOME=D/'build/DPGS'
sha=q.sha
LOCK=D/'selection/protocol.json'
def read(f):return json.loads(f.read_bytes())
def put(f,x):
    assert f.resolve()==f and HOME in f.parents
    f.parent.mkdir(parents=True,exist_ok=True)
    if not f.exists():
        tmp=f.with_suffix(f'.pending{os.getpid()}')
        with tmp.open('x') as h:json.dump(x,h,indent=1,sort_keys=True,allow_nan=False)
        os.link(tmp,f);tmp.unlink()
    assert read(f)==json.loads(json.dumps(x))
def setup(n,rep):
    assert sha(LOCK)==(LOCK.parent/'LOCK').read_text().strip()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and os.environ.get('PYTHONHASHSEED') is None
    assert Path.cwd()==q.DP and ROOT in q.DP.resolve().parents and Path(os.environ['TMPDIR']).resolve().is_relative_to(ROOT)
    assert q.CODE=='dc1ce835ea3c6bb7887333c50df7a13497a45c09' and n in q.SIX and rep in (1,2,3)
    files=q.inputs(n);code=q.source()
    hold=q.HOME/'native1/plan.json'
    assert sha(hold)=='85c11f253ddfb76188be948c3b0a970577161118b600ce8ed95ea960d9dcb6f7'
    old=read(hold)
    assert code==old['source'] and sha(Path(q.__file__))==old['script']
    tag=f'r{rep}'
    with patch.object(q,'HOME',HOME):
        cmd=q.commands(n,tag,'0');r,s,m,y,d=q.paths(n,tag)
    assert s.resolve()==s and m.resolve()==m and HOME in m.parents
    assert len(read(LOCK)['dtu']['timing'])==18
    meta=dict(scan=n,repeat=rep,lock=sha(LOCK),training=cmd['train'],extraction=cmd['mesh'],release=files,code=code,
        source=q.CODE,launcher=sha(Path(__file__)),upstream='author MASt3R and Metric3D input products. Do not count as computed. No score is opened in this program.')
    return meta,s,m,y,d,old
def dev():
    vals=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True).strip()
    pid=subprocess.check_output(['nvidia-smi','-i','0','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).split()
    return vals,pid
def run(d,cmd,step):
    stat=d/(step+'.status.json');log=d/(step+'.log')
    if stat.is_file():
        z=read(stat);assert z['cmd']==cmd and z['log']==sha(log) and z['rc']==0
        return z
    assert not dev()[1],'A GPU context is already active'
    ids=set();peak=0;errors=0
    with log.open('xb') as h,(d/(step+'.gpu.csv')).open('x') as f:
        f.write('seconds,mib,percent,watts,pids\n')
        begin=time.monotonic();stamp=time.time()
        p=subprocess.Popen(cmd,cwd=q.DP,stdout=h,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
        while p.poll() is None:
            try:
                vals,pid=dev();ids.update(pid);peak=max(peak,int(vals.split(',')[0]))
                f.write(f'{time.monotonic()-begin:.4f},{vals},{" ".join(pid)}\n');f.flush()
            except subprocess.SubprocessError:errors+=1
            try:p.wait(timeout=.65)
            except subprocess.TimeoutExpired:pass
        end=time.monotonic()
    z=dict(cmd=cmd,start=stamp,wall=end-begin,rc=p.returncode,peak=peak,child=p.pid,pids=sorted(ids),gpu_errors=errors,exclusive=len(ids)==1,log=sha(log))
    put(stat,z)
    print('DP_FINISH',step,p.returncode,round(z['wall'],5),peak,len(ids),errors,flush=True)
    assert not p.returncode
    return z
def main(n,rep,mode):
    req,s,m,y,d,old=setup(n,rep)
    print('DP_VERIFY',n,rep,mode,q.CODE,'GPU0',flush=True)
    if mode=='check':return
    assert mode=='build'
    put(d/'request.json',req)
    if (d/'sealed.json').is_file():
        result=read(d/'sealed.json')
        for k0,x in result['files'].items():assert sha(m/k0)==x
        print('DP_RECHECK',n,rep,sha(d/'sealed.json'));return
    t0=time.monotonic()
    tr=run(d,req['training'],'train')
    data=(d/'train.log').read_text(errors='replace')
    assert 'Training complete.' in data and '[ITER 10000] Saving Gaussians' in data
    assert sha(m/'input.ply')==sha(s/'mast3r/points.ply')
    cloud=m/'point_cloud/iteration_10000/point_cloud.ply'
    assert cloud.is_file() and len(read(m/'cameras.json'))==3
    me=run(d,req['extraction'],'mesh')
    end=time.monotonic()
    assert 'Loading trained model at iteration 10000' in (d/'mesh.log').read_text(errors='replace')
    import numpy as np
    from plyfile import PlyData
    arr=PlyData.read(str(cloud))['vertex'].data
    terms={k:int((~np.isfinite(arr[k])).sum()) for k in arr.dtype.names}
    invalid=~np.isfinite(np.column_stack([arr[k] for k in arr.dtype.names])).all(1)
    logs=re.findall(r'(?i)(?:Loss|depth_prop|gt_normal|depth_smooth)=[+-]?(?:nan|inf)',data)
    with patch.object(q,'HOME',HOME):
        pre=q.pcdata(y/'fuse.ply',True);post=q.pcdata(y/'fuse_post.ply',True)
    assert q.inputs(n)==req['release']
    hashes={str(f.relative_to(m)):sha(f) for f in sorted(m.rglob('*')) if f.is_file()}
    duration=time.monotonic()-t0
    meta=dict(req=sha(d/'request.json'),files=hashes,train=tr,mesh=me,pre=pre,post=post,model=sha(cloud),
        model_size=cloud.stat().st_size,count=len(arr),nonfinite=int(invalid.sum()),bad_fields=terms,log_faults=len(logs),
        upper_wall=duration,started_to_mesh=end-t0,timed_processes=tr['wall']+me['wall'],peak=max(tr['peak'],me['peak']),
        logs={f.name:sha(f) for f in d.iterdir() if f.is_file() and f.name!='sealed.json'})
    put(d/'sealed.json',meta)
    print('DP_LOCK',n,rep,len(arr),int(invalid.sum()),post['vertices'],tr['wall'],me['wall'],duration,sha(d/'sealed.json'),flush=True)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]),sys.argv[3])

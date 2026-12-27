"""R171 immutable mesh products on a frozen three-view field. No ground truth imports here."""
import os,sys,time,json,gc,hashlib,math
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np, torch
from experiments import r43_record as R,r7_mesh as M
from experiments.r43_record import match,sha,read
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
sys.path[:0]=[str(J/'src'/p) for p in ['112bde666f5bd1d27f26719e0c703b152e1f5682','323fa01e4156d32cddd84845be9d7f9863e427f0','85aed87753b87457989cad9a706496b758b38ae9']]
import r171_surface as U,r171_tetra as C,r169_archive as Z
assert U.P=='aa85c29fbf542dbbe14e103609003a42bde0b132bf3bb3405217c39271098359'
assert C.P=='500fef2de1e2e0466a9e55b17cb0eaad813788668af413ebe6e4a166e210c461'
assert Z.CODE=='4d9fabd7b5526ab8e1cdfdeb046986ca7cf305943d37d538739f16bb67cdeff3'
P=sha(Path(__file__).resolve())
STORE=J/'results/R171'
ROOT=STORE/'built'/P[:12]
TAGS=('A','B0','B','D','H','E','C')
SCANS=U.SCANS
def safequota(extra=0):
    f=J/'logs/171duA.log'
    assert f.with_suffix('.rc').read_text().strip()=='0'
    b=int(f.read_text().split()[0])
    use=sum(x.stat().st_blocks*512 for p in (STORE,J/'reports/171') for x in p.rglob('*') if x.is_file())
    reserve=1450000000
    bound=b+use+reserve+extra
    print('SPACE171',b,use,extra,bound,flush=True)
    assert bound<1024000000000
def cell(t,n):return ROOT/t/f'scan{n}'
def verify(t,n):
    d=cell(t,n)
    a=R.verify(d)
    q=a['request']
    assert q['tag']==t and q['scan']==n and q['program']==P and q['source']==U.PIN
    assert q['readout']==U.P and q['tetra']==C.P
    b=read(U.ROOT/f'scan{n}/sealed.json',read(U.ROOT/'all-sealed.json',U.PIN)[str(n)])
    s=read(U.ROOT/f'scan{n}/Pile/verified.json',b['cells']['Pile'])
    assert q['seal']==b['cells']['Pile'] and q['model']==s['field']['sha'] and q['median']==s['files']['median.npz']
    if t=='A':assert s['mesh']['sha']==a['mesh']['sha']==sha(U.ROOT/f'scan{n}/Pile/surface.ply')
    else:assert (d/'surface.kply').is_file()
    return a
def unpack(t,n,f):
    a=verify(t,n)
    if t=='A':
        raw=(U.ROOT/f'scan{n}/Pile/surface.ply').read_bytes()
    else:raw=Z.decode_ply((cell(t,n)/'surface.kply').read_bytes())
    assert hashlib.sha256(raw).hexdigest()==a['mesh']['sha']
    with R.produce(f) as out:out.write(raw)
    match(f,a['mesh']['sha'])
    return f
def require(s,t):
    return dict(scan=s['n'],tag=t,source=U.PIN,program=P,readout=U.P,tetra=C.P,seal=s['seal'],model=s['field'],
       median=s['med'],views=U.VIEWS,mask=False,refit=False)
def commit(s,t,w,pair,info):
    n=s['n'];d=cell(t,n);req=require(s,t)
    if (d/'verified.json').is_file():
        assert verify(t,n)['request']==req
        return
    files=[]
    tmp=w/(t+'.ply')
    if t=='A':rec=U.baseline(s,tmp)
    else:
        x,f=pair
        assert x.ndim==f.ndim==2 and x.shape[1]==f.shape[1]==3 and f.min()>=0 and f.max()<len(x)
        assert np.isfinite(x).all() and f.dtype.kind in 'iu'
        need=24*x.shape[0]+13*f.shape[0]+4096
        assert need<500000000
        safequota(need)
        rec=M.write_mesh(tmp,[(x.astype('f8',copy=False),f.astype('i4',copy=False))])
        raw=tmp.read_bytes();encoded=Z.encode_ply(raw)
        assert Z.decode_ply(encoded)==raw
        packed=d/'surface.kply'
        with R.produce(packed) as fd:fd.write(encoded)
        assert Z.decode_ply(packed.read_bytes())==raw
        files.append(packed)
    rec={k:rec[k] for k in ('vertices','faces','sha')}
    rec['bytes']=tmp.stat().st_size
    assert sha(tmp)==rec['sha'] and rec['vertices']>0 and rec['faces']>0
    R.put(d/'readout.json',info)
    files.append(d/'readout.json')
    R.seal(d,req,files,mesh=rec,gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),peak=int(torch.cuda.max_memory_allocated()))
    verify(t,n)
    print('BUILT171',t,n,rec['vertices'],rec['faces'],sum(f.stat().st_size for f in files),sha(d/'verified.json'),flush=True)
def build(n,targets):
    safequota()
    s=U.get(n)
    todo=[]
    for t in targets:
        d=cell(t,n)
        if (d/'verified.json').is_file():verify(t,n)
        else:todo.append(t)
    def begin():
        gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        return U.timepoint()
    if 'A' in todo:
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='a171-') as tmp:
            start=begin()
            commit(s,'A',Path(tmp),None,dict(identity=True,original=sha(s['x'])))
            print('TIME171',n,'A',U.timepoint()-start,flush=True)
    joint=[t for t in todo if t in U.LABELS]
    if joint:
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='tsdf171-') as tmp:
            start=begin();w=Path(tmp)
            engine=U.engine(w)
            U.check_dual();U.synthetic_projection(engine)
            for t,geom,note in U.joint(s,engine,joint):
                with TemporaryDirectory(dir=w,prefix='surface-') as scratch:
                    commit(s,t,Path(scratch),geom,note)
                del geom
            print('TIME171',n,joint,U.timepoint()-start,flush=True)
    for t,fn in [('B0',lambda x:U.open3d_standard(s)),('C',lambda x:C.tetra(s,x/'tet'))]:
        if t not in todo:continue
        safequota()
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='base171-') as tmp:
            start=begin();w=Path(tmp);geom,note=fn(w)
            seconds=U.timepoint()-start
            commit(s,t,w,geom,dict(note,extraction_s=seconds))
            print('TIME171',n,t,seconds,U.timepoint()-start,flush=True)
            del geom
    for t in targets:verify(t,n)
    print('DONE171',n,*targets,flush=True)
def main(group,slot,tasks):
    assert group in ('dev','more','all') and slot in (0,1)
    assert slot==int(os.environ['CUDA_VISIBLE_DEVICES']) and torch.cuda.device_count()==1 and 'A100' in torch.cuda.get_device_name()
    todo=tasks.split(',') if tasks!='all' else list(TAGS)
    assert set(todo)<=set(TAGS) and len(set(todo))==len(todo)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    scans=(SCANS[:4] if group=='dev' else SCANS[4:] if group=='more' else SCANS)[slot::2]
    marks={}
    for n in scans:
        build(n,todo)
        marks[str(n)]={t:sha(cell(t,n)/'verified.json') for t in todo}
    path=ROOT/f'{group}-{slot}-{"_".join(todo)}.json'
    R.put(path,marks);print('SEALED171',group,slot,sha(path),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':
        U.check()
    else:main(sys.argv[1],int(sys.argv[2]),sys.argv[3])

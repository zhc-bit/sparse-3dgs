"""Post-hoc R170 sensitivity. Never alter an original author file.
Read the original point stream in order and retain only rows with every float finite.
No fitting, replacement, adjustment, native extraction or selection. Results separate.
"""
from pathlib import Path
import os,sys,hashlib,re,gc
from tempfile import TemporaryDirectory
from unittest.mock import patch
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path.insert(0,str(J/'src/97093d8ca0fe2341bd26bc3886a5c23c8bc56f42'))
import r170_geo as G
from r170_geo import R,C,sha,read,match,np,SCANS,BASE
P=sha(Path(__file__).resolve())
assert G.P=='55e94ee264be6198deb66f884a96475279cb9e32532613c443dc69382b07649d'
ROOT=BASE/'sensitivity'
def isolate(n,x,s,f):
    match(x,s['model'])
    raw=x.read_bytes()
    k=raw.index(b'end_header\n',0,8192)+11
    data=raw[k:];head=raw[:k]
    lines=head.decode('ascii').splitlines()
    assert lines[:3]==['ply','format binary_little_endian 1.0','element vertex '+str(s['count'])]
    assert all(z.startswith('property float ') for z in lines[3:-1])
    names=[z.split()[-1] for z in lines[3:-1]]
    assert len(names)==len(set(names)) and set(names)==set(s['bad_fields'])
    a=np.frombuffer(data,dtype='<f4').reshape(s['count'],len(names))
    bad=~np.isfinite(a)
    assert dict(zip(names,map(int,bad.sum(0))))==s['bad_fields']
    ok=~bad.any(1);count=int(ok.sum())
    assert s['count']-count==s['nonfinite']>0
    ix=np.flatnonzero(ok).astype('<i8')
    raw2=a.view('u1').reshape(s['count'],-1)[ix].copy().tobytes()
    h=head.replace(lines[2].encode(),('element vertex '+str(count)).encode())
    with R.produce(f) as out:out.write(h);out.write(raw2)
    buf=f.read_bytes()[len(h):]
    assert buf==a[ok].tobytes() and np.isfinite(np.frombuffer(buf,'<f4')).all()
    match(x,s['model'])
    entry=dict(scan=n,program=P,source=s['model'],keep=count,total=s['count'],bad=s['nonfinite'],
        indexsha=hashlib.sha256(ix.tobytes()).hexdigest(),filtered=sha(f),counts=s['bad_fields'])
    print('SUBSET170',n,count,s['count'],entry['indexsha'],entry['filtered'],flush=True)
    return entry
def dry():
    for n in [65,69]:
        q=C.PLAN['rows'][str(n)]
        d=C.R.ROOT/q['receipt'];m=C.R.ROOT/q['model']
        s=read(d/'sealed.json')
        assert read(d/'request.json',s['req'])==q['request']
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='dp170-finitecheck-') as tmp:
            isolate(n,m/'point_cloud/iteration_10000/point_cloud.ply',s,Path(tmp)/'finite.ply')
def coverage(n,A):
    pred,t,b=G.view(n)
    assert not b['valid'] and t['invalid']>0 and n not in C.OLD
    sign,pc,y,s=C.dp(n)
    m=t['request']['pose']
    d=ROOT/f'pred/scan{n}';v=ROOT/f'views/scan{n}'
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='finite170-') as tmp:
        w=Path(tmp);f=w/'finite.ply'
        entry=isolate(n,pc,s,f)
        req=dict(entry,seal=sign,pose=m,pre=b['pred'])
        if not entry['keep']:
            R.put(d/'no-finite.json',req)
            return dict(valid=False,why='empty',proof=sha(d/'no-finite.json'))
        keep=entry['keep']
        if not (d/'verified.json').exists():
            with np.load(pred/'plane.npz',allow_pickle=False) as ar:ks,es,mask=[ar[k] for k in ('K','E','mask')]
            g=A.load_model(f,keep);z=[];rows=[]
            for idx,k,e in zip(C.VIEWS,ks,es):
                camera,meta=A.render(g,idx,k,e,m,672,504)
                depth=A.C.cpu(camera['z'])
                assert tuple(depth.shape)==(504,672) and np.isfinite(depth).all()
                z.append(depth);rows.append(dict(scan=n,**meta))
                del camera
            del g
            z=np.stack(z);cells={}
            R.table(d/'centers.csv',rows)
            with R.produce(d/'plane.npz') as out:np.savez_compressed(out,K=ks,E=es,z=z,mask=mask)
            for tag,plane in [('DPgridF',z),('DPsilF',np.where(mask,z,0))]:
                cells[tag]=C.grid(w/(tag+'.ply'),ks,es,plane)
            R.seal(d,req,[d/'centers.csv',d/'plane.npz'],cells=cells,invalid=0)
        data=R.verify(d,req)
        def proxy(key):
            assert key==n
            return sign,f,y,dict(s,count=keep,model=entry['filtered'],nonfinite=0)
        with patch.object(C,'dp',proxy),patch.object(C,'BASE',ROOT),patch.object(C,'P',P):
            C.views(n,A,data)
        assert R.verify(v)['request']['cloud']==entry['filtered']
        match(pc,s['model'])
        return dict(valid=True,view=sha(v/'verified.json'),pred=sha(d/'verified.json'),count=keep)
def observe():
    import torch
    A=C.setup();rows={}
    with torch.no_grad():
        for n in SCANS:
            p,s,b=G.view(n)
            if b['valid']:continue
            C.guard()
            rows[str(n)]=coverage(n,A)
            gc.collect();torch.cuda.empty_cache()
    R.put(ROOT/'ready.json',dict(rows=rows,program=P,parent=sha(BASE/'all.json')))
    print('FINITE170VIEW',len(rows),sha(ROOT/'ready.json'),flush=True)
def geo(tag):
    import torch
    assert tag in ('DPsilF','DPgridF')
    seq=read(ROOT/'ready.json')
    assert seq['program']==P and seq['parent']==sha(BASE/'all.json')
    done={}
    for key,row in seq['rows'].items():
        if not row['valid']:continue
        n=int(key);d=ROOT/f'pred/scan{n}'
        match(d/'verified.json',row['pred']);s=R.verify(d)
        cell=s['cells'][tag]
        req=dict(scan=n,tag=tag,program=P,source=row['pred'],seed=23,cell=cell)
        target=G.G/tag/f'summary/scan{n}'
        if not (target/'verified.json').exists():
            C.guard()
            with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='sensitive170-') as tmp:
                src=Path(tmp)/'surface.ply'
                with np.load(d/'plane.npz',allow_pickle=False) as ar:
                    ks,es,z,mask=[ar[k] for k in ('K','E','z','mask')]
                assert C.grid(src,ks,es,np.where(mask,z,0) if tag=='DPsilF' else z)==cell
                R.put(target/'prediction.json',req)
                G.score(n,tag,src,sha(target/'prediction.json'),req)
        R.verify(target,req);done[key]=sha(target/'verified.json')
        gc.collect();torch.cuda.empty_cache()
    R.put(G.G/tag/'subset.json',done)
    print('FINITESCORED',tag,len(done),sha(G.G/tag/'subset.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='check':dry()
    elif sys.argv[1]=='read':observe()
    else:geo(sys.argv[1])

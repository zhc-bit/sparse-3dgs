"""162. Generate frozen chart meshes exactly twice, then evaluate using archived DTU seed-23 scoring."""
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory
import sys,gc,torch,numpy as np,open3d as o
import r48_eval as Q
from r52_ms_rays import S,eng
from r53_build import B,J,R,k,T,sha,read,load
from experiments import r7_mesh as grid
P=sha(Path(__file__).resolve())
ROOT=J/'reports/162Exact'/P[:12]
SRC=J/'results/R157A'
PIN='351c373d51e81479a6112af0acec290efc05e42d6d9b71ce6058a293877fdecc'
ALL='7d65f8afd82c5aca7755e1c7f0e434e9b10064b184170a543ee18fe2af608f8e'
NAMES=['Pile','Short','Zero','FineFull','FineShort','FineZero','NoProp']
def write(d,x,f):
    if not d.exists():
        d.parent.mkdir(parents=True,exist_ok=True)
        obj=o.geometry.TriangleMesh(o.utility.Vector3dVector(np.asarray(x,dtype='f8')),o.utility.Vector3iVector(np.asarray(f,dtype='i4')))
        tmp=d.with_name('forming.ply')
        assert o.io.write_triangle_mesh(str(tmp),obj,write_ascii=False,compressed=False,write_vertex_normals=False)
        tmp.replace(d)
    obj=o.io.read_triangle_mesh(str(d))
    assert np.array_equal(np.asarray(obj.vertices),x) and np.array_equal(np.asarray(obj.triangles),f)

def input157(n):
    p=SRC/f'scan{n}';v=read(SRC/'all.json',ALL)[str(n)]
    R.match(p/'verified.json',v);r=R.verify(p)
    _,w,h=B.inputs(n)
    assert r['request']['program']==PIN and r['request']['front']==h
    z=load(p/'full.npz')['hit'];idx=load(p/'index.npz')['id']
    assert z.shape==(len(NAMES),3,504,672) and np.isfinite(z).all()
    assert np.array_equal(z.reshape(len(NAMES),-1)[:,idx],load(p/'C012.npz')['hit'])
    return w,z,v
def make(n,name,w,z,v,path):
    dep=z[NAMES.index(name)]
    x,f=grid.merge(k.grid(w,dep*.001))
    write(path/'surface.ply',x,f)
    return dict(scan=n,name=name,model=v,depth=k.rawsha(dep),mesh=sha(path/'surface.ply'),faces=len(f),points=len(x))
def check_copy(n,name,v,d,row):
    w2,z2,h=input157(n)
    assert h==v
    r=make(n,name,w2,z2,h,d/'verify')
    assert row==r and (d/'surface.ply').read_bytes()==(d/'verify/surface.ply').read_bytes()
    assert d.resolve()==d and (J/'tmp') in d.parents
def thaw(n,name):
    lock=read(ROOT/'frozen.json')
    assert lock['code']==P and lock['source']==ALL
    d=ROOT/'restored'/f'scan{n}'/name
    assert d.resolve()==d
    r=make(n,name,*input157(n),d)
    assert r==lock['rows'][f'{n}/{name}']
    print('RESTORED',d,r['mesh'])
def guard():
    path=J/'logs/157duA.log'
    assert path.with_suffix('.rc').read_text().strip()=='0'
    assert int(path.read_text().split()[0])+560000000+260000000*6+280000000+160000000<=1024000000000
    assert (J/'tmp').resolve()==J/'tmp'
    assert sha(Path(Q.__file__).resolve())=='5fff4b67e9b8696bebb601aa751e02ddddbeccdb5c1b74ee6f3e6083f69c0755'
def build():
    rows={}
    for n in S.DEV:
        w,z,v=input157(n)
        for name in NAMES:
            with TemporaryDirectory(dir=J/'tmp',prefix='pairs162-') as folder:
                d=Path(folder);row=make(n,name,w,z,v,d)
                check_copy(n,name,v,d,row)
                rows[f'{n}/{name}']=row
                print('FROZEN162',n,name,row['faces'],row['mesh'],flush=True)
    assert len(rows)==28
    R.put(ROOT/'frozen.json',dict(code=P,source=ALL,rows=rows,seed=23))
    print('SEALED162',sha(ROOT/'frozen.json'),flush=True)
def check():
    pin=sha(ROOT/'frozen.json');lock=read(ROOT/'frozen.json',pin)
    assert lock['code']==P and lock['source']==ALL and lock['seed']==23
    rows=[];keys=['keep','d2s_keep','s2d_keep','F1','F5','cap20']
    for n in S.DEV:
        w,z,v=input157(n)
        for name in NAMES:
            line=lock['rows'][f'{n}/{name}']
            with TemporaryDirectory(dir=J/'tmp',prefix='dtueval162-') as folder:
                d=Path(folder)
                assert line==make(n,name,w,z,v,d)
                def prediction(m,h):
                    assert m==n and h==pin and sha(d/'surface.ply')==line['mesh']
                    return line,d
                dst=ROOT/'eval'/name
                Q.A.route(dst,{n:None},pin)
                with patch.object(Q.A.E,'prediction',prediction):
                    a=Q.measured(dst,n,pin)
                check_copy(n,name,v,d,line)
                assert a['mesh']==line['mesh']
                rows.append(dict(scan=n,name=name,**{i:float(a[i]) for i in keys}))
                print('CD162',n,name,a['keep'],a['F1'],flush=True)
            gc.collect();torch.cuda.empty_cache()
        R.table(ROOT/f'partial-{n}.csv',[a for a in rows if a['scan']==n])
    avg=S.summaries(rows,['name'],keys)
    values=lambda name:np.array([[x[k] for k in keys] for x in rows if x['name']==name])
    tests=[]
    for a,b in [('Short',v) for v in NAMES if v!='Short']+[('NoProp','FineShort')]:
        d=(values(b)-values(a))*np.array([1,1,1,-1,-1,1])
        cd=d[:,0]
        tests.append(dict(first=a,other=b,**dict(zip(keys,d.mean(0).tolist())),wins=int((cd>0).sum()),loo=float((cd.sum()-cd.max())/3.),worst=float(cd.min())))
    dest=ROOT/'summary';payload=dict(rows=rows,avg=avg,tests=tests)
    for name,tab in payload.items():S.compact(dest/'short',name,list(tab[0]),tab,7)
    S.record(dest,dict(code=P,source=pin),payload)
@torch.no_grad()
def main():
    assert __debug__
    eng.setup();k.precise();torch.set_num_threads(2)
    if sys.argv[1]=='restore':
        n=int(sys.argv[2]);key=sys.argv[3]
        assert n in S.DEV and key in NAMES
        return thaw(n,key)
    guard()
    assert sys.argv[1] in ('build','check')
    (build if sys.argv[1]=='build' else check)()
if __name__=='__main__':main()

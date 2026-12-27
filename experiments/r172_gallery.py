"""Fixed-camera 9-sample flat-shaded mesh plates, read only after per-mesh evaluation.
No smoothing, foreground cutout, hole filling or image inputs. Output z is from the actual triangular surfaces.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from statistics import fmean
import sys,os,time,gc,math,hashlib,csv
import numpy as np, cv2,torch
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path[:0]=[str(J/'src'/v) for v in ('f18358b701d27a0b2f1a68829bea9118d315583d','1c299b9c5d2eeee0ad8693357baf4cb7afd44026')]
import r171_measure as A,r172_measure as M
from r171_measure import R,O,sha,match,read,SCANS
assert A.P=='fbeedf5e9b73e1d201dfe3dfb19402adef98df982ba8d1f787b19b261e17769a' and M.P=='7fc8201e82c258101080daa47eeb36c6d8c70beb41a64196ffbe1f86779af35c' and O is M.O
P=sha(Path(__file__))
ROOT=J/'reports/171/paper'/P[:12]
W,H=1600,1200
SHOW=('A','T','C','E','F','P','L','B0','B','D','H')
def save(p,x):
    ok,d=cv2.imencode('.png',x,[cv2.IMWRITE_PNG_COMPRESSION,5]);assert ok
    with R.produce(p) as f:f.write(d.tobytes())
    assert np.array_equal(cv2.imread(str(p),cv2.IMREAD_UNCHANGED),x)
def draw(eng,x,f,K,E,scale):
    h=x@E[:3,:3].T+E[:3,3];p=h@K.T
    p[:,:2]=scale*(p[:,:2]/p[:,2:].clamp_min(.001)+.5)-.5
    z,owner,_=O.raster(eng,p,f,H*scale,W*scale)
    ok=owner<len(f);tri=f.long()
    a=h[tri[:,0]];b=h[tri[:,1]];c=h[tri[:,2]]
    n=torch.nn.functional.normalize(torch.cross(b-a,c-a,dim=1),dim=1)
    n=torch.where((n*a).sum(1,keepdim=True)>0,-n,n)
    key=torch.nn.functional.normalize(O.T([-.46,-.61,-.79]),dim=0)
    fill=torch.nn.functional.normalize(O.T([.85,.35,-.45]),dim=0)
    light=.18+.63*(n@key).clamp_min(0)+.12*(n@fill).clamp_min(0)+.07*(1+n[:,2]).square()
    gray=torch.full_like(z,250.)
    gray[ok]=235.*light.clamp(0,1)[owner[ok].long()]
    result=gray.view(H,scale,W,scale).mean((1,3)).round().byte()
    center=(gray[scale//2::scale,scale//2::scale]+.5).byte()
    return O.arr(result),O.arr(center),float(ok.float().mean()),float(light.mean())
def one(n,slot,engine):
    out=ROOT/f'scan{n}'
    if (out/'verified.json').exists():R.verify(out);return
    A.B.safequota()
    bb,_=O.bank(n)
    cams=[(v,O.T(k),O.T(e)) for v,k,e,*_ in bb if v in O.DRAW]
    del bb
    assert sorted(v for v,_,_ in cams)==sorted(O.DRAW)
    files=[];rows=[]
    for t in SHOW:
        u=A if t in A.B.TAGS else M
        s=u.verify(n,t);q=u.B.verify(t,n)
        assert q['mesh']['sha']==s['mesh']
        with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='gallery-') as tmp:
            if t=='T':
                ply=out/f'DTU{n:03d}_Pile_T_m.ply'
                u.B.unpack(t,n,ply);files.append(ply)
            elif t=='A':ply=match(u.B.U.ROOT/f'scan{n}/Pile/surface.ply',s['mesh'])
            else:
                ply=Path(tmp)/'view.ply'
                u.B.unpack(t,n,ply)
            x,f=O.readgeo(ply)
        X=O.T(x);F=O.T(f,torch.int32)
        del x,f
        for v,k,e in cams:
            raw=u.D/t/f'summary/scan{n}/views/v{v}/clay.png'
            old=cv2.imread(str(raw),cv2.IMREAD_GRAYSCALE)
            gray,center,cover,l=draw(engine,X,F,k,e,3)
            err=np.abs(center.astype('i4')-old.astype('i4'))
            assert np.isfinite(gray).all() and float((err>3).mean())<.003
            img=out/f'v{v}'/(t+'.png')
            save(img,gray);files.append(img)
            rows.append(dict(n=n,tag=t,v=v,mesh=s['mesh'],faces=s['faces'],vertices=s['vertices'],fg_miss=s['fg_miss_pct'],CD=s['keep'],F1=s['F1'],
                samples=9,w=W,h=H,visible=cover,aa_center_mae=float(err.mean()),center_over3=float((err>3).mean()),pose_source=str(raw.relative_to(J)),
                original=sha(raw),file=str(img.relative_to(out)),sha=sha(img),source=str(u.B.cell(t,n).relative_to(J))))
        del X,F
        print('FIGURE172',n,t,round(cover,5),float((err>3).mean()),flush=True)
    assert len(rows)==22
    R.table(out/'manifest.csv',rows)
    R.seal(out,dict(n=n,cameras=list(O.DRAW),program=P,obs=O.P,aa=3,methods=list(SHOW),device=slot),files+[out/'manifest.csv'])
    R.verify(out)
    print('PAPER172',n,sha(out/'verified.json'),flush=True)
if __name__=='__main__':
    slot=int(sys.argv[1]);assert slot in (0,1) and int(os.environ['CUDA_VISIBLE_DEVICES'])==slot
    torch.set_num_threads(3);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='clay172-') as tmp:
        engine=O.engine(Path(tmp))
        for n in SCANS[:4][slot::2]:
            one(n,slot,engine);gc.collect();torch.cuda.empty_cache()

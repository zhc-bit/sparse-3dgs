"""Render existing original DTU paper meshes, no prediction, metric pass or re-selection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,sys,os,gc
J=Path(os.environ['J'])
assert __debug__ and J==Path('/UNICOMFS/sysu_xdliang_5/VRLab/sparse-round48/job-26122025') and J.resolve()==J
sys.path.insert(0,str(J/'src/3bed80ca39939de90ab10cad3fd500ff58c59704'))
from r172_gallery import P as G,ROOT as DEVOUT,A,R,O,read,match,sha,save,draw,torch,cv2,np,SCANS
assert G=='5eb7ad5e3afd982f261a15a48801102fa2c04d17c917a4ed5afc5b124c3329fd'
P=sha(Path(__file__))
ROOT=J/'reports/171/original'/P[:12]
k=read(J/'results/52/build/all-sealed.json','cb41d38c04a0b1e3d4409604792f775a9003a83c40ba07b2d8879da1711c7dc8')['dtu']
b=read(J/'results/R168A/all-sealed.json',A.B.U.PIN)
with match(J/'reports/52/geometry/all.csv','a0670206418cdc87592bac1ab2e0aacb2bae4a7c44f79cdd03501653c37068db').open() as f:
    old={int(row['scan']):row for row in csv.DictReader(f) if row['tag']=='K5'}
def image(n,t):
    if t=='K5':
        a=k[str(n)]['meshes'][t]
        path=match(R.ROOT/a['path'],a['sha']);row=old[n]
    else:
        folder=J/f'results/R168A/scan{n}'
        c=read(folder/'sealed.json',b[str(n)])
        d=read(folder/t/'verified.json',c['cells'][t])
        path=match(folder/t/'surface.ply',d['mesh']['sha'])
        ref=J/'reports/168/c955a419a7c7'/t
        q=read(ref/'scores.json')
        assert q['request']['pin']==A.B.U.PIN
        with match(ref/f'joint-{n}.csv',q['items'][str(n)]).open() as f:row,=csv.DictReader(f)
    assert row['mesh']==sha(path)
    return path,row
def run(slot):
    assert int(os.environ['CUDA_VISIBLE_DEVICES'])==slot and slot in (0,1)
    torch.set_num_threads(3);cv2.setNumThreads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    with TemporaryDirectory(dir=R.checked(J/'tmp'),prefix='paper-') as tmp:
        eng=O.engine(Path(tmp))
        for n in SCANS[slot::2]:
            A.B.safequota()
            dest=ROOT/f'scan{n}'
            if (dest/'verified.json').exists():
                R.verify(dest);continue
            bank,_=O.bank(n)
            cams=[(v,O.T(K),O.T(E)) for v,K,E,*_ in bank if v in O.DRAW]
            del bank
            rows=[];files=[]
            for t in ('K5','MeanPile','Pile'):
                src,r=image(n,t)
                x,f=O.readgeo(src);X=O.T(x);F=O.T(f,torch.int32)
                for v,K,E in cams:
                    gray,_,cover,_=draw(eng,X,F,K,E,3)
                    file=dest/f'v{v}'/(t+'.png')
                    save(file,gray);files.append(file)
                    if t=='Pile' and n in SCANS[:4]:
                        cmp=DEVOUT/f'scan{n}/v{v}/A.png'
                        ref=cv2.imread(str(cmp),0)
                        assert np.mean(np.abs(ref.astype('i4')-gray))<.02
                    rows.append(dict(n=n,v=v,tag=t,CD=r['keep'],F1=r['F1'],source=str(src.relative_to(R.ROOT)),mesh=r['mesh'],
                        image=str(file.relative_to(dest)),sha=sha(file),vertices=len(x),faces=len(f)))
                del x,f,X,F
            assert len(files)==6
            R.table(dest/'manifest.csv',rows)
            R.seal(dest,dict(n=n,cameras=list(O.DRAW),program=P,shader=G,samples=9,slot=slot),files+[dest/'manifest.csv'])
            R.verify(dest)
            print('ORIGINAL172',n,sha(dest/'verified.json'),sum(x.stat().st_size for x in files),flush=True)
            gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':run(int(sys.argv[1]))

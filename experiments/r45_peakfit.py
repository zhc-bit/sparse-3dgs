"""Fit the fixed masked-window probes without reading any referee files."""
from . import r45_masking as M
from .r45_masking import P,R,rec,SOURCES,path,meta,np,cv2,argparse
import time
PINS={"24":"5d4d7c74817920c3e2f32a5c5e7284d86e05a9c84de6a36e4fceb1da687e0295","37":"c974d512965d64934e311301b98acb70280036aa291396f820f8e2ce7b7c4d8d","40":"4a87475cf5e4096110cc76ca3fe8320e11ab54a4b0db53c2550f8111ef76bea0","106":"b3af35e8adeb163319f58b7c8417c19196027aa14ea3f280a21934e71e501614"}
GRID=np.arange(-48,49,dtype='f8')*.00025
def load(n):
    p=path(n,'blind1','45A-masking')
    rec.match(p/'verified.json',PINS[str(n)]);row=rec.verify(p)
    with np.load(p/'audit.npz',allow_pickle=False) as f:pts=f['centres']
    assert len(pts)==row['summary']['chosen']
    k,e,im,_=R.eq.gettrip(n,'K')
    return pts,k.astype('f8'),e.astype('f8'),im
def make(pt,e):
    d=pt-P.center(e);d/=np.linalg.norm(d);r=e[:3,:3]
    a,b=np.meshgrid(np.arange(-4,5)*.0008,np.arange(-4,5)*.0008)
    return pt+(a.reshape(-1,1)*r[0]+b.reshape(-1,1)*r[1]),d
def profile(planes,k,e,pics):
    src=[]
    for i in (0,2):
        uv,z=P.project(planes.reshape(-1,3),k[i],e[i])
        assert z.min()>.1 and uv.min()>=0 and (uv<np.array([1551,1163])).all()
        src.append(M.samples(pics[i],uv.reshape(len(planes),81,2)))
    return M.score(*src)
def dest(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(45)/'results'/'45A-peakfit'/tag)
def run(tag):
    d=dest(tag);req=dict(tag=tag,grid_mm=(GRID*1000.).tolist(),stamps=PINS,fit=[22,28],generated=0,**meta(__file__,M.__file__,R.eq.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);t=time.monotonic();fitted=[];curves=[];textures=[]
    for n in rec.DEV:
        pts,k,e,pics=load(n);pics[1]=None
        for j,pt in enumerate(pts):
            center,v=make(pt,e[1]);s,t0=profile(center+GRID[:,None,None]*v,k,e,pics)
            assert s.shape==t0.shape==(97,) and np.isfinite(s).all()
            i=int(np.argmax(s));away=abs(GRID-GRID[i])>=.006-1.e-12
            gap=float(s[i]-s[away].max())
            good=s[i]>=.8 and gap>=.04 and t0[i]>=.02 and i not in (0,96)
            fitted.append(dict(scan=n,task=j,index=i,step_mm=GRID[i]*1000.,ncc=s[i],gap=gap,texture=t0[i],accepted=int(good)))
            curves.append(s);textures.append(t0)
        print('PEAKS45',n,len(pts),sum(x['accepted'] for x in fitted if x['scan']==n),flush=True)
    assert len(fitted)==56
    with rec.produce(d/'fit.npz') as f:np.savez_compressed(f,correlation=np.stack(curves),contrast=np.stack(textures))
    rec.table(d/'frozen.csv',fitted)
    rec.seal(d,req,[d/x for x in ('request.json','frozen.csv','fit.npz')],seconds=time.monotonic()-t)
    rec.verify(d,req);print('PEAKS_FROZEN',tag,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);a=p.parse_args()
    cv2.setNumThreads(1);run(a.tag)

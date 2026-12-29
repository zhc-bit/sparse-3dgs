"""Read-only connected gap report using a sealed DTU 69 shading replay."""
import os,hashlib,json
from pathlib import Path
from types import ModuleType
j=Path(os.environ['J'])
f=Path(os.environ['SNOW'])
assert __debug__ and f.resolve()==f and j in f.parents and j.is_absolute()
assert hashlib.sha256(f.read_bytes()).hexdigest()==os.environ['SNOW_SHA']
r=ModuleType('snow')
r.__file__=str(f)
exec(compile(f.read_bytes(),str(f),'exec'),vars(r))
s=r.load_scene(j)
cv,np=r.cv,r.np
panels=[]
rows=[]
out=r.safe(j,j/'out/snowgaps-r1')
out.mkdir()
for idx in (0,60,180):
    m=r.render(s,idx)
    mask=m['mask']
    ref=cv.imread(str(s.root/'review'/f'mesh_{idx:03}.png'),0)
    assert cv.absdiff(ref,m['flat']).mean()<.04
    count,labels,stats,centres=cv.connectedComponentsWithStats((mask<3).astype('u1'),connectivity=8)
    internal=np.ones(count,bool)
    internal[0]=False
    for border in (labels[0],labels[-1],labels[:,0],labels[:,-1]):
        internal[border]=False
    sums=[np.bincount(labels[mask==k],minlength=count) for k in range(3)]
    def partition(valid):
        return [int(x[valid].sum()) for x in sums]
    gaps=[]
    for i in np.argsort(-stats[:,4]):
        if not internal[i] or stats[i,4]<40:
            continue
        gaps.append(dict(xywh_area=stats[i].tolist(),missing_by_stage=[int(x[i]) for x in sums]))
    print('GAPS',idx,int(internal.sum()),partition(internal),gaps[:6],flush=True)
    rows.append(dict(frame=idx,stats=m['stats'],holes=int(internal.sum()),pixels=partition(internal),large=gaps))
    if idx==0:
        img=cv.cvtColor(m['flat'],cv.COLOR_GRAY2BGR)
        col=[(63,85,216),(13,164,235),(190,128,25)]
        for k in range(3):
            img[internal[labels]&(mask==k)]=col[k]
        header=np.full((100,1600,3),255,'u1')
        for i,text in enumerate(['No raw triangle','Silhouette filter','Density cleanup']):
            x=75+510*i
            cv.circle(header,(x,50),12,col[i],-1,cv.LINE_AA)
            cv.putText(header,text,(x+27,62),cv.FONT_HERSHEY_SIMPLEX,1.04,(32,32,32),2,cv.LINE_AA)
        assert cv.imwrite(str(out/'holes.png'),np.vstack([header,img]))
report=dict(script=r.sha(Path(__file__)),renderer=r.sha(f),inputs=s.pins,
            scope='Enclosed 8-connected uncovered centre rays only. Excludes outside-connected gaps. Not a GT error count.',
            order=['no_raw_mesh','silhouette_removed','density_cleanup_removed'],frames=rows,map=r.sha(out/'holes.png'))
(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('VERIFIED_GAPS',r.sha(out/'summary.json'))

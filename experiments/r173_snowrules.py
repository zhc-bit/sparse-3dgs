"""Frozen scan 69 geometry, sensitivity of the DISPLAY selector only.
Uses archivable global policies, no hole-specific modifications or inpainting."""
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
h,c=r.module(j,'HOUSE',r.HOUSE),r.module(j,'CLEAN',r.CLEAN)
out=r.safe(j,j/'out/snowrules-r1')
out.mkdir()
# Recover exact double coordinates from the previously verified scored PLY.
inv=json.loads((s.root/'manifest/inventory.json').read_bytes())
ply=r.safe(j,Path(inv['field'])/'surface.ply')
assert r.sha(ply)==inv['files']['surface.ply']
with ply.open('rb') as fp:
    for _ in range(32):
        if fp.readline().strip()==b'end_header':
            break
    x=np.fromfile(fp,dtype='<f8',count=s.x.size).reshape(s.x.shape)
assert np.array_equal(x.astype('f4'),s.x)
fg=json.loads((s.root/'manifest/build.json').read_bytes())['foreground']
cfg=fg['vertices']['config']
obs=json.loads((s.root/'review/projection.json').read_bytes())
votes=np.zeros(len(x),'i4')
margin=np.zeros(len(x))
for n in r.VIEWS:
    img=j/f'data/small_overlap/scan69/images/{n:04d}.png'
    assert r.sha(img)==fg['sources'][str(n)]['sha256']
    q=cv.resize(cv.imread(str(img),-1)[:,:,3],(1600,1200))>=128
    assert h.digest(q)==fg['sources'][str(n)]['support']
    dist=cv.distanceTransform((~q).astype('u1'),cv.DIST_C,3)
    K,E=(np.array(obs[str(n)][k]) for k in ['K','E'])
    loc=x@E[:3,:3].T+E[:3,3]
    p=loc@K.T
    u,v=np.rint(p[:,:2]/np.maximum(p[:,2:],.001)).astype('i4').T
    ok=(u>=0)&(u<1600)&(v>=0)&(v<1200)&(loc[:,2]>.01)
    votes[ok]+=q[v[ok],u[ok]]
    margin[ok]=np.maximum(margin[ok],dist[v[ok],u[ok]])
assert fg['recipe']['tolerance_px']==4 and cfg['minimum']==12
policies={'original':(4,False,12),'pad8':(8,False,12),'pad12':(12,False,12),
          'two':(4,True,12),'two6':(4,True,6)}
def change(tol,majority,dense):
    keep=(votes>0)&(margin<=tol)
    if majority:
        keep|=votes>=2
    mask=keep[s.f].all(1)
    ids=np.unique(s.f[mask])
    accepted,_=c.support(x[ids],cfg['cell_mm'],dense)
    keep[:]=False
    keep[ids[accepted]]=True
    faces=keep[s.f].all(1)
    tri=s.f[faces]
    a,b,cc=x[tri].transpose(1,0,2)
    n=np.cross(b-a,cc-a)
    v=np.zeros_like(x)
    for t in range(3):
        for k in range(3):
            v[:,k]+=np.bincount(tri[:,t],weights=n[:,k],minlength=len(x))
    v/=np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-16)
    return r.NS(**dict(vars(s),normal=v.astype('f4'),stage=mask.astype('u1')+faces.astype('u1')))
shots=(0,60,180)
refs={}
panels={i:[] for i in shots}
records={}
for key,rule in policies.items():
    alt=change(*rule)
    if key=='original':
        assert np.array_equal(s.stage,alt.stage) and np.array_equal(s.normal,alt.normal)
    assert np.all(alt.stage[s.stage==2]==2)
    rec=records[key]=dict(config=rule,face_set=h.digest(alt.stage==2),added_faces=int((alt.stage==2).sum()-(s.stage==2).sum()),frames=[])
    for i in shots:
        m=r.render(alt,i)
        mask=m['mask']==3
        if key=='original':
            count,l,st,_=cv.connectedComponentsWithStats((~mask).astype('u1'),connectivity=8)
            inside=np.ones(count,bool)
            inside[0]=False
            for border in (l[:,0],l[:,-1],l[0],l[-1]):
                inside[border]=False
            far=cv.distanceTransform((~mask).astype('u1'),cv.DIST_C,3)>3
            refs[i]=(mask,l,inside[l],far,st)
        old,l,inside,far,st=refs[i]
        added=mask&~old
        assert not (old&~mask).any()
        sizes=[]
        for xx,yy in [(325,557),(485,504),(710,479)] if i==0 else []:
            comp,=np.flatnonzero((st[:,0]==xx)&(st[:,1]==yy))
            sizes.append([int(st[comp,4]),int(((l==comp)&added).sum())])
        row=dict(frame=i,interior_added=int((added&inside).sum()),outside_added=int((added&~inside).sum()),
                 outside_far=int((added&~inside&far).sum()),regions=sizes)
        rec['frames'].append(row)
        print(key,row,flush=True)
        if i==0:
            assert cv.imwrite(str(out/(key+'.png')),m['phong'])
        plate=cv.resize(m['phong'],(640,480),interpolation=cv.INTER_AREA)
        label=np.full((55,640),255,'u1')
        cv.putText(label,key+'   /   '+str(i),(28,34),cv.FONT_HERSHEY_SIMPLEX,.86,24,2,cv.LINE_AA)
        panels[i].append(np.vstack([label,plate]))
assert cv.imwrite(str(out/'compare.png'),np.vstack([np.hstack(panels[i]) for i in shots]))
report=dict(records=records,pins=s.pins,script=r.sha(Path(__file__)),renderer=r.sha(f),contact=r.sha(out/'compare.png'),
            scope='No changes to the original triangles or geometry. Missing rays are not labelled reconstruction errors.')
(out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
print('VERIFIED_RULES',r.sha(out/'summary.json'))

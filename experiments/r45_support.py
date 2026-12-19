"""45C6. Real-view neighbourhoods only. All source geometry is read before any diffusion or reference-depth result."""
from . import r45_stereovis as S,r45_withdraw as W
from .r45_withdraw import H,B,P,R,rec,meta,np,cKDTree,argparse,SOURCES,time,Path
from .r45_stereovis import Epi,L,rk
def home(tag,stage):
    assert tag.isalnum() and stage in ('support','bridge','bridge-eval')
    return rec.checked(rec.base(45)/'results'/('45C-'+stage)/tag)
def pull(n):
    d=Epi.book('stereo1');rec.match(d/'verified.json',S.STEREO)
    p=Epi.folder(n,'stereo1');rec.match(p/'verified.json',rec.verify(d)['request']['book'][str(n)])
    q=rec.verify(p);ep=rk.arr(p/'stereo.npz');assert L.digest(ep)==q['identity']
    assert q['request']['scan']==n and list(SOURCES)==[22,25,28]
    k,e,images,source=Epi.pull(n)
    assert source==q['request']['source'] and all(im.shape[:2]==(1164,1552) for im in images)
    sensor,outer=R.src.camera(n,SOURCES)
    np.testing.assert_allclose(e,outer,rtol=0.,atol=3.e-6)
    assert not np.array_equal(sensor,k)
    sides=[]
    for key,a,b,which in [(28,0,1,'B'),(22,1,2,'A')]:
        get=lambda v:ep[f'r{key}_'+v]
        x,ok,err,angle=Epi.triangulate(a,b,get('pointsA'),get('pointsB'),k,e)
        np.testing.assert_allclose(get('x'),x,atol=2.e-6,rtol=0.)
        assert np.array_equal(get('good'),ok)
        pix=get('points'+which)[ok];orig,z=P.project(x[ok],k[1],e[1])
        assert (np.linalg.norm(orig-pix,axis=1)<=1.).all()
        assert (get('mutual')[ok]<=1.).all() and (get('ncc')[ok]>=.799999).all()
        sides.append((pix,z))
    return k,e,sides
def median(z,w):
    k=np.argsort(z,kind='stable')
    return z[k[np.searchsorted(np.cumsum(w[k]),.5*w.sum())]]
def depth(pix,z,uv):
    assert pix.shape==(len(z),2) and np.all(z>0)
    rows=[]
    for v,ids in zip(uv,cKDTree(pix).query_ball_point(uv,6.,return_sorted=True)):
        d=np.sum((pix[ids]-v)**2,axis=1)
        if len(ids):
            u=z[ids];w=1./(1.+d);y=median(u,w);s=median(abs(u-y),w)
            near=np.sqrt(d.min());good=len(ids)>=3 and near<=3. and s<=.002
        else:
            near=y=s=-1.;good=False
        rows.append([len(ids),near,y,s,int(good)])
    return np.array(rows,dtype='f8')
def combine(a,b):
    za,zb=a[:,2],b[:,2];u,v=a[:,4]>0,b[:,4]>0
    dual=u&v;conflict=dual&(abs(za-zb)>.005)
    count=u.astype(int)+v.astype(int)
    obs=(u|v)&~conflict
    z=(u*za+v*zb)/np.maximum(1,count)
    mad=(u*a[:,3]+v*b[:,3])/np.maximum(1,count)
    return dict(dual=(dual&obs).astype(int),clash=conflict.astype(int),valid=obs.astype(int),
        stereo=np.where(obs,z,0.),mad=np.where(obs,mad,-1.))
def test():
    pix=np.array([[0,0],[0,1],[-1,0],[0,2],[5,0]],float)
    a=depth(pix,np.array([1.,1.,1.,1.2,1.5]),np.array([[0,0],[20,20],[8.1,0]]))
    assert a[0].tolist()==[5.,0.,1.,0.,1.] and a[1,0]==a[2,4]==0.
    b=a.copy();b[0,2]=1.007
    c=combine(a,b);assert c['clash'][0]==1 and c['valid'].sum()==0
    b[0,2]=1.004
    assert abs(combine(a,b)['stereo'][0]-1.002)<1.e-12
    b[0,4]=0.;assert combine(a,b)['stereo'][0]==1.
def run(tag):
    test();start=time.monotonic();d=home(tag,'support')
    req=dict(stereo=S.STEREO,old=W.G.LOCK,new=W.NEW,tag=tag,radius=6.,nearest=3.,support=3,spread=.002,gap=.005,
        **meta(__file__,S.__file__,Epi.__file__,W.__file__))
    rec.put(d/'request.json',req)
    lines=[];summary=[]
    for n in rec.DEV:
        k,e,sides=pull(n)
        for name in W.SAMPLES:
            r,pin=W.get(n,name);lab=r['label'];uv,dist=P.project(r['x'],k[1],e[1])
            np.testing.assert_allclose(uv,r['uv'],atol=.005,rtol=0.)
            sets=[depth(p,z,r['uv'].astype('f8')) for p,z in sides]
            data=combine(*sets)
            for key,t in zip(('L','R'),sets):
                for j,col in enumerate(('n','near','z','mad','ok')):data[key+col]=t[:,j]
            for i,label in enumerate(lab):
                lines.append(dict(scan=n,model=name,task=i,cls=int(label),K=float(dist[i]),facet=int(r['facets'][i]),
                             **{j:float(t[i]) for j,t in data.items()}))
            for g,l in [('weak',lab<2),('stable',lab==3),('conflict',lab==2)]:
                counts={col:int(data[col][l].sum()) for col in ('Lok','Rok','dual','clash','valid')}
                row=dict(scan=n,model=name,group=g,N=int(l.sum()),**counts)
                summary.append(row)
    assert len(lines)==3981 and len(summary)==24
    for name in W.SAMPLES:
        group=[r for r in summary if r['model']==name and r['group']=='weak']
        print('SUPPORT',name,*(sum(v[col] for v in group) for col in ('N','Lok','Rok','dual','clash','valid')),
               ','.join(str(v['valid']) for v in group))
    rec.table(d/'positions.csv',lines);rec.table(d/'summary.csv',summary)
    rec.seal(d,req,[d/f for f in ('positions.csv','summary.csv','request.json')],seconds=time.monotonic()-start)
    rec.verify(d,req);print('SUPPORT_LOCK',rec.sha(d/'verified.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);run(p.parse_args().tag)

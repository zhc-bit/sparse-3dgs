"""Measure a freshly produced visible surface and its protected extension in one trial.
No evaluation data, previously predicted field, mesh, or layer is a dependency.
"""
from . import r46_transfer as G,r44_virtualgrid as V
from .r46_transfer import B,P,R,L,ind,rec,sh,k,rk,NS,patch,SIX,CAP,torch,np,gc,Path
from .r44_virtualgrid import ad,cpu
def source(n,arm,d,rgb):
    q=rec.read(d/'complete.json');chk=rec.sha(d/'complete.json')
    src=rec.match(d/'field.npz',q['field']['sha'])
    med=rec.match(d/'median.npz',q['files']['median.npz'])
    with np.load(med,allow_pickle=False) as f:K,E,Z=[f[a] for a in ('K','E','z')]
    name,(full,ext,im,_),_=k.read_inputs(G.F.src.folder('R41')/f'handoff/inputs/scan{n}.json')
    assert name==f'scan{n}' and q['mode']=='K' and q['video']==0
    np.testing.assert_array_equal(ext,E)
    sensor,rawE=G.F.src.camera(n,P.VIEW)
    np.testing.assert_allclose(rawE,E,atol=2.e-6,rtol=0.)
    assert rgb.shape==(3,504,672,3) and rgb.dtype==np.uint8 and k.rawsha(rgb)==q['inputs']['rgb']
    field=sh.read(src);obj=sh.tensors(field)
    assert len(obj['xyz'])==1016064 and sh.degree(field)==1
    state=L.start(field)
    actual=list(P.actual(K,full,sensor,E));virtual=list(P.virtual(K,E,Z))
    assert len(actual)==12 and len(virtual)==72
    proof=dict(field=q['field']['sha'],mesh=q['mesh']['sha'],median=q['files']['median.npz'],rgb=k.rawsha(rgb))
    calib=L.digest(dict(work=K,matched=full,sensor=sensor,w2c=E,virtual=np.stack([v.e for v in virtual])))
    req=dict(scan=n,aperture=arm,previous=chk,ref=k.rawsha(rgb),manifest=chk,source=k.rawsha(rgb),parent=proof,
        field=state.fingerprint,geometry=sh.geo_digest(field),calibration=calib)
    return NS(n=n,req=req,s=state,obj=obj,rgb=rgb,K=K,E=E,Z=Z,actual=actual,virtual=virtual,
              work=[v for v in actual if v.key.startswith('work-')])

@torch.no_grad()
def cloud(X,obj,d):
    points=[];indices=[];count=0
    for j,v in enumerate(X.work+X.virtual):
        cam,g=R.forward(X.obj,v);u=B.weights(obj,v,('Local',))['Local']
        o=B.render(v,cam,B.combine(g,obj,u))
        z=cpu(o['z'])
        if j<3:
            assert z.tobytes()==X.Z[j].tobytes()
            continue
        y=z.ravel();idx=np.flatnonzero(y>.01)
        uv=np.column_stack((idx%v.width,idx//v.width))
        xyz=P.unproject(uv,y[idx].astype('f8'),v.k,v.e)*1000.
        points.append(ad(xyz));indices.append(ad((idx+(j-3)*V.SIZE).astype('i4')))
        count+=len(idx)
    xyz,ix=V.collapse(torch.cat(points),torch.cat(indices),1,0.)
    data=cpu(xyz)
    assert 0<len(data)<=count and data.shape==(len(ix),3) and np.isfinite(data).all()
    p=d/'volume.npz'
    with rec.produce(p) as w:np.savez(w,xyz=data,ray=cpu(ix))
    return dict(points=len(data),rays=count,source_same=True,signature=L.digest(dict(xyz=data)),bytes=p.stat().st_size,sha=rec.sha(p))
def run(n,arm,d,rgb,step):
    assert n in SIX and arm in G.PARENTS and rec.base(46) in d.resolve().parents
    tag='time1';directory=d.parent/'extension';directory.mkdir()
    def place(scene,mode,trial,group='44A-support'):
        assert scene==n and mode==arm and trial.isalnum() and group.startswith('44A-') and '/' not in group
        return rec.checked(directory/group/trial)
    chk=rec.sha(d/'complete.json');X=source(n,arm,d,rgb)
    def local(scene,mode):
        assert n==scene and arm==mode
        return X
    with patch.object(G,'place',place),patch.object(G,'parent',local),patch.object(G,'ROOT',chk),G.scope(arm,tag):
        R.setup()
        step('extension_input')
        R.run(n,NS(book=arm,key='Parent',seal=chk,tag=tag))
        gc.collect();torch.cuda.empty_cache();step('support')
        ind.create(n,tag);gc.collect();torch.cuda.empty_cache();step('proposals')
        G.rear.run(n,NS(tag=tag,pool=tag,budget=CAP,arms=('CapLive',)))
        step('densify')
        p=B.outdir(n,tag,CAP,'CapLive')
        info=rec.verify(p);v=info['summary'][0]
        assert v['valid'] and int(v['source_all_z'])==0 and v['live']<=CAP
        _,state,part=R.load_saved(place(n,arm,tag))
        assert state.fingerprint==X.s.fingerprint
        raw=rk.arr(p/'layer.npz');assert L.digest(raw)==info['identity']
        obj=B.restore(raw);assert len(obj['row'])==v['live']
        dev=B.aperture.engine(n,tag);B.aperture.attach(obj,X.obj,part['stable2'],dev)
        step('extension_check')
        point=cloud(X,obj,d);step('extension_cloud')
        return dict(method='CapLive',identity=info['identity'],live=v['live'],count=len(X.s.ids['uid'])+len(obj['row']),
            bytes=(p/'layer.npz').stat().st_size,volume=point,request=rec.sha(p/'verified.json'))

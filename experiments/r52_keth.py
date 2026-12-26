"""R52 K5 transfer without held observations or score access.
D7 is the unchanged source-only estimator. Only the initial depth correction
changes in the D0/D3 controls; fresh motion, remeasurement and solving in each.
"""
import r52_scope as L
import r52_policy as Z
import r52_ethinput as X
import r48_factor as B
from r48_factor import *
import r49_init as I
import r49_build as G
from experiments import r46_ethpredict as P,r33_field as model
from r52_ethinput import C
from contextlib import contextmanager
VER=sha(Path(__file__).resolve())
DEST=Z.B/'ETH3D'
ARMS=list(Z.ETH)
assert ARMS==['D7','D0','D3'] and X.NAMES==Z.NAMES
assert Z.Q['model']['k5']==D.identity()
UPSTREAM=R.base(46)/'results/46VEX-six/p1/protocol22121836'
assert (UPSTREAM/'boundary.py').resolve()==UPSTREAM/'boundary.py'
def state(scene):
    assert scene in X.NAMES
    d=X.validate(scene);meta=X.META[scene];pin=sha(d/'verified.json')
    q=R.verify(d)['request']
    assert q==read(d/'request.json') and q['scene']==scene and q['local']==meta['hash']
    cams,pose=C.cameras(d/'undistorted_images.txt',C.catalog(d/'undistorted_cameras.txt'))
    assert cams==q['camera'] and C.ranking(cams,pose)==q['choice']
    c=q['choice'];names=c['source']+[v[1] for v in c['held']]
    assert len(names)==meta['all']==len(set(names)) and names[:3]==meta['source']
    name,trip,sign=k.read_inputs(d/'unit.json');assert name==scene.replace('_','')+'unit'
    # Only camera parameters, no pixels, are consulted for non-source cameras.
    K0=np.stack([C.matrix(cams[t],672,504) for t in names]);E=np.stack([C.norm(pose[t],c) for t in names])
    np.testing.assert_allclose(E[:3],trip[1],rtol=0,atol=1.e-7)
    req=P.metadata(q,'unit',pin)
    req['code'].update({Path(f).name:sha(Path(f).resolve()) for f in (__file__,X.__file__,X.I.__file__,C.__file__,P.__file__,B.__file__,G.__file__,I.__file__,model.__file__,UPSTREAM/'boundary.py')})
    req.update(arms=ARMS,names=names,inputs=sign,scene=scene,unit=c['unit'],design='R52-ETH',lock=L.verify(),calibration=Z.Q['cameras'])
    import json
    return json.loads(json.dumps(req)),trip,K0,E,q,pose
@contextmanager
def transfer(req):
    # Exactly the common R47C6 interior construction, validated at the original margin.
    old=model.assemble
    def reduced(*a,**kw):
        assert not kw and len(a)==7
        bank=old(*a,margin=2.499)
        for t in bank:
            assert t['margin']==2.499
            t['margin']=2.5
        return bank
    with patch.object(model,'assemble',reduced),patch.object(D,'identity',lambda:req['profile']):
        yield
def build_front(name,trip,d,config):
    if (d/'verified.json').exists():
        R.verify(d,config);w=load(d/'evidence.npz')
    else:
        d.mkdir(exist_ok=True,parents=True)
        model,api,_=k.setup();net=k.getnet();k.reset39();torch.cuda.reset_peak_memory_stats();t=N.sync()
        raw={};links={};edges=[];order=[];pairs={}
        net0,warp0,evid0=front.run_network39,front.readwarp,front.prepare_evidence39
        def network(m,a,tr,rows,hook):
            def capture(r,ii,res):
                hook(r,ii,res)
                for key,x in r.items():raw[f'p{len(order)}_{key}']=np.asarray(x).copy()
                order.append(dict(order=list(ii),res=res))
            return net0(m,a,tr,rows,capture)
        def warp(*a):
            q,valid=warp0(*a);edges.append((q,valid));return q,valid
        def evidence(w,signals):
            pairs.update(signals);return evid0(w,signals)
        with patch.object(front,'run_network39',network),patch.object(front,'readwarp',warp),patch.object(front,'prepare_evidence39',evidence):
            w,summary,peak=N.estimate(trip,api,model,net,None,d)
        sec=N.sync()-t;assert len(order)==8 and len(edges)==len(pairs)==6
        del net,model;gc.collect()
        K0,E,z=map(k.T,(w['K'],w['E'],w['z']))
        with torch.no_grad():
            for (i,j),(q,valid) in zip(permutations(range(3),2),edges):
                P=front.geometry32(K0,E,i,j,z)
                center,u,v,t0=front.axis(P,z[i])
                for key,x in dict(q=q,valid=valid,epi=((q-center)*v).sum(-1),t0=t0,**pairs[i,j]).items():links[f'e{i}{j}_{key}']=k.arr(x)
        save(d/'evidence.npz',**w);save(d/'depth8.npz',**raw);save(d/'pairs.npz',**links)
        R.put(d/'orders.json',order)
        R.seal(d,config,allfiles(d),seconds=sec,summary=summary,peak=peak,front=sig(w))
    print('FRONT52',name,sha(d/'verified.json'),flush=True)
    return w

def verify(scene):
    d=DEST/scene;s=read(d/'sealed.json')
    assert s['request']['lock']==L.verify() and s['request']['scene']==scene and set(s['cells'])==set(ARMS)
    R.match(d/'inputs/verified.json',s['front']);R.verify(d/'inputs')
    R.match(d/'time.csv',s['timing'])
    R.match(d/'centers'/scene/'sealed.json',s['initialization'])
    for tag in ARMS:
        R.match(d/tag/'verified.json',s['cells'][tag]);v=R.verify(d/tag)
        assert v['request']['unit']==s['request']['unit'] and v['field']['count']==1016064 and v['field']['degree']==3
        assert v['files']['surface.ply']==v['mesh']['sha'] and v['files']['field.json']==v['field']['sha']
        for a in ('move','snapshot'):
            f=d/(a+'-'+tag)
            R.match(f/'verified.json',s['tracking'][tag][a]);R.verify(f)
    return sha(d/'sealed.json')
def one(scene):
    assert scene in X.NAMES
    req,trip,K0,E,_,_=state(scene)
    d=DEST/scene
    if (d/'sealed.json').exists():
        assert read(d/'sealed.json')['request']==req
        print('PREVIOUS52',scene,verify(scene),flush=True);return
    print('ETH52_BEGIN',scene,req['names'][:3],req['unit'],flush=True)
    R.put(d/'request.json',req)
    src=d/'inputs';w=build_front(scene,trip,src,req)
    np.testing.assert_allclose(w['K'],K0[:3],rtol=0,atol=.0005);np.testing.assert_allclose(w['E'],E[:3],rtol=0,atol=1.e-7)
    del w;gc.collect();k.precise();k.reset39()
    initroot=d/'centers';folder0=initroot/scene
    with torch.no_grad(),patch.object(I,'ROOT',initroot),patch.object(I,'input_path',lambda s:src):
        I.predict(scene,'newETH52',ARMS)
    key=read(folder0/'sealed.json')
    assert key['request']['front']==sha(src/'verified.json')
    w,p,f,*_=I.evidence(src)
    cells={};times=[];tracking={}
    for tag in ARMS:
        R.match(folder0/tag/'verified.json',key['cells'][tag])
        ww=I.loadcenter(w,f,folder0,tag)
        assert B.sig(ww)==read(folder0/tag/'verified.json')['hashes']
        if tag=='D7':I.checkd7(src,ww)
        if tag=='D0':assert np.array_equal(ww['center'],ww['z'])
        q=dict(scan=scene,scene=scene,pin=PIN,lock=req['lock'],program=VER,source=req['input'],unit=req['unit'],profile=req['profile'],inputs=req['names'][:3],
          group='newETH52',steps=[180,49,48,24],seed=601,backend=B.PROGRAM,init=I.VERSION,arm_input=key['cells'][tag],w=B.sig(ww),border=[2.499,2.5])
        with transfer(req):cost=G.buildcell(trip,ww,q,tag,d)
        cells[tag]=sha(d/tag/'verified.json')
        tracking[tag]={label:sha(d/(label+'-'+tag)/'verified.json') for label in ('move','snapshot')}
        times.append(cost);gc.collect()
    if not (d/'time.csv').exists():R.table(d/'time.csv',times)
    R.put(d/'sealed.json',dict(request=req,cells=cells,tracking=tracking,initialization=sha(folder0/'sealed.json'),
        timing=sha(d/'time.csv'),front=sha(src/'verified.json')))
    print('ETH52_K5',scene,len(cells),verify(scene),flush=True)
def main():
    init();k.precise();k.reset39()
    if sys.argv[1]=='seal':
        full={s:verify(s) for s in X.NAMES}
        R.put(DEST/'sealed.json',full);print('ETH52_COMPLETE',sha(DEST/'sealed.json'),flush=True);return
    assert sys.argv[1] in ('build','check')
    for s in sys.argv[2:]:
        if sys.argv[1]=='check':
            req,trip,K0,E,q,pose=state(s);print('CALIBRATION52',s,req['unit'],K0.shape,E.shape,flush=True)
        else:one(s)
        gc.collect()
if __name__=='__main__':main()

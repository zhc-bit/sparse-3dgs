"""Post-seal ETH3D exact camera replay, all holdouts, no black-view exclusions.
The same driver can read later matched interventions with separate receipts.
"""
import r48_eth as T
from r48_eth import *
from experiments import r46_ethselectread as S
import concurrent.futures as pool
import math,csv
Q=U.Q;I=X.I;C=X.C
VERSION_R=sha(Path(__file__).resolve())
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def safe_cache(scene):
    checked={}
    for key in ('depth','undistorted'):
        tool,f=I.safe_archive(scene,key)
        checked[scene,key]=(tool,f,[(p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns) for p in (tool,f)])
    def cache(s,k):
        tool,f,v=checked[s,k]
        assert v==[(p.stat().st_ino,p.stat().st_size,p.stat().st_mtime_ns) for p in (tool,f)]
        return tool,f
    return patch.object(I,'safe_archive',cache)
def render_scene(d,arms,req,K0,E):
    pred={};traces=[]
    for arm in arms:
        f=d/arm;v=R.verify(f)
        assert v['field']['degree']==3 and v['request']['unit']==req['unit']
        with np.load(f/'median.npz',allow_pickle=False) as a:
            Ks,Es,ref=(a[k] for k in ['K','E','z'])
        model=D.fetched(f,v['field']['sha']);out=[]
        for j,name in enumerate(req['names']):
            cam,e=(Ks[j],Es[j]) if j<3 else (K0[j],E[j])
            r,h=X.render(model,cam,e)
            if j<3:assert np.array_equal(r['z'],ref[j])
            out.append({key:r[key].copy() for key in ('z','rgb')})
            traces.append(dict(arm=arm,index=j,name=name,black=int(not r['z'].any()),**{key:h[key]['sha'] for key in h}))
        pred[arm]=out;del model
    return pred,traces
@torch.no_grad()
def score(scene,root,arms,contrasts,lock,pin):
    out=root.parent/(root.name+'-score')/scene
    d=root/scene;v=read(d/'sealed.json',lock[scene]);assert set(v['cells'])==set(arms)
    for arm in arms:R.match(d/arm/'verified.json',v['cells'][arm])
    previous=U.P2/scene/'eval1';tag=R.verify(previous)['request'];assert tag['lock']==X.PIN
    req,trip,K0,E,q,pose=X.state(scene);names=req['names'];unit=req['unit']
    ticket=dict(scene=scene,lock=pin,ref=sha(previous/'verified.json'),task=root.name,eval=VERSION_R,
        depth=sha(Path(S.__file__)),reader=U.CODE,unit=unit,arms=list(arms),pairs=[list(x) for x in contrasts])
    if (out/'verified.json').exists():R.verify(out,ticket);return
    t=N.sync()
    R.put(out/'request.json',ticket)
    pred,traces=render_scene(d,arms,req,K0,E)
    print('READY',scene,len(traces),round(N.sync()-t,3),flush=True)
    facts=rows(previous/'audit.csv')
    region={(int(r['index']),r['group']):int(r['n']) for r in rows(previous/'region.csv') if r['arm']=='K5'}
    def prepare(j):
        name=names[j];raw=q['raw'][name];cam=q['camera'][name]
        depth,h=Q.reference(scene,name,raw)
        im,hs=I.rgb(scene,'undistorted',name,(cam['h'],cam['w']))
        rgb=cv2.resize(im,(672,504),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(float)/255.;del im
        x,y,m=C.mapgrid(cam,raw,672,504)
        g=S.sample(depth,x,y,1,1,m).astype('f8')
        assert h==facts[j]['depth'] and hs==facts[j]['image'] and facts[j]['name']==name and int(facts[j]['valid'])==np.isfinite(g).sum()
        return g,rgb,depth if j<3 else None
    cameras=[];regions=[];edges=[];sources=[]
    with safe_cache(scene),pool.ThreadPoolExecutor(2) as executor:
        pending={i:executor.submit(prepare,i) for i in range(2)}
        for j,name in enumerate(names):
            g,ref,dep=pending.pop(j).result()
            if j+2<len(names):pending[j+2]=executor.submit(prepare,j+2)
            if j<3:sources.append(dep)
            mask=np.isfinite(g);overlap=1. if j<3 else q['choice']['held'][j-3][0]
            kind='source' if j<3 else 'near' if overlap>=.5 else 'far'
            assert facts[j]['kind']==kind
            base=dict(scene=scene,index=j,name=name,kind=kind,overlap=overlap)
            z={a:pred[a][j]['z'].astype('f8')/unit for a in arms}
            common=np.logical_and.reduce([v>0 for v in z.values()])
            groups={} if j<3 else dict(Q.groups(g,pose[name],K0[j],sources,names[:3],q,pose))
            for group,area in groups.items():assert int(area.sum())==region[j,group]
            hit={}
            for a in arms:
                rgb=pred[a][j]['rgb'].astype('f8').clip(0,1);mse=float(((rgb-ref)**2).mean())
                q0=Q.ds(z[a],g,mask,common)
                cameras.append(dict(**base,arm=a,black=int(not z[a].any()),psnr=-10.*math.log10(mse),ssim=Q.SSIM(rgb,ref),**q0))
                split=[]
                for group,area in groups.items():
                    x=Q.ds(z[a],g,area,common)
                    split.append(dict(**base,arm=a,group=group,**x))
                if j>=3:
                    assert all(sum(x[k] for x in split)==q0[k] for k in ('n','valid','hit2','hit5','hit10','hit20'))
                    regions+=split
                hit[a]=mask&(z[a]>0)&(abs(z[a]-g)<=.05)
            for u,v0 in contrasts:
                gain=int((hit[v0]&~hit[u]).sum());loss=int((hit[u]&~hit[v0]).sum())
                assert gain-loss==int(hit[v0].sum())-int(hit[u].sum())
                edges.append(dict(**base,parent=u,arm=v0,n=int(mask.sum()),gain=gain,loss=loss,both=int((hit[u]&hit[v0]).sum())))
    assert len(cameras)==len(arms)*len(names)
    for k0,r in [('camera',cameras),('domain',regions),('transitions',edges),('traces',traces)]:R.table(out/(k0+'.csv'),r)
    R.seal(out,ticket,allfiles(out),seconds=N.sync()-t)
    R.verify(out,ticket)
    print('ETH_SCORE',scene,len(cameras),round(N.sync()-t,2),flush=True)
def reduce(root,arms,pin):
    base=root.parent/(root.name+'-score');summary=[];proof={}
    for scene in NAMES:
        d=base/scene;v=R.verify(d);assert v['request']['lock']==pin
        proof[scene]=sha(d/'verified.json')
        a=rows(d/'camera.csv')
        for arm in arms:
            for part in ('near','all'):
                subset=[r for r in a if r['arm']==arm and r['kind']!='source' and (part=='all' or r['kind']=='near')]
                x=dict(scene=scene,part=part,arm=arm,views=len(subset),black=sum(int(r['black']) for r in subset))
                for key in ('hit2','hit5','hit10','valid','cap20','psnr','ssim'):
                    x[key]=mean(float(r[key]) if key in ('psnr','ssim') else 100.*float(r[key])/float(r['n']) for r in subset)
                x['conditional_cm']=mean(100.*float(r['abs'])/float(r['valid']) for r in subset if int(r['valid'])>0)
                x['conditional_cameras']=sum(int(r['valid'])>0 for r in subset);summary.append(x)
    R.table(base/'scene.csv',summary)
    for a in arms:
        data=[r for r in summary if r['arm']==a]
        assert sum(r['views'] for r in data if r['part']=='near')==37 and sum(r['views'] for r in data if r['part']=='all')==159
        for p in ('near','all'):
            u=[r for r in data if r['part']==p]
            print('ETH_AVG',a,p,*[round(mean(r[k] for r in u),6) for k in ('hit2','hit5','hit10','psnr','valid','cap20')],sum(r['black'] for r in u))
    R.put(base/'sealed.json',dict(input=pin,proof=proof,summary=sha(base/'scene.csv'),script=VERSION_R))
    print('EVAL_LOCK',sha(base/'sealed.json'),flush=True)
def execute(root,arms,contrasts):
    X.check();lock=read(root/'sealed.json');pin=sha(root/'sealed.json')
    assert set(lock)==set(NAMES)
    for name in NAMES:
        d=root/name
        v=read(d/'sealed.json',lock[name])
        for arm in arms:
            f=d/arm;q=read(f/'verified.json',v['cells'][arm]);R.match(f/'field.json',q['field']['sha']);R.match(f/'surface.ply',q['mesh']['sha'])
    for name in NAMES:score(name,root,arms,contrasts,lock,pin);gc.collect()
    reduce(root,arms,pin)
if __name__=='__main__':execute(ROOT,SCHEDULE,[('000','111'),('011','111'),('101','111'),('110','111'),('010','011')])

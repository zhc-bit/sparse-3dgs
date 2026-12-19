"""46D3. Self-paired readback of first-run models, with per-camera references and witness hashes."""
from . import r46_rebuilt as D,r46_timecast as T,r46_moveviews as Y,r46_movevolume as Q
from .r46_moveviews import A,G,V,S,B,R,P,L,sh,rk,rec,torch,np,cv2,SIX,io
from .r46_score import serve,folder
from .r46_transfer import Path,argparse,gc,os,time
from unittest.mock import patch
import sys,csv,subprocess
EXTRA={'KX':'K','NativeX':'Native'}
LOOK={**D.TABLE,**{k:D.TABLE[v]+'+CapLive' for k,v in EXTRA.items()}}
def parse(p):
    with p.open() as f:return list(csv.DictReader(f))
def baseline(n,key):
    root=D.BANK/f'views/scan{n}'/key
    r=rec.read(root/'verified.json')
    assert r['views']==25 and r['request']['scan']==n and r['request']['lock']==G.ROOT
    row=rec.read(D.BANK/'predictions.json',G.ROOT)['scenes'][str(n)]
    assert r['request']['model']==row['models'][key]['sha']
    return {int(v['view']):v for v in parse(rec.match(root/'hash.csv',r['files']['hash.csv']))}
def load_m(n,key,entry):
    assert key in ('M0','M1')
    p=D.artifact(n,key,entry,'model.ply')
    repo=folder('R2')/'src/MAtCha-official'
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==serve.ma.PIN
    original=str(repo/'2d-gaussian-splatting')
    if original not in sys.path:sys.path.insert(0,original)
    from gaussian_renderer import GaussianModel
    if 'cfg_args' in entry['files']:
        c=serve.ma.model_config(D.artifact(n,key,entry,'cfg_args'))
        assert c.sh_degree==3 and not c.white_background
    m=GaussianModel(3);m.load_ply(str(p))
    assert len(m.get_xyz)==entry['points'] and m.active_sh_degree==3
    return key,m,entry['files']['model.ply']['sha'],entry['points']
def load_k(n,key,entry,t):
    prior=D.TABLE[key];d=D.home(n,key)
    for f in ['field.npz','median.npz','complete.json','layer.npz','overlay.json','volume.npz']:D.artifact(n,key,entry,f)
    src,_,q,_=G.files(n,prior)
    if key=='K':
        b=G.F.path(n,'base1','46B-front');v=rec.verify(b)
        assert v['request']['pin']==G.F.PIN and v['request']['scan']==n
        loc=rec.match(b/'front.npz',v['files']['front.npz'])
    else:loc=rec.match(src.parent/'sensor.npz',q['files']['sensor.npz'])
    with np.load(loc,allow_pickle=False) as r:rgb=r['rgb']
    assert G.k.rawsha(rgb)==q['inputs']['rgb']
    view=T.source(n,prior,d,rgb)
    assert len(view.obj['xyz'])==entry['points']
    v=rec.read(d/'overlay.json');w=rk.arr(d/'layer.npz')
    assert L.digest(w)==v['identity'] and v['request']['scan']==n
    obj=B.restore(w)
    assert len(obj['row'])==v['summary'][0]['live']
    with G.scope(prior,t):
        # Rediscover support from these three source cameras; never reuse historical labels.
        with torch.enable_grad():part,_=R.observe(view)
        dev=B.aperture.engine(n,t+'Replay')
        B.aperture.attach(obj,view.obj,part['stable2'],dev)
        for j,v0 in enumerate(view.work):
            z=Y.live(view.obj,v0,obj,'CapLive')['z']
            assert sh.numpy(z).tobytes()==view.Z[j].tobytes()
    pin=L.digest(dict(stable2=part['stable2']))
    return (prior,view.obj,entry['files']['field.npz']['sha'],entry['points']),obj,pin
def stats(n,key,v,o,ref,y,im,masks,labels,dt):
    dig={k:V.msha(o[k]) for k in ('z','rgb','alpha','id')}
    fg=masks['fg'][0];rows=V.measure(n,key,v,dt,o['rgb'],o['z'],o['alpha'],im,y,masks)
    areas,other,_=V.records(n,key,v,labels,o,ref,y,im,fg)
    for item in rows:
        item['miss_rate']=item['miss']/item['n']
        if item['part']=='fg':item.update(other)
    V.checkrows(rows,areas)
    assert all(a['camera']==v for a in rows)
    return rows,areas,dict(scan=n,key=key,camera=v,**dig)
def union(d,name,rows):
    fields=list(dict.fromkeys(k for r in rows for k in r));f=d/(name+'.csv')
    rec.table(f,[{k:r.get(k,'') for k in fields} for r in rows]);return f
@torch.no_grad()
def views(n,tag,h):
    group=D.locked(tag,h)[str(n)];t0=R.now();d=D.root(tag,'read')/f'scan{n}'
    dst=V.target(SIX);assert V.ready(SIX)==io.read(dst/'eligibility.json')
    bank,proof,_,hh=V.bank34(n,SIX,dst)
    check=baseline(n,'K');assert len(check)==len(bank)==25 and set(check)==set(a[0] for a in bank)
    zones=A.Zones(n)
    request=dict(scan=n,seal=h,old=G.ROOT,proof=hh,sources=zones.hashes,
        **G.protocol(__file__,D.__file__,T.__file__,A.__file__,V.__file__,Y.__file__,serve.__file__))
    if (d/'verified.json').exists():rec.verify(d,request);return
    rec.put(d/'request.json',request)
    torch.cuda.reset_peak_memory_stats()
    parent=rec.read(D.BANK/'predictions.json',G.ROOT)['scenes'][str(n)]['models']['K']
    f=G.pin(parent);obj=serve.pts.cuda(serve.pts.read(f))
    assert len(obj['xyz'])==1016064
    base=('K',obj,parent['sha'],len(obj['xyz']))
    methods={};layers={};support={}
    for key in D.ARMS:
        if key in ('M0','M1'):methods[key]=load_m(n,key,group[key])
        else:methods[key],layers[key],support[key]=load_k(n,key,group[key],tag)
    metrics=[];areas=[];digests=[];trial=[];replays=[]
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        valid=sets['fg'][0]&(y>0)
        labels=zones.camera(k,e,y.double(),valid);masks=V.add_domain(sets,labels,valid)
        ref=serve.image(base,k,e)
        hashes={x:V.msha(ref[x]) for x in ('z','alpha','rgb','id')}
        assert all(check[v][x]==a for x,a in hashes.items()),(n,v,'historical replay')
        replays.append(dict(scan=n,view=v,**hashes))
        obs={}
        for key in LOOK:
            start=R.now()
            if key in D.ARMS:
                o=serve.image(methods[key],k,e);anchor=ref
                if key in layers:obs[key]=o
            else:
                mode=EXTRA[key];view=P.View('score',k,e,1200,1600,'readout',-1)
                o=Y.live(methods[mode][1],view,layers[mode],'CapLive');anchor=obs[mode]
            r,a,dig=stats(n,key,v,o,anchor,y,im,masks,labels,R.now()-start)
            metrics+=r;areas+=a;digests.append(dig)
            relevant,=[x for x in r if x['part']=='fg']
            trial.append(dict(scan=n,key=key,view=v,n=relevant['n'],L200=relevant['L200'],
                H20=relevant['H20'],H5=relevant['H5'],PSNR=relevant['psnr']))
        del obs,ref,o,anchor
        if (j+1)%5==0:print('PROD_CAM',n,j+1,round(R.now()-t0,2),flush=True)
    assert len(metrics)==450 and len(digests)==150 and len(replays)==25
    files=[d/'request.json']
    for name,x in [('metrics',metrics),('zones',areas),('checks',trial),('hash',digests),('anchor',replays)]:
        files.append(union(d,name,x))
    for k in LOOK:
        a=[r for r in trial if r['key']==k];assert len(a)==25
        print('PROD_VIEW',n,k,*(round(float(np.mean([r[x] for r in a])),6) for x in ('L200','PSNR')),flush=True)
    rec.seal(d,request,files,cameras=25,observations=150,support=support,peak=torch.cuda.max_memory_allocated(),seconds=R.now()-t0)
    rec.verify(d,request);print('VIEWS_LOCK',n,rec.sha(d/'verified.json'),flush=True)
@torch.no_grad()
def volume(n,tag,h):
    group=D.locked(tag,h)[str(n)];t0=R.now();d=D.root(tag,'volume')/f'scan{n}'
    req=dict(scan=n,seal=h,grid='1c',**G.protocol(__file__,D.__file__,Q.__file__,Q.F.__file__,Q.V.__file__,A.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);Q.V.test()
    with patch.object(Q.F,'read',Q.truth),patch.object(Q.geo,'Zones',A.Zones):engine=Q.V.Score(n,d)
    rows=[];measures=[];files=[d/'request.json']
    for mode in ('K','Native'):
        a=group[mode];q=D.artifact(n,mode,a,'volume.npz')
        original=rec.read(D.trial(n,mode)/'cold/verified.json',a['measured'])['result']['extension']['volume']
        assert q.stat().st_size==original['bytes'] and rec.sha(q)==original['sha']
        z=rk.arr(q);points=z['xyz'];idx=z['ray']
        assert len(idx)==len(points)==original['points'] and L.digest(dict(xyz=points))==original['signature']
        assert np.isfinite(points).all() and idx.min()>=0 and idx.max()<72*Q.V.SIZE
        with patch.object(Q.V,'reduce',Q.reduce):parts,p1,p2=engine.measure(points)
        r=Q.geo.regional(parts,dict(scan=n,arm=mode+'X',grid='1c'))
        head,=[u for u in r if u['zone']=='all'];rows+=r
        measures.append(dict(scan=n,arm=mode+'X',direct=p1,reverse=p2,points=len(idx),stamp=original['signature']))
        print('PROD_VOLUME',n,mode,round(head['cd'],6),round(head['F5'],6),flush=True)
    files+=[union(d,'summary',rows),union(d,'samples',measures)]
    rec.seal(d,req,files,seconds=R.now()-t0,proof=engine.proof)
    rec.verify(d,req);print('VOLUME_LOCK',n,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['volume','views'])
    p.add_argument('--scan',required=True,nargs='+',choices=SIX,type=int);p.add_argument('--tag',required=True);p.add_argument('--seal',required=True)
    a=p.parse_args();R.setup();cv2.setNumThreads(1)
    if a.stage=='views':serve.check_id()
    for n in a.scan:
        (volume if a.stage=='volume' else views)(n,a.tag,a.seal)
        gc.collect();torch.cuda.empty_cache()

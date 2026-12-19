"""R46A3 signed factorial replay: optional CapLive x appearance in two fields of view.
No fitting, camera selection, alpha tuning or additional primitives.
"""
from . import r46_default as K,r46_moveviews as Y,r46_split as Z
from .r46_colorread import R,G,rec,sh,SIX,torch,np,cv2,Path,argparse,gc,V,Zones,io,arr,csv
from .r46_moveviews import B,P
from . import r46_colorread as C
import statistics as st
NAMES=('Parent','SH1','SH3')
PARTS=('whole','fg','common')
STATS=('psnr','ssim','mse','L200','L5','miss_rate')
KEY='CapLive'
TAG='move1'
def path(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(46)/'results/46A-joint'/tag)
def rd(p):
    with p.open() as f:return list(csv.DictReader(f))
def deps(n,arm):
    d=C.dst(n,arm,K.COLOR);c=rec.verify(d);old=Y.dst(arm,TAG,n)
    q=rec.verify(old);ext=old/KEY;r=rec.verify(ext)
    assert c['request']['lock']==K.COLOR_LOCK and c['request']['arm']==arm
    assert q['request']['seal']==Z.PINS[arm] and q['request']['scan']==n and q['request']['aperture']==arm
    assert q['request']['manifest']==c['request']['manifest']
    assert r['views']==25 and r['request']['arm']==KEY
    proof=dict(color=rec.sha(d/'verified.json'),views=rec.sha(old/'verified.json'),layer=rec.sha(ext/'verified.json'),
        camera=c['request']['manifest'],sources=q['request']['sources'])
    assert proof['sources']==c['request']['sources']
    return proof,d,ext,r
def inputs(n,arm):
    a=Y.S.verify(arm,TAG,Z.PINS[arm])['scenes'][str(n)]
    p=deps(n,arm)[0]
    assert a['branches'][KEY]['order']==a['branches']['Pivot']['order']
    return dict(proof=p,field=a['field'],extension=a['branches'][KEY],color=K.COLOR_LOCK,move=Z.PINS[arm])
def manifest(n,tag,arm):
    return dict(scan=n,tag=tag,arm=arm,profile=K.profile(),keys=inputs(n,arm),**G.protocol(
        __file__,K.__file__,C.__file__,C.C.__file__,Y.__file__,Y.S.__file__,Z.__file__,V.__file__))
def combined(v,obj,a,u):
    cam,g=R.forward(obj,v)
    return B.render(v,cam,B.combine(g,a,u))
def guards(X,a,stable,obj,arm):
    new=B.table(len(X.s.ids['uid']),sh.numpy(a['row']))
    rows=[]
    for v in R.cameras(X):
        source=v.role=='source';u=B.weights(a,v,('Local',))['Local']
        sig={}
        for key in NAMES:
            before=R.render(obj[key],v);z=combined(v,obj[key],a,u)
            for k in ('id','z','alpha'):
                assert torch.equal(sig.setdefault(k,z[k]),z[k]),(X.n,arm,key,v.key,k)
            c=R.paircheck(R.cpu(before),R.cpu(z),X.s,new,stable,source)
            rows.append(dict(scan=X.n,parent=arm,camera=v.key,source=int(source),color=key,**c))
            del before,z
    assert len(rows)==108 and sum(z['source'] for z in rows)==36
    return rows
def metric(n,arm,view,key,layer,m):
    return dict(scan=n,parent=arm,view=view,key=key,layer=layer,part=m['part'],
        n=int(m['n']),pixels=int(m['pixels']),miss=int(m['miss']),**{k:float(m[k]) for k in STATS})
@torch.no_grad()
def run(n,tag,arm):
    t=R.now();torch.cuda.reset_peak_memory_stats()
    d=path(tag)/arm/f'scan{n}';req=manifest(n,tag,arm)
    if (d/'verified.json').exists():rec.verify(d,req);return
    proof,parent,old,p=deps(n,arm)
    assert proof==req['keys']['proof']
    obj,pins=K.variants(n,arm);X=G.parent(n,arm)
    _,_,part=R.load_saved(G.place(n,arm,TAG))
    scene,base,models,_,_,_,_,_=Y.resources(n,arm,TAG,Z.PINS[arm]);a=models[KEY]
    assert scene['parent']==X.s.fingerprint and scene['branches'][KEY]==req['keys']['extension']
    for key in NAMES:
        for name in sh.GEOMETRY:assert torch.equal(obj[key][name],base[name])
    rec.put(d/'request.json',req)
    guard=guards(X,a,part['stable2'],obj,arm)
    print('JOINT_GUARD',arm,n,*[sum(not z['ok'] for z in guard if z['color']==k) for k in NAMES],flush=True)
    files=[d/'request.json'];images=[];digests=[];metrics=[]
    oldhash={(int(z['view']),z['key']):z for z in rd(parent/'replay.csv')}
    oldrows={(int(z['camera']),z['arm'],z['part']):z for z in rd(parent/'metrics.csv')}
    assert len(oldhash)==75 and len(oldrows)==225
    rt=V.target(SIX);assert V.ready(SIX)==io.read(rt/'eligibility.json')
    bank,_,_,hh=V.bank34(n,SIX,rt);zones=Zones(n)
    assert len(bank)==25 and hh==proof['camera'] and zones.hashes==proof['sources']
    for v,k,e,im,y,sets in bank:
        valid=sets['fg'][0]&(y>0);labels=zones.camera(k,e,y.double(),valid)
        common=V.add_domain(sets,labels,valid)
        view=P.View('score',k,e,1200,1600,'readout',-1)
        ref=f'v{v:02d}/verified.json'
        compare=rec.read(old/ref,p['files'][ref])
        assert compare['view']==v
        rows={m['part']:m for m in compare['metrics']}
        u=B.weights(a,view,('Local',))['Local']
        for key in NAMES:
            before=R.render(obj[key],view)
            for name in before:assert V.msha(before[name])==oldhash[v,key][name],(n,v,arm,key,name,'baseline')
            del before
            t1=R.now();z=combined(view,obj[key],a,u);dt=R.now()-t1
            dig={name:V.msha(z[name]) for name in ('rgb','alpha','z','id')}
            for name in dig:
                if key=='Parent' or name!='rgb':assert dig[name]==compare['sha'][name],(n,v,arm,key,name,'overlay')
            digests.append(dict(scan=n,parent=arm,view=v,key=key,**dig))
            if v in (1,29,47):
                f=d/f'{key}-rgb{v:02d}.png'
                V.png(f,arr((z['rgb'].clamp(0,1)*255).round().byte())[...,::-1]);files.append(f)
                images.append((v,key))
            for m in V.measure(n,key,v,dt,z['rgb'],z['z'],z['alpha'],im,y,common):
                m['miss_rate']=m['miss']/m['n'];role=m['part'];prev=rows[role]
                par=oldrows[v,key,role]
                assert int(par['n'])==int(m['n']) and int(par['pixels'])==int(m['pixels'])
                for name in ['camera','part','n','miss','L200','L5','mean_alpha','pixels']:
                    assert m[name]==prev[name],(v,name,arm,key)
                if key=='Parent':
                    assert max(abs(float(m[name])-float(prev[name])) for name in STATS)<2.e-6
                metrics.extend((metric(n,arm,v,key,0,par),metric(n,arm,v,key,1,m)))
            del z
    assert len(digests)==75 and len(images)==9 and len(metrics)==450
    result=[]
    for key in NAMES:
        for layer in (0,1):
            for part in PARTS:
                g=[z for z in metrics if (z['key'],z['layer'],z['part'])==(key,layer,part)]
                assert len(g)==25 and len({z['view'] for z in g})==25
                result.append(dict(scan=n,parent=arm,key=key,layer=layer,part=part,
                     **{k:st.mean(x[k] for x in g) for k in STATS}))
    for name,q in [('hash',digests),('guard',guard),('metrics',metrics),('summary',result)]:
        f=d/(name+'.csv');rec.table(f,q);files.append(f)
    rec.seal(d,req,files,seconds=R.now()-t,peak=torch.cuda.max_memory_allocated(),count=len(a['row']),failed=sum(not z['ok'] for z in guard))
    rec.verify(d,req)
    print('JOINT_SCENE',arm,n,*[round(z['psnr'],7) for z in result if z['part']=='whole'],flush=True)
def summary(tag,arm):
    d=path(tag)/arm;files=[];values={};receipt={};guards=[];cases=[]
    for n in SIX:
        p=d/f'scan{n}';q=rec.verify(p,manifest(n,tag,arm))
        receipt[str(n)]=rec.sha(p/'verified.json')
        rows=rd(p/'summary.csv');guards+=rd(p/'guard.csv')
        assert len(rows)==18
        for r in rows:
            values[n,r['part'],int(r['layer']),r['key']]=r
    assert len(values)==108 and len(guards)==648
    for n in SIX:
        for part in PARTS:
            for col in STATS:
                def get(layer,key):return float(values[n,part,layer,key][col])
                plus=get(1,'SH3');step=get(0,'SH3');e1=get(1,'SH1');e0=get(0,'SH1')
                x=dict(scan=n,part=part,metric=col,parent=get(0,'Parent'),old_live=get(1,'Parent'),sh1=e0,
                     fixed=step,joint=plus,sh1_live=e1,layer=plus-step,order=step-e0,live_order=plus-e1,
                     joint_vs_legacy=plus-get(0,'Parent'),both_colors=plus-get(1,'Parent'),cross=(plus-e1)-(step-e0))
                if col in ('L200','L5','miss_rate'):assert x['order']==x['cross']==x['both_colors']==0
                cases.append(x)
    agg=[]
    for part in PARTS:
        for col in STATS:
            rows=[r for r in cases if (r['part'],r['metric'])==(part,col)];assert len(rows)==6
            for name in list(rows[0])[3:]:
                y=[x[name] for x in rows]
                leave=[st.mean(y[:j]+y[j+1:]) for j in range(6)]
                agg.append(dict(part=part,metric=col,term=name,mean=st.mean(y),median=st.median(y),positive=sum(t>0 for t in y),
                                low=min(leave),high=max(leave)))
    gr=[]
    for key in NAMES:
        u=[r for r in guards if r['color']==key]
        assert len(u)==216 and set(r['ok'] for r in u)<={'True','False'}
        gr.append(dict(color=key,views=len(u),fail=sum(r['ok']!='True' for r in u),
            depth=sum(int(r['stable_depth']) for r in u),ids=sum(int(r['stable_ids']) for r in u),
            source_depth=sum(int(r['z_changes']) for r in u if int(r['source'])),
            rgb=max(float(r['stable_rgb']) for r in u),alpha=max(float(r['stable_alpha']) for r in u)))
    o=d/'all'
    for name,rows in [('contrasts',cases),('summary',agg),('protection',gr)]:
        f=o/(name+'.csv');rec.table(f,rows);files.append(f)
    req=dict(seals=receipt,profile=K.profile(),arm=arm,tag=tag,code=rec.sha(Path(__file__).resolve()))
    rec.seal(o,req,files);rec.verify(o,req)
    print('JOINT_LOCK',arm,[z['fail'] for z in gr],rec.sha(o/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','run','seal'])
    p.add_argument('--tag',default='join1');p.add_argument('--parent',default=K.NATIVE,choices=G.PARENTS)
    p.add_argument('--scan',type=int,nargs='+',choices=SIX,default=list(SIX))
    z=p.parse_args();assert __debug__;arm=z.parent
    if z.action=='run':R.setup();cv2.setNumThreads(1);R.renderer.check_id()
    with G.scope(arm,TAG):
        if z.action=='check':
            for n in z.scan:
                r=manifest(n,z.tag,arm)
                assert r['profile']['sh_degree']==3 and r['keys']['move']==Z.PINS[arm]
                print('JOINT_INPUT',n,arm,r['keys']['proof']['camera'],flush=True)
        elif z.action=='seal':summary(z.tag,arm)
        else:
            for n in z.scan:run(n,z.tag,arm);gc.collect();torch.cuda.empty_cache()

"""Single locked opening. All selected ETH3D poses, normalized prediction to metres.
Use exactly the per-image mapping, depth and held-view implementation used in 47C6/48B.
"""
import r48_ethread as P
import r52_keth as KX
from r52_seal import *
import numpy as np,cv2,torch,gc
import concurrent.futures as cf
from statistics import mean
Q=P.Q;I=P.I;C=P.C
assert I is KX.X.I and I.safe_archive is KX.X.safe and set(I.PLAN)==set(Z.NAMES)
OUT=O/'external'
AUD=sha(Path(__file__))
ARMS=Z.ETH
CONTRASTS=(('D3','D7'),('D0','D7'))
def prepare(s,j,req,q):
    gate()
    name=req['names'][j];raw=q['raw'][name];cam=q['camera'][name]
    depth,h=Q.reference(s,name,raw)
    im,hs=I.rgb(s,'undistorted',name,(cam['h'],cam['w']))
    rgb=cv2.resize(im,(672,504),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(float)/255.;del im
    x,y,m=C.mapgrid(cam,raw,672,504)
    g=P.S.sample(depth,x,y,1,1,m).astype('f8')
    return g,rgb,depth if j<3 else None,dict(scene=s,index=j,name=name,valid=int(np.isfinite(g).sum()),image=hs,depth=h)
def verify_scene(s):
    doc,h=gate()
    v=doc['eth'][s]
    match(ETH/s/'sealed.json',v['seal'])
    req,trip,k,e,q,pose=KX.state(s)
    assert v['unit']==req['unit'] and read(ETH/s/'sealed.json')['request']==req
    for a in ARMS:match(ETH/s/a/'verified.json',v['models'][a]['proof'])
    return req,trip,k,e,q,pose
@torch.no_grad()
def scene(s):
    req,trip,kv,ex,q,poses=verify_scene(s)
    unit=req['unit'];names=req['names'];base=Z.CAM['manifest'][s]
    spec=dict(scene=s,gate=gate()[1],program=AUD,reader=P.VERSION_R,eval=sha(Path(Q.__file__)),
              depth=sha(Path(P.S.__file__)),pred=sha(Path(P.X.render.__code__.co_filename)),
              archives=base['pins'],arms=list(ARMS),pairs=[list(x) for x in CONTRASTS],unit=unit)
    dst=OUT/s
    if (dst/'verified.json').exists():R.verify(dst,spec);return
    R.put(dst/'request.json',spec)
    init=time.monotonic()
    pred,traces=P.render_scene(ETH/s,ARMS,req,kv,ex)
    print('EXT52_PRED',s,len(traces),round(time.monotonic()-init,3),flush=True)
    cams=[];regions=[];effects=[];audit=[];sources=[]
    with P.safe_cache(s),cf.ThreadPoolExecutor(2) as pool:
        pending={i:pool.submit(prepare,s,i,req,q) for i in range(2)}
        for j,name in enumerate(names):
            g,ref,dep,v=pending.pop(j).result()
            if j+2<len(names):pending[j+2]=pool.submit(prepare,s,j+2,req,q)
            if j<3:sources.append(dep)
            overlap=1. if j<3 else float(q['choice']['held'][j-3][0])
            kind='source' if j<3 else 'near' if overlap>=.5 else 'far'
            if j>=3:
                assert name==base['held'][j-3][1] and abs(overlap-base['held'][j-3][0])<1.e-10
            audit.append(dict(v,kind=kind,overlap=overlap))
            row=dict(scene=s,index=j,name=name,kind=kind,overlap=overlap)
            mask=np.isfinite(g)
            z={a:pred[a][j]['z'].astype('f8')/unit for a in ARMS}
            common=np.logical_and.reduce([w>0 for w in z.values()])
            groups={} if j<3 else dict(Q.groups(g,poses[name],kv[j],sources,names[:3],q,poses))
            hit={};cover={}
            for a in ARMS:
                rgb=pred[a][j]['rgb'].astype('f8').clip(0.,1.)
                mse=float(((rgb-ref)**2).mean())
                stat=Q.ds(z[a],g,mask,common)
                cams.append(dict(row,arm=a,black=int(not z[a].any()),black_rgb=int(not rgb.any()),psnr=-10.*math.log10(mse),ssim=Q.SSIM(rgb,ref),**stat))
                if j>=3:
                    split=[dict(row,arm=a,group=group,**Q.ds(z[a],g,sel,common)) for group,sel in groups.items()]
                    assert all(sum(x[k] for x in split)==stat[k] for k in ('n','valid','hit2','hit5','hit10','hit20'))
                    regions.extend(split)
                cover[a]=mask&(z[a]>0);hit[a]=cover[a]&(abs(z[a]-g)<=.05)
            for u,w in CONTRASTS:
                gain=hit[w]&~hit[u];loss=hit[u]&~hit[w]
                assert int(gain.sum())-int(loss.sum())==int(hit[w].sum())-int(hit[u].sum())
                effects.append(dict(row,parent=u,arm=w,n=int(mask.sum()),gain=int(gain.sum()),loss=int(loss.sum()),both=int((hit[u]&hit[w]).sum()),
                    add_hit=int((gain&~cover[u]).sum()),gain_common=int((gain&cover[u]).sum()),drop_hit=int((loss&~cover[w]).sum()),loss_common=int((loss&cover[w]).sum())))
            if j%10==0:print('EXT52_CAMERA',s,j,len(names),flush=True)
    assert len(cams)==len(ARMS)*len(names) and sum(a['kind']=='near' for a in audit)==base['near']
    for lab,data in [('camera',cams),('domain',regions),('transitions',effects),('audit',audit),('traces',traces)]:R.table(dst/(lab+'.csv'),data)
    R.seal(dst,spec,P.allfiles(dst),seconds=time.monotonic()-init)
    R.verify(dst,spec)
    print('EXT52_SCORED',s,len(cams),round(time.monotonic()-init,3),sha(dst/'verified.json'),flush=True)
def summary(rows,meta):
    def avg(k,values,den=None):
        use=[float(r[k])/int(r[den]) if den else float(r[k]) for r in values if not den or int(r[den])>0]
        return mean(use) if use else None
    rd=lambda v:100.*v if v is not None else None
    data=dict(meta,views=len(rows),depth_views=sum(int(r['n'])>0 for r in rows),pixels=sum(int(r['n']) for r in rows),
         conditional_views=sum(int(r['valid'])>0 for r in rows),common_views=sum(int(r['common'])>0 for r in rows))
    for k in ('hit2','hit5','hit10','hit20','valid','cap20','cap100'):data[k]=rd(avg(k,rows,'n'))
    for k,o,d in [('conditional_cm','abs','valid'),('common_cm','matched','common')]:data[k]=rd(avg(o,rows,d))
    if 'psnr' in rows[0]:
        for k in ('ssim','psnr'):data[k]=avg(k,rows)
        for k in ('black','black_rgb'):data[k]=sum(int(r[k]) for r in rows)
    return data
def combine():
    rows=[];regions=[];transitions=[];raw=[];links=[];domains=[];proof={}
    for s in Z.NAMES:
        dst=OUT/s;q=R.verify(dst)
        assert q['request']['gate']==gate()[1] and q['request']['program']==AUD
        proof[s]=sha(dst/'verified.json')
        a=P.rows(dst/'camera.csv');b=P.rows(dst/'domain.csv');z=P.rows(dst/'transitions.csv')
        raw.extend(a);links.extend(z);domains.extend(b)
        for part in ('source','near','far','all'):
            def select(row):
                return (row['kind']!='source' if part=='all' else row['kind']==part)
            for arm in ARMS:
                sub=[r for r in a if select(r) and r['arm']==arm]
                if not sub:continue
                meta=dict(scene=s,part=part,arm=arm)
                rows.append(summary(sub,meta))
                if part=='source':continue
                for g in sorted({r['group'] for r in b}):
                    u=[r for r in b if select(r) and r['arm']==arm and r['group']==g]
                    assert len(u)==len(sub)
                    regions.append(summary(u,dict(meta,group=g)))
            for u,w in CONTRASTS:
                x=[r for r in z if select(r) and r['parent']==u and r['arm']==w and int(r['n'])>0]
                if not x:continue
                out=dict(scene=s,part=part,arm=w,parent=u,depth_views=len(x))
                for k in ('gain','loss','both','add_hit','gain_common','drop_hit','loss_common'):
                    out[k]=100.*mean(float(r[k])/int(r['n']) for r in x)
                transitions.append(out)
    for a in ARMS:
        for part,count in [('near',88),('all',245)]:
            x=[r for r in rows if r['arm']==a and r['part']==part]
            assert len(x)==6 and sum(r['views'] for r in x)==count
            print('EXTERNAL52',a,part,count,*[round(mean(r[k] for r in x),6) for k in ('hit2','hit5','hit10','valid','cap20','psnr','ssim')],sum(r['black'] for r in x),flush=True)
    p=PAPER/'external';files=[]
    for lab,data in [('scene',rows),('camera',raw),('domain',regions),('transitions',transitions),('changes',links),('regions_raw',domains)]:
        f=p/(lab+'.csv');R.table(f,data);files.append(f)
    R.put(p/'all.json',rows)
    R.seal(p,dict(program=AUD,gate=gate()[1],proof=proof),files+[p/'all.json']);R.verify(p)
    print('EXTERNAL52_SEALED',sha(p/'verified.json'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='adapter':
        assert not FINAL.exists()
        print('EXTERNAL52_ADAPTER',Z.NAMES,AUD,P.VERSION_R,flush=True)
    else:
        gate()
        if sys.argv[1]=='combine':combine()
        else:
            assert sys.argv[1]=='run'
            KX.init();KX.k.precise();KX.k.reset39()
            for s in sys.argv[2:] or Z.NAMES:scene(s);gc.collect()

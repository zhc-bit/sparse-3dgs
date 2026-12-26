"""Post-seal 51B and position audit. Same RGB on all splats, same prediction
IDs as the fitted run. Equal cameras before equal scans for every rate."""
import os,sys,gc,time,csv
from pathlib import Path
from collections import defaultdict
from statistics import mean
import numpy as np,torch
import r48_stats as S,r49_decide as Z,r49_rays as Y,r48_depth as D,r51_read as A
from r48_depth import R,J,eng,k,B,V,M,Q,sha,read,sets,load
VERSION=sha(Path(__file__).resolve())
def spec(task,group):
    assert task in ('51B','51C') and group in ('dev','six')
    root=J/'results'/task
    tags=read(root/(group+'.json'))['arms']
    if task=='51B':
        name='O5';pairs=[('O5',t) for t in tags if t!='O5']
    else:
        name='Original';pairs=[('Original',t) for t in tags if t!='Original']
    pairs+=[('K5',t) for t in tags]
    plans=[(task,{t:t for t in tags}),('48B',{'111':'K5'})]
    return plans,pairs,name
def fixed_scene(n,group,d,req,data):
    if (d/'verified.json').exists():R.verify(d,req);return
    tic=time.monotonic()
    R.put(d/'request.json',req)
    _,w,_=B.inputs(n);color=k.T(w['rgb']).reshape(-1,3)/255.
    fields={a:M.fetched(p[n][1],p[n][0]['model']) for a,p in data.items()}
    bank,_=D.E.A.E.bank(n)
    hashes={(a['tag'],a['camera']):a for a in D.table(Path(req['rays'])/'hash.csv')}
    rows=[];corrections=[];vertices=[]
    for a,rec in data.items():
        v=R.verify(rec[n][1])
        vertices.append(dict(scan=n,tag=a,vertices=v['mesh']['vertices'],mesh=v['mesh']['sha'],geom=v['positions']['xyz'],
              time=v['time']['mesh'],optical=v['time']['extinction']-v['time']['graph'],peak=v['peak']))
    reg=read(A.ROOT/(group+'-sealed.json'))
    record=read(A.ROOT/f'scan{n}/index.json',reg[str(n)])
    for it,(v,kv,ex,im,y,s) in enumerate(bank):
        pix=(y>0).flatten().nonzero().flatten()
        truth=y.flatten()[pix].double();view=A.view_of(kv,ex)
        ad=A.folder(n,v);R.match(ad/'verified.json',record['hashes'][str(v)])
        lock=read(ad/'verified.json')
        with np.load(R.match(ad/'audit.npz',lock['files']['audit.npz'])) as z:
            code=k.T(z['code'][1],torch.uint8)
        assert len(code)==len(pix)
        ok=(code>=2)&(code<=6)
        known=(code==3)|(code==4)
        absent=(code<=1)
        hit={};valid={}
        for a,f in fields.items():
            with M.strict():r=eng.render(Q.uniform(f.geo,color),view)
            assert all(V.msha(r[t])==hashes[a,str(v)][t] for t in ('id','z','alpha'))
            rows+=V.measure(n,a,v,0.,r['rgb'],r['z'],r['alpha'],im,y,s)
            dep=D.states(r,pix)
            hit[a]=(dep-truth).abs()<=5.;valid[a]=dep.isfinite()
        for parent,tag in req['pairs']:
            was,now=hit[parent],hit[tag]
            repair=~was&now;damage=was&~now
            both=valid[parent]&valid[tag]
            delta=dict(right=was,new=now,fix=repair,harm=damage,old_layer_fix=repair&ok&valid[parent],
                       layer_fix=repair&ok&both,layer_harm=damage&ok&both,old_layer_mask_repair=repair&known,
                       new_miss=damage&~valid[tag],miss_repair=repair&~valid[parent],no_near_repair=repair&absent,has_near_harm=damage&ok)
            cnt=torch.stack(list(delta.values())).sum(1).long().cpu().tolist()
            z=dict(scan=n,camera=v,parent=parent,tag=tag,n=len(pix),**dict(zip(delta,cnt)))
            z['net']=z['fix']-z['harm']
            z['net_layer']=z['layer_fix']-z['layer_harm']
            z['conservative']=z['old_layer_fix']-z['has_near_harm']
            assert z['net']==z['new']-z['right']
            corrections.append(z)
        if it==0 or (it+1)%10==0:print('FIXED',n,v,it+1,round(time.monotonic()-tic,1),flush=True)
    for key,x in [('rgb',rows),('paired',corrections),('vertices',vertices)]:R.table(d/(key+'.csv'),x)
    R.seal(d,req,B.allfiles(d));R.verify(d,req)
@torch.no_grad()
def fixed(task,group):
    cfg=spec(task,group);plans,pairs,name=cfg
    y=J/f'reports/{task}-rays/{group}'
    if not (y/'verified.json').exists():Y.run(task,group,cfg)
    R.verify(y)
    eng.setup();torch.set_num_threads(2)
    pin,data,_=Y.extract(plans,group)
    out=J/f'reports/{task}-fixed/{group}'
    verified={};corrections=[];color=[];vertices=[]
    for n in sets[group]:
        d=out/f'scan{n}';p=y/f'scan{n}';R.verify(p)
        req=dict(program=VERSION,scan=n,task=task,group=group,source=pin,pairs=list(map(list,pairs)),rays=str(p),
              ref=sha(p/'verified.json'),classifications=sha(A.ROOT/(group+'-sealed.json')),color='raw source sRGB /255, no angular solve; require identical hit ID, alpha and z')
        fixed_scene(n,group,d,req,data)
        gc.collect();torch.cuda.empty_cache()
        verified[str(n)]=sha(d/'verified.json')
        vertices+=D.table(d/'vertices.csv')
        x=D.table(d/'paired.csv')
        for a,b in pairs:
            r=[z for z in x if z['parent']==a and z['tag']==b];assert len(r)==25
            keys=list(r[0])[5:]
            row=dict(scan=n,parent=a,tag=b,**{k:100*mean(int(u[k])/int(u['n']) for u in r) for k in keys})
            row.update({'total_'+k:sum(int(u[k]) for u in r) for k in keys})
            corrections.append(row)
        x=D.table(d/'rgb.csv')
        for tag in data:
            for part in ['whole','fg']:
                r=[z for z in x if z['arm']==tag and z['part']==part];assert len(r)==25
                color.append(dict(scan=n,tag=tag,part=part,**{k:mean(float(u[k]) for u in r) for k in ['psnr','ssim','L200']}))
    totals=[]
    for a,b in pairs:
        r=[x for x in corrections if x['parent']==a and x['tag']==b]
        row=dict(parent=a,tag=b)
        for key in list(r[0])[3:]:row[key]=(sum if key.startswith('total_') else mean)(x[key] for x in r)
        totals.append(row)
        print('LAYER',a,b,*[round(row[k],6) for k in ('net_layer','net','new_miss','conservative','total_net_layer','total_net')],flush=True)
    for key,r in [('paired',corrections),('mean',totals),('fixed',color),('vertices',vertices)]:R.table(out/(key+'.csv'),r)
    R.seal(out,dict(program=VERSION,sources=verified,rays=sha(y/'verified.json')),sorted(out.glob('*.csv')));R.verify(out)
    print('LOCK51FIX',task,group,sha(out/'verified.json'),flush=True)
def decide(task,group):
    root=J/'results'/task
    plans,pairs,parent=spec(task,group);raw={};pins={}
    for p,z in plans:Z.stack(p,group,raw,pins,z)
    out=J/f'reports/{task}-{group}'
    y=J/f'reports/{task}-rays/{group}';R.verify(y)
    f=J/f'reports/{task}-fixed/{group}';R.verify(f)
    pins.update(views=sha(y/'verified.json'),fixed=sha(f/'verified.json'))
    layers={(a['parent'],a['tag']):a for a in D.table(f/'mean.csv')}
    trans={(a['parent'],a['tag'],a['part']):a for a in D.table(y/'transition-mean.csv')}
    fixedrows=D.table(f/'fixed.csv');vertices=D.table(f/'vertices.csv')
    tags=list(plans[0][1]);ns=sets[group]
    cost=[]
    for a in [*tags,'K5']:
        rgb=[x for x in fixedrows if x['tag']==a];vv=[x for x in vertices if x['tag']==a]
        assert len(vv)==len(ns) and len(rgb)==2*len(ns)
        p=dict(tag=a,**{k:mean(float(x[k]) for x in vv) for k in ['vertices','time','optical','peak']})
        for part in ('whole','fg'):
            for m in ('psnr','ssim'):p[part+'_'+m]=mean(float(x[m]) for x in rgb if x['part']==part)
        cost.append(p)
        print('FIXED_COST',a,*[round(p[t],5) for t in ['whole_psnr','fg_psnr','time','optical','vertices']],flush=True)
    R.table(out/'fixed-cost.csv',cost)
    gates=[];gate={}
    for a,b in pairs:
        test=S.comp(ns,raw,a,b);z=layers[a,b]
        assert int(z['total_net'])==int(trans[a,b,'whole']['count_net'])
        part=trans[a,b,'stable_multi']
        assert int(part['scenes'])==len(ns)
        extra=test['whole_miss_rate']<=.001 and float(z['net_layer'])>0 and int(z['total_net_layer'])>0
        if group=='six':extra&=test['d2s_keep']<=-.01
        item=dict(parent=a,tag=b,CD_gain=test['mean'],accuracy_gain=-test['d2s_keep'],miss_pp=test['whole_miss_rate']*100,
              layer_pp=float(z['net_layer']),layer_count=int(z['total_net_layer']),net_pp=float(z['net']),stable_multi=float(part['net']),
              stable_miss=float(part['damage_miss']),common_gate=test['joint_numeric_only'],special=extra,eligible=bool(test['joint_numeric_only'] and extra))
        gate[a,b]=item;gates.append(item)
        print('GATE',a,b,*[round(item[k],7) for k in ('CD_gain','accuracy_gain','miss_pp','layer_pp','net_pp','stable_multi')],item['eligible'],flush=True)
    R.table(out/'criteria.csv',gates)
    if task=='51C' and 'Modified' in tags:
        inter=[]
        for n in ns:
            x=dict(scan=n)
            for k in S.metrics:x[k]=(raw[n,'Combined'][k]-raw[n,'Modified'][k])-(raw[n,'Corrected'][k]-raw[n,'Original'][k])
            inter.append(x)
        R.table(out/'interactions.csv',inter)
    Z.save(out,group,raw,pins,pairs,dict(program=VERSION,gate='DTU miss as a fraction, 0.001 = 0.1pp. Both-hit transitions net at 5mm on fixed eligible rays; stable region and tails manually reviewed.'))
    metric=lambda a:mean(raw[n,a]['keep'] for n in ns)
    candidates=['O6','O7','O8'] if task=='51B' else ['Combined' if 'Combined' in tags else 'Corrected']
    eligible=[a for a in candidates if a in tags and gate[parent,a]['eligible'] and gate['K5',a]['eligible']]
    candidate=min(eligible,key=metric) if eligible else None
    if group=='dev' and task=='51B':
        simple=min(['O0','O1','O2','O3'],key=metric)
        send=['O5',simple,'O4']+([candidate] if candidate else [])
        assert len(set(send))==len(send)
        R.put(root/'decision.json',dict(program=VERSION,dev=sha(root/'dev-sealed.json'),report=sha(out/'verified.json'),simple=simple,
                candidate=candidate,send=send,review='Only one candidate allowed, conditional on local damage review. Do not rescreen on six.'))
        print('SEND51B',simple,candidate,send,flush=True)
    else:
        R.put(root/(group+'-outcome.json'),dict(program=VERSION,report=sha(out/'verified.json'),candidate=candidate,requires_review=True))
        print('REVIEW',task,group,candidate,flush=True)
if __name__=='__main__':
    mode,task,group=sys.argv[1:]
    assert mode in ('fixed','decide')
    (fixed if mode=='fixed' else decide)(task,group)

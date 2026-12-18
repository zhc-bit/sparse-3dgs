"""R42E, common 25-view DTU readout. Requires the complete six-scene
prediction manifest. Preserve the original R42 foreground and hit semantics.
"""
import os,sys,csv,time,argparse,gc
from pathlib import Path
from unittest.mock import patch
import torch,cv2,numpy as np
from . import r42_sixgeo as G,r42_sixseal as seal,r42_sixfit as F,r42_sixinputs as S
from . import r42_serve as serve,r42_views as V,r34_fov as fov
from .r32_motion import precise,T,arr
from .r33_eval import depths
from .r39_state import receipt39
from .r42_sixinputs import E,SIX,SOURCES,io,save,verified,folder
from .r32_sources import table
PANELS=(1,29,47)
HERE=Path(__file__)
def home(n):
    assert n in SIX
    d=E/'views'/f'scan{n}';assert d.resolve()==d
    return d
def parent(key):
    return {'K':'K','Krebuild':'K','Native':'K','M0':'K','M1':'M0','Historical':'K'}[key]
def models(n,r,keys):
    out={}
    for k in keys:
        v=r['models'][k];path=seal.resolve(v)
        if k in ('M1','M0','Historical'):
            m=F.load_cloud(n,k);assert m[2]==v['sha'] and m[3]>0
            out[k]=m
        else:
            q=S.pts.cuda(S.pts.read(path));c=len(q['xyz'])
            assert c==1016064
            out[k]=(k,q,v['sha'],c)
    return out
def reference(n,proof,manifest,root):
    d0,u,_=receipt39(n,'39KET')
    d1,w,_=fov.receipt(n,'34XT')
    sources={t:io.sha(root/(t+'.json')) for t in ('eligibility','image','depth')}
    result={}
    for k,d,q,key in [('K',d0,u,'Atlas'),('Historical',d1,w,'native')]:
        assert q['proof']==proof and q['data']==sources,(n,key)
        if k=='K':assert q['manifest']==manifest
        else:assert q['arms']['native'][:2]==['34MT','native']
        def records(file):
            with verified(d/file,q['files'][file]).open() as f:return [r for r in csv.DictReader(f) if r['arm']==key]
        hashes={int(r['view']):r for r in records('view_hashes.csv')}
        rows={(int(r['camera']),r['part']):r for r in records('views.csv')}
        assert set(hashes)==set(fov.ALL) and len(rows)==50
        result[k]=(hashes,rows)
    return result
def match(n,key,v,obs,source,record):
    hashes,rows=source
    y=dict(scan=n,arm=key,camera=v)
    for a,b in [('z','median'),('alpha','alpha'),('rgb','rgb')]:
        assert V.msha(obs[a])==record['sha'][a]
        y[b]=int(hashes[v][b]==record['sha'][a])
    for p in record['metrics']:
        if p['part'] in ('fg','whole'):
            q=rows[v,p['part']]
            for x in ['n','pixels','hit','within5','miss','windows','psnr','ssim','L5','L200']:
                gap=abs(float(q[x])-p[x])
                y[x]=max(y.get(x,0.),gap)
    y['exact']=int(all(y[k] for k in ['median','alpha','rgb']))
    y['consistent']=int(max(y[k] for k in ('n','pixels','hit','within5','miss','windows','psnr','ssim','L5','L200'))<1.e-6)
    return y

def extra(d,files):
    d.mkdir(exist_ok=True,parents=True)
    out={}
    for name,pix in files.items():
        path=d/name
        if not path.exists():V.png(path,np.ascontiguousarray(pix))
        assert np.array_equal(cv2.imread(str(path),cv2.IMREAD_UNCHANGED),pix)
        out[name]=io.sha(path)
    return out
def pair(n,key,v,obs,base,y,valid,labels):
    z=depths(obs['z'][valid]);p=depths(base['z'][valid])
    b=y[valid].double()
    assert b.numel()==labels.numel() and b.min()>0
    a=(z-b).abs();r=(p-b).abs()
    out=[]
    for domain,keep in [('fg',torch.ones_like(labels,dtype=torch.bool)),('common',labels%8>=4),('cropped',labels%8==3)]:
        m=int(keep.sum())
        if not m:continue
        row=dict(scan=n,arm=key,base=parent(key),camera=v,part=domain,n=m)
        for level in (5,20):
            old=r<=level;new=a<=level
            row['good'+str(level)]=int((old&keep).sum())
            row['damage'+str(level)]=int((old&(~new)&keep).sum())
            row['repair'+str(level)]=int(((~old)&new&keep).sum())
            assert row['good'+str(level)]-row['damage'+str(level)]+row['repair'+str(level)]==int((new&keep).sum())
        out.append(row)
    return out

def extras(out,obs,ref,y,fg):
    # Signed distance image in tenths of a mm. 0 outside support, 1 no hit.
    # 32768 is zero error. Damage legend 1 retained, 2 lost, 3 repaired, 4 both fail.
    valid=fg&(y>0)
    z=depths(obs['z']);u=depths(ref['z'])
    delta=z-y.double()
    err=torch.where(valid&z.isfinite(),32768+(10*delta).round().clamp(-32766,32766),valid.double())
    good=abs(delta)<=20;prior=abs(u-y.double())<=20
    damage=valid.byte()*(1+(~good).byte()+2*(~prior).byte())
    alpha=(obs['alpha'].double().clamp(0.,1.)*65535).round()
    return extra(out,{'alpha16.png':arr(alpha).astype('u2'),'signed10.png':arr(err).astype('u2'),
                      'transition20.png':arr(damage).astype('u1')})
def primary(out,im,fg,y,labels):
    valid=fg&(y>0);zone=torch.zeros_like(y,dtype=torch.uint8)
    zone[valid]=labels%8+1
    return extra(out,{'photo.png':arr((im*255).round().byte())[...,::-1],
        'mask.png':arr(fg.byte()*255),'zones.png':arr(zone)})
def write_once(d,name,rows):
    dest=d/name
    if dest.exists():
        with dest.open() as f:records=list(csv.DictReader(f))
        assert len(records)==len(rows) and all({k:str(v) for k,v in q.items()}==r for q,r in zip(rows,records))
    else:table(dest,rows)
    return io.sha(dest)

@torch.no_grad()
def run(h,n):
    row=G.read(h,n);keys=G.viewarms(row)
    root=V.target(SIX)
    assert V.ready(SIX)==io.read(root/'eligibility.json')
    precise();torch.cuda.reset_peak_memory_stats()
    bank,proof,_,hh=V.bank34(n,SIX,root)
    assert set(v for v,*_ in bank)==set(fov.ALL) and len(bank)==25
    prev=reference(n,proof,hh,root);material=models(n,row,keys)
    geo=G.Zones(n);base=home(n);base.mkdir(exist_ok=True,parents=True)
    ph=save(base/'camera-evidence.json',dict(proof=proof,manifest=hh))
    req=dict(scan=n,source=geo.hashes,proof=hh,cameras=ph,K=material['K'][2],lock=h,
        code=io.sha(HERE),renderer=io.sha(Path(serve.__file__)),scorer=io.sha(Path(V.__file__)),
        geometry=io.sha(Path(G.__file__)),panels=list(PANELS),keys=keys)
    sig=save(base/'request.json',req)
    jobs={key:dict(**req,arm=key,model=material[key][2],count=material[key][3]) for key in keys}
    history={k:[] for k in keys}
    audits=[];damage=[];panels={};raw=serve.image
    for j,(v,k,e,im,y,sets) in enumerate(bank):
        fg=sets['fg'][0];valid=fg&(y>0)
        labels=geo.camera(k,e,y.double(),valid)
        common=V.add_domain(sets,labels,valid)
        assert 'common' in common
        if v in PANELS:
            dest=base/'panels'/f'v{v:02d}'
            panels[str(v)]={'real':primary(dest/'real',im,fg,y,labels)}
        obsbank={}
        ref=raw(material['K'],k,e);obsbank['K']=ref
        for key in keys:
            d=base/key/f'v{v:02d}'
            def image(*a,**kw):
                assert key!='K' and key not in obsbank
                obsbank[key]=raw(*a,**kw)
                return obsbank[key]
            with patch.object(V.model,'image',image):
                rec=V.commit_view(n,key,v,d,jobs[key],k,e,im,y,common,labels,ref,material[key])
            history[key].append(rec)
            if key not in obsbank:
                obsbank[key]=raw(material[key],k,e)
                assert all(V.msha(obsbank[key][t])==rec['sha'][t] for t in ('z','rgb','id','alpha'))
            obj=obsbank[key];target=obsbank[parent(key)]
            damage.extend(pair(n,key,v,obj,target,y,valid,labels))
            if key=='K' or key==('M0' if row['alias'] else 'Historical'):
                who='K' if key=='K' else 'Historical'
                audits.append(match(n,key,v,obj,prev[who],rec))
            if v in PANELS:panels[str(v)][key]=extras(dest/key,obj,target,y,fg)
        del ref,obsbank,obj,target
        if (j+1)%5==0:print('VIEWS42E',n,j+1,keys,torch.cuda.max_memory_allocated(),flush=True)
    assert len(audits)==50 and len(panels)==3 and len(damage)>=50*len(keys)
    files={}
    for name,data in [('replay.csv',audits),('paired-guard.csv',damage)]:
        files[name]=write_once(base,name,data)
    files['panels.json']=save(base/'panels.json',dict(lock=h,files=panels,parents={k:parent(k) for k in keys}))
    for key in keys:
        d=base/key
        if not (d/'verified.json').exists():V.finish(n,key,d,jobs[key],history[key])
        stamp=S.verify_files(d,'verified.json')
        assert stamp['request']==jobs[key] and stamp['views']==25
        files[key+'/verified.json']=io.sha(d/'verified.json')
    passed=sum(q['exact'] for q in audits);close=sum(q['consistent'] for q in audits)
    print('REPLAY42E',n,passed,close,50,len(keys)*25,flush=True)
    save(base/'readback.json',dict(scan=n,lock=h,request=sig,files=files,exact=passed,
                                    consistent=close,groups=len(keys),views=len(keys)*25))
    assert passed==close==50,'historical drift, inspect replay.csv'
def dry():
    assert len(fov.ALL)==25 and set(PANELS)<=set(fov.ALL) and not set(fov.ALL)&set(SOURCES)
    assert all(parent(k) in G.viewarms({'alias':False}) for k in G.viewarms({'alias':False}))
    y=torch.full((2,3),1000.)
    valid=torch.tensor([[False,True,True],[True,True,True]])
    labels=torch.tensor([3,4,5,11,12],dtype=torch.uint8)
    x={'z':torch.tensor([[0.,1.,1.],[1.,.910,0.]]),'alpha':torch.ones_like(y)*.75}
    b={'z':torch.tensor([[0.,1.,1.],[0.,1.,0.]])}
    rows=pair(55,'M1',1,x,b,y,valid,labels)
    assert rows[0]['damage20']==rows[0]['repair20']==1 and rows[0]['base']=='M0'
    assert [r['n'] for r in rows]==[5,3,2]
    with patch.object(sys.modules[__name__],'extra',lambda o,f:f),patch.object(sys.modules[__name__],'arr',lambda z:z.numpy()):
        t=extras(None,x,b,y,valid)
        assert t['transition20.png'].tolist()==[[0,1,1],[3,2,4]]
        assert t['signed10.png'].tolist()==[[0,32768,32768],[32768,31868,1]]
        assert t['alpha16.png'][1,1]==49151
    print('VIEW_PRE42E',len(fov.ALL),PANELS,'visibility, damage, signed error, invalid rays, alpha OK',flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['check','run'])
    p.add_argument('--seal');p.add_argument('--scan',nargs='+',type=int,choices=SIX)
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    if a.action=='check':return dry()
    assert a.scan and len(set(a.scan))==len(a.scan) and a.seal
    seal.read(a.seal);precise();serve.check_id()
    for n in a.scan:
        run(a.seal,n);gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()

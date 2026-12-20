"""44G4b. Sealed source bank vs held-out depths, ideal unshaded point footprints.
No locations, chosen branches, or maps are written back to the generator.
"""
from . import r44_strips as S,r44_fullbounds as B,r43_score as N
from .r44_strips import DEV,F,L,P,R,rec,np,sh,Path,time,gc,csv,argparse
from statistics import mean
import torch
PIN='d0108628029ea4edaac283df4f35f20f89c212b96cd3563f13321c69492ad00b'
GROUP=('all',*B.ZONE)
def root(t):
    assert t.isalnum()
    return rec.checked(rec.base(44)/'results/44G-stripread'/t)
def basecloud(bank,K,E,device):
    out={};m=bank['view'];f=bank['flags']
    for r,band in enumerate(S.BANDS):
        valid=4 if not r else 2
        for j,arm in enumerate(S.ARMS[:valid]):
            for mode in ('Self','Common'):
                eligible=(f[:,j]>0) if mode=='Self' else (f[:,:valid]>0).all(1)
                a=[]
                for v in range(3):
                    mask=(m==v)&(bank['band']==r)&eligible
                    x=bank['pixel'][mask];z=bank['z'][mask,j]
                    q=P.unproject(x,z.astype('f8'),K[v],E[v])
                    a.append(q)
                out[band,arm,mode]=torch.as_tensor(np.concatenate(a),device=device,dtype=torch.float64)
        assert len(set(len(x) for (b,a,k),x in out.items() if b==band and k=='Common'))==1
    assert len(out)==16
    return out
def raster(xyz,K,E,h,w):
    x=xyz@E[:3,:3].T+E[:3,3]
    y=x@K.T
    u,v=(y[:,:2]/x[:,2,None].clamp_min(.01)+.5).floor().long().T
    ok=(x[:,2]>.01)&(u>=-1)&(v>=-1)&(u<=w)&(v<=h)
    pix=(v+1)*(w+2)+u+1
    buf=xyz.new_full(((h+2)*(w+2),),torch.inf)
    buf.scatter_reduce_(0,pix[ok],x[ok,2]*1000.,reduce='amin',include_self=True)
    return -torch.nn.functional.max_pool2d(-buf.view(1,h+2,w+2),3,stride=1)[0]
def table(n,v,sel,fg,labels,parent,truth,maps):
    a=parent[sel];q=truth[sel];base=(a-q).abs().clamp_max(200.)
    miss=~a.isfinite();num=len(base)
    group=torch.stack([torch.ones_like(miss),*[(labels%8)==j for j in range(len(B.ZONE))]]).double()
    assert torch.all(group[1:].sum(0)==1) and torch.isfinite(q).all()
    rows=[];external=[]
    for band in S.BANDS:
        arms=S.ARMS if band=='Pair' else S.ARMS[:2]
        paired=torch.stack([maps[band,k,'Common'].isfinite() for k in arms]).all(0)
        for arm in arms:
            for mode in ('Self','Common','Overlap'):
                z=maps[band,arm,'Common' if mode=='Overlap' else mode]
                hit=paired if mode=='Overlap' else z.isfinite()
                outside=hit&~fg;empty=~parent.isfinite()
                external.append(dict(scan=n,view=v,band=band,arm=arm,mode=mode,N=fg.numel(),foreground=int(fg.sum()),
                    reached=int(hit.sum()),added=int((hit&empty).sum()),off=int(outside.sum()),
                    off_fill=int((outside&empty).sum()),no_gt=int((hit&fg&~sel).sum()),no_gt_fill=int((hit&fg&~sel&empty).sum())))
                valid=hit[sel]
                dif=z[sel]-q
                loss=dif.abs().clamp_max(200.)
                put=valid&miss;good=loss<=5.;gross=loss>20.
                gain=base-loss
                f=dict(base=base,miss=miss,available=valid,fill=put,
                    gain=put*gain,repair=put&good,gross=put&gross,
                    middle=put&~good&~gross,early=put&(dif< -5.),late=put&(dif>5.),
                    add_error=put*loss,add_L5=put*loss.clamp_max(5.),possible=valid*gain.clamp_min(0.),
                    other=valid*~miss*gain.clamp_min(0.),can_fix=valid&(base>5.)&good,
                    candidate_ok=valid&good,candidate_gross=valid&gross,candidate_error=valid*loss,
                    hit_early=valid&(dif< -5.),hit_late=valid&(dif>5.))
                val=sh.numpy(group@torch.stack(list(f.values()),dim=1).double())
                assert np.max(abs(val[0]-val[1:].sum(0)))<1.e-4
                assert np.max(abs(val[:,3]-val[:,5]-val[:,6]-val[:,7]))==0
                for k,y in zip(GROUP,val):
                    rows.append(dict(scan=n,view=v,N=num,group=k,band=band,arm=arm,mode=mode,
                                     **{field:float(r) for field,r in zip(f,y)}))
    return rows,external
def test():
    eye=torch.eye(4,dtype=torch.double)
    a=torch.tensor([[.0,.0,.5],[0.,0.,.6],[.8,1.2,.4],[1.8,.0,.3],[-.7,.7,.7]],dtype=torch.double)
    y=raster(a,eye[:3,:3],eye,5,6);goal=torch.full((5,6),torch.inf,dtype=y.dtype)
    goal[0:2,0:2]=500.;goal[2,0]=700.;goal[2:5,1:4]=400.;goal[0:2,5]=300.
    torch.testing.assert_close(y,goal,rtol=0,atol=1.e-8)
    assert raster(a[:0],eye[:3,:3],eye,5,6).isinf().all()
    fg=torch.ones_like(y,dtype=torch.bool)
    truth=torch.full_like(y,501.);parent=y.clone();parent[:2,:2]=torch.inf
    z={ (b,k,m):y for b in S.BANDS for k in S.ARMS for m in ('Self','Common') }
    rows,ext=table(24,1,fg,fg,torch.zeros_like(truth.flatten(),dtype=torch.long),parent,truth,z)
    assert len(rows)==24*len(GROUP) and len(ext)==24
    for r in rows:
        if r['group']=='all':
            assert r['fill']==r['repair']==4 and r['gross']==0 and r['gain']==796==r['possible']
    print('STRIP_READ_UNIT',len(rows),flush=True)
def meta():
    return R.meta(__file__,B.__file__,F.__file__,S.__file__,N.__file__,N.geo.__file__)
@torch.no_grad()
def run(n,t):
    st=R.now();torch.cuda.reset_peak_memory_stats()
    b,K,E=S.load(n,'gap1',PIN)
    clouds=basecloud(b,K,E,'cuda')
    data,*_=F.field(n);obj=sh.tensors(data)
    colors=B.hue(n);p,old,_=B.load(n,'Native')
    target=N.target(DEV);assert N.ready(DEV)==rec.read(target/'eligibility.json')
    views,_,_,h=N.bank34(n,DEV,target);zones=N.geo.Zones(n)
    assert h==old['request']['proof'] and zones.hashes==old['request']['source']
    d=root(t)/f'scan{n}';req=dict(scan=n,tag=t,prediction=PIN,appear=F.TRAIN,profile=F.CONFIG,
         proof=h,truth=zones.hashes,old=rec.sha(p/'verified.json'),**meta())
    if (d/'verified.json').exists():rec.verify(d,req);return
    rec.put(d/'request.json',req);allrows=[];outside=[];check=[]
    for j,(v,k,e,im,y,sets) in enumerate(views):
        camera=P.View('strip',k,e,1200,1600,'readout',-1)
        ref=R.render(obj,camera)
        f=f'v{v:02d}/verified.json';pr=rec.read(p/f,old['files'][f]);assert pr['view']==v
        assert all(N.msha(ref[k])==pr['sha'][k] for k in ('z','alpha','id'))
        assert N.msha(ref['rgb'])==colors[v]
        a=N.depths(ref['z'])
        fg=sets['fg'][0];sel=fg&(y>0);lab=zones.camera(k,e,y.double(),sel)
        gold,=[x for x in pr['metrics'] if x['part']=='fg']
        assert gold['n']==int(sel.sum()) and gold['miss']==int((~a[sel].isfinite()).sum())
        K0=torch.as_tensor(k,dtype=torch.double,device='cuda');E0=torch.as_tensor(e,dtype=torch.double,device='cuda')
        maps={q:raster(x,K0,E0,*a.shape) for q,x in clouds.items()}
        rows,out=table(n,v,sel,fg,lab,a,y.double(),maps)
        assert abs(rows[0]['base']/gold['n']-gold['L200'])<1.e-5
        check.append(dict(scan=n,camera=v,foreground=gold['n'],miss=gold['miss'],rgb=colors[v],z=pr['sha']['z']))
        allrows+=rows;outside+=out
        del ref,maps,rows,out
        if (j+1)%5==0:print('STRIP_READ',n,j+1,round(R.now()-st,2),flush=True)
    files=[d/'request.json']
    assert len(allrows)==25*24*len(GROUP) and len(check)==25 and len(outside)==600
    for k,tab in (('events',allrows),('image',outside),('check',check)):
        name=d/(k+'.csv');rec.table(name,tab);files.append(name)
    rec.seal(d,req,files,seconds=R.now()-st,peak=torch.cuda.max_memory_allocated());rec.verify(d,req)
def combine(rows,scan,kind):
    keys=['band','arm','mode']+(['group'] if kind=='events' else [])
    blocks={};records=[]
    for r in rows:blocks.setdefault(tuple(r[k] for k in keys),[]).append(r)
    assert len(blocks)==24*(len(GROUP) if kind=='events' else 1)
    for k,tab in blocks.items():
        row=dict(scan=scan,**dict(zip(keys,k)))
        local=scan!='all'
        assert len(tab)==(25 if local else 4)
        assert len(set(r['view' if local else 'scan'] for r in tab))==len(tab)
        for col in tab[0]:
            if col in row or col in ('N','view'):continue
            row[col]=mean(float(y[col])/float(y['N']) if local else y[col] for y in tab)
        if kind=='events':
            assert abs(row['gain']+row['other']-row['possible'])<1.e-6
            assert abs(row['repair']+row['gross']+row['middle']-row['fill'])<1.e-8
        records.append(row)
    return records
def summary(t):
    pins={};tables={'events':[],'image':[]}
    for n in DEV:
        p=root(t)/f'scan{n}';q=rec.verify(p)['request'];assert q['scan']==n and q['prediction']==PIN and q['tag']==t
        assert q['code']==meta()['code']
        pins[str(n)]=rec.sha(p/'verified.json')
        for key in tables:tables[key]+=combine(B.parse(p/(key+'.csv')),n,key)
    d=root(t)/'all';files=[]
    for key,tab in tables.items():
        table=combine(tab,'all',key)
        for name,content in ((key,table),(key+'-scans',tab)):
            f=d/(name+'.csv');rec.table(f,content);files.append(f)
    req=dict(tag=t,prediction=PIN,pins=pins,**meta())
    rec.seal(d,req,files);rec.verify(d,req)
    print('STRIP_DONE',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['test','run','report'])
    p.add_argument('--scan',nargs='+',type=int,choices=DEV,default=list(DEV));p.add_argument('--tag',default='sample1')
    a=p.parse_args();assert __debug__
    if a.action=='test':
        test()
        for n in DEV:
            s,k,e=S.load(n,'gap1',PIN)
            print('STRIP_CHECK',n,len(s['z']),len(B.hue(n)),flush=True)
    elif a.action=='run':
        R.setup()
        for n in a.scan:run(n,a.tag);gc.collect();torch.cuda.empty_cache()
    else:summary(a.tag)

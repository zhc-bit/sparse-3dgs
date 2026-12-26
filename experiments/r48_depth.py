"""48D fixed-ray field, mesh and first-error audit. Read sealed sources only.
Group support, derivative, edge and disagreement by 000's contributor. Gaps
are explicitly between independent source renders, not the next triangle.
All depth errors are mm and a missing ray incurs the full cap.
"""
from pathlib import Path
import sys,os,time,csv,gc,json,math
import numpy as np, torch, cv2
from experiments import r42_geo as geo,r46_score as zon,r43_record as R,r33_eval as full
from experiments.r46_kviews import M,R as eng,Q,V
import r48_factor as B,r48_eval as E
from r48_front import J,sha,read,DEV,SIX,sets,k,front,folder,load
HERE=Path(__file__).resolve()
OUT=J/'results/48D'
TAGS=(*B.SCHEDULE,'free','abs','shift')
PAIRS=[('000','111'),('011','111'),('101','111'),('110','111'),('000','100'),('000','010'),('010','011'),('100','110'),('100','101'),('000','001'),('001','011'),('free','111'),('abs','111'),('shift','111')]
def data(group):
    h={};p={}
    for t,tags in [('48B',B.SCHEDULE),('48C',TAGS[8:])]:
        h[t],q=E.records(J/'results'/t,group,tags);p.update(q)
    return h,p
def rays(kv,e,idx):
    y,x=idx//1600,idx%1600
    uv=torch.stack((x,y,torch.ones_like(x)),1).double()
    K=k.T(kv,torch.float64);E0=k.T(e,torch.float64)
    d=uv@torch.linalg.inv(K).T@E0[:3,:3]
    c=-E0[:3,3]@E0[:3,:3]
    return c,d
def visibility(z,X):
    counts=torch.zeros((4,len(X)),device='cuda',dtype=torch.int16)
    for a,K,E0,y in zip(z.A,z.K,z.E,z.refs):
        x=X@E0[:3,:3].T+1000*E0[:3,3];q=x[:,2]
        uv=(x@K.T)[:,:2]/q[:,None].clamp_min(.001)
        uv0=(x@a.T)[:,:2]/q[:,None].clamp_min(.001)
        inside=(q>0)&(uv.amin(1)>=0)&(uv[:,0]<1599)&(uv[:,1]<1199)
        u,v=uv.round().long().T;ref=y[v.clamp(0,1199),u.clamp(0,1599)]
        hit=inside&(ref>0)&((q-ref).abs()<=5)
        common=hit&(uv0.amin(1)>=0)&(uv0[:,0]<1551)&(uv0[:,1]<1163)
        u,v=uv.floor().long().T;u=u.clamp(0,1598);v=v.clamp(0,1198)
        b=torch.stack([y[v,u],y[v+1,u],y[v,u+1],y[v+1,u+1]])
        hidden=inside&(b.amin(0)>0)&(q-b.amax(0)>5)
        counts+=torch.stack([inside,hidden,hit,common]).short()
    inside,hidden,hits,common=counts
    return (inside>0).byte()+(hidden==3).byte()+2*(hits>=1).byte()+(hits>=2).byte(),(common>0).byte()
def source(w,n):
    p=load(folder(n)/'pairs.npz')
    z,K,E0=[k.T(w[t]) for t in ('z','K','E')]
    cols=[]
    for i in range(3):
        row=[]
        for j in range(3):
            if i==j:continue
            a=lambda s:k.T(p[f'e{i}{j}_'+s])
            x=a('zero')
            ok=a('neutral').bool()&((1000.*torch.log(x/z[i])).abs()<105)&(a('cycle_score')>.03)
            P=front.geometry32(K,E0,i,j,z);D,t=P
            px=(D[...,:2]*t[2]-D[...,2:]*t[:2]).norm(dim=-1)/a('t0').square().clamp_min(.0001)
            row.append((ok,x,px))
        u,v=row;count=u[0].byte()+v[0].byte()
        clash=(count==2)&((u[1]-v[1]).abs()>.003)
        assert torch.equal((count>0)&~clash,k.T(w['keep'][i],torch.bool))
        slope=torch.maximum(u[2],v[2])*.01
        edge0=k.T(w['center'][i]).reshape(1,1,504,672)*1000
        pool=lambda a:torch.nn.functional.max_pool2d(a,3,1,1).reshape(504,672)
        edge=(pool(edge0)+pool(-edge0)>5)
        cols.append(torch.stack([1+count,1+(slope>=1).byte()+(slope>=2).byte(),1+edge.byte(),1+(count==2).byte()+clash.byte()]))
    return torch.stack(cols,1).reshape(4,-1)
def render(f,view,extra=False):
    with M.strict():
        color=f.run(Q.center(view));r=eng.render(Q.uniform(f.geo,color),view)
        if not extra:return r
        depths=[]
        for i in range(3):
            a=slice(i*504*672,(i+1)*504*672)
            g={t:x[a].contiguous() for t,x in f.geo.items()}
            q=eng.render(Q.uniform(g,color[a].contiguous()),view)
            depths.append(full.depths(q['z'].squeeze()))
        z=torch.stack(depths).sort(0).values
        gap=z[1]-z[0]
        cat=torch.where(z[1].isfinite(),1+(gap>5).byte()+(gap>20).byte(),0).byte()
        return r,cat
def labels(x,ident,gap,idx,z,kv,e,y,s):
    ij=ident.long().reshape(-1)[idx]
    assert (ij>=-1).all() and (ij<1016064).all()
    code=x[:,ij.clamp_min(0)]*(ij>=0)[None].byte()
    c,d=rays(kv,e,idx);visible,common=visibility(z,1000*c+d*y.reshape(-1)[idx,None].double())
    fg=s['fg'][0].reshape(-1)[idx]
    return torch.stack([fg.byte(),visible,common,*code,gap.reshape(-1)[idx]])
def groups(label):
    fg,vis,common,support,slope,edge,clash,gap=label
    group={'whole':torch.ones_like(fg),'fg':fg,'common':common*fg}
    for c,t in enumerate(['outside','unknown','hidden','single','multi']):
        group['gt_'+t]=vis==c;group['fg_'+t]=(vis==c)&fg.bool()
    for col,labels in [(support,'no_contributor support0 support1 support2'),(slope,'none parallax_lt1 parallax_1_2 parallax_ge2'),(edge,'none smooth edge'),(clash,'none sparse agree conflict'),(gap,'one_or_none gap_le5 gap5_20 gap_gt20')]:
        for j,t in enumerate(labels.split()):
            if t!='none':group[t]=col==j
    return group
def states(r,idx):
    a=r['alpha'].reshape(-1)[idx]
    z=full.depths(r['z'].reshape(-1)[idx])
    assert torch.equal(a>=.5,z.isfinite())
    return z
def reduce(n,v,y,lab,depths,kind,taglist=TAGS,pairs=PAIRS):
    parts=groups(lab)
    masks=torch.stack(list(parts.values())).double()
    count=masks.sum(1);out=[];tr=[]
    for tag in taglist:
        z=depths[tag];q=z-y;e=q.abs();valid=z.isfinite()
        ds=dict(cover=valid,hit1=e<=1,hit5=e<=5,early=q< -5,late=(q>5)&valid,miss=~valid,bad20=e>20,
            L5=e.clamp_max(5),L20=e.clamp_max(20),L200=e.clamp_max(200))
        values=(masks@torch.stack([x.double() for x in ds.values()]).T).cpu().numpy()
        for j,(part,c) in enumerate(zip(parts,count.tolist())):
            a=dict(scan=n,camera=v,kind=kind,tag=tag,part=part,n=int(c))
            for t,b in zip(ds,values[j]):a[t]=float(b/c) if t[0]=='L' and c else (None if t[0]=='L' else int(round(b)))
            out.append(a)
    good={a:(b-y).abs()<=5 for a,b in depths.items()}
    for p,t in pairs:
        x,w=depths[p],depths[t];a,b=good[p],good[t]
        ds=dict(right=a,fix=~a&b,loss=a&~b,damage20=a&((w-y).abs()>20),rescue20=((x-y).abs()>20)&b,
            lost_coverage=x.isfinite()&~w.isfinite(),added_coverage=~x.isfinite()&w.isfinite(),repair_early=(x<y-5)&b,
            damage_early=a&(w<y-5),damage_late=a&(w>y+5)&w.isfinite(),damage_miss=a&~w.isfinite())
        vals=(masks@torch.stack(list(ds.values())).double().T).round().long().cpu().numpy()
        for part,c,r in zip(parts,count.tolist(),vals):
            h=dict(scan=n,camera=v,kind=kind,parent=p,tag=t,part=part,n=int(c),**dict(zip(ds,r.tolist())))
            assert h['loss']==h['damage_early']+h['damage_late']+h['damage_miss']
            h['net']=h['fix']-h['loss'];tr.append(h)
    return out,tr
def table(path):
    with path.open() as f:return list(csv.DictReader(f))
def imwrite(path,img):
    with R.produce(path) as f:f.write(cv2.imencode('.png',img)[1].tobytes())
def examples(d,n,v,idx,truth,depths,rgbs,lab,valid):
    # Fixed frame and tiling before viewing results. Same crops across all tags.
    shape=(1200,1600)
    def image(a,fill=0):
        b=torch.full((1920000,),fill,device='cuda',dtype=a.dtype);b[idx]=a
        return b.view(*shape)
    correct={a:(b-truth).abs()<=5 for a,b in depths.items()}
    grid={}
    for category,parent,pos in [('improve','000',True),('harm','011',False)]:
        b=correct[parent];a=correct['111']
        g=image((a&~b) if pos else (~a&b))
        nwin=torch.nn.functional.avg_pool2d(g.float()[None,None],160,40).squeeze()
        j=int(nwin.argmax());t=j//nwin.shape[1]*40;l=j%nwin.shape[1]*40
        key=f'v{v}-{category}'
        grid[key]=dict(parent=parent,tag='111',row=t,col=l,size=160,n=int(g[t:t+160,l:l+160].sum()))
        ims=[];err=[]
        for a in ['truth',*depths]:
            c=(rgbs[a][t:t+160,l:l+160].clamp(0,1)*255).round().byte().cpu().numpy()
            ims.append(cv2.cvtColor(c,cv2.COLOR_RGB2BGR))
            if a=='truth':
                arr=image(lab[1]+1)[t:t+160,l:l+160].cpu().numpy()
                err.append(np.array([[0,0,0],[90,90,90],[180,180,180],[180,80,80],[30,180,250],[130,200,30]],np.uint8)[arr])
                continue
            v0=depths[a]-truth
            b=image(torch.where(v0.isfinite(),2+(v0>5).byte()-(v0< -5).byte(),4).byte())[t:t+160,l:l+160].cpu().numpy()
            err.append(np.array([[0,0,0],[80,70,245],[75,170,45],[250,150,50],[170,30,160]],np.uint8)[b])
        grid[key]['columns']=['truth',*depths]
        imwrite(d/(key+'.png'),np.vstack([np.hstack(ims),np.hstack(err)]))
    R.put(d/f'windows{v}.json',grid)
def save_label(path,labels,valid):
    with R.produce(path) as f:np.savez_compressed(f,label=labels.cpu().numpy(),valid=np.packbits(valid.cpu().numpy()))
def fieldscan(n,group,pack,request):
    start=time.monotonic()
    d=OUT/'field'/f'scan{n}'
    if (d/'verified.json').exists():R.verify(d,request);return
    R.put(d/'request.json',request)
    _,w,sig=B.inputs(n);x=source(w,n)
    print('SOURCE',n,x.shape,flush=True)
    bank,proof=E.A.E.bank(n);assert len(bank)==25
    z=geo.Zones(n) if n in DEV else zon.Zones(n)
    f={a:M.fetched(pack[a][n][1],pack[a][n][0]['model']) for a in TAGS}
    print('FIELDS',n,len(f),flush=True)
    rows=[];pairs=[];hashes=[];photos=[]
    for v,kv,e,im,y,s in bank:
        valid=y>0;idx=valid.reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        depths={};rgbs={'truth':im}
        for a in TAGS:
            if a=='000':
                r,gap=render(f[a],view,True)
                label=labels(x,r['id'],gap,idx,z,kv,e,y,s)
                save_label(d/f'labels{v}.npz',label,valid)
            else:r=render(f[a],view)
            hashes.append(dict(scan=n,camera=v,tag=a,**{t:V.msha(r[t]) for t in ('z','id','rgb','alpha')}))
            depths[a]=states(r,idx)
            if v in (23,27):rgbs[a]=r['rgb']
            photos+=V.measure(n,a,v,0.,r['rgb'],r['z'],r['alpha'],im,y,s)
        if v in (23,27):examples(d,n,v,idx,truth,depths,rgbs,label,valid)
        row,tr=reduce(n,v,truth,label,depths,'field')
        rows.extend(row);pairs.extend(tr)
        if len(hashes)%55==0 or len(hashes)==11:print('RAYS',n,v,len(hashes),round(time.monotonic()-start,2),flush=True)
    for name,vals in [('depth',rows),('transition',pairs),('hash',hashes),('photo',photos)]:R.table(d/(name+'.csv'),vals)
    R.seal(d,request,B.allfiles(d),front=sig,masks=z.hashes,seconds=time.monotonic()-start)
    R.verify(d,request)
    print('FIELDS_DONE',n,sha(d/'verified.json'),flush=True)
def verify(n,group):
    d=OUT/'field'/f'scan{n}';R.verify(d)
    hashes={(r['tag'],r['camera']):r for r in table(d/'hash.csv')}
    stats={(r['tag'],r['camera'],r['part']):r for r in table(d/'depth.csv')}
    photos={(r['arm'],r['camera'],r['part']):r for r in table(d/'photo.csv')}
    seen=[]
    for a in TAGS:
        p=J/'results'/('48B-score' if a in B.SCHEDULE else '48C-score')/group/a/f'views/scan{n}'
        R.verify(p)
        for r in table(p/'hash.csv'):
            q=hashes[a,r['camera']]
            assert all(q[t]==r[t] for t in ('z','id','rgb','alpha'))
        for r in table(p/'metrics.csv'):
            id0=a,r['camera'],r['part'];q=stats[id0];b=photos[id0]
            for x,y in [('n','n'),('hit5','within5'),('miss','miss')]:assert q[x]==r[y],(id0,x,q[x],r[y])
            for x in ('L5','L20','L200'):assert abs(float(q[x])-float(r[x]))<1e-8
            for x in ('psnr','ssim'):assert abs(float(b[x])-float(r[x]))<1e-8
            seen.append(id0)
    assert len(set(seen))==len(seen)==550 and len(hashes)==275
    print('AUDIT',n,len(hashes)*4,len(seen),flush=True)
@torch.no_grad()
def run(group,kind):
    eng.setup();torch.set_num_threads(2)
    if kind=='verify':
        for n in sets[group]:verify(n,group)
        return
    inputs,pack=data(group)
    for n in sets[group]:
        args=dict(scan=n,kind=kind,program=sha(HERE),source=inputs,group=group,tags=list(TAGS),pairs=[list(p) for p in PAIRS],view_order=list(E.A.E.TEST))
        assert kind=='field';fieldscan(n,group,pack,args)
        gc.collect();torch.cuda.empty_cache()
    R.put(OUT/f'{kind}-{group}.json',{str(n):sha(OUT/kind/f'scan{n}/verified.json') for n in sets[group]})
    print('DONE',group,kind,flush=True)
if __name__=='__main__':run(*sys.argv[1:])

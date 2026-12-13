"""32F: common-support and source-camera audit on locked outputs. This is evaluation only."""
from .r32_maudit import *
import csv
def layout(n):
    tr=n in TRANSFER
    src='32DInput' if tr else '32A2'
    a,b,c=('32DPhoto','32DField','32DSolve') if tr else ('32C0','32C2','32C3All')
    # Uniform source camera re-render files. The official model is shared_native only on DEV.
    ga,gb=('32DGrid','32DGrid') if tr else ('32C2Grid','32C3Grid')
    groups=[
        ('official',a,'matcha',ga,'official'),('raw',a,'raw',ga,'raw'),
        ('free0',a,'free',ga,'free0' if tr else 'free'),('smooth',b,'smooth',ga,'smooth'),
        ('within',b,'within',gb,'within'),('cross',b,'cross',ga,'cross'),
        ('direct',b,'direct',gb,'direct')]
    groups+=[(k,c,k,gb,k) for k in ['free','fixed','measured','space','joint','mid','middle']]
    mapping={k:(v+'Eval',key,gd,j) for k,v,key,gd,j in groups}
    return src,b,mapping

def stats(n,arm,part,m,y,v,appearance=None):
    r=dict(scan=n,arm=arm,part=part,n=int(m.sum()))
    x=v[m];t=y[m];a=x-t;e=a.abs();hit=x.isfinite()
    r.update(hit=int(hit.sum()),within1=int((e<=1).sum()),within5=int((e<=5).sum()),
        early=int((a<-5).sum()),late=int(((a>5)&hit).sum()),miss=int((~hit).sum()))
    for q in [5,20,200]:
        r['L'+str(q)]=float(e.clamp_max(q).mean()) if len(e) else None
    r['abs_med']=float(e[hit].median()) if hit.any() else None
    if appearance is not None:
        mse=float(appearance[m].mean()) if len(e) else None
        r.update(mse=mse,psnr=-10.*np.log10(mse) if mse else None)
    return r

@torch.no_grad()
def full(n,tag,lock):
    t=time.monotonic();precise();d=out(n,tag);files={}
    for s,l in lock.items():assert receipt(n,s)[2]==l[str(n)]
    src,field,arms=layout(n);w=get(n,src,'full_std')
    R,Y,part,sides,keep,records,proof=cohort(n,d)
    truth8=np.stack([records[v]['rgb'] for v in SIDES])
    assert truth8.dtype==np.uint8
    ground=T(truth8.reshape(-1,3)[keep]).double()/255.
    xyz=T(R[:,:3],torch.float64)+T(R[:,3:],torch.float64)*(Y[:,None]*.001)
    h,wd=w['z'].shape[-2:];vis=[]
    for K,E in zip(w['K'],w['E']):
        e=T(E,torch.float64);k=T(K,torch.float64)
        X=(xyz@e[:3,:3].T+e[:3,3])@k.T;u,v=(X[:,:2]/X[:,2:3]).unbind(-1)
        vis.append((X[:,2]>.01)&(u>=-.5)&(u<wd-.5)&(v>=-.5)&(v<h-.5))
    count=torch.stack(vis).sum(0)
    old=part['object'];pred={};alpha={};err={};s2={};reference={}
    gt,_,hgt=reference32(n,w);on=T(get(n,field,'anchors')['keep'],torch.bool)
    for k,(s,name,grid,g) in arms.items():
        pair=list(csv.DictReader(sealed(n,s,'pair.csv').open()))
        q=get(n,s,name)
        rgb=q['rgb'].reshape(-1,3)[keep];assert rgb.dtype==np.uint8
        err[k]=(T(rgb).double()/255.-ground).square().mean(-1)
        alpha[k]=T(q['alpha'].ravel()[keep])
        z=T(q['median'].ravel()[keep],torch.float64)
        pred[k]=torch.where((alpha[k]>=.5)&(z>0)&z.isfinite(),z,torch.inf)
        row=next(r for r in pair if r['arm']==name and r['kind']=='median' and r['part']=='all')
        L=float(abs(pred[k]-Y).clamp_max(200).mean())
        assert abs(L-float(row['L']))<2.e-5 and int(row['miss'])==int((~pred[k].isfinite()).sum()),(k,L,row['L'])
        g0=get(n,grid,g)
        z0=T(g0['z'])*1000.
        assert z0.shape==gt.shape
        s2[k]=torch.where(z0>0,z0,torch.inf)
    all_visible=torch.stack([z.isfinite() for z in pred.values()]).all(0)
    opaq=all_visible&torch.stack([a>=.9 for a in alpha.values()]).all(0)
    masks=dict(all=part['all'],object=old,single=part['single'],multi=part['multi'],
        object_in=old&(count>0),object_out=old&(count==0),
        inside=count>0,all_cameras=count==3,outside=count==0,
        common=all_visible,common_object=all_visible&old,common_single=all_visible&part['single'],
        opaque=opaq,opaque_object=opaq&old,opaque_inside=opaq&(count>0),
        common_visible=all_visible&part['visible'],common_hidden=all_visible&part['hidden'])
    # Save fixed masks but never expose them to training programs.
    archive(d,files,'positions',**{k:arr(v) for k,v in masks.items()})
    tables=[]
    for k,z in pred.items():
        for p,m in masks.items():tables.append(stats(n,k,p,m,Y,z,err[k]))
    table(d/'targets.csv',tables)
    valid=gt>0;both=valid&torch.stack([z.isfinite() for z in s2.values()]).all(0)
    before=(s2['cross']-gt).abs()<=5.
    regions=dict(all=valid,on=on&valid,off=~on&valid,common=both,common_on=both&on,common_off=both&~on,
             right=on&valid&before,wrong=on&valid&~before)
    rows=[]
    for k,z in s2.items():
        for p,m in regions.items():rows.append(stats(n,k,p,m,gt.double(),z.double()))
    table(d/'sources.csv',rows)
    origin='32DCheck' if n in TRANSFER else '32C3AllCheck'
    scores=list(csv.DictReader(sealed(n,origin,'support.csv').open()))
    for r in rows:
        k=r['arm']
        if k not in ['free','fixed','measured','space','joint','mid','middle'] or r['part']!='on':continue
        a=next(x for x in scores if x['arm']==k and x['part']=='on' and x['kind']=='visible')
        assert abs(float(a['l20'])-r['L20'])<.002,(a,r)
    finish(n,tag,d,files,__file__,lock=lock,inputs=src,ground=hgt,sides=proof,branches=arms,
        common=int(all_visible.sum()),opaque=int(opaq.sum()),seconds=time.monotonic()-t)
    print('DONE',n,len(tables),len(rows),int(all_visible.sum()),int(opaq.sum()),round(time.monotonic()-t,3),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    src,field,arms=layout(ns[0])
    stages={src,field,'32DCheck' if ns==TRANSFER else '32C3AllCheck'}
    for s,k,t,g in arms.values():stages.update([s,t])
    lock={s:freeze(s,ns) for s in sorted(stages)}
    for n in a.scan:full(n,a.out,lock)

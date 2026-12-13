"""32G0. What was prevented by the swept field constraint?
This diagnostic needs depth labels. It is never imported by the optimizers.
"""
from .r32_maudit import *
@torch.no_grad()
def explain(n,stage,src,lock):
    precise();t=time.monotonic();d=out(n,stage)
    assert receipt(n,src)[2]==lock[str(n)]
    h=receipt(n,src)[1];w=get(n,h['inputs'],'full_std')
    gt,_,sig=reference32(n,w)
    f=get(n,h['correspondence'],'anchors')
    measured=T(w['z'])*(.001*T(f['delta'])).exp()*1000.
    gate=T(f['keep'],torch.bool);valid=(gt>0)&gate;pair=T(f['paired'],torch.bool)
    cams=[calibration(k,e,*gt.shape[-2:]) for k,e in zip(w['K'],w['E'])]
    cache={}
    for k in ['raw','middle','safe','retain','uniform','relocate']:
        _,_,G=payload(n,src,k);z=[]
        for cam in cams:
            o=draw(cam,*G)
            z.append(torch.where((o['depth']>.01)&(o['alpha']>=.5),o['depth']*1000.,torch.inf))
        cache[k]=torch.stack(z)
    B,C=cache['raw'],cache['middle']
    p=B-measured;c=C-measured
    old=p.abs();new=c.abs()
    clean=old<=2.5
    trigger=(new>2.5)&(new>old+.25)
    reduced=(new+0.25<old)
    groups={'all':valid,'clean':valid&clean,'suspect':valid&~clean,'active':valid&trigger,
        'quiet':valid&~trigger,'resolves':valid&reduced,'in_front':valid&trigger&(c<0.),
        'behind':valid&trigger&(c>0.),'severe':valid&trigger&(new>20.),'double':valid&pair,
        'old_near':valid&(p<-2.5),'old_far':valid&(p>2.5),'clean_active':valid&trigger&clean,
        'old_active':valid&trigger&~clean,'soft':valid&~reduced&~trigger}
    # Counterfactual switching is per receiver, not a deployable Gaussian field.
    cache.update(ray_switch=torch.where(trigger,cache['safe'],C),ray_reset=torch.where(trigger,B,C),
        ray_front=torch.where(trigger&(c<0),B,C))
    rows=[]
    was=(B-gt).abs();pre=was<=5.;nom=(C-gt).abs()<=5.
    for k,y in cache.items():
        e=(y-gt).abs();hit=e<=5.
        for label,m in groups.items():
            cnt=lambda v:int((m&v).sum())
            rows.append(dict(scan=n,arm=k,part=label,n=int(m.sum()),initial=cnt(pre),
                cost=cnt(pre&~hit),save=cnt(~pre&hit),net=cnt(hit)-cnt(pre),
                front=cnt(pre&(y<gt-5)),sharp=cnt(pre&(e>20)),
                avert=cnt(pre&~nom&hit),create=cnt(pre&nom&~hit),
                miss_save=cnt(~pre&nom&~hit),more_save=cnt(~pre&~nom&hit),
                l20=float(e[m].clamp_max(20).mean()) if m.any() else None))
    table(d/'why.csv',rows)
    finish(n,stage,d,{},__file__,src=src,lock=lock,ref=sig,rows=len(rows),seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,3),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--src',required=True);p.add_argument('--scan',type=int,nargs='+',choices=DEV,required=True)
    a=p.parse_args();lock=freeze(a.src,DEV)
    for n in a.scan:explain(n,a.out,a.src,lock)

"""32C2. Evaluation only, depth on and off measured correspondences; side-view support changes.
Keep masks diagnostic and never send labels or scores to the reconstruction pipeline.
"""
from .r32_slopeaudit import reference32
from .r32_audit import *
def compare(n,k,z,y,prior,group,base,kind):
    r=abs(prior-y);e=abs(z-y)
    row=[]
    def take(E,m):return float(E[m].mean()) if m.any() else None
    for part,g in group.items():
        n0=g&prior.isfinite();nz=g&z.isfinite()
        common=n0&nz;again=nz&~n0;lost=n0&~nz
        row.append(dict(scan=n,arm=k,base=base,kind=kind,part=part,m=int(g.sum()),hit=int(nz.sum()),
            same=int(common.sum()),new=int(again.sum()),lost=int(lost.sum()),inside5=int((g&(e<=5)).sum()),
            save=int((g&(e<=5)&(r>5)).sum()),cost=int((g&(e>5)&(r<=5)).sum()),
            sharp=int((g&(e>20)&(r<=5)).sum()),near=int((g&(e<=5)&(r>20)).sum()),
            gain=take(r.clamp_max(200)-e.clamp_max(200),g),gain20=take(r.clamp_max(20)-e.clamp_max(20),g),
            l=take(e.clamp_max(200),g),l20=take(e.clamp_max(20),g),l5=take(e.clamp_max(5),g),
            med=float(e[nz].median()) if nz.any() else None,
            same_gain=take(r.clamp_max(200)-e.clamp_max(200),common),
            same_gain20=take(r.clamp_max(20)-e.clamp_max(20),common),
            new5=int((again&(e<=5)).sum()),lost5=int((lost&(r<=5)).sum()),
            ordinary=take(e,nz),same_l20=take(e.clamp_max(20),common),same_l=take(e.clamp_max(200),common)))
    return row

@torch.no_grad()
def run(n,stage,src,a,b,lock,extras):
    precise();t=time.monotonic()
    d=out(n,stage);files={}
    for q,h in lock.items():assert receipt(n,q)[2]==h[str(n)]
    u=receipt(n,src)[1];source=u['inputs']
    w=get(n,source,'full_std');m=get(n,src,'anchors')
    truth,_,sig=reference32(n,w)
    valid=truth>0;on=T(m['keep'],torch.bool);fail=T(m['conflict'],torch.bool)
    groups={'all':valid,'on':valid&on,'off':valid&~on,'conflict':valid&fail,
            'single':valid&T(m['single'],torch.bool),'double':valid&T(m['paired'],torch.bool)}
    assert (groups['single']|groups['double']).equal(groups['on'])
    # Distance from any accepted match, on the same native source chart.
    far=torch.stack([T(cv2.distanceTransform((~m0).astype('u1'),cv2.DIST_L2,5)) for m0 in arr(on)])
    groups.update(off8=valid&(far>8),off32=valid&(far>32))
    origin=T(w['z'])*1000;rows=[]
    for s,keys in [(src,u['arms']),(b,extras)]:
        assert receipt(n,s)[1]['inputs']==source
        for k in keys:
            pred=T(get(n,s,k)['z'])*1000
            rows+=compare(n,k,pred,truth,origin,groups,'raw','z')
    table(d/'support.csv',rows)
    R,Y,parts,sides,keep,records,proof=cohort(n,d)
    h=get(n,a,'hits');v=get(n,b+'Eval','hits');rows=[]
    for name in ('median','expected','mesh'):
        F=lambda k:name+'_'+k
        arms={k:T(h[F(k)],Y.dtype) for k in u['arms']}
        assert torch.allclose(arms['raw'],T(v[F('raw')],Y.dtype),atol=.002,rtol=1e-5)
        for k in extras+(['matcha'] if F('matcha') in v else []):
            arms[k]=T(v[F(k)],Y.dtype)
        group=dict(parts)
        core=['raw','smooth','within','cross','direct','free','dascale']
        if 'matcha' in arms:core.append('matcha')
        common=torch.stack([arms[k].isfinite() for k in core]).all(0)
        group['common']=common;group['common_obj']=common&group['object'];group['common_hid']=common&group['hidden']
        for base in ['smooth','free']+(['matcha'] if 'matcha' in arms else []):
            for k,z in arms.items():
                rows+=compare(n,k,z,Y,arms[base],group,base,name)
    table(d/'target.csv',rows)
    if (d/'knn-cost.json').is_file():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,stage,d,files,__file__,lock=lock,inputs=source,truth=sig,proof=proof,seconds=time.monotonic()-t)
    print('OFF',n,*(int(v.sum()) for v in groups.values()),len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);p.add_argument('--ref',required=True)
    p.add_argument('--extra',nargs='+',default=['free','dascale','edge','selfedge'])
    a=p.parse_args();lock={k:freeze(k,DEV) for k in (a.src,a.src+'Eval',a.ref,a.ref+'Eval')}
    for n in a.scan:run(n,a.out,a.src,a.src+'Eval',a.ref,lock,a.extra)

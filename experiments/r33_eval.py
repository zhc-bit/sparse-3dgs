"""Post-lock, quantitative diagnostic for R33. Predict and seal before running.
Use identical observations and a fixed 15-way intersection from R32 even on new misses.
"""
from .r33_optical import *
from .r32_audit import cohort
from .r32_fair import stats
from .r32_slopeaudit import reference32
from .r32_off import compare
import csv
def predict(n,tag,k):
    s=receipt(n,tag)[1]
    if s['type']=='optical':return recover(n,tag,k)
    from .r33_field import reconstruct
    return reconstruct(n,tag,k)
def depths(z):
    return torch.where((z>.01)&z.isfinite(),z.double()*1000.,torch.inf)
def decompose(cam,G):
    if not isinstance(G,dict):return G
    from .r33_adapt import query
    return query(cam,G)
def rgba(w,G,ids,sides):
    pack=[]
    for _,cam,_ in sides:
        p,a,err=origin(cam,decompose(cam,G),ids)
        pack.append(dict(median=arr(depth32(p)*1000.),alpha=arr(p['alpha']),rgb=byte(p['rgb']),
            share=arr(a.half()),expected=arr(p['expected']*1000.)))
    return {k:np.stack([u[k] for u in pack]) for k in pack[0]}
@torch.no_grad()
def assess(n,tag,src,lock,arms):
    precise();d=out(n,tag);files={};t=time.monotonic()
    assert lock[str(n)]==receipt(n,src)[2]
    info=receipt(n,src)[1];args=arms or info['arms']
    inp,geom,base=source(n);w=get(n,inp,'full_std')
    cohort_name='32FTwinCheck' if n in DEV else '32FTwinTCheck'
    R,Y,parts,sides,keep,records,proof=cohort(n,d)
    gt,_,hgt=reference32(n,w)
    valid=gt>0;anchor=T(get(n,geom,'anchors')['keep'],torch.bool)
    ref=get(n,'32C3Grid' if n in DEV else '32DGrid','middle')
    old=depths(T(ref['z']))
    cross=depths(T(get(n,'32C2Grid' if n in DEV else '32DGrid','cross')['z']))
    truth=np.stack([im for _,_,im in sides])
    y=T(truth.reshape(-1,3)[keep],torch.float64)
    old_rgb=get(n,base+'Eval','middle')
    fixed=get(n,cohort_name,'positions')
    m={k:T(fixed[k],torch.bool) for k in ['all','object','common','common_object','common_single','opaque_object','common_hidden','inside','outside']}
    for k in ('single','multi','hidden','visible','object_single'):m[k]=parts[k]
    assert torch.equal(parts['object'],m['object']) and m['all'].numel()==len(Y)
    srcmap=dict(valid=valid,on=valid&anchor,off=valid&~anchor)
    scores=[];rgb=[];source_stats=[];change=[];grid_bank={}
    def evaluate(k,p):
        color=T(p['rgb'].reshape(-1,3)[keep]).double()/255.
        err=(color-y).square().mean(-1)
        z=T(p['median'].ravel()[keep],torch.float64)
        hit=(T(p['alpha'].ravel()[keep])>=.5)&(z>.01)&z.isfinite()
        return torch.where(hit,z,torch.inf),err
    target,_=evaluate('prior',old_rgb)
    print('TEST',n,src,len(args),int(m['common_object'].sum()),flush=True)
    for k in args:
        a,G,ids=predict(n,src,k)
        for name in 'K E rgb'.split():np.testing.assert_array_equal(w[name],a[name])
        q=get(n,src,k)
        p=rgba(w,G,ids,sides)
        z,err=evaluate(k,p)
        if k=='middle':
            np.testing.assert_array_equal(p['rgb'],old_rgb['rgb'])
            assert torch.equal(z.isfinite(),target.isfinite())
            assert abs(z[z.isfinite()]-target[z.isfinite()]).max()<.001
            assert torch.equal(T(q['z']),T(ref['z']))
        archive(d,files,k,**p)
        for name,sel in m.items():
            r=stats(n,k,name,sel,Y,z,err)
            r.update(new=int((sel&z.isfinite()&~target.isfinite()).sum()),lost=int((sel&~z.isfinite()&target.isfinite()).sum()))
            scores.append(r)
        for i,(v,_,im) in enumerate(sides):
            cost=np.square(p['rgb'][i].astype(float)/255.-im).mean()
            rgb.append(dict(scan=n,arm=k,view=int(v),mse=cost,psnr=float(-10*np.log10(cost))))
        for field in ('z','foreign_z','self_z'):
            if field not in q:continue
            pred=depths(T(q[field]))
            for name,mask in srcmap.items():
                row=stats(n,k,name,mask,gt.double(),pred)
                row.update(channel=field);source_stats.append(row)
            if field=='z':
                for label,base_z in [('middle',old),('cross',cross)]:
                    change.extend(compare(n,k,pred,gt,base_z,srcmap,label,'visible'))
        for file,rows in [('targets',scores),('sources',source_stats),('rgb',rgb),('change',change)]:table(d/(file+'.csv'),rows)
        print('REAL',n,k,*[round(float(abs(z-Y).clamp_max(c).mean()),5) for c in [5,20,200]],
            round(np.mean([u['psnr'] for u in rgb[-4:]]),5),round(time.monotonic()-t,2),flush=True)
    if (d/'knn-cost.json').exists():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,tag,d,files,__file__,inputs=src,lock=lock,arms=args,proof=proof,hgt=hgt,fixed=receipt(n,cohort_name)[2],
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(args),len(scores),round(time.monotonic()-t,2),flush=True)
@torch.no_grad()
def export(n,tag,src,lock,arms):
    precise();d=out(n,tag);files={};t=time.monotonic()
    assert lock[str(n)]==receipt(n,src)[2]
    w=get(n,source(n)[0],'full_std');bank={}
    args=arms or receipt(n,src)[1]['arms']
    for k in args:
        z=get(n,src,k)['z']
        assert np.isfinite(z).all() and z.shape==w['z'].shape and np.min(z)>=0.
        bank[k]=r7_mesh.write_mesh(d/(k+'.ply'),grid(w,z));files[k+'.ply']=bank[k]['sha']
        if k=='middle':
            orig=receipt(n,'32C3Grid' if n in DEV else '32DGrid')[1]['bank'][k]
            assert orig['sha']==bank[k]['sha']
        print('EXPORT',n,k,bank[k]['faces'],round(time.monotonic()-t,2),flush=True)
    finish(n,tag,d,files,__file__,inputs=src,lock=lock,arms=args,bank=bank,seconds=time.monotonic()-t)
    print('DONE',n,len(args),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+');p.add_argument('--src',required=True)
    p.add_argument('--export',action='store_true')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:(export if a.export else assess)(n,a.out,a.src,lock,a.arms)
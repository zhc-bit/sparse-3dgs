"""34Q. Intervene on target content, exposure mask and spatial allocation.
Each variant is assessed at the same unaltered source target as well as its own training condition.
"""
from .r34_step import *
from .r33_order import coords
from .r32_paired import depth32
from .r34_atlas import restore
import argparse
QKEYS='Self Dense Cover NoCover Mean Shift Early Late DASelf DAReflect DAMean'.split()

def compare_source34(n,key,w,model,Y,ok,old):
    rows=[]
    for (i,scale),ref in old.items():
        cam,select,z0,a0,target=ref
        o=render(cam,*query(cam,model));z=select(depth32(o))*1000.
        alpha=select(o['alpha'])
        active=target>0.
        good=active&((z-target).abs()<=2.5002);was=active&((z0-target).abs()<=2.5002)
        delta=(z-z0).abs()
        rows.append(dict(scan=n,arm=key,view=i,scale=scale,total=int(active.sum()),n=active.numel(),
            base=int(was.sum()),inliers=int(good.sum()),better=int((good&~was).sum()),worse=int((was&~good).sum()),
            mae=float((z-target)[active].abs().clamp_max(5.).mean()),moved=int((delta>.05).sum()),
            moved1=int((delta>1.).sum()),moved5=int((delta>5.).sum()),inlier_moved=int(((delta>.05)&active).sum()),
            loss=int(((z==0)&(z0>0)).sum()),restored=int(((z0==0)&(z>0)).sum()),
            a_mae=float((alpha-a0).abs().mean()),missing=int((z==0).sum()),z_mae=float(delta.mean())))
    return rows
def reps34(w,M,Y,on):
    old={};h,b=w['z'].shape[-2:]
    for i in range(3):
        for scale in (1,-3,3):
            H,W,sub,ds=coords(h,b,scale)
            fn0=(lambda x,s=scale:x[s//2::s,s//2::s].contiguous()) if scale>0 else (lambda x:x)
            cam=calibration(lattice(w['K'][i],ds),w['E'][i],H,W)
            o=render(cam,*query(cam,M));target=sub(torch.where(on[i],Y[i],0.))
            old[i,scale]=(cam,fn0,fn0(depth32(o))*1000.,fn0(o['alpha']),target)
    return old
@torch.no_grad()
def runq(n,tag,base,keys,lock,da,field):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if saved34(n,tag,lock,keys):return
    d=out(n,tag);files={};states={}
    _,w,a,G,p,m,goals,counts=construct(n,base[3],None)
    refs=ladder(n,w,a,G,base,None)
    Y,mask=goals['combined']
    views,hs=capture(n,w);assert hs==receipt(n,base[0])[1]['pixels']
    rows=[];checks=[];trace=[];paint=[];source_rows=[];exp=[];common=[];hist=[]
    e=Device(d,PROGRAM,('collect','pick','lines','solve'));tests=micro(e)
    identity=dict(code=io.sha(Path(__file__)),lock=lock,keys=keys)
    current=''
    for key in keys:
        tick=time.monotonic()
        label='DA' if key.startswith('DA') else 'Field'
        mode=key[2:] if label=='DA' else key
        if label!=current:
            current=label;z=refs[label];zm=z*1000.;H=build(w,z);f=reference_cam(w,H)
            _,reference,_=restore(n,da if label=='DA' else field,label+'Fit')
            assert digest(H[:3])==digest(reference['parent']['base'][:3])
            original=reference['parent']['a']
            old=reps34(w,reference,Y,mask)
            delta=(zm-Y).abs()[mask]
            hist.append(dict(scan=n,geometry=label,measured=len(delta),mean=float(delta.mean()),
                median=float(delta.median()),p90=float(torch.quantile(delta,.9)),
                w05=int((delta<=.5).sum()),w1=int((delta<=1.).sum()),w25=int((delta<=2.5).sum()),
                w5=int((delta<=5.).sum()),b10=int((delta>10.).sum())))
            table(d/'target.csv',hist);print('TARGET',n,hist[-1],flush=True)
        path=d/(key+'-stage.json')
        if path.exists():
            r=io.read(path);assert r['ident']==identity
            io.verified(d/(key+'.npz'),r['state']['sha']);files[key+'.npz']=r['state']['sha']
        else:
            tr=[];pa=[];ch=[];so=[];ex=[]
            target={'Self':zm,'Dense':zm,'Reflect':2.*zm-Y,'Early':Y-5.,'Late':Y+5.}.get(mode,Y)
            gate=torch.ones_like(mask) if mode=='Dense' else mask
            bank=assemble(e,n,w,H,target,gate,(1,-3,3));mix_mats(w,H,f,bank)
            if mode=='Mean':A=original.mean(1,keepdim=True).expand_as(original).contiguous()
            elif mode=='Shift':
                A=original.view(2,*z.shape).roll(336,-1).reshape_as(original).contiguous()
            else:
                lab=0. if mode=='Cover' else 8.
                cov=0. if mode=='NoCover' else 2.
                A=coupled(e,n,bank,H,key,.24,.86,lab,cov,tr)
            M=make(H,f,A,H[3])
            for u in bank:ch.append(check_predictions(e,u,w,query(u['cam'],M),key,n))
            del bank
            assert sum(u['error']+u['invalid'] for u in ch)==0
            tk=time.monotonic()
            c,b,o,at=radiance(n,key,prepare_light(views,M,'both'),H[3],24,.035,True,pa)
            rgb=light(M,c,b,o)
            torch.cuda.synchronize();tl=time.monotonic()
            so+=replay_cam(w,rgb,idmap(z),n,key)[0]
            fixed=compare_source34(n,key,w,rgb,Y,mask,old)
            rec=verify_export(n,key,d,files,rgb,w,ex)
            rate=dict(scan=n,arm=key,field=label,geom=digest(H[:3]),active=int(gate.sum()),
              low=float(A[0].mean()),high=float(A[1].mean()),d_low=float((A[0]-original[0]).abs().mean()),
              d_high=float((A[1]-original[1]).abs().mean()),optical=tk-tick,emit_s=tl-tk,chosen=at,
              psnr=float(np.mean([u['psnr'] for u in so])),
              **{j:sum(v[j] for v in ch) for j in ('cert','actual','harm','error','invalid','hit','lost')},
              **{j:sum(v[j] for v in fixed) for j in ('total','base','inliers','better','worse','moved1','moved5')})
            assert rate['inliers']==rate['base']+rate['better']-rate['worse']
            r=dict(ident=identity,state=rec,rate=rate,source=so,checks=ch,trace=tr,color=pa,export=ex,common=fixed)
            io.put(path,r)
        files[path.name]=io.sha(path);states[key]=r['state']
        common+=r['common'];rows.append(r['rate']);checks+=r['checks'];trace+=r['trace']
        paint+=r['color'];source_rows+=r['source'];exp+=r['export']
        emit34(d,rows,checks,trace,paint,source_rows,exp);table(d/'common.csv',common)
        print('REFIT',n,key,*(r['rate'][j] for j in ['base','inliers','better','worse','moved1']),
            round(time.monotonic()-tick,1),round(time.monotonic()-t,1),flush=True)
    close34(n,tag,d,files,lock,keys,states,tests,t,rows,__file__,parents=base,pixels=hs,counts=counts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+',choices=QKEYS,default=QKEYS)
    p.add_argument('--da',default='34PA');p.add_argument('--field',default='34PB')
    a=p.parse_args();assert len(a.arms)==len(set(a.arms))
    b=parents34(DEV);lock={s:freeze(s,DEV) for s in b+[a.da,a.field]}
    for n in a.scan:runq(n,a.out,b,a.arms,lock,a.da,a.field)
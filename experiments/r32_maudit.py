"""Post-seal 32C3. Joint audit of the parameter range and actual first-hit reversals.
Matched support compared on fixed camera-space identities. No prediction output here.
"""
from .r32_off import *
from .r22_surfel import render as draw
@torch.no_grad()
def observe(n,tag,src,lock,eval_name=None):
    for k,h in lock.items():assert receipt(n,k)[2]==h[str(n)]
    precise();t=time.monotonic()
    d=out(n,tag);s=receipt(n,src)[1];parent=s['correspondence'];p=receipt(n,parent)[1]
    assert p['inputs']==s['inputs'] and s['parent']==receipt(n,parent)[2]
    a=get(n,s['inputs'],'full_std');m=get(n,parent,'anchors');keys=s['arms']
    y,_,sig=reference32(n,a);valid=y>0;on=T(m['keep'],torch.bool)
    far=torch.stack([T(cv2.distanceTransform((~m0).astype('u1'),cv2.DIST_L2,5)) for m0 in arr(on)])
    ref=T(get(n,src,'raw')['z'])*1000.
    cams=[calibration(k,e,*y.shape[-2:]) for k,e in zip(a['K'],a['E'])]
    group=dict(all=valid,on=on&valid,off=~on&valid,far=(far>32)&valid,dbl=T(m['paired'],torch.bool)&valid)
    rows=[];base=None;support=[]
    for k in keys:
        w,b,G=payload(n,src,k);z=T(b['z'])*1000.
        support+=compare(n,k,z,y,ref,group,'raw','chart')
        out_z=[]
        for cam in cams:
            q=draw(cam,*G);ok=(q['depth']>.01)&(q['alpha']>=.5)
            out_z.append(torch.where(ok,q['depth']*1000,torch.inf))
        pred=torch.stack(out_z)
        if k=='raw':base=pred
        support+=compare(n,k,pred,y,base,group,'raw','visible')
        for kind,x in [('chart',z),('visible',pred)]:
            old=ref if kind=='chart' else base
            for part,mask in group.items():
                accurate=mask&(abs(old-y)<=5.)
                rows.append(dict(scan=n,arm=k,kind=kind,part=part,N=int(mask.sum()),
                    correct=int(accurate.sum()),front=int((mask&(x<y-5.)).sum()),
                    behind=int((mask&(x>y+5.)).sum()),to_front=int((accurate&(x<y-5.)).sum()),
                    to_behind=int((accurate&(x>y+5.)).sum()),to_near20=int((accurate&(x<y-20.)).sum())))
    table(d/'real.csv',rows);table(d/'support.csv',support)
    R,Y,parts,_,_,_,proof=cohort(n,d)
    H=get(n,eval_name or src+'Eval','hits');A=get(n,parent+'Eval','hits')
    scores=[];files={}
    for kind in ['median','mesh','expected']:
        V={k:T(H[kind+'_'+k],Y.dtype) for k in keys}
        V.update(start=T(A[kind+'_raw'],Y.dtype),smooth=T(A[kind+'_smooth'],Y.dtype))
        assert torch.allclose(V['raw'],T(A[kind+'_'+s['initial']],Y.dtype),rtol=.0001,atol=.002)
        common=torch.stack([z0.isfinite() for z0 in V.values()]).all(0)
        parts.update(common=common,common_obj=common&parts['object'],common_hid=common&parts['hidden'])
        for baseline in ['free','fixed','start']:
            if baseline not in V:continue
            for k,z0 in V.items():
                scores+=compare(n,k,z0,Y,V[baseline],parts,baseline,kind)
    table(d/'target.csv',scores)
    if (d/'knn-cost.json').is_file():files['knn-cost.json']=io.sha(d/'knn-cost.json')
    finish(n,tag,d,files,__file__,lock=lock,ref=sig,proof=proof,seconds=time.monotonic()-t)
    print('DONE',n,len(rows),len(scores),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',choices=SPLIT,type=int,required=True)
    p.add_argument('--evaluation');p.add_argument('--src',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    base=receipt(a.scan[0],a.src)[1]['correspondence']
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    eval_name=a.evaluation or a.src+'Eval'
    locks={k:freeze(k,ns) for k in [a.src,eval_name,base,base+'Eval']}
    for n in a.scan:
        scored=receipt(n,eval_name)[1]
        assert scored['inputs']==a.src and scored['lock']==locks[a.src]
        observe(n,a.out,a.src,locks,eval_name)

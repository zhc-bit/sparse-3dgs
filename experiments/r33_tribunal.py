"""Evaluation after all source proposals are frozen. No output enters a training script."""
from .r33_eval import *
def score(n,k,zone,mode,b,y,x,m):
    d=x[m];v=b[m];q=y[m]
    a=abs(v-q);r=abs(v+d-q)
    v1,v2=float(a.clamp_max(20).mean()),float(r.clamp_max(20).mean())
    return dict(scan=n,arm=k,part=zone,style=mode,n=len(a),old5=float(a.clamp_max(5).mean()),
        new5=float(r.clamp_max(5).mean()),old20=v1,new20=v2,gain20=v1-v2,move=float(d.abs().mean()),
        positive=int((d>0).sum()),signed=float(d.mean()),support=int((r<=1.).sum()),base1=int((a<=1.).sum()),
        oldgood=int((a<=5.).sum()),newgood=int((r<=5.).sum()),closer=int((r<a).sum()),harm=int(((r>5.)&(a<=5.)).sum()),
        save=int(((r<=5.)&(a>5.)).sum()),direction=int(((q-v)*d>0).sum()),jump=int(((r>20.)&(a<=5.)).sum()))
@torch.no_grad()
def run(n,stage,src,lock):
    precise();d=out(n,stage);t=time.monotonic()
    _,q,h=receipt(n,src);assert h==lock[str(n)] and receipt(n,q['parent'])[2]==q['reference']
    w,a,G=payload(n,q['parent'],'middle');z=T(a['z'])*1000.
    y,_,truth=reference32(n,w)
    A=get(n,source(n)[1],'anchors');on=T(A['keep'],torch.bool)
    parent=T(w['z'])*torch.exp(.001*T(A['delta']))*1000.
    p=get(n,src,'panel');rows=[];test=[]
    def v(key):return T(p[key+'_valid'],torch.bool)
    for k in q['keys']:
        delta=T(p[k]);ok=v(k)
        masks=dict(all=y>0,on=(y>0)&on,off=(y>0)&~on,active=(y>0)&(delta.abs()>.25),
                   known=(y>0)&(delta.abs()>.25)&on,new=(y>0)&(delta.abs()>.25)&~on)
        for name,region in masks.items():
            mask=region&ok
            if not mask.any():continue
            for mode,proposal in [('take',delta),('other',-delta),('half',.5*delta),('simple',T(p['open']))]:
                rows.append(score(n,k,name,mode,z,y,proposal,mask))
            if name in ('on','known'):rows.append(score(n,k,name,'prior',z,y,parent-z,mask))
        table(d/'measured.csv',rows)
    for i,j in permutations(range(3),2):
        rec=get(n,src,f'pair{i}{j}')
        r=lambda key:T(rec[key])
        new=r('dz');u=r('one')
        for name,sel in dict(propose=(r('ok')>0)&(r('held_score')<1.2),score=r('valid')>0,
           folded=r('folded')>0,reciprocal=r('cycle')>0,
           failed=(r('valid')>0)&(r('folded')==0),accepted=(r('held')>.02)&(r('valid')>0),
           reverse=(r('held')<=0.)&(r('valid')>0)).items():
            region=sel&(y[i]>0)&(u.abs()>.25)
            if not region.any():continue
            for key,val in [('first',u),('both',new)]:
                test.append(score(n,str(i)+str(j),name,key,z[i],y[i],val,region))
    table(d/'pair.csv',test)
    finish(n,stage,d,{},__file__,inputs=src,lock=lock,truth=truth,wall=time.monotonic()-t)
    print('DONE',n,len(rows),len(test),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=SPLIT)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True);a=p.parse_args()
    ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    for n in a.scan:run(n,a.out,a.src,lock)
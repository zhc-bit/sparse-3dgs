"""31B1. Build layered proposals in the three calibrated source frames.
Separate stability to color interventions from agreement in another virtual projection.
"""
from .r31_cameras import *
MODES=('raw','fill','shift')
def input31(n):
    w,d,q,h=inputs30(n,'30C2')
    assert list(w['ids'])==list(IDS)
    return w,h
def pred31(n,stage,i):
    with np.load(verified31(n,'31A1',f'view{i}.npz')) as a:
        k=T(a['K']);e=T(a['E']);z=T(a['z']);alpha=T(a['alpha'])
        x={name:T(a[name],torch.uint8) for name in MODES}
    for m in MODES:
        with np.load(verified31(n,stage,f'{m}{i}.npz')) as b:
            torch.testing.assert_close(k,T(b['K'][3]),rtol=1.e-6,atol=.0003)
            torch.testing.assert_close(e[:3],T(b['E'][3,:3]),rtol=1.e-6,atol=1.e-6)
            assert int((T(b['rgb'])-x[m].float()).abs().max())<=1
            x['z_'+m]=T(b['z'][3]);x['c_'+m]=T(b['confidence'][3])
    return dict(K=k,E=e,before=z,alpha=alpha,**x)
def geom31(w,p,depth):
    # Compare to the more distant end of the two fixed source estimates for strict occlusion.
    k=p['K'];e=p['E'];z=p[depth];cur=p['before']
    front=torch.zeros_like(z,dtype=torch.bool)
    cnt=torch.zeros_like(z,dtype=torch.uint8);back=cnt.clone();near=cnt.clone()
    prior=T(w['Z']['prior']);init=T(w['Z']['init'])
    far=F.max_pool2d(torch.maximum(prior,init)[None],5,1,2)[0]
    for j,(a,b) in enumerate(zip(T(w['K']),T(w['E']))):
        uv,t=warp(transform(k,e,a,b,H,W),z)
        ok=(t>.01)&(uv>=2.).all(-1)&(uv<=T([W-3,H-3])).all(-1)
        dif=t-sampler(prior[j],uv)
        cnt+=ok.byte();near+=(ok&(dif.abs()<=.005)).byte();front|=ok&(dif<-.005)
        back+=(ok&(t>sampler(far[j],uv)+.012)).byte()
    allin=cnt==3;clear=(cnt>0)&~front;novel=(cur<=0)|(z<cur-.005)
    assert not ((back==3)&(~clear)).any()
    return dict(front=front,visible=cnt,back=back,near=near,change=novel,
         strict=novel&(back==3),inside=novel&allin&clear,clear=novel&clear)
def agreement31(q,i,m,mask):
    v=xy(H,W)[mask];p=q[i];z=p['z_'+m][mask]
    out=torch.zeros((4,H,W),dtype=torch.uint8,device='cuda')
    score=torch.zeros((4,len(z)),dtype=torch.uint8,device='cuda')
    if not len(z):return out
    for j,r in enumerate(q):
        if j==i:continue
        uv,d,ok=project31(p['K'],p['E'],v,z,r['K'],r['E'])
        a=fetch31(r['before'],uv)
        pred=fetch31(r['z_'+m],uv)
        novel=ok&((a<.01)|(a>d+.005))
        eq=(pred-d).abs()<=.005
        score[0]+=(eq&ok).byte()
        score[1]+=(eq&novel).byte()
        score[2]+=(novel&(pred>d+.005)).byte()
        score[3]+=novel.byte()
    out[:,mask]=score
    return out
def masks31(a):
    raw=a['raw_strict'];fill=a['fill_strict']
    fixed=raw&fill&((a['z_raw']-a['z_fill']).abs()<=.005)
    return dict(raw=raw,fill=fill,shift=a['shift_strict'],both=fixed,
          invariant=fixed&a['shift_strict']&((a['z_shift']-a['z_raw']).abs()<=.005),
          other=raw&(a['raw_agree'][1]>0),inside=a['raw_inside'],clear=a['raw_clear'],
          inner=a['raw_inside']&~raw,partial=a['raw_clear']&~a['raw_inside'])
def load31(n,s,i):
    with np.load(verified31(n,s,f'field{i}.npz')) as a:
        return {k:torch.as_tensor(a[k],device='cuda') for k in a.files}
@torch.no_grad()
def action(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);w,h=input31(n);p,Q,U=b31(n,src)
    assert U==sign[str(n)] and Q['source'][str(n)]==b31(n,'31A1')[2] and b31(n,'31A1')[1]['source']==h
    bank=[pred31(n,src,i) for i in range(16)];files={};summary=[];scope=[];perturb=[]
    for i,a in enumerate(bank):
        old=a['before'];b='between' if i<4 else ('near' if i<8 else 'far')
        for mode in MODES:
            x=geom31(w,a,'z_'+mode);p=x['clear']
            x['agree']=agreement31(bank,i,mode,p)
            a.update({mode+'_'+k:v for k,v in x.items()})
            rec={k:int(x[k].sum()) for k in ('front','change','strict','inside','clear')}
            summary.append(dict(scan=n,view=i,band=b,mode=mode,empty=int((old<=0).sum()),
                common=int((x['visible']==3).sum()),outside=int((x['visible']==0).sum()),
                strict_empty=int((x['strict']&(old<=0)).sum()),all_back=int((x['back']==3).sum()),**rec))
        sets=masks31(a);assert (sets['inner'].sum()+sets['raw'].sum()+sets['partial'].sum())==sets['clear'].sum()
        for tag,m in sets.items():
            mode=tag if tag in MODES else 'raw'
            z=a['z_'+mode];j=a[mode+'_agree']
            scope.append(dict(scan=n,view=i,band=b,mask=tag,num=int(m.sum()),empty=int((m&(old<=0)).sum()),
                   multi=int((m&(j[0]>0)).sum()),novelmulti=int((m&(j[1]>0)).sum()),disagree=int((m&(j[2]>0)).sum()),
                   testable=int((m&(j[3]>0)).sum()),conf=float(a['c_'+mode][m].median()) if m.any() else None))
        for tag,m in {'all':old>=0,'uncovered':old<=0,'covered':old>0,'strict':sets['raw'],'clear':sets['clear']}.items():
            for aa,bb in [('raw','fill'),('raw','shift'),('fill','shift')]:
                e=(a['z_'+aa]-a['z_'+bb]).abs()[m]*1000.
                perturb.append(dict(scan=n,view=i,band=b,mask=tag,a=aa,b=bb,num=len(e),within5=int((e<=5.).sum()),
                            mm=float(e.sum()),p50=float(e.median()) if len(e) else None,
                            p95=float(torch.quantile(e,.95)) if len(e) else None))
        archive31(d,f'field{i}.npz',files,**a)
        table(d/'counts.csv',summary);table(d/'masks.csv',scope);table(d/'shifts.csv',perturb)
        io.put(d/'progress.json',dict(files=files,last=i,seconds=time.monotonic()-t))
        print('FIELD',n,i,b,*[int(sets[k].sum()) for k in ('raw','inside','clear','both','other')],round(time.monotonic()-t,1),flush=True)
    for f in ['counts.csv','masks.csv','shifts.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,source=sign,model=src,prior=h,files=files,code=io.sha(Path(__file__)),
           seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(summary),len(scope),len(perturb),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B1');p.add_argument('--src',default='31A2')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:action(n,a.out,a.src,sign)
"""44G14-M. Verify sealed interventions; evaluate full frames, edge regions and additive PSNR contrasts."""
from . import r44_mipmask as F,r44_mipbandread as W,r44_mipholeread as U
from .r44_mipmask import P,H,T,B,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES,MODES
import torch.nn.functional as fn
from statistics import mean
REF={"bonsai5":"d03cf4f652454d7de763038ae0146f2e0ac6ccdf84d5c5de1385f25f9c4d5b61","bonsai3":"9b9dccb1a0cf780acba0bc4e3e3c1b7d2600415924f91385ae3f7470beea9234","garden5":"52b28e4bf56ec9117faf2d79bcf353042e570f8216a535bcb68a91b1ae9f9121","garden3":"393f560201e0ad74e84d7ceb6c6a5c48fb97e558c61d820cf381d4e3e3cf133f"}
GROUP=('BothZero','Mzero','Kzero','BothHit')
def evaluate(cam,j,record,pred,out,im,old):
    expected=torch.as_tensor(im,device='cuda').double()/255.
    mk=[torch.as_tensor(out[key][1],device='cuda') for key in ('M0','K')]
    m,k=mk;u=m|k
    dilation=lambda a:fn.max_pool2d(a[None,None].float(),5,1,2)[0,0]>0.
    rim=dilation(u)&dilation(~u)
    mask=dict(Full=torch.ones_like(m),BothZero=m&k,Mzero=m&~k,Kzero=~m&k,BothHit=~m&~k,Rim=rim)
    assert tuple(mask)[1:5]==GROUP
    aco={k:torch.as_tensor(b[3],device='cuda') for k,b in out.items()}
    rows=[];dpart=[];views=[]
    for model,arm in pred.items():
        alpha=aco[model]
        zones=dict(**mask,Dim01=(alpha>0)&(alpha<=.01),Dim10=(alpha>.01)&(alpha<=.1),Dim25=(alpha>.1)&(alpha<=.25),
              Dim50=(alpha>.25)&(alpha<.5),Strong=alpha>=.5)
        v=torch.stack([x.double().flatten() for x in zones.values()])
        ns=[int(x) for x in v.sum(1).tolist()]
        assert ns[0]==sum(ns[1:5])
        assert ns[0]==sum(ns[6:])+int((alpha==0).sum())
        assert all(sum(ns[6:6+i])==int(record[model+q+'lost']) for i,q in enumerate(F.CUTS,1))
        ref=arm['Both']
        for key,x in arm.items():
            t=torch.as_tensor(x,device='cuda').double()
            err=W.metric(t-expected)
            vals=(v@err.flatten(1).T).tolist()
            for l in range(3):assert abs(sum(r[l] for r in vals[1:5])-vals[0][l])<2.e-6
            ps=H.psnr(x,im);assert abs(ps-U.stat(vals[0][0]/ns[0]))<1.e-8
            if key in F.BASE:
                assert abs(ps-old[j,model,key])<1.e-8
            change=np.any(x!=ref,axis=2)
            shared=dict(index=j,idx=cam['idx'],part=cam['part'],model=model,method=key)
            views.append(dict(**shared,psnr=ps,delta=ps-old[j,model,'Both'],changed=int(change.sum()),
              nonzero=int((change&(out[model][3]>0)).sum()),N=ns[0],rgb=vals[0][0],high=vals[0][1],grad=vals[0][2],
              rim=ns[5],edge=vals[5][0],edgehigh=vals[5][1],edgegrad=vals[5][2]))
            for region,n,(mse,hi,grad) in zip(zones,ns,vals):
                rows.append(dict(**shared,region=region,N=n,rgb=mse,high=hi,grad=grad))
            del err,t
    assert len(rows)==220 and len(views)==20
    for key in MODES:
        fx=lambda a,b:next(x for x in rows if x['method']==key and x['model']==a and x['region']==b)
        M,K=[fx(z,'Full')['rgb'] for z in ('M0','K')]
        delta=M-K
        dB=math.log1p(delta/K)*10./math.log(10.)
        scale=dB/delta if delta!=0. else 10./(M*math.log(10.))
        pv={x['model']:x['psnr'] for x in views if x['method']==key}
        assert abs(dB-(pv['K']-pv['M0']))<1.e-8
        r=[]
        for name in GROUP:
            m,k=[fx(z,name) for z in ('M0','K')]
            assert m['N']==k['N']
            if key=='Same' and name!='BothHit':assert abs(m['rgb']-k['rgb'])<1.e-7
            if key=='Overlap' and name=='BothZero':assert abs(m['rgb']-k['rgb'])<1.e-7
            r.append(dict(index=j,idx=cam['idx'],part=cam['part'],method=key,region=name,N=m['N'],M0=m['rgb'],K=k['rgb'],
                      contribution=scale*(m['rgb']-k['rgb']),full=dB))
        assert abs(sum(w['contribution'] for w in r)-dB)<1.e-8
        dpart+=r
    return views,rows,dpart
def summary(views,parts):
    rows=[];bins=[]
    for c in ['all','near','wide']:
        for k in MODES:
            g=[x for x in views if c in ('all',x['part']) and x['method']==k]
            N0=len(g)//2;assert N0==(10 if c=='all' else 5)
            data={m:[x for x in g if x['model']==m] for m in ('M0','K')}
            d=[k0['psnr']-m['psnr'] for m,k0 in zip(*data.values())]
            for m,a in data.items():
                assert len(a)==N0
                stat={h:sum(w[h] for w in a) for h in ('changed','nonzero','N','rgb','high','grad','rim','edge','edgehigh','edgegrad')}
                rows.append(dict(part=c,method=k,model=m,psnr=mean(x['psnr'] for x in a),delta=mean(x['delta'] for x in a),
                  wins=sum(x['delta']>1.e-9 for x in a),Kwin=sum(x>1.e-9 for x in d),diff=mean(d),minimum=min(d),maximum=max(d),
                  lo=(sum(d)-max(d))/(N0-1),hi=(sum(d)-min(d))/(N0-1),**stat))
            b=[]
            for reg in GROUP:
                z=[x for x in parts if c in ('all',x['part']) and x['method']==k and x['region']==reg]
                assert len(z)==N0
                b.append(dict(part=c,method=k,region=reg,N=sum(r['N'] for r in z),M0=sum(r['M0'] for r in z),
                    K=sum(r['K'] for r in z),db=mean(r['contribution'] for r in z)))
            assert abs(sum(x['db'] for x in b)-mean(d))<1.e-8
            bins+=b
    return rows,bins
@torch.no_grad()
def score(sc,t,h,out):
    d=P.root(sc,t);rec.match(d/'verified.json',h);meta=rec.verify(d)
    state,obs,r=F.state(sc,t);assert r==meta['request']
    sealed=H.U.table(d/'sealed.csv');assert len(sealed)==10
    test=P.dest(sc)/'test';assert rec.verify(test)['request']['lock']==state[3]['lock']
    b=B.folder(sc,'common1');ref=REF[sc+str(N)];rec.match(b/'verified.json',ref)
    assert rec.verify(b)['request']['lock']==r['pin']
    old={(int(x['index']),x['model'],x['method']):float(x['psnr']) for x in H.U.table(b/'views.csv') if x['region']=='Full'}
    assert len(old)==100
    dest=B.folder(sc,out)
    req=dict(scenario=sc,inputs=N,tag=t,out=out,prior=ref,pin=h,test=rec.sha(test/'verified.json'),
      code={Path(x).name:rec.sha(Path(x).resolve()) for x in (__file__,F.__file__,W.__file__,U.__file__)})
    if not (dest/'verified.json').exists():
        st=time.monotonic();torch.cuda.reset_peak_memory_stats();rec.put(dest/'request.json',req);files=[dest/'request.json']
        views=[];regions=[];parts=[]
        for j,(cam,hw) in enumerate(state[4]):
            record,pred,arms=F.draw(state,j,obs[j]);assert {k:str(w) for k,w in record.items()}==sealed[j]
            im=B.imgread(test/cam['name']);assert tuple(hw)==im.shape[:2]
            v,r0,d0=evaluate(cam,j,record,pred,arms,im,old)
            views+=v;regions+=r0;parts+=d0
            print('VIEW_MASK',sc,N,j,len(v),len(r0),flush=True)
            del im,pred,arms;gc.collect()
        totals,bins=summary(views,parts)
        for fn0,table,num in [('views',views,200),('regions',regions,2200),('decomposition',parts,400),('report',totals,60),('bins',bins,120)]:
            assert len(table)==num
            files.append(dest/(fn0+'.csv'));rec.table(files[-1],table)
        rec.seal(dest,req,files,seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated())
    rec.verify(dest,req);print('MASK_RESULT',sc,N,rec.sha(dest/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('pins',nargs=2);p.add_argument('--tag',default='mask1');p.add_argument('--out',default='mask1')
    u=p.parse_args();assert __debug__;T.setup()
    for sc,h in zip(SCENES,u.pins):score(sc,u.tag,h,u.out);gc.collect();torch.cuda.empty_cache()

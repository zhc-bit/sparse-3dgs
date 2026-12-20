"""G10-M matched interventions with RGB error, residual band and edge errors.
The prediction stage is separate and has never opened any evaluation picture.
"""
from . import r44_mipband as D, r44_mipholeread as U
from .r44_mipband import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
import torch.nn.functional as F
from statistics import mean,median
REF={"bonsai5":"458b791b1801e2f3df1950c32ba9ac1dfd56cb6031d6cdfec6a620f99525eb72","garden5":"2af37faf5b42a694a055b190f4e2af033fccdbecb1f7937b4ce3466326074b8a","bonsai3":"bffb612d16014c8a92d7e9f45bdaf05fea8e581bf78a9e47f575bef587527e2f","garden3":"7bdecdaf605f8183439b3d1e175005191190d968619c2af73e54add7164a7ce2"}
def prior(sc,tag,h):
    p=P.root(sc,tag);rec.match(p/'verified.json',h)
    obj=rec.verify(p);r=obj['request']
    assert r['inputs']==N and r['tag']==tag and r['scene']==sc and r['seed']==D.SEED and r['levels']==D.LEVELS
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    f=D.previous(sc,r['prior'],r['pin'])
    cert=H.U.table(p/'sealed.csv');assert len(cert)==10
    t=P.dest(sc)/'test';test=rec.verify(t)['request']
    assert test['lock']==rec.verify(f[3])['request']['source']
    cams=P.record(sc,test['lock'])
    a=B.folder(sc,r['prior']);rh=REF[sc+str(N)]
    rec.match(a/'verified.json',rh);assert rec.verify(a)['request']['lock']==r['pin']
    cmp={(int(q['index']),q['method']):float(q['psnr']) for q in H.U.table(a/'views.csv')}
    return p,f,t,cams,cert,cmp,obj
def metric(err):
    # Linear filters on prediction minus truth. A link is assigned equally to both endpoints.
    e=err.permute(2,0,1)[None]
    hi=(e-F.avg_pool2d(F.pad(e,(2,2,2,2),mode='reflect'),5,1)).square().mean(1)[0]
    go=torch.zeros_like(hi)
    a=(err[:,1:]-err[:,:-1]).square().mean(-1)
    b=(err[1:]-err[:-1]).square().mean(-1)
    go[:,1:]+=a;go[:,:-1]+=a;go[1:]+=b;go[:-1]+=b
    return torch.stack([err.square().mean(-1),hi,.25*go])
def score(j,im,x,z,c,b,mu,idx,cert,cam,cmp,d):
    n=z.size;dev='cuda';zero=torch.as_tensor(z,device=dev)
    border=zero&(F.max_pool2d((~zero).float()[None,None],5,1,2)[0,0]>0)
    reach=zero.clone();reach[zero]=torch.as_tensor(c['stage']>0,device=dev)
    assert int(reach.sum())==int(cert['opportunities']) and int(zero.sum())==int(cert['pixels'])
    masks={'Full':torch.ones_like(zero),'Zero':zero,'Rim':border,'Deep':zero&~border,'Hit':reach,'Miss':zero&~reach}
    weights=torch.stack([m.flatten().double() for m in masks.values()])
    cnt=weights.sum(1).cpu().tolist()
    assert cnt[2]+cnt[3]==cnt[4]+cnt[5]==cnt[1]
    tar=torch.as_tensor(im,device=dev).double()/255.
    ref=torch.as_tensor(x,device=dev).double()
    before=(ref-tar).square().mean(-1)
    goal=(tar.amax(-1)>10./255.)&zero
    arms=D.choices(b,c,mu,x,idx);old={'Cond':'None','Mean':'AvgAll','Near':'NearAll','First':'First'}
    files=[];rows=[]
    for key,a in dict(Cond=x[z],**arms).items():
        if key!='Cond':assert B.sha(a)==cert[key]
        y=x.copy();y[z]=a
        assert np.array_equal(y[~z],x[~z]) and np.isfinite(y).all() and y.min()>=0. and y.max()<=1.
        pred=torch.as_tensor(y,device=dev).double()
        val=metric(pred-tar)
        actual=val[0];bright=pred.amax(-1)>1./255.
        eq=(actual-before)
        check=torch.stack([goal,goal&bright&(eq < -1.e-14),goal&bright&(eq>1.e-14),goal&~bright,
                           zero&(eq>1.e-14),zero&~goal&(eq>1.e-14)])
        m=weights@torch.cat([val,check.double()]).flatten(1).T
        table=m.cpu().tolist()
        psnr=U.stat(table[0][0]/n)
        independent=H.psnr(y,im)
        assert abs(psnr-independent)<1.e-8
        if key in old:assert abs(cmp[j,old[key]]-psnr)<1.e-7
        if key in ('Mean','Low','Shrink','Geo','NearResidual'):
            path=d/'frames'/f'v{j:02d}-{key}.png';U.write(path,y);files.append(path)
        for label,count,(rgb,high,grad,target,fixed,wrong,dark,worse,off) in zip(masks.keys(),cnt,table):
            assert fixed+wrong+dark<=target and count>=0
            rows.append(dict(index=j,idx=idx,part=cam['part'],method=key,region=label,N=int(count),
                             rgb=rgb,high=high,grad=grad,target=int(target),fixed=int(fixed),wrong=int(wrong),
                             still=int(dark),worse=int(worse),off=int(off),psnr=psnr))
    return rows,files
def aggregate(rows):
    out=[]
    for part in ('all','near','wide'):
        for key,region in dict.fromkeys((r['method'],r['region']) for r in rows):
            a=[r for r in rows if r['method']==key and r['region']==region and part in ('all',r['part'])]
            assert len(a)==(10 if part=='all' else 5)
            s={k:sum(r[k] for r in a) for k in 'N rgb high grad target fixed wrong still worse off'.split()}
            out.append(dict(part=part,method=key,region=region,psnr=mean(r['psnr'] for r in a),**s))
    return out
@torch.no_grad()
def main(sc,tag,h,out):
    T.setup()
    p,f,t,cams,cert,cmp,doc=prior(sc,tag,h);d=B.folder(sc,out)
    meta=dict(scene=sc,inputs=N,tag=tag,lock=h,ref=REF[sc+str(N)],test=rec.sha(t/'verified.json'),out=out,
              code={Path(k).name:rec.sha(Path(k)) for k in (__file__,D.__file__,U.__file__,P.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',meta);files=[d/'request.json'];rows=[];st=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for j,((cam,hw),a) in enumerate(zip(cams,cert)):
            x,z,c,mu,idx=D.state(j,f);b=P.load(p/f'base{j}.npz')
            assert int(a['index'])==j and int(a['idx'])==cam['idx']==idx and G.R.L.digest(b)==a['base']
            im=B.imgread(t/cam['name']);assert im.shape==x.shape and tuple(hw)==z.shape
            rr,ff=score(j,im,x,z,c,b,mu,idx,a,cam,cmp,d);rows+=rr;files+=ff
            print('BAND_TEST',sc,N,idx,*[round(o['psnr'],6) for o in rr if o['region']=='Full'],flush=True)
            del im,b,x,z,c;gc.collect()
        for name,items in [('views',rows),('report',aggregate(rows))]:
            loc=d/(name+'.csv');rec.table(loc,items);files.append(loc)
        rec.seal(d,meta,files,seconds=time.monotonic()-st,peak=doc['peak'],prepare=doc['seconds'],score_peak=torch.cuda.max_memory_allocated())
    rec.verify(d,meta);print('BAND_SCORE',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='band2');p.add_argument('--out',default='band2')
    a=p.parse_args();assert __debug__;main(a.scene,a.tag,a.lock,a.out)

"""G11-M. Compare input ray search and its matched control on committed pixels."""
from . import r44_mipsweep as X, r44_mipbandread as W
from .r44_mipsweep import P,H,T,B,Q,G,N,rec,sh,Path,torch,np,argparse,math,gc,time,SCENES
from .r44_mipbandread import U
import torch.nn.functional as F
REF={"bonsai5":"98f1da94536f85f668d82c75206008158a1da02dc21c7a12f6deaefa1c533c53","garden5":"ded49e6ffc2c940408d3ec0036adace4d239c2b630197ed15a583f26fe6a330a","bonsai3":"59abbe5aae216d588568b42444542e2c817919ec9060a7e508a95e7ab2747f1c","garden3":"5ff29888e6a26558eac328de94fdca5941ad5868932f110f421c75daec9cad83"}
def previous(sc,h,tag):
    p=P.root(sc,tag);rec.match(p/'verified.json',h);doc=rec.verify(p);r=doc['request']
    assert r['inputs']==N and r['scene']==sc and r['tag']==tag and r['seed']==X.SEED and r['var']==X.VAR and r['tol']==X.TOL
    for f,g in r['code'].items():rec.match(Path(__file__).parent/f,g)
    y=X.previous(sc,r['prior'],r['pin']);cert=H.U.table(p/'sealed.csv');assert len(cert)==10
    a=B.folder(sc,r['prior']);ref=REF[sc+str(N)]
    rec.match(a/'verified.json',ref);assert rec.verify(a)['request']['lock']==r['pin']
    cmp={int(q['index']):q for q in H.U.table(a/'views.csv') if q['region']=='Zero' and q['method']=='Low'}
    t=P.dest(sc)/'test';assert rec.verify(t)['request']['lock']==y[3]['source']
    return p,y,cert,cmp,t,doc
def score(j,x,z,low,idx,cam,im,q,cert,cmp,out):
    masks=X.masks(q);arms=X.choices(low,q,idx)
    assert all(int(m.sum())==int(cert[k]) for k,m in masks.items())
    assert np.array_equal(np.flatnonzero(z),q['pixel']) and int(cert['idx'])==cam['idx']==idx
    dev='cuda';zero=torch.as_tensor(z,device=dev)
    rim=zero&(F.max_pool2d((~zero).float()[None,None],5,1,2)[0,0]>0)
    masks.update(Rim=sh.numpy(rim[zero]),Deep=sh.numpy(~rim[zero]))
    part={'Full':torch.ones_like(zero),'Zero':zero}
    for a,b in masks.items():
        w=zero.clone();w[zero]=torch.as_tensor(b,device=dev);part[a]=w
    weights=torch.stack([m.flatten().double() for m in part.values()])
    count=weights.sum(1).cpu().tolist()
    tar=torch.as_tensor(im,device=dev).double()/255.;goal=(tar.amax(-1)>10./255.)&zero
    before=tar.square().mean(-1);rows=[];files=[]
    for k,a in arms.items():
        assert B.sha(a)==cert['sha'+k] and np.isfinite(a).all()
        y=x.copy();y[z]=a;assert np.array_equal(y[~z],x[~z]) and y.min()>=0. and y.max()<=1.
        pred=torch.as_tensor(y,device=dev).double();val=W.metric(pred-tar)
        bright=pred.amax(-1)>1./255.;eq=val[0]-before
        if k=='Low':base=val[0].clone()
        extra=torch.stack([goal,goal&bright&(eq< -1.e-14),goal&bright&(eq>1.e-14),goal&~bright,
                          zero&(eq>1.e-14),zero&~goal&(eq>1.e-14)])
        table=(weights@torch.cat([val,extra.double()]).flatten(1).T).cpu().tolist()
        psnr=U.stat(table[0][0]/z.size);assert abs(H.psnr(y,im)-psnr)<1.e-8
        if k=='Low':
            assert abs(float(cmp['psnr'])-psnr)<1.e-8
            assert all(abs(float(cmp[f])-m)<1.e-6 for f,m in zip(('rgb','high','grad'),table[1]))
        elif k!='Soft':
            name=k.replace('Mix','')
            keep=part[name];assert torch.equal(val[0][~keep],base[~keep])
        if k in ('Hit','Stable','Sky','Soft'):
            path=out/'frames'/f'v{j:02d}-{k}.png';U.write(path,y);files.append(path)
        for region,n,t in zip(part,count,table):
            rgb,high,grad,target,fixed,wrong,dark,worse,off=t
            rows.append(dict(index=j,idx=idx,part=cam['part'],method=k,region=region,N=int(n),rgb=rgb,
                       high=high,grad=grad,target=int(target),fixed=int(fixed),wrong=int(wrong),still=int(dark),
                       worse=int(worse),off=int(off),psnr=psnr))
    return rows,files
@torch.no_grad()
def main(sc,tag,h,out):
    T.setup()
    p,f,cert,cmp,t,doc=previous(sc,h,tag);cams=f[4];d=B.folder(sc,out)
    meta=dict(scene=sc,inputs=N,tag=tag,lock=h,ref=REF[sc+str(N)],test=rec.sha(t/'verified.json'),out=out,
              code={Path(k).name:rec.sha(Path(k)) for k in (__file__,X.__file__,W.__file__,U.__file__,P.__file__)})
    if not (d/'verified.json').exists():
        rec.put(d/'request.json',meta);files=[d/'request.json'];rows=[];st=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        for j,((cam,hw),a) in enumerate(zip(cams,cert)):
            x,z,ix,b,idx=X.state(j,f);c=P.load(p/f'trace{j}.npz')
            assert int(a['index'])==j and np.array_equal(ix,c['pixel']) and G.R.L.digest(c)==a['sha']
            im=B.imgread(t/cam['name']);assert im.shape==x.shape and tuple(hw)==z.shape
            rr,ff=score(j,x,z,b,idx,cam,im,c,a,cmp[j],d);rows+=rr;files+=ff
            print('SWEEP_TEST',sc,N,idx,*[round(o['psnr'],6) for o in rr if o['region']=='Full'],flush=True)
            del im,b,x,z,c;gc.collect()
        for name,items in [('views',rows),('report',W.aggregate(rows))]:
            loc=d/(name+'.csv');rec.table(loc,items);files.append(loc)
        rec.seal(d,meta,files,seconds=time.monotonic()-st,peak=doc['peak'],prepare=doc['seconds'],score_peak=torch.cuda.max_memory_allocated())
    rec.verify(d,meta);print('SWEEP_SCORE',sc,N,rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('scene',choices=SCENES);p.add_argument('lock')
    p.add_argument('--tag',default='sweep1');p.add_argument('--out',default='sweep1')
    a=p.parse_args();assert __debug__;main(a.scene,a.tag,a.lock,a.out)

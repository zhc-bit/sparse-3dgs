"""27B0. Input-only competing calibrated ray positions. One vote per physical baseline.
Reconstruct every surface with the same rasterizer. Do not read target or scanner assets.
"""
from .r27_edges import *
from .r26_field import scene26,b26,photos26
from .r26_control import pixel_bank
from .r26_field import smooth as ridge27
def read27(n,stage,i,j,s):
    with np.load(verified27(n,stage,f'm{i}{j}_x{s}.npz')) as a:
        return {k:T(a[k],torch.bool if a[k].dtype==np.bool_ else torch.float32) for k in a}
def edge27(q,k):
    z,e,p,ok,fb,tri=[q[k+'_'+v] for v in ['z','err','px','ok','fb','tri']]
    good=ok&(e<=.75)&(fb<=1.)
    w=(1.+(e/.45)**2+(fb/.6)**2).reciprocal()*p.clamp(.25,1.5)
    return dict(z=z,ok=ok,epi=e,cycle=good,w=w,sens=p,tri=tri,fb=fb)
def fit_one(q,base):
    # Within one optical baseline only. Same edge with different prompts never counts as an extra camera.
    E={k:edge27(q,k) for k in ['native','h7','h9','h11','pair','mean']}
    R={'direct':E['native'],'center':E['h9'],'mean':E['mean'],'pair':E['pair']}
    for mode,items in [('all',list(E)[:4]),('warp',list(E)[1:4])]:
        X=[E[k] for k in items]
        def stack(k):return torch.stack([u[k] for u in X])
        z=stack('z');w=stack('w');ok=stack('cycle');p=stack('sens')
        # Account for both pixel localization uncertainty and finite sample footprints.
        r=(z[:,None]-z[None]).abs()*1000
        same=(r<=(1.+.65/p[:,None].clamp_min(.05)+.65/p[None].clamp_min(.05)))&ok[None]&ok[:,None]
        v=w*ok
        quality=(same*v[None]).sum(1)+v*.01
        index=quality.argmax(0,keepdim=True)
        take=lambda a:a.gather(0,index)[0]
        D=same.gather(0,index[:,None].expand(1,len(items),H,W))[0]
        support=D.sum(0);ws=(v*D);den=ws.sum(0).clamp_min(1.e-7)
        val=(z*ws).sum(0)/den
        width=(ws*((z-val)*1000).square()).sum(0)/den
        rep=take(stack('tri'))
        conf=(v*D).amax(0)/(1.+width/4.)
        def entry(Z,W,valid,tri=rep):return dict(z=Z,w=W,cycle=valid,ok=valid,tri=tri,fb=take(stack('fb')),epi=take(stack('epi')),sens=take(p))
        best=v.argmax(0,keepdim=True)
        R[mode+'one']={k:stack(k).gather(0,best)[0] for k in X[0]}
        R[mode+'two']=entry(val,conf,support>=2)
        R[mode+'soft']=entry(val,conf*torch.where(support>=2,1.,.35),support>0)
        if mode=='all':
            # Counterfactual: choose the cycle-accepted point closest to the prior.
            close=((z-base).abs()).masked_fill(~ok,10.).argmin(0,keepdim=True)
            R['prior']={k:stack(k).gather(0,close)[0] for k in X[0]}
            R['strict']=entry(val,conf,(support>=2)&(rep<=1.))
            R['unstable']=entry(val,conf,support==1)
            R['raw']=dict(E['native'],cycle=E['native']['ok'],w=E['native']['sens'].clamp(.25,1.5))
    return R
def across(a,b,z0):
    # Two independently positioned cameras observing one source ray.
    z=torch.stack([a['z'],b['z']])
    mask=torch.stack([a['cycle'],b['cycle']])
    w=torch.stack([a['w'],b['w']])*mask
    both=mask.all(0);unseen=~mask.any(0);gap=1000*(z[0]-z[1]).abs()
    collide=both&(gap>3.)
    # An unresolved pair is retained as two alternatives instead of erasing their disagreement.
    target=(z*w).sum(0)/w.sum(0).clamp_min(1.e-7)
    trust=mask.any(0)&~collide
    disp=(target-z0)*1000.
    near=trust&(disp.abs()<=24.)
    mid=trust&(disp.abs()<=48.)
    best=w.argmax(0,keepdim=True)
    M=lambda q:q.gather(0,best)[0]
    alt=M(z.flip(0))
    return dict(w=w.amax(0),target=torch.where(trust,target,z0),any=mask.any(0),both=both,none=unseen,conflict=collide,
                valid=near,mid=mid,delta=torch.where(trust,disp,0.),comp=torch.where(collide,M(z),z0),
                other=torch.where(collide,alt,z0),joint=both&~collide,tri=torch.where(mask,torch.stack([a['tri'],b['tri']]),999.).amin(0))
def at(n,i,k,z0,src='27A4'):
    maps=[read27(n,src,i,j,k) for j in range(3) if j!=i]
    a,b=[fit_one(q,z0) for q in maps]
    return {m:across(a[m],b[m],z0) for m in a}
def grouped(items):
    return {k:{v:torch.stack([x[k][v] for x in items]) for v in items[0][k]} for k in items[0]}
def action(x):return torch.where(x['valid'],x['delta'],0.)
@torch.inference_mode()
def run(n,out):
    precision();torch.set_num_threads(2);torch.manual_seed(2703)
    d=out27(n,out);t=time.monotonic();w,gate,agree,ref=photos26(n)
    z=T(w['Z']['std']);half=T(w['Z']['half']);old=scene26(n,'26D1');base=T(old['Z']['depth'])
    np.testing.assert_array_equal(old['Z']['std'],w['Z']['std'])
    np.testing.assert_array_equal(old['Z']['half'],w['Z']['half'])
    rows=[];allmoves={};saved={};diag=[]
    for src,s,tag in [('27A2',2,'fixed'),('27A4',1,'low'),('27A4',2,'')]:
        a=grouped([at(n,i,s,base[i],src) for i in range(3)])
        for k,v in a.items():
            valid=v['valid'];m=action(v)
            for i,u in enumerate(IDS):
                rec={f:int(v[f][i].sum()) for f in ['any','both','none','conflict','joint','valid','mid']}
                rows.append(dict(scan=n,method=tag+k,view=int(u),**rec,far=int((v['any'][i]&~v['conflict'][i]&~valid[i]).sum()),
                      checked=int((valid[i]&(v['tri'][i]<=1.)).sum()),anchor=int((valid[i]&gate[i]).sum()),
                      alt30=int((v['conflict'][i]&((v['comp'][i]-v['other'][i]).abs()>=.030)).sum()),
                      movement=float(m[i].abs().mean())))
            if tag and k not in ['direct','alltwo','warpsoft','center']:continue
            if tag=='fixed' and k=='direct':continue
            allmoves[tag+k]=m
            if (not tag and k in ['alltwo','allsoft','direct','allone','prior','center','warptwo']) or (tag=='low' and k=='alltwo'):
                for name in ['target','w','valid','delta','joint','conflict','comp','other','tri','any']:
                    saved[tag+k+'_'+name]=v[name].cpu().numpy()
        if not tag:
            x=a['alltwo'];m=action(x);v=x['valid'];keep=m.abs()>0
            # Equal signed-movement distribution, shuffled only within each view and the supported set.
            loc=torch.zeros_like(m);perm=torch.zeros_like(m)
            for i in range(3):
                srcv=m[i][keep[i]]
                loc[i][keep[i]]=srcv[torch.randperm(len(srcv),device='cuda')]
                perm[i].view(-1)[torch.randperm(H*W,device='cuda')[:len(srcv)]]=srcv
                for l in (loc,perm):
                    torch.testing.assert_close(l[i].abs().mean(),m[i].abs().mean(),atol=1.e-5,rtol=1.e-5)
            allmoves.update(anti=-m,permute=perm,localperm=loc,double=2*m,onlyjoint=m*x['joint'],onlynew=m*(~gate),
                      wider=torch.where(x['mid'],x['delta'],0.),softdirect=action(a['direct'])*(x['valid']))
            # Local propagation uses the identical image/depth basis as the prior control.
            fea=pixel_bank(w,base)['depth']
            pred=ridge27(m,fea,v);allmoves['spread']=torch.where(v,m,pred)
            allmoves['plain']=torch.where(v,m,ridge27(m,torch.ones_like(fea[...,:1])*10.,v))
            allmoves['atrisk']=torch.where(x['conflict'],((x['comp']-base)*1000).clamp(-24,24),m)
            allmoves['atother']=torch.where(x['conflict'],((x['other']-base)*1000).clamp(-24,24),m)
        table(d/'support.csv',rows)
        print('READ',n,s,tag,int(a['alltwo']['valid'].sum()),int(a['direct']['valid'].sum()),round(time.monotonic()-t,2),flush=True)
        del a
    zc=dict(std=w['Z']['std'],half=w['Z']['half'],depth=old['Z']['depth'])
    for k,m in allmoves.items():
        # The main experiment keeps half of any measured residual.
        step=m*.5;zc[k]=(base+.001*step).cpu().numpy()
        diag.append(dict(scan=n,arm=k,N=int((step!=0).sum()),mae=float(step.abs().mean()),peak=float(step.abs().max()),
                      over5=int((step.abs()>5).sum()),total=float(((base-z)*1000+step).abs().mean())))
    assert len(set(zc))==len(allmoves)+3
    io.npz_atomic(d/'hypotheses.npz',**saved,gate=gate.cpu().numpy(),anchor=base.cpu().numpy())
    table(d/'motion.csv',diag)
    ctx=dict(inputs={s:b27(n,s)[2] for s in ('27A2','27A4')},parent=b26(n,'26D1')[2],prior=ref,code=io.sha(Path(__file__)),seconds=time.monotonic()-t)
    seal23(n,d,w,zc,ctx,['hypotheses.npz','motion.csv','support.csv'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);p.add_argument('--out',default='27B0')
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

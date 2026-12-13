"""26A2. Test-time same-ray nuisance covariance vs input stereo. No scanner/target camera."""
from .r26_source import modes,b26,verified26,out26
from .r23_state import *
def depth26(n,k):
    with np.load(verified26(n,'26A1',k+'.npz')) as q:
        return T(q['z']),T(q['ok'],torch.bool)
def scene26(n,stage):
    with np.load(verified26(n,stage,'full.npz')) as q:
        return dict(ids=q['ids'],K=q['K'],E=q['E'],rgb=q['rgb'],Z={k[2:]:q[k] for k in q if k.startswith('z_')})
def photos26(n):
    w=charts23(n,'full','23A2');d,q,h=bundle23(n,'23A2')
    gate=[];agree=[]
    for v in IDS:
        f=f'proposals{v}.npz'
        with np.load(io.verified(d/f,q['files'][f])) as p:
            gate.append(T(p['gate']|p['agree'],torch.bool))
            agree.append(T(p['agree'],torch.bool))
    return w,torch.stack(gate),torch.stack(agree),h
def offsets(n,z,gate):
    V=[];C=[];M=[];report=[];delta={};common=None
    def read(k):
        raw,mask=depth26(n,k)
        core=gate&mask
        assert core.sum()>200
        ratio=(raw[core]/z[core]).median()
        a0=(raw-z)*1000.;a=(raw/ratio-z)*1000.
        report.append(dict(scan=n,mode=k,beta=float(ratio),N=int(mask.sum()),anchor=int(core.sum()),
             raw=float(a0[mask].abs().median()),centered=float(a[mask].abs().median()),bias=float(a[mask].mean())))
        return a0*mask,a*mask,mask
    for k in ['base','repeat','array','native','high']:
        a,b,ok=read(k);delta[k]=a;delta[k+'center']=b
    for k,size,kind,sign,pattern in modes():
        r,a,ok=read(k);V.append(r);C.append(a);M.append(ok)
    names=[k[0] for k in modes()]
    def ensemble(arr,sel):
        v=torch.stack([a for k,a in zip(names,arr) if sel(k)])
        flags=torch.stack([m for k,m in zip(names,M) if sel(k)])
        x=v.masked_fill(~flags,float('nan')).nanmedian(0).values
        return torch.where(flags.sum(0)>=len(v)//2,x,0.)
    delta['rawmed']=ensemble(V,lambda k:True)
    delta['median']=ensemble(C,lambda k:True)
    delta['lowmed']=ensemble(C,lambda k:'672_' in k)
    delta['himed']=ensemble(C,lambda k:'1008_' in k)
    pairs=[];labels=[];flags=[]
    for i,k in enumerate(names):
        if '_1_' not in k:continue
        j=names.index(k.replace('_1_','_-1_'))
        ok=M[i]&M[j]
        pairs.append((.5*(C[i]-C[j])).clamp(-18,18)*ok);labels.append(k);flags.append(ok)
    assert len(pairs)==20
    X=torch.stack(pairs,dim=-1);valid=torch.stack(flags,-1).sum(-1)>=10
    return delta,X,valid,labels,report
def project(y,X,w,tile=12,slide=0):
    # Solve ridge regression with support in each ray tile. Unit RMS per response on active rays.
    assert H%tile==W%tile==0
    S,H0,W0=3,H//tile,W//tile
    def pieces(x):
        return x.roll((-slide,-slide),dims=(1,2)).reshape(S,H0,tile,W0,tile,-1).transpose(2,3).reshape(S*H0*W0,tile*tile,-1)
    def merge(x):
        return x.view(S,H0,W0,tile,tile).transpose(2,3).reshape(S,H,W).roll((slide,slide),dims=(1,2))
    a=pieces(X);b=pieces(y);c=pieces(w).float()
    n=c.sum(1,keepdim=True);scale=((a.square()*c).sum(1,keepdim=True)/n.clamp_min(1)+1.).sqrt()
    a=a/scale
    mat=(a*c).mT@a
    eye=torch.eye(a.shape[-1],device=a.device)
    sol=torch.linalg.solve_ex(mat+(.35*n+4.)*eye,(a*c).mT@b)
    assert (sol.info==0).all()
    z=(a@sol.result)*(n>=8)
    return merge(z).clamp(-16,16)
def smooth(y,X,w):
    return .5*(project(y,X,w)+project(y,X,w,12,6))
def same_norm(y,target,valid):
    f=lambda x:(x.abs()*valid).sum((1,2),keepdim=True)
    return torch.where(valid,y*f(target)/f(y).clamp_min(.001),y)
def decompose(y,X,valid,gate,labels):
    active=valid&gate
    pred=smooth(y,X,active)*valid
    lo=smooth(y,X[...,:10],active)*valid
    hi=smooth(y,X[...,10:],active)*valid
    cm=smooth(y,torch.ones_like(X[...,:1])*10.,active)*valid
    fake=smooth(y,X.roll((H//2,W//2),dims=(1,2)),active)*valid
    sd=X.square().mean(-1).sqrt()
    var=torch.where(valid,y/(1.+(sd/5)**2),y)
    rest=y-pred
    return dict(reject=rest,keep=y+pred,negate=-rest,projected=torch.where(valid,pred,y),
         low=y-lo,highfamily=y-hi,shift=y-fake,biasremove=y-cm,shrink=same_norm(y,rest,valid),
         variance=same_norm(var,rest,valid),halfstep=y*.5,
         transfer=torch.where(gate,y,pred),affine=torch.where(gate,y,cm),wrongtransfer=torch.where(gate,y,fake),
         inject=torch.where(gate,y,y+.5*pred),valid=valid,pred=pred,cm=cm,sd=sd)
def audit(n,X,y,valid,gate,agree):
    # A disjoint source subset is used only to diagnose propagation of reliable stereo residuals.
    g=xy(H,W).long()
    folds=((g[...,0]//4+g[...,1]//4)%2)[None]
    rows=[]
    for i in range(2):
        w=valid&gate&(folds!=i);test=valid&agree&(folds==i)
        for k,D in [('zero',None),('constant',torch.ones_like(X[...,:1])*10),('actual',X),
                    ('shuffled',X.roll((H//2,W//2),dims=(1,2))),('small',X[...,:10]),('large',X[...,10:])]:
            t=smooth(y,D,w) if D is not None else y*0.
            for j in range(3):
                ok=test[j];r=t[j][ok];a=y[j][ok]
                rows.append(dict(scan=n,arm=k,fold=i,src=int(IDS[j]),N=int(ok.sum()),
                 mae=float((r-a).abs().mean()),mse=float((r-a).square().mean()),move=float(r.abs().mean()),
                 sign=float(((r*a)>0).float().mean())))
    return rows
@torch.no_grad()
def run(n,out):
    precision();torch.set_num_threads(2);d=out26(n,out);st=time.monotonic()
    w,gate,agree,old=photos26(n);z=T(w['Z']['std']);y=(T(w['Z']['half'])-z)*1000
    D,X,valid,labels,records=offsets(n,z,gate)
    table(d/'alignment.csv',records);print('ALIGN',n,len(records),int(valid.sum()),flush=True)
    rows=audit(n,X,y,valid,gate,agree);table(d/'transfer.csv',rows)
    result=decompose(y,X,valid,gate,labels)
    keep=['valid','pred','cm','sd']
    saved={k:result.pop(k).cpu().numpy() for k in keep}
    io.npz_atomic(d/'effects.npz',**saved,gate=gate.cpu().numpy(),agree=agree.cpu().numpy(),
       X=X.cpu().numpy(),labels=np.array(labels))
    zc={'std':w['Z']['std'],'half':w['Z']['half'],'c3':w['Z']['c3']}
    motions={}
    for k in ['base','native','high','highcenter','rawmed','median','lowmed','himed']:
        motions[k]=D[k]
    motions['medmix']=.5*(D['median'].clamp(-24,24)+y)
    motions['highmix']=.5*(D['highcenter'].clamp(-24,24)+y)
    motions.update(result);m=[]
    for k,v in motions.items():
        t=v.clamp(-48,48) if k in result else v
        zc[k]=(z+.001*t).cpu().numpy()
        m.append(dict(scan=n,arm=k,mm=float(t.abs().mean()),change=float((t-y).abs().mean()),big=int((t.abs()>20).sum())))
    table(d/'movement.csv',m)
    ctx=dict(prior=b26(n,'26A1')[2],old=old,valid=int(valid.sum()),gate=int(gate.sum()),
             code=io.sha(Path(__file__)),seconds=time.monotonic()-st)
    seal23(n,d,w,zc,ctx,['alignment.csv','effects.npz','transfer.csv','movement.csv'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='26A2')
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

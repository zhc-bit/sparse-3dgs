"""26D: identify what a calibrated response basis adds beyond local and image-conditioned regression."""
from .r26_train import *
from .r26_field import smooth as ridge
from .r24_actions import energy
from .r26_source import lock26
def pixel_bank(w,z):
    rgb=(T(w['rgb'])/255.).permute(0,3,1,2)
    scale=lambda x,p:F.avg_pool2d(x,2*p+1,stride=1,padding=p,count_include_pad=False)
    g=xy(H,W);coords=(g/T([W,H])).permute(2,0,1)[None].expand(3,2,-1,-1)
    depth=z[:,None]
    dc=((depth-scale(depth,6))*1000).clamp(-20,20)
    near=((depth-scale(depth,2))*1000).clamp(-20,20)
    ones=torch.ones_like(depth)*10.
    cyc=torch.cat([torch.sin(coords*2*3.14159265*2),torch.cos(coords*2*3.14159265*2)],1)*10.
    I=(rgb-scale(rgb,6))*60.;J=(rgb-scale(rgb,2))*60.
    dx=(rgb-rgb.roll(1,dims=2))*50.
    dy=(rgb-rgb.roll(1,dims=3))*50.
    col=(rgb-.5)*10
    features={'constant':ones,'color':torch.cat([ones,col,I,J,dx,dy],1),
           'depth':torch.cat([ones,dc,near,cyc],1),
           'guide':torch.cat([ones,dc,near,cyc,col,I,J,dx,dy[:,:1]],1)}
    assert features['guide'].shape[1]==20
    return {k:v.permute(0,2,3,1).contiguous() for k,v in features.items()}
def amplitude(v,t,valid):
    out=[]
    for j in range(3):
        out.append(energy(t[j][valid[j]],v[j][valid[j]],24.))
    a=v.clone()
    for j in range(3):
        a[j][valid[j]]=out[j]
        assert (out[j].abs().mean()-t[j][valid[j]].abs().mean()).abs()<.0001
    return a
@torch.no_grad()
def targets(n,out,src):
    precision();torch.set_num_threads(2);d=out26(n,out);t=time.monotonic()
    w,gate,agree,ref=photos26(n);z=T(w['Z']['std']);y=(T(w['Z']['half'])-z)*1000.
    with np.load(verified26(n,src,'effects.npz')) as p:
        X=T(p['X']);valid=T(p['valid'],torch.bool);pred=T(p['pred']);sd=T(p['sd'])
        assert torch.equal(gate,T(p['gate'],torch.bool))
    D=pixel_bank(w,z)
    active=valid&gate
    def field(a):return torch.where(valid,ridge(y,a,active),y)
    f=field(X)
    torch.testing.assert_close(f,torch.where(valid,pred,y),rtol=0.,atol=.0001)
    assert torch.allclose(z+f*.001,T(scene26(n,src)['Z']['projected']),atol=1e-7,rtol=0.)
    moves={k:field(u) for k,u in D.items()}
    moves.update(shifted=field(X.roll((H//2,W//2),dims=(1,2))),
        lowonly=field(X[...,:10]),highonly=field(X[...,10:]),
        matched=amplitude(y,f,valid),toflat=amplitude(f,moves['constant'],valid),
        guideequal=amplitude(moves['guide'],f,valid),
        onanchor=torch.where(gate,f,y),offanchor=torch.where(gate,y,f),
        attenuate=torch.where(valid,f/(1+(sd/5.)**2),y),
        combined=field(torch.cat([D['guide'],X],-1)))
    arrays=dict(std=w['Z']['std'],half=w['Z']['half'])
    diag=[]
    for name,v in dict(projected=f,**moves).items():
        assert torch.isfinite(v).all() and (v.abs().max()<=24.001)
        diag.append(dict(scan=n,arm=name,mm=float(v.abs().mean()),interior=float(v[valid].abs().mean()),
          fit=float((v-y)[active].abs().mean()),gap=float((v-f).abs().mean()),cos=float(F.cosine_similarity(v.flatten(),f.flatten(),dim=0))))
        if name!='projected':arrays[name]=(z+v*.001).cpu().numpy()
    table(d/'motion.csv',diag)
    io.npz_atomic(d/'effects.npz',valid=valid.cpu().numpy(),gate=gate.cpu().numpy())
    seal23(n,d,w,arrays,dict(prior=b26(n,src)[2],old=ref,code=io.sha(Path(__file__)),seconds=time.monotonic()-t),
       ['effects.npz','motion.csv'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);p.add_argument('--fit',action='store_true')
    a=p.parse_args()
    if a.fit:lock26(a.src)
    for n in a.scan:
        if not a.fit:targets(n,a.out,a.src)
        else:
            names=[k for k in scene26(n,a.src)['Z'] if k not in ('std','half')]
            assert set(names)==set("constant color depth guide shifted lowonly highonly matched toflat guideequal onanchor offanchor attenuate combined".split())
            # In crop coverage or on a photo anchor, the states must agree. Else half is retained here, not zero.
            u=scene26(n,a.src)['Z'];v=scene26(n,'26A2')['Z']
            with np.load(verified26(n,a.src,'effects.npz')) as p:shared=p['valid']|p['gate']
            np.testing.assert_array_equal(u['offanchor'][shared],v['transfer'][shared])
            np.testing.assert_array_equal(u['offanchor'][~shared],v['half'][~shared])
            np.testing.assert_array_equal(v['transfer'][~shared],v['std'][~shared])
            print("DISTINCT",n,int((u['offanchor']!=v['transfer']).sum()),int((~shared).sum()),flush=True)
            TASKS.update({k:(k,None) for k in names})
            run(n,a.out,a.src,names)

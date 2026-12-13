"""24C1. Attach a distinct observed or predicted fourth layer to frozen source surfels.
All masks are input estimates. No reference scanner, held-out photo or measured depth.
"""
from .r24_actions import *
KINDS=('real','null','wrong')
MASKS=('all','safe','hidden','reveal')
ADDITIONS=('novel','random_hidden','random_safe','original_color','coupled','smallstep')
BANK=tuple(f'{s}_{m}' for s in KINDS for m in MASKS)+ADDITIONS
def read4(n,v,s,act):
    stage='24A2' if s=='null' else act
    key={'real':'real','wrong':'mismatch','null':'unchanged'}[s]+str(v)
    with np.load(valid24(n,stage,key+'.npz')) as q:
        k,e=calib(n,v);np.testing.assert_allclose(k,q['K'][3],atol=.0003,rtol=1.e-6)
        np.testing.assert_allclose(e[:3],q['E'][3,:3],atol=1.e-6)
        return T(q['z'][3]),T(q['confidence'][3]),T(q['rgb'])/255.,k,e
def projection(w,z0,z3,world):
    assert world[0].shape==(H,W)
    depth4,conf,rgb,k,e=world
    count=torch.zeros_like(depth4,dtype=torch.int32);back=count.clone();front=count.bool();near=count.bool()
    # Maximum of the two input-derived front surfaces over a footprint conservatively bounds the back side.
    maxold=F.max_pool2d(torch.maximum(z0,z3)[None],5,1,2)[0]
    for i in range(len(IDS)):
        uv,z=warp(transform(T(k),T(e),T(w['K'][i]),T(w['E'][i]),H,W),depth4)
        inside=(z>.01)&(uv>=2.).all(-1)&(uv<=T([W-3,H-3])).all(-1)
        gap=z-sampler(z0[i],uv)
        count+=inside.int();front|=inside&(gap<-.005)
        near|=inside&(gap.abs()<=.005)
        back+=(inside&(z>sampler(maxold[i],uv)+.012)).int()
    hidden=back==3;safe=(count>0)&(~front)
    assert not bool((hidden&~safe).any())
    return dict(safe=safe,hidden=hidden,projected=count,front=front,near=near)
def choices(n,v,w,z0,z3,G,act):
    fourth={k:read4(n,v,k,act) for k in KINDS}
    k,e=calib(n,v);r=calibration(k,e,H,W)
    current=render(r,*G)
    empty=(current['alpha']<.5)|(current['depth']<=.01)
    masks={};summary=[]
    for s,t in fourth.items():
        z,conf,rgb,_,_=t
        geo=projection(w,z0,z3,t);c=geo['projected']
        hole=empty|(z<current['depth']-.005);back=geo['hidden']
        flags=dict(all=torch.ones_like(back),safe=geo['safe'],hidden=back,reveal=back&hole)
        for key,b in flags.items():masks[s+'_'+key]=b
        summary.append(dict(scan=n,cam=v,origin=s,all=z.numel(),in0=int((c==0).sum()),partial=int(((c>0)&(c<3)).sum()),
              in3=int((c==3).sum()),front=int(geo['front'].sum()),near=int(geo['near'].sum()),safe=int(flags['safe'].sum()),
              hidden=int(back.sum()),reveal=int(flags['reveal'].sum()),holes=int((back&empty).sum()),median=float(conf.median())))
        assert summary[-1]['in0']+summary[-1]['partial']+summary[-1]['in3']==z.numel()
    z,conf,rgb,_,_=fourth['real'];reveal=masks['real_reveal']
    new=reveal&((z-fourth['null'][0]).abs()>.005)&(conf>=conf.median())
    masks['novel']=new;g=torch.Generator(device='cuda');g.manual_seed(601+n+v)
    for source in ['hidden','safe']:
        ids=torch.where(masks['real_'+source].flatten())[0]
        p=torch.randperm(ids.numel(),generator=g,device='cuda')[:int(new.sum())]
        x=torch.zeros_like(back);x.flatten()[ids[p]]=True
        assert x.sum()==new.sum()
        masks['random_'+source]=x
    for name in ('original_color','coupled','smallstep'):masks[name]=reveal
    assert tuple(masks)==BANK
    return masks,summary,fourth
def combine(n,v,w,base,fourth,masks,state_stage='24B3'):
    g={s:form(x,k,e,rgb)[0] for s,(x,c,rgb,k,e) in fourth.items()}
    assert all(len(q[0])==H*W for q in g.values())
    extra={}
    with np.load(valid24(n,state_stage,f'states{v}.npz')) as f:
        for tag,arm in [('coupled','response'),('smallstep','matched')]:extra[tag]=build(w,T(f[arm]))
    for name in BANK:
        s=name.split('_')[0] if name not in ADDITIONS else 'real'
        a=masks[name].flatten()
        p=tuple(t[a] for t in g[s])
        if name=='original_color':
            with np.load(valid24(n,'24A1',f'query{v}.npz')) as x:
                p=(*p[:3],(T(x['unchanged_rgb']).reshape(-1,3)/255.)[a],p[4])
        orig=extra.get(name,base)
        yield name,fuse([orig,p])
def make(n,src):
    w,z=scene(n);base=build(w,z['unchanged'])
    yield -1,'std',base
    act=b24(n,src)[1]['act']
    for v in TARGETS:
        with np.load(valid24(n,src,f'masks{v}.npz')) as p:
            m={k:T(p[k],torch.bool) for k in p.files}
        f={k:read4(n,v,k,act) for k in KINDS}
        for name,g in combine(n,v,w,base,f,m):
            yield v,name,g
@torch.no_grad()
def run(n,out,act,prior):
    t=time.monotonic();precision();torch.set_num_threads(2)
    w,z=scene(n);z0=z['unchanged'];z3=depth(n,'base')[:3]
    d=outdir(n,out);G=build(w,z0);rgb=T(w['rgb'])/255.
    cameras=[calibration(k,e,H,W) for k,e in zip(w['K'],w['E'])]
    init=[render(r,*G) for r in cameras]
    records=[];traces=[];overview=[];files={}
    def check(v,arm,obj,extra):
        assert len(obj[0])==len(G[0])+extra
        tag='three' if arm=='std' or arm.startswith('null_') else 'extra'
        row=dict(scan=n,cam=v,arm=arm,availability=tag)
        records.append(dict(**row,N=len(obj[0]),added=extra,state=digest(obj)))
        for i,c in enumerate(cameras):
            ref=init[i];obs=render(c,*obj)
            ok=(ref['alpha']>=.5)&(ref['depth']>.01);seen=(obs['alpha']>=.5)&(obs['depth']>.01)
            dz=(obs['depth']-ref['depth'])*1000.
            h20=ok&((dz.abs()>20.)|~seen)
            s=stats(obs,rgb[i],z0[i])
            traces.append(dict(**row,view=int(IDS[i]),added=extra,move20=int(h20.sum()),
                 change5=int((ok&(dz.abs()>5.)).sum()),early5=int((ok&(dz< -5.)).sum()),
                 changed_rgb=float((ref['rgb']-obs['rgb']).abs().mean()),**s))
        return obj
    check(-1,'std',G,0)
    for v in TARGETS:
        m,b,f=choices(n,v,w,z0,z3,G,act)
        overview.extend(b)
        fn=f'masks{v}.npz';io.npz_atomic(d/fn,**{k:y.cpu().numpy() for k,y in m.items()})
        files[fn]=io.sha(d/fn)
        for name,obj in combine(n,v,w,G,f,m):
            check(v,name,obj,int(m[name].sum()))
            if name=='real_reveal':ref_g=obj
            if name=='original_color':assert all(torch.equal(obj[j],ref_g[j]) for j in (0,1,2,4))
        for fn,r in [('states',records),('source',traces),('layers',overview)]:table(d/(fn+'.csv'),r)
        io.put(d/'progress.json',dict(scan=n,cam=v,prior=prior,files=files))
        print('LAYER',n,v,b[0]['hidden'],b[0]['reveal'],int(m['novel'].sum()),round(time.monotonic()-t,2),flush=True)
    for name in ['states.csv','source.csv','layers.csv']:files[name]=io.sha(d/name)
    assert len(records)==1+len(TARGETS)*len(BANK)
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,act=act,arms=list(BANK),shared=['std'],
         action_source=b24(n,'24B3')[2],null=b24(n,'24A2')[2],parents=b24(n,'24A1')[2],
         code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(records),len(traces),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24C1');p.add_argument('--act',default='24B2')
    a=p.parse_args();prior=lock24(a.act)
    for n in a.scan:run(n,a.out,a.act,prior)

"""32B2. Predictions at the omitted source. No evaluation RGB or GT here.
All candidate locations originate in a synthetic panel, possibly with a nonzero baseline.
The saved camera-space indices and factorized interventions can be replayed without labels.
"""
from .r32_loo import *
from .r23_state import precision

PLAN=('copy','raw','resize','fill','reference','ahead','back')
CORE=('copy','raw','resize','fill','reference')
def uvgrid(h,w):
    y,x=torch.meshgrid(torch.arange(h,device='cuda'),torch.arange(w,device='cuda'),indexing='ij')
    return torch.stack([x,y,torch.ones_like(x)],-1).float()
def transfer(k,e,l,f,uv,z):
    k,e,l,f=map(T,(k,e,l,f))
    ray=uv@torch.linalg.inv(k).T
    X=(ray*z[...,None]-e[:3,3])@e[:3,:3]
    cam=X@f[:3,:3].T+f[:3,3]
    p=cam@l.T
    return p[...,:2]/p[...,2:].clamp_min(.0001),cam[...,2]
def sample(image,uv,mode='bilinear'):
    h,w=image.shape[:2]
    im=image[...,None] if image.dim()==2 else image
    x=F.grid_sample(im.permute(2,0,1)[None],(2*(uv.reshape(1,-1,1,2)+.5)/T([w,h])-1),
                    mode=mode,padding_mode='border',align_corners=False)
    return x[0,:,:,0].T.reshape(*uv.shape[:-1],*image.shape[2:])
def map32(w,p,z,alt=None):
    h,b=z.shape;v=uvgrid(h,b)
    source=T(w['z']);alt=source if alt is None else T(alt)
    far=F.max_pool2d(torch.maximum(source,alt)[None],5,1,2)[0]
    cnt=torch.zeros_like(z,dtype=torch.int32);near=cnt.clone();front=cnt.clone();back=cnt.clone()
    residual=torch.full_like(z,float('inf'));color=residual.clone()
    for j,(k,e) in enumerate(zip(w['K'],w['E'])):
        uv,t=transfer(p['K'],p['E'],k,e,v,z)
        ok=(t>.01)&(uv>=2).all(-1)&(uv<=T([b-3,h-3])).all(-1)
        dif=t-sample(source[j],uv);gap=t-sample(far[j],uv)
        cnt+=ok.int();near+=(ok&(abs(dif)<.005)).int()
        front+=(ok&(dif<-.005)).int();back+=(ok&(gap>.012)).int()
        residual=torch.where(ok,torch.minimum(residual,abs(dif)),residual)
        if 'fill' in p:
            cost=abs(sample(T(w['rgb'][j]),uv)-T(p['fill'])).mean(-1)/255.
            color=torch.where(ok,torch.minimum(color,cost),color)
    good=(cnt>0)&(front==0)&torch.isfinite(z)&(z>.01)
    return dict(clear=good,visible=cnt,near=near,back=back,front=front,strict=back==len(w['E']),
                gap=residual,color=color)
def layer(p,z,ix,c=None):
    if len(ix)==0:return None
    h,w=z.shape
    g,ok=form(z,p['K'],p['E'],T(p['fill'])/255. if c is None else T(c))
    assert ok.all() and ix.max()<h*w and ix.min()>=0
    return tuple(v[ix] for v in g)
def merge(G,B):return fuse([G,B]) if B is not None else G
def depth32(o):return torch.where((o['depth']>.01)&(o['alpha']>=.5),o['depth'],0.)
def bundle32(n,s,L):
    p=get(n,s,L);m={k:get(n,s,L+'_'+k) for k in CORE[1:]}
    z={k:T(q['z'][-1]) for k,q in m.items()}
    z['copy']=T(p['copy']);z['ahead']=(z['raw']-.03).clamp_min(.02);z['back']=z['raw']+.03
    return p,m,z
def save32(d,files,name,o,**aux):
    archive(d,files,name,rgb=byte(o['rgb']),z=depth32(o).cpu().numpy(),a=o['alpha'].half().cpu().numpy(),**aux)
def savecase(n,stage,source,v,d,files,events):
    _,meta,h0=receipt(n,source);a=meta['inputs'];ids=tuple(k for k in SOURCES if k!=v)
    w=get(n,a,f'p{v}_std');G=build(w);assert digest(G)==meta['variants'][str(v)]['base']
    alt=get(n,source,f'p{v}_abB')['z']
    rig0=get(n,source,f'p{v}_rig');h,b=w['z'].shape[-2:]
    assert list(w['ids'])==list(ids)
    k,e=rig0['K'][0],rig0['E'][0]
    camera0=calibration(k,e,h,b);base=render(camera0,*G);old=depth32(base)
    save32(d,files,f'p{v}_hold',base,K=k,E=e)
    budget=2*h*b//20
    for i in range(3):
        L=f'p{v}_{i}';p,m,z=bundle32(n,source,L)
        np.testing.assert_allclose(p['E'],rig0['E'][i])
        seed=139+v*3+i
        rng=torch.Generator(device='cuda').manual_seed(seed)
        order=torch.randperm(h*b,generator=rng,device='cuda')
        hole=T(p['before'])<.01
        ok={k:map32(w,p,z[k],alt) for k in PLAN}
        masks={k:ok[k]['clear']&hole for k in PLAN}
        take=lambda mask:order[mask.flatten()[order]][:budget]
        groups={'same':CORE,'shift':('raw','ahead','back'),'free':CORE}
        for policy,methods in groups.items():
            common=take(torch.stack([masks[k] for k in methods]).all(0))
            for a0 in methods:
                ix=take(masks[a0]) if policy=='free' else common
                B=layer(p,z[a0],ix)
                result=render(camera0,*merge(G,B)) if B is not None else base
                new=depth32(result);tag=L+'_'+policy+'_'+a0
                save32(d,files,tag,result,ix=ix.int().cpu().numpy())
                def count(t):return int(t.flatten()[ix].sum())
                events.append(dict(scan=n,target=v,panel=i,policy=policy,method=a0,tag=tag,budget=budget,
                    support=int(masks[a0].sum()),used=len(ix),strict=count(ok[a0]['strict']),allin=count(ok[a0]['visible']==2),
                    hash=hashlib.sha256(ix.cpu().numpy().tobytes()).hexdigest(),
                    filled=int(((new>.01)&(old==0)).sum()),old=int((old>.01).sum()),lost=int(((new==0)&(old>.01)).sum()),
                    moved=int(((old>.01)&(new>.01)&(abs(new-old)>.005)).sum())))
            if policy!='free':assert len(set(t['hash'] for t in events[-len(methods):]))==1
        table(d/'proposals.csv',events)
        print('TRIAL',n,v,i,len(events),[r['used'] for r in events[-5:]],flush=True)
    assert digest(G)==meta['variants'][str(v)]['base']
@torch.no_grad()
def perform(n,stage,source):
    precise();precision();d=out(n,stage);files={};ev=[];t=time.monotonic()
    for v in SOURCES:savecase(n,stage,source,v,d,files,ev)
    assert len(ev)==117 and len(files)==120
    finish(n,stage,d,files,__file__,source=receipt(n,source)[2],source_stage=source,seconds=time.monotonic()-t,
           peak=torch.cuda.max_memory_allocated(),count=len(ev))
    print('DONE',n,len(ev),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=DEV,required=True)
    p.add_argument('--out',required=True);p.add_argument('--source',default='32B1');a=p.parse_args()
    for n in a.scan:perform(n,a.out,a.source)

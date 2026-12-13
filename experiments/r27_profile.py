"""27E2. Compare translated occlusion hypotheses with a calibrated, leave-one-exposure-out color lift.
Uses the same physical proposal and re-rasterizes all depth samples with the full parent.
"""
from .r27_pose import *
import itertools
OFF=np.arange(-40,41,5,dtype=int)
CH=('template','mask','transfer','wrong','hybrid')
def replace(B,col):return (*B[:3],col,B[4])
def prep(G,K,E,X,img):
    cam=calibration(K,E,256,256);ref=render0(cam,G)
    old=ref['rgb'];y=T(img)/255.
    u=roi(K,E,X)
    broad=cv2.dilate(u,np.ones((23,23),'u1'))>0
    outer=cv2.dilate(u,np.ones((51,51),'u1'))>0
    r=T(outer&~broad,torch.bool)&(ref['alpha']>.90)
    # Radiometry outside the disputed tile only. Shared across every displacement.
    if int(r.sum())>=64:
        a=y[r];b=old[r];i=a.mean(0);j=b.mean(0)
        scale=((a-i)*(b-j)).mean(0)/(a.var(0,unbiased=False)+1.e-5)
        y=((y-i)*scale.clamp(.65,1.55)+j).clamp(0,1)
    err=(y-old).abs().mean(-1)
    noise=err[r].median().clamp(.004,.08) if r.any() else T(.015)
    return dict(cam=cam,K=K,E=E,ref=ref,y=y,old=old,noise=noise,err=err)
def backproject(cam,G,B,ref):
    # For fixed geometry and alpha the framebuffer is affine in layer pigment:
    # B0 + W c. W is never instantiated. Both numerator and denominator use the rasterizer adjoint.
    y=ref['y']
    zero=torch.zeros_like(B[3]);one=torch.ones_like(zero)
    with torch.enable_grad():
        c=zero.clone().requires_grad_(True)
        a=render0(cam,fuse([G,replace(B,c)]))
        b=a['rgb'];black=b.detach()
        white=render0(cam,fuse([G,replace(B,one)]))['rgb'].detach()
        w=(white-black).mean(-1).clamp(0,1)
        # conj W times (y-B0), divided by conj W times W1
        num=torch.autograd.grad(b,c,(y-black).detach(),retain_graph=True)[0]
        den=torch.autograd.grad(b,c,w[...,None].expand_as(b).contiguous())[0]
        assert torch.isfinite(num).all() and torch.isfinite(den).all()
    # Never fill unseen pigment from the proposal. No overlap gives no held-out contribution.
    color=(num/den.clamp_min(.002)).clamp(0,1).detach()
    support=(den.mean(1,keepdim=True)>.01).float()
    return dict(black=black,w=w,color=color,support=support,den=den.mean(1),z=a['depth'].detach(),
                M=delta(ref['ref'],a)[0].cpu().numpy())
def appearance(r,G,B,obs,sibling,check=False):
    y=r['y'];old=r['old'];err=r['err'];sigma=r['noise']
    cam=r['cam'];w=obs['w'];black=obs['black']
    # Compute pixel-space gain in a fixed unit (one opaque 64-pixel patch). Suppress tiny alpha.
    def paint(c):return render0(cam,fuse([G,replace(B,c)]))['rgb']
    def gain(pred,weight):
        m=weight>.075
        a=(err-(pred-y).abs().mean(-1)).clamp(-.2,.2)
        return (a*m).sum()/64.
    def lifted(other):
        keep=other['support']
        reveal=(paint(keep.expand_as(B[3]).contiguous())-black).mean(-1).clamp(0.,1.)
        # Use only the common part of the effective opacity. Unconstrained colors cannot vote.
        trusted=(reveal>.7*w)&(reveal>.075)
        right=paint(keep*other['color'])
        estimate=black+(right-black)*(w/reveal.clamp_min(.001))[...,None]
        wrong=paint(keep*other['color'].roll(max(len(keep)//2,1),0))
        shuffled=black+(wrong-black)*(w/reveal.clamp_min(.001))[...,None]
        return gain(estimate,trusted.float()),gain(shuffled,trusted.float()),int(trusted.sum())
    template=paint(B[3]);gt=gain(template,w)
    if check:
        pred=paint(torch.full_like(B[3],.4))
        assert (pred-(black+w[...,None]*.4)).abs().max()<.0001
    # Silhouette-only baseline. The gain vanishes with absent foreground contrast.
    change=(err-2.*sigma).clamp(0.,.15)
    shape=(torch.minimum(w*.075,change)*2.-w*.075).sum()/64.
    cx,wrong,count=lifted(sibling)
    return torch.stack([gt,shape,cx,wrong,.5*(shape+cx)]),count
def score_case(G,B,X,gen,pair,pics):
    if any(e is None for k,e in pair):return None
    ref=[prep(G,k,e,X,img) for (k,e),img in zip(pair,pics)]
    counts=[];curves=[];visibility={}
    for mm in OFF:
        layer=move27(B,gen,float(mm));out=[backproject(r['cam'],G,layer,r) for r in ref]
        vals=[appearance(r,G,layer,out[i],out[1-i],mm==0) for i,r in enumerate(ref)]
        curves.append(torch.stack([r[0] for r in vals]));counts.append([r[1] for r in vals])
        if mm==0:
            maps=[dict(M=x['M'],z=x['z'].cpu().numpy(),E=e,K=k,N=int(x['M'].sum()),score=0.,event=0)
                      for x,(k,e) in zip(out,pair)]
            visibility=hidden_gate(*maps,X,1.)
    curves=torch.stack(curves).cpu().numpy()
    assert np.isfinite(curves).all() and curves.shape==(len(OFF),2,len(CH))
    return curves,np.array(counts),visibility
def decode(result):
    out=[]
    for ix,k in enumerate(CH):
        z=len(OFF)//2
        if result is None:
            out.append(dict(method=k,pose=0,left=99,right=99,joint=99,zero=-1.,delta=-1.,visible=0,
                 points=0,geometry=0,moving=0,px30=0,call=0,paired=0,verified=0,margin=0.,peak=-1.));continue
        c,N,h=result;L,R=c[:,:,ix].T
        m=(L+R)*.5;center=min(float(L[z]),float(R[z]));joint=int(OFF[int(m.argmax())])
        a,b=int(OFF[int(L.argmax())]),int(OFF[int(R.argmax())])
        margin=float(m[z]-m[np.abs(OFF)>=15].max())
        gap=min(float(u[z]-u[np.abs(OFF)>=15].max()) for u in (L,R))
        hit=int(center>.012 and abs(joint)<=5 and margin>.004)
        both=int(hit and abs(a)<=10 and abs(b)<=10 and min(L.max(),R.max())>.012)
        out.append(dict(method=k,pose=1,left=a,right=b,joint=joint,zero=center,delta=gap,visible=h['visible'],
               points=int(N[z].min()),geometry=h['geometry'],moving=h['moving'],px30=h['distinguish'],
               call=hit,paired=both,verified=int(both*h['geometry']),margin=margin,peak=float(m.max())))
    return out
def summarize(rec):
    out=[]
    for key in CH:
        P={r['case']:r for r in rec if r['method']==key}
        assert set(P)==set(CASES)
        for rule in ['call','paired','verified']:
            v={k:int(x[rule]) for k,x in P.items()};pos=sum(v[k] for k in ('add','tone','blur'))
            bad=sum(v[k] for k in ('near','far','empty','emptytone','blink'))
            extended=sum(v[k] for k in ('minus17','plus17','tint','paint'))
            pose=int(all(x['pose'] for x in P.values()))
            # Negative decisions are scored on raw output, even when geometric verification later rejects a location.
            unsafe=sum(P[k]['paired' if rule=='verified' else rule] for k in ('near','far','empty','emptytone','blink','minus17','plus17','tint','paint'))
            good=int(pose and pos==3 and bad==0)
            strict=int(good and v['texture'] and v['novel'] and unsafe==0)
            calibrated=sum(int(P[k]['pose'] and abs(P[k]['joint']-u)<=5 and P[k]['peak']>.012) for k,u in [('near',-30),('far',30),('minus17',-17),('plus17',17)])
            out.append(dict(method=key,rule=rule,**v,positive=pos,negative=bad,extended=extended,unsafe=unsafe,
                 pose=pose,ok=good,strict=strict,calibrated=calibrated,allpos=int(strict and calibrated==4)))
    return out
@torch.no_grad()
def run(n,out,mode,src='25A2'):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out27(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);files={};A=[];S=[]
    checks={}
    if b27(n,'27E1')[1]['files']:
        checks={(int(x['task']),x['case']):x['hash'] for x in rows(verified27(n,'27E1','poses.csv'))}
    for j,B,X,r,(v,a,b) in primary(n,src):
        assert digest(fuse([G,B]))==r['action']
        E0=Q[int(r['cam'])][-1];inputs=stimuli(n,j,B,X,v,a,b,G,E0);data={};rec=[]
        with np.load(verified27(n,'27E1',f'pose{j}.npz')) as p:
            for cond in CASES:
                images=[f['case'][cond] for f in inputs]
                assert hashlib.sha256(np.stack(images).tobytes()).hexdigest()==checks[j,cond]
                pair=[]
                for i,u in enumerate(inputs):
                    E=u['E'] if mode=='fixed' else perturb(u['E'],i) if mode=='rough' else p[cond+str(i)]
                    pair.append((u['K'],E if np.isfinite(E).all() else None))
                result=score_case(G,B,X,E0,pair,images)
                if result is not None:
                    data[cond]=result[0];data[cond+'_count']=result[1]
                for y in decode(result):rec.append(dict(scan=n,task=j,cam=v,a=a,b=b,mode=mode,case=cond,**y))
                if len(rec)%25==0:io.put(d/'progress.json',dict(last=j,case=cond,size=len(rec)))
        name=f'curves{j}.npz'
        io.npz_atomic(d/name,off=OFF,methods=np.array(CH),**data);files[name]=io.sha(d/name)
        A.extend(rec);S.extend([dict(scan=n,task=j,cam=v,a=a,b=b,mode=mode,**q) for q in summarize(rec)])
        table(d/'profiles.csv',A);table(d/'decisions.csv',S);io.put(d/'progress.json',dict(task=j,files=files))
        print('PROFILE',n,j,mode,len(A),len(S),sum(x['strict'] for x in S),round(time.monotonic()-t,1),flush=True)
    if A:
        for key in ('profiles.csv','decisions.csv'):files[key]=io.sha(d/key)
    assert len(A)==len(checks)*len(CH)
    io.put(d/'sealed.json',dict(scan=n,files=files,mode=mode,source=b25(n,src)[2],poses=b27(n,'27E1')[2],
          outputs=len(A),code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(S),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,type=int,choices=NS)
    p.add_argument('--mode',choices=['fixed','estimated','rough'],required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:run(n,a.out,a.mode)

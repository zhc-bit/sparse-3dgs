"""27C1. 25A2's 18 independent layer alternatives; identical frozen photographs and paths.
Read two RGB frames by a flow that must survive a coordinate intervention.
The fixed pose is a ceiling. A second pass estimates the pose using protected real-source features.
"""
from .r25_dense import *
from .r27_match import getnet,out27,b27,induced,inside,mapxy,colorat,SHA
from .r27_edges import line27,reciprocity
from .r23_sweep import xy,transform,warp,sampler
from collections import defaultdict
import hashlib
METHODS=('direct','center','mean','stable','either')
def flowbank(net,pair,images,zs,scale=1):
    h,w=images[0].shape[:2];assert h%8==w%8==0
    g=xy(h*scale,w*scale);inp=[colorat(T(a)/255.,g/scale) for a in images]
    M=[];U=[];V=[]
    for j in (0,1):
        for z in zs[j]:
            m=induced(*[T(a) for a in (*pair[j],*pair[1-j])],z)
            uv=mapxy(m,g/scale)*scale;valid=inside(uv,h*scale,w*scale,0)
            M.append(m);U.append(inp[j]);V.append(torch.where(valid[...,None],colorat(inp[1-j],uv),.5))
    prep=lambda a:(torch.stack(a)*2.-1.).permute(0,3,1,2).contiguous()
    f=net(prep(U),prep(V),num_flow_updates=12)[-1].permute(0,2,3,1)
    assert torch.isfinite(f).all()
    out=[[],[]]
    for i,m in enumerate(M):
        r=(g+f[i])[::scale,::scale].contiguous()/scale
        q=mapxy(m,r)
        out[i//len(zs[0])].append((q,inside(r,h,w)&inside(q,h,w)))
    return out
def flowread(net,pair,img,mid,scale=1):
    # Three interventions change the coordinates of the very same exposure.
    planes=[[0.,z-.030,z,z+.030] for z in mid]
    obs=flowbank(net,pair,img,planes,scale)
    h,w=img[0].shape[:2];g=xy(h,w)
    P=transform(*[T(a) for a in (*pair[0],*pair[1])],h,w)
    def info(a,b):
        q,v=a;z,err,px,ok=line27(P,q)
        fb=reciprocity(a,b,g)
        good=v&ok&(err<=.75)&(fb<=1.)&(px>=.005)
        return q,z,good,px,err,fb
    outputs=[info(a,b) for a,b in zip(*obs)]
    def mean(a):
        q,u=zip(*a[1:]);return torch.stack(q).mean(0),torch.stack(u).all(0)
    avg=info(mean(obs[0]),mean(obs[1]))
    Q,Z,V,S,E,F=map(torch.stack,zip(*outputs))
    votes=V[:,None]&V[None]&((Q[:,None]-Q[None]).norm(dim=-1)<=.8)
    weights=V.float()/(1.+(E/.45)**2+(F/.6)**2)
    score=(votes*weights[None]).sum(1)+.01*weights
    idx=score.argmax(0,keepdim=True)
    pick=lambda u:u.gather(0,idx)[0]
    best=Q.gather(0,idx[...,None].expand(1,h,w,2))[0],*[pick(x) for x in (Z,V,S,E,F)]
    vote=pick(votes.sum(1));raw=outputs[0];central=outputs[2]
    result=dict(direct=raw,center=central,mean=avg,stable=(*best[:2],best[2]&(vote>=2),*best[3:]),either=best)
    return g,P,result
def explain(img,K,E,G,B):
    c=calibration(K,E,256,256)
    p=render0(c,G);q=render0(c,fuse([G,B]))
    mask=delta(p,q)[0].cpu().numpy();old=picture(p);add=picture(q)
    x,score,event,mag,sep=evidence(img,old,add,mask)
    # A candidate may have little or no predicted support under the recovered pose.
    return dict(M=mask,z=q['depth'].cpu().numpy(),E=E,K=K,score=score,event=event,mag=mag,sep=sep,N=int(mask.sum()))
def read_layer(net,vis,G,B,X,obs,imgs,scale):
    # No true frame mask, known case name, or measured label enters this decision.
    pair=[(x['K'],x['E']) for x in obs]
    center=[float(np.median(project(k,e,X)[1])) for k,e in pair]
    assert min(center)>.03
    g,P,r=flowread(net,pair,imgs,center,scale)
    event=all(q['event'] and q['N']>=64 for q in obs)
    support=all(q['score']>.25 and q['N']>=64 for q in obs)
    mask=T(obs[0]['M'],torch.bool);v=T(obs[1]['M']);Z=T(obs[0]['z'])
    true_depth=T(vis[0]['zref']);true1=T(vis[0]['M'],torch.bool);true2=T(vis[1]['M'])
    expected,pz=warp(P,Z)
    rows=[]
    for name,(q,z,ok,sens,e,fb) in r.items():
        ox=(q-g).norm(dim=-1)
        found=ok&mask&(ox>=4.)&(sampler(v,q.contiguous())>.5)
        bad=(z-Z).abs()*1000.
        fit=found&(bad<=5.)&((q-expected).norm(dim=-1)<=1.)
        def values(x):return x[fit].cpu().numpy()
        a=values(g);b=values(q)
        geo=triangulate(pair,a,b,X)
        accept=bool(geo['accept'] and event)
        # Verification after the decision checks actual added identity and true-frame visibility.
        identity=fit&true1&(sampler(true2,q.contiguous())>.5)&((z-true_depth).abs()<=.005)
        test=triangulate(pair,g[identity].cpu().numpy(),q[identity].cpu().numpy(),X)
        rows.append(dict(method=name,pose=1,event=int(event),template=int(support),N=int(found.sum()),N5=int(fit.sum()),
                    verified_points=test['correct'],area=geo['area'],raw=geo['accept'],call=int(accept),paired=int(support and geo['accept']),
                    pass_id=int(test['accept'] and accept),pass_template=int(test['accept'] and support),
                    px30=int((fit&(sens*.030*1000>=1.)).sum()),margin=float(bad[found].median()) if found.any() else -1.,
                    mag1=obs[0]['mag'],mag2=obs[1]['mag'],sep1=obs[0]['sep'],sep2=obs[1]['sep']))
    return rows
def unavailable():
    return [dict(method=k,pose=0,event=0,template=0,N=0,N5=0,verified_points=0,area=0.,raw=0,call=0,paired=0,
            pass_id=0,pass_template=0,px30=0,margin=-1.,mag1=0.,mag2=0.,sep1=0.,sep2=0.) for k in METHODS]
def route(n,j,v,a,b,cache,X,primary,G,B,real,sift,net,scale,fitted):
    U=[cache[a],cache[b]];rows=[];poses=[]
    for name in MODES:
        imgs=[stimulus(p['images'],name,i==0,25*10**6+n*10000+j*100+i) for i,p in enumerate(U)]
        obs=[]
        for i,(o,img) in enumerate(zip(U,imgs)):
            K,E=o['K'],o['E']
            if fitted:
                # Only the conservative exclusion region is tied to the planned camera.
                area=cv2.dilate(roi(K,E,X),np.ones((17,17),np.uint8))
                E,st=outside_pose(img,K,area,real,sift)
                poses.append(dict(scan=n,task=j,cam=v,a=a,b=b,case=name,side=i,**st,reproj=-1. if E is None else
                       float(np.linalg.norm(project(K,E,X)[0]-o['uv'],axis=-1).mean())))
            if E is not None:obs.append(explain(img,K,E,G,B))
        answers=read_layer(net,U,G,B,X,obs,imgs,scale) if len(obs)==2 else unavailable()
        inputs=hashlib.sha256(np.stack(imgs).tobytes()).hexdigest()
        for row in answers:rows.append(dict(scan=n,task=j,cam=v,a=a,b=b,primary=int(primary),case=name,scale=scale,fitted=int(fitted),input_sha=inputs,**row))
    return rows,poses
def decisions(raw):
    groups=defaultdict(dict);out=[]
    fields=['scan','task','cam','a','b','primary','scale','fitted','method']
    for x in raw:groups[tuple(x[k] for k in fields)][x['case']]=x
    for key,p in groups.items():
        assert set(p)==set(MODES)
        for rule,positive in [('call','pass_id'),('paired','pass_template')]:
            vals={k:x[positive if k in MODES[:4] else rule] for k,x in p.items()}
            pose=int(all(x['pose'] for x in p.values()))
            core=sum(vals[k] for k in ('add','tone','blur'));bad=sum(vals[k] for k in MODES[4:])
            out.append(dict(zip(fields,key),rule=rule,pose=pose,**vals,main=core,negative=bad,ok=int(core==3 and bad==0 and pose),
                         pos_unverified=sum(p[k][rule] for k in ('add','tone','blur')),pos_px30=int(p['add']['px30'])))
    return out
@torch.inference_mode()
def run(n,src,out,prior,net,scale,fitted):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1);t=time.monotonic()
    d=out27(n,out);w,z0,G,Q=seed_scene(n);A=[];P=[];S=[];files={}
    views=rows(verified25(n,src,'views.csv'));R=rows(verified25(n,src,'tasks.csv'))
    sift=cv2.SIFT_create(nfeatures=1800,contrastThreshold=.02)
    real=source_features(w,z0,sift) if fitted else None
    for r in R:
        if not int(r['admit']):continue
        j=int(r['task']);cam=int(r['cam']);eligible={}
        with np.load(verified25(n,src,r['source'])) as z:
            B=tuple(T(z[k]) for k in 'XQSCA');X=z['X'].astype(float)
        assert digest(fuse([G,B]))==r['action'];V=alternatives(B,Q[cam][-1])
        for v in TARGETS:
            if v==cam:continue
            C={h:{int(x['step']):int(x['count']) for x in views if int(x['task'])==j and int(x['h'])==h and int(x['cam'])==v and int(x['ok'])} for h in [H,256]}
            if min(map(len,C.values()))<2:continue
            for a,b in combinations(C[256],2):eligible[v,a,b]=min(C[256][a],C[256][b])
        best=max(eligible,key=eligible.get)
        for v in TARGETS:
            keys=[k for k in eligible if k[0]==v]
            if not keys:continue
            cache=frames(n,v,sorted({s for k in keys for s in k[1:]}),G,V,X)
            for t0,entry in cache.items():
                c=calibration(entry['K'],entry['E'],256,256)
                entry['zref']=render0(c,fuse([G,B]))['depth'].cpu().numpy()
            for key in keys:
                vals,poses=route(n,j,*key,cache,X,key==best,G,B,real,sift,net,scale,fitted)
                A.extend(vals);S.extend(decisions(vals));P.extend(poses)
                for name,body in [('audit',A),('decisions',S),('poses',P)]:
                    if body:table(d/(name+'.csv'),body)
                io.put(d/'progress.json',dict(last=j,key=key,prior=prior,records=len(A)))
                print('LAYER',n,j,*key,len(A),sum(q['ok']*q['primary'] for q in S),round(time.monotonic()-t,1),flush=True)
    for k in ['audit.csv','decisions.csv','poses.csv']:
        if (d/k).is_file():files[k]=io.sha(d/k)
    assert len(S)==b25(n,'25A4')[1]['records']//len(MODES)*len(METHODS)*2
    assert sum(x['primary'] for x in S)==sum(int(x['admit']) for x in R)*len(METHODS)*2
    io.put(d/'sealed.json',dict(scan=n,src=src,prior=prior,model=SHA,scale=scale,fitted=fitted,files=files,code=io.sha(Path(__file__)),
             seconds=time.monotonic()-t,records=len(A),decisions=len(S),poses=len(P)))
    print('DONE',n,len(A),len(S),len(P),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25A2');p.add_argument('--out',required=True);p.add_argument('--scale',type=int,choices=[1,2],default=1)
    p.add_argument('--fit',action='store_true');a=p.parse_args()
    prior={k:lock25(k) for k in [a.src,'25A4']}
    net=getnet()
    for n in a.scan:run(n,a.src,a.out,prior,net,a.scale,a.fit)

"""27G1. Pre-exposure ranking under an unknown but physically shared surface color.
The acquisition process reads no test case, held-out photo, evaluation table or video.
"""
from .r27_profile import *
from .r27_match import lock27
PROBES=(-30,-20,0,20,30)
RULES=('primary','area','span','common','parallax','smooth','pattern','joint','protected','budget')
def available(n,src,views,j,cam):
    eligible={}
    for v in TARGETS:
        if v==cam:continue
        C={h:{int(x['step']):int(x['count']) for x in views if int(x['task'])==j and int(x['h'])==h and int(x['cam'])==v and int(x['ok'])} for h in [H,256]}
        if min(map(len,C.values()))<2:continue
        for a,b in combinations(C[256],2):
            eligible[v,a,b]=min(C[256][a],C[256][b])
    assert eligible
    return eligible
def pigments(B):
    x=B[0];a=.51+.14*torch.cos(x[:,2:3]*57.+x[:,:1]*31.)
    b=.43+.39*torch.sin(x[:,[1,0,2]]*183.-x[:,[2,1,0]]*235.+T([[.7,2.3,1.4]]))
    return a.expand_as(B[3]).contiguous(),b.contiguous()
def strength(G,B,source,pair,X,col):
    painted=replace(B,col)
    pics=[picture(render0(calibration(k,e,256,256),fuse([G,painted]))) for k,e in pair]
    ref=[prep(G,k,e,X,img) for (k,e),img in zip(pair,pics)]
    scores=[];geometry={}
    for mm in PROBES:
        layer=move27(B,source,float(mm))
        out=[backproject(r['cam'],G,layer,r) for r in ref]
        scores.append(torch.stack([appearance(r,G,layer,out[i],out[1-i],mm==0)[0][2] for i,r in enumerate(ref)]))
        if mm==0:
            maps=[dict(M=x['M'],z=x['z'].cpu().numpy(),E=e,K=k,N=int(x['M'].sum()),score=0.,event=0)
                        for x,(k,e) in zip(out,pair)]
            geometry=hidden_gate(*maps,X,1.)
    s=torch.stack(scores).cpu().numpy();assert np.isfinite(s).all()
    central=s[2].min();margin=s[2].mean()-s[[0,1,3,4]].mean(1).max()
    return min(float(central),float(margin)),geometry,s
def select(n,j,group):
    out=[]
    for rule in RULES:
        def rank(q):
            if rule in ('protected','budget'):return q['geometry'],q['joint'],q['coverage']
            if rule=='area':return q['coverage'],
            return q[rule],q['coverage']
        z=max(group,key=rank)
        ask=int(rule!='budget' or (z['geometry'] and z['joint']>.004))
        out.append(dict(scan=n,task=j,policy=rule,query=ask,cam=z['cam'],a=z['a'],b=z['b'],idx=z['idx'],choices=len(group)))
    assert out[0]['idx']==out[1]['idx']
    return out
@torch.no_grad()
def run(n,out,src='25A2'):
    precision();cv2.setNumThreads(1);torch.set_num_threads(2)
    d=out27(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);A=[];S=[];curves=[]
    views=rows(verified25(n,src,'views.csv'))
    for j,B,X,r in task_list(n,src):
        assert digest(fuse([G,B]))==r['action']
        cam=int(r['cam']);origin=Q[cam][-1];C=available(n,src,views,j,cam)
        best=max(C,key=C.get);group=[]
        for (v,a,b),size in C.items():
            pair=[lens(n,v,POSES[k],256) for k in [a,b]]
            i=len(A);t0=time.monotonic()
            u,geom,lo=strength(G,B,origin,pair,X,pigments(B)[0])
            h,check,hi=strength(G,B,origin,pair,X,pigments(B)[1])
            assert geom==check and np.isfinite([u,h]).all()
            start,end=[-e[:3,3]@e[:3,:3] for k,e in pair]
            s=dict(scan=n,task=j,cam=v,a=a,b=b,idx=i,primary=int((v,a,b)==best),coverage=size,
                   span=float(np.linalg.norm(end-start)),common=int(geom['shared']),parallax=int(geom['distinguish']),
                   smooth=u,pattern=h,joint=min(u,h),**geom,seconds=time.monotonic()-t0)
            curves.append(np.stack([lo,hi]));A.append(s);group.append(s)
        S.extend(select(n,j,group))
        table(d/'forecasts.csv',A);table(d/'choices.csv',S)
        io.npz_atomic(d/'probes.npz',offset=np.array(PROBES),value=np.stack(curves))
        io.put(d/'progress.json',dict(task=j,options=len(A),decisions=len(S)))
        print('PREDICT',n,j,len(A),len(S),sum(x['geometry'] for x in A),round(time.monotonic()-t,1),flush=True)
    files={}
    if A:
        for name in ['forecasts.csv','choices.csv','probes.npz']:files[name]=io.sha(d/name)
    assert len(S)==sum(x['primary'] for x in A)*len(RULES)
    io.put(d/'sealed.json',dict(scan=n,source=b25(n,src)[2],files=files,records=len(A),choices=len(S),policies=RULES,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(A),len(S),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

"""29A2. Symmetric maximal jointly testable sets for each policy. No observations at target views."""
from .r29_path import *
from .r27_archived import occupied,hull
from .r27_profile import move27
from .r20_close import rows as readrows

def ids(a):return [int(j) for j in a['tasks'].split(',') if j]
def specs(n,stage='29A1'):
    with np.load(verified29(n,stage,'camera.npz')) as q:return q['K'],q['E']
def shots(K,E,i):return [(K,E[i,t]) for t in (10,15)]
def choose(rows,n):
    rng=np.random.default_rng(290000+n)
    random=int(rng.integers(28));select=[]
    scores={'joint':lambda y:(y['actions'],y['area']),'cover':lambda y:(y['coverage'],),
          'visible':lambda y:(y['visible'],),'long':lambda y:(y['baseline'],),'short':lambda y:(-y['length'],),
          'rgb':lambda y:(y['appearance'],),'random':lambda y:(int(y['route']==random),),
          'tight':lambda y:(y['strong'],y['actions'],y['area']),'depth':lambda y:(y['depth'],y['strong'],y['actions'],y['area'])}
    for key,val in scores.items():
        pick=max(rows,key=lambda y:(*val(y),-y['length'],-y['route']))
        select.append(dict(rule=key,**pick))
    return select
def sep29(vis,B,X,gen):
    # Move about the original generating camera, not about a target endpoint.
    dist=[];valid=[];uv=[]
    both=[move27(B,gen,mm)[0].cpu().numpy().astype(float) for mm in (-30.,30.)]
    for r in vis:
        K,E=r['K'],r['E']
        u,z=project(K,E,X);uv.append(u)
        valid.append(occupied(r['M'],r['z'],u,z))
        dist.append(np.minimum.reduce([np.linalg.norm(project(K,E,P)[0]-u,axis=1) for P in both]))
    t=valid[0]&valid[1]&(np.linalg.norm(uv[0]-uv[1],axis=1)>=4.)
    ok=t&(np.minimum(*dist)>=4.)
    area=min(hull(x[ok]) for x in uv)
    return dict(pxA=int((t&(dist[0]>=4.)).sum()),pxB=int((t&(dist[1]>=4.)).sum()),pxBoth=int(ok.sum()),
        area30=area,depth=int(ok.sum()>=3 and area>=4.))
@torch.no_grad()
def solve(n,out,src):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out29(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    sig=digest(G);assert sig==b29(n,src)[1]['parent']
    C=frame_sources(w,G);K,E=specs(n,src)
    prior=readrows(verified29(n,src,'routes.csv'));assert len(prior)==28
    R=readrows(verified29(n,src,'witness.csv')) if tasks else []
    S=[];A=[];P=[];V=[];cache={};options=[];files={}
    def compose(sub):
        if not sub:return G
        return fuse([G]+[tasks[k][0] for k in sub])
    for r in prior:
        i=int(r['route']);pairs=shots(K,E,i)
        views=[(e,calibration(k,e,256,256)) for k,e in pairs]
        eligible=[int(x['task']) for x in R if int(x['route'])==i and int(x['geometry'])]
        assert len(eligible)==int(r['marginal'])
        take=[];tests=0
        for count in range(len(eligible),0,-1):
            for sub in combinations(eligible,count):
                tests+=1;total=compose(sub)
                if sub not in cache:
                    safe,H,h,num=guard29(n,len(cache),G,[tasks[k][0] for k in sub],C)
                    S.extend(H);cache[sub]=(safe,h,num,len(cache))
                safe,h,num,idx=cache[sub]
                assert digest(total)==h
                det=[]
                for j in sub:
                    B,X,rec=tasks[j];less=compose([k for k in sub if k!=j])
                    vis=[vis29(K,e,c,render0(c,less),total) for e,c in views]
                    lo=hidden_gate(*vis,X,1.);hi=hidden_gate(*vis,X,4.)
                    dep=sep29(vis,B,X,Q[int(rec['cam'])][-1])
                    det.append(dict(scan=n,route=i,task=j,guard=idx,first_width=vis[0]['width'],second_width=vis[1]['width'],
                               strong=hi['geometry'],**lo,**dep))
                feasible=safe and all(x['geometry'] for x in det)
                score=sum(np.log1p(x['area']) for x in det)
                options.append(dict(scan=n,route=i,guard=idx,feasible=int(feasible),safe=int(safe),count=count,
                  survived=sum(x['geometry'] for x in det),area=score,tasks=','.join(map(str,sub)),composite=h))
                if feasible:take.append((score,sub,det,h,num))
            if take:break
        score,sub,det,h,num=max(take,key=lambda x:x[0]) if take else (0.,(),[],sig,0)
        assert len(sub)>=int(r['actions'])
        if len(sub)==int(r['actions']) and sub:assert h==r['composite']
        V.extend(det)
        P.append(dict(scan=n,route=i,a=int(r['a']),b=int(r['b']),length=float(r['length']),baseline=float(r['baseline']),
              appearance=int(r['appearance']),visible=int(r['visible']),coverage=int(r['coverage']),marginal=len(eligible),
              old=int(r['actions']),actions=len(sub),strong=sum(x['strong'] for x in det),depth=sum(x['depth'] for x in det),
              tests=tests,area=score,add=num,parent=sig,restore=sig,composite=h,tasks=','.join(map(str,sub))))
        if tests:
            table(d/'routes.csv',P);io.put(d/'progress.json',dict(scan=n,route=i,seconds=time.monotonic()-t))
            print('SEARCH',n,i,tests,len(eligible),len(sub),P[-1]['depth'],round(time.monotonic()-t,2),flush=True)
    sel=choose(P,n);assert digest(G)==sig
    for name,L in [('guard',S),('routes',P),('choices',sel),('witness',V),('subsets',options)]:
        if L:table(d/(name+'.csv'),L);files[name+'.csv']=io.sha(d/(name+'.csv'))
    io.put(d/'sealed.json',dict(scan=n,src=src,input=b29(n,src)[2],files=files,code=io.sha(Path(__file__)),parent=sig,
        tasks=len(tasks),rows=len(V),seconds=time.monotonic()-t))
    print('DONE',n,sel[0]['route'],sel[0]['tasks'],len(V),len(options),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--out',required=True);p.add_argument('--src',default='29A1');a=p.parse_args()
    for n in a.scan:solve(n,a.out,a.src)

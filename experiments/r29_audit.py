"""Post-freeze audit. Distinguish filling an empty ray from locating a surface.
Audit photo acceptances against the rendered joint intervention, not the single-layer proxy.
"""
from .r29_layer import *
from .r29_control import leave_one
from .r29_truth import reference29,read_truth,lock28
from .r21_bound import evaluate

def classify(a,b,y,where):
    live=(b>0)&np.isfinite(b);before=(a>0)&np.isfinite(a)
    x0=np.where(before,np.minimum(np.abs(a-y),200.),200.)
    x1=np.where(live,np.minimum(np.abs(b-y),200.),200.)
    d=x0-x1;add=live&~before;miss=before&~live
    change=live&before&(np.abs(np.where(live,b,0.)-np.where(before,a,0.))>.2)
    rows=[]
    for label,u in where.items():
        ok=u&(y>0)
        for part,f in [('all',ok),('fill',ok&add),('move',ok&change),('lost',ok&miss),
                      ('other',ok&~(add|change|miss))]:
            c=lambda m:int((f&m).sum())
            rows.append(dict(region=label,part=part,denom=int(ok.sum()),num=int(f.sum()),gain=float(d[f].sum()),
                cost=float(x1[f].sum()),old5=c(x0<=5.),within5=c(x1<=5.),exceed20=c(x1>20.),
                rescue=c((x0>20.)&(x1<=20.)),hurt=c((x0<=20.)&(x1>20.)),n20=c(x1<=20.),
                net5=c(x1<=5.)-c(x0<=5.),positive=c(d>0.),negative=c(d<0.),capped=c(x1>=200.)))
    return rows
def geometry(n,d):
    A,R,Y,P,sig=evaluate(n,d)
    Y=Y.cpu().numpy()
    region={k:P[k].cpu().numpy().astype(bool) for k in ['all','weak','hidden','object','other']}
    data=readCSV(verified29(n,'29E2','pair.csv'));L=[]
    assert len(data)==3510
    T0={(x['parent'],x['method'],x['kind']):x for x in data if x['reference']=='parent' and x['part']=='all'}
    with np.load(verified29(n,'29E2','hits.npz')) as f:
        use={k:f[k] for k in f}
    for (p,m,k),x in T0.items():
        s=classify(use[k+'_'+p+'_hold'],use[k+'_'+x['canonical']],Y,region)
        assert abs(s[0]['gain']/len(Y)-float(x['gain']))<1.e-8
        assert s[0]['net5']==int(x['net5'])
        L.extend(dict(scan=n,parent=p,method=m,kind=k,**r) for r in s)
    return L,sig

def positive(n):
    d,q,h=b29(n,'29C3')
    if not q['contexts']:return []
    rows=readCSV(verified29(n,'29C3','rules.csv'))
    depth,anchors,sig=read_truth(n,lock28('28D3'))
    assert b29(n,'29C2')[1]['truth']==sig
    w,z0,G,Q=seed_scene(n)
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    R,V,J=sets(n);records=[]
    for v in TARGETS:
        K,E=lens(n,v,1.,256)
        c=calibration(K,E,256,256)
        y,h,o,b=reference29(n,v,depth[v],anchors)
        for route,task,solo in sorted(set((int(a['route']),int(a['task']),int(a['solo'])) for a in rows if int(a['a'])==v or int(a['b'])==v)):
            less=G if solo else leave_one(G,tasks,R[route],task)
            start=render0(c,less);end=render0(c,fuse([less,tasks[task][0]]))
            mask=delta(start,end)[0].cpu().numpy().astype(bool)
            def mm(a):return torch.where(a['alpha']>=.5,a['depth']*1000.,0.).cpu().numpy()
            s=classify(mm(start),mm(end),y,dict(whole=mask,hidden=mask&h))
            for x in rows:
                if int(x['route'])==route and int(x['task'])==task and int(x['solo'])==solo:
                    records.extend([dict(scan=n,view=v,task=task,route=route,solo=solo,rule=x['method'],strict=x['strict'],
                         chosen=x['photo'],support=x['photo_support'],**r) for r in s])
    assert len(records)==len(rows)*2*2*5
    return records

@torch.no_grad()
def run(n,out,seal):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1);t=time.monotonic();d=out29(n,out)
    L,sig=geometry(n,d);table(d/'events.csv',L)
    print('EVENTS',n,len(L),round(time.monotonic()-t,2),flush=True)
    M=positive(n)
    if M:table(d/'physical.csv',M)
    files={p.name:io.sha(p) for p in d.glob('*') if p.is_file()}
    io.put(d/'sealed.json',dict(scan=n,files=files,code=io.sha(Path(__file__)),inputs=seal,reference=sig,
        entries=len(L),physical=len(M),seconds=time.monotonic()-t))
    print('DONE',n,len(L),len(M),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True);p.add_argument('--out',required=True)
    a=p.parse_args()
    seal={s:lock29(s) for s in ['29E2','29C2','29C3']}
    for n in a.scan:run(n,a.out,seal)

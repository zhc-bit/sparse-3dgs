"""R16B. Fixed physical capacity evaluation, with and without observable anchor filters."""
import csv
from .r15_capacity import *
from .r16_bank import cached,prior_anchors,retention
@torch.no_grad()
def run(n):
    t=time.monotonic();torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    d=folder('R16')/'16B'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    views,_,box,_,origin=inputs(n);C,src=loadcache(n)
    obs,plane,cloud,refs,sig=loadref(n)
    ix=np.unique(np.floor(cloud/.5).astype(np.int64),axis=0,return_index=True)[1]
    S=cloud[ix];ok=np.logical_and(*domain(S,obs,plane));S=S[ok&((S>=box[0]*1000)&(S<=box[1]*1000)).all(1)]
    ok=np.concatenate([strata(T(S[i:i+131072]),refs)['robust'].cpu().numpy() for i in range(0,len(S),131072)])
    S=S[ok]
    print('POINTS',n,len(S),flush=True)
    rows=[];ij=torch.triu_indices(15,15,1,device='cuda')
    tree=cKDTree(cloud)
    old=folder('R15')/'15D'/f'scan{n}';p=io.read(old/'sealed.json')
    assert p['source']==src
    ctrl=list(csv.DictReader(io.verified(old/'capacity.csv',p['files']['capacity.csv']).open()))
    assert len(ctrl)==24
    replay=0;cost=[]

    for c in IDS:
        banks,M,pts,cache=cached(n,c)
        prior=prior_anchors(n,c,pts);banks['original']=C[c]
        assert (M[0]==prior[0]).all()
        retention0={}
        for group,cam in banks.items():
            anchors,kept=retention(cam['Q'],prior if group=='original' else M)
            retention0[group]=anchors,kept
            cost.append(dict(scan=n,camera=c,family=group,anchors=anchors,pairs=len(kept),median=np.median(kept),
              **{'ret'+str(k):int((kept>=max(12,anchors*k/100)).sum()) for k in [25,50,75]}))
        rel=S-C[c]['O'][0].cpu().numpy()*1000.
        depth=(rel@C[c]['E'][0,2,:3].cpu().numpy())
        for off in [-20.,20.]:
            B=S+off*rel/depth[:,None]
            data=np.stack([S,B]);inside=((B>=box[0]*1000)&(B<=box[1]*1000)).all(1)
            X=to(data*.001);m,g,three=hidden(C,X)
            use=inside&(m&g&three).cpu().numpy()
            X=X[:,T(use)]
            z=B[use];strict=np.logical_and(*domain(z,obs,plane))&strata(T(z),refs)['robust'].cpu().numpy()
            strict&=(tree.query(z,workers=2)[0]>10)
            uv=projection(C[c],X,torch.zeros(1,dtype=torch.long,device='cuda'))[0][0,0].round().int().cpu().numpy()
            srcpx=uv[:,1]*256+uv[:,0]
            for group,cam in banks.items():
                raw=[]
                for lo in range(0,X.shape[1],4096):
                    for r in query(cam,X[:,lo:lo+4096],ij):
                        r[:,0]+=lo;raw.append(r)
                rec=np.vstack(raw) if raw else np.empty((0,7),np.int32)
                anchors,kept=retention0[group]
                shared=kept[rec[:,1]]
                for task,legal in [('visible',np.ones(len(z),bool)),('dual',strict)]:
                    for k in [0,1]:
                        ok=legal[rec[:,0]]&(rec[:,2]>=k)
                        prev=None
                        for a0 in [0,25,50,75]:
                            sel=ok if not a0 else ok&(shared>=max(12,anchors*a0/100))
                            if prev is None or not np.array_equal(prev,sel):vals=measure(rec[sel],srcpx,S[use])
                            prev=sel
                            result=dict(scan=n,camera=c,offset=off,group=task,threshold=k,real=len(S),survive=int(legal.sum()),**vals)
                            if group=='original' and not a0:
                                oldrow,=[x for x in ctrl if int(x['camera'])==c and float(x['offset'])==off and x['group']==task and int(x['threshold'])==k]
                                assert all(str(y)==oldrow[u] for u,y in result.items()),(result,oldrow)
                                replay+=1
                            rows.append(dict(family=group,percent=a0,anchors=anchors,**result))
                print('STEP',n,c,off,group,len(z),len(rec),round(time.monotonic()-t,1),flush=True)
                table(d/'capacity.csv',rows)
    assert replay==24 and len(rows)==384
    table(d/'anchors.csv',cost)
    for task in ['visible','dual']:
        for group in banks:
            for gate in [0,50]:
                a=[x for x in rows if x['group']==task and x['threshold']==1 and x['family']==group and x['percent']==gate]
                print('CAP',n,task,group,gate,*[max(x[k] for x in a) for k in ['source','max_target','local_target','half_target','boxes','half_boxes']],flush=True)
    v.write(d/'sealed.json',dict(scan=n,source=src,cache=cache,origin=origin,truth=sig,baseline=io.sha(old/'sealed.json'),replay=replay,
      files={k:io.sha(d/k) for k in ['capacity.csv','anchors.csv']},code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    for n in parser.parse_args().scan:run(n)

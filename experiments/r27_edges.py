"""27A2. Input-only ray triangulation, reciprocal/third-camera transfer and prompt response.
All perturbations of one edge are correlated. Never count them as distinct optical centres.
"""
from .r27_match import *
def line27(P,q):
    D,t=P
    v=D[...,:2]*t[2]-D[...,2:]*t[:2]
    v=F.normalize(v,dim=-1)
    p=(D[...,:2]+t[:2])/(D[...,2:]+t[2]).clamp_min(.01)
    foot=p+v*((q-p)*v).sum(-1,keepdim=True)
    z,_,ss,ok=solve(P,foot)
    return z,(foot-q).norm(dim=-1),ss,ok
def median_ok(X,V,axis=0,fill=0.):
    return torch.nanmedian(torch.where(V,X,float('nan')),axis).values.nan_to_num(nan=fill)
def uvget(Q,uv):return torch.stack([sampler(x,uv.contiguous()) for x in Q.unbind(-1)],-1)
def loadedge(n,src,i,j,s,h):
    with np.load(verified27(n,src,fname(i,j,s,h))) as x:return T(x['q']),T(x['inframe'],torch.bool)
def reciprocity(x,y,g):
    q,ok=x;r,v=y
    e=(uvget(r,q)-g).norm(dim=-1)
    return torch.where(ok&(sampler(v.float(),q.contiguous())>.999),e,999.)
def compressed(obs):
    Q=[];U=[]
    for h in DEPTHS[1:]:
        q,u=obs[h];Q.append(q);U.append(u)
    Q=torch.stack(Q);U=torch.stack(U)
    # Coordinate-wise lower median may form a nonphysical point for two prompts.
    # Recenter on the closest pair only when all three are present and one is remote.
    L=((Q-Q.roll(1,0)).norm(dim=-1)).masked_fill(~(U&U.roll(1,0)),float('inf'))
    k=L.argmin(0)
    pick=(k[None]==torch.arange(3,device='cuda')[:,None,None])
    best=torch.where(pick[...,None],(Q+Q.roll(1,0))*.5,0.).sum(0)
    count=U.sum(0)
    avg=(Q*U[...,None]).sum(0)/count.clamp_min(1)[...,None]
    close=L.amin(0);span=L.masked_fill(~torch.isfinite(L),0.).amax(0)
    keep=(count==3)&(span>torch.maximum(close*3,close+1.))
    fused=torch.where(keep[...,None],best,avg)
    return dict(mean=(avg,count>0),paired=(fused,count>=2),close=close,span=span,count=count)
def stages(n,i,s,K,E,base,bounds=None):
    g=xy(H,W);x=base[i];r=[]
    for j in range(3):
        if j==i:continue
        k=3-i-j
        P=transform(K[i],E[i],K[j],E[j],H,W)
        Q=transform(K[i],E[i],K[k],E[k],H,W)
        obs=x[j];f=compressed(obs)
        span=f['span'];nd=f['count'];close=f['close']
        # Keys 700/900/1100 denote low/central/high slots in the adaptive run.
        lo,hi=(.7,1.1) if bounds is None else (bounds[i,j][0],bounds[i,j][2])
        q0,q2=obs[700][0],obs[1100][0]
        dh=warp(P,torch.full_like(g[...,0],hi))[0]-warp(P,torch.full_like(g[...,0],lo))[0]
        drift=((q2-q0)*dh).sum(-1)/dh.square().sum(-1).clamp_min(.01)
        drift=torch.where(obs[700][1]&obs[1100][1],drift,999.)
        aux={'close':close.clamp_max(999.),'span':span,'nd':nd.to(torch.uint8),'follow':drift}
        for label,h in [('native',0),('h7',700),('h9',900),('h11',1100),('mean','mean'),('pair','paired')]:
            def item(l,m):return base[l][m][h]
            q,u=item(i,j)
            z,e,sens,v=line27(P,q)
            ok=u&v&(sens>=.035)
            fb=reciprocity((q,ok),item(j,i),g)
            pred,pz=warp(Q,z)
            tg,tk=item(i,k);hop,hk=item(j,k)
            agree=(pred-tg).norm(dim=-1)
            loop=(uvget(hop,q)-tg).norm(dim=-1)
            both=ok&tk&inside(pred,H,W)&(pz>.1)&(sampler(hk.float(),q.contiguous())>.999)
            tri=torch.where(both,torch.maximum(agree,loop),999.)
            good=ok&(e<=.75)&(fb<=1.)
            # Thresholds are defined in working pixels independently of the scene.
            stable=good&(nd>=2)&(close<=.8)
            z=torch.where(ok,z,0.)
            aux.update({label+'_'+m:x for m,x in dict(z=z,err=e.clamp_max(999),px=sens.clamp_max(999),ok=ok,fb=fb.clamp_max(999),tri=tri.clamp_max(999)).items()})
            r.append((label,dict(ok=ok,good=good,stable=stable,correct=both&(tri<=1.),e=e,fb=fb,tri=tri,z=z)))
        common=torch.stack([p['ok'] for _,p in r]).all(0)
        rows=[]
        for label,p in r:
            for name,m in [('full',p['ok']),('common',common),('cycle',p['good']),('stable',p['stable'])]:
                def med(a,valid=m):return float(a[valid].median()) if valid.any() else -1.
                a=m&(p['tri']<999.)
                rows.append(dict(scan=n,origin=int(IDS[i]),dest=int(IDS[j]),scale=s,method=label,part=name,total=H*W,N=int(m.sum()),
                       epi=med(p['e']),fb=med(p['fb']),cycle=int((m&p['good']).sum()),overlap=int(a.sum()),third=int((m&p['correct']).sum()),
                       third_med=med(p['tri'],a),span=med(span,m&(nd==3)),close=med(close,m&(nd>=2)),bias=med(drift.abs(),m&(drift<999.)),
                       high_follow=int((m&(drift<999.)&(drift.abs()>.2)).sum())))
        yield j,aux,rows
        r=[]
@torch.inference_mode()
def run(n,out,src):
    torch.set_num_threads(2);d=out27(n,out);st=time.monotonic();w=charts23(n,'full','23A2')
    K=T(w['K']);E=T(w['E']);q=b27(n,src)[1];assert q['charts']==bundle23(n,'23A2')[2] and q['model']==SHA
    files={};allrows=[]
    for s in LEVELS:
        base={i:{} for i in range(3)}
        for i in range(3):
            for j in range(3):
                if i==j:continue
                raw={h:loadedge(n,src,i,j,s,h) for h in DEPTHS}
                tmp=compressed(raw);base[i][j]=dict(raw,mean=tmp['mean'],paired=tmp['paired'])
        for i in range(3):
            for j,a,rows in stages(n,i,s,K,E,base):
                name=f'm{i}{j}_x{s}.npz'
                io.npz_atomic(d/name,**{k:x.cpu().numpy() for k,x in a.items()})
                files[name]=io.sha(d/name);allrows.extend(rows)
                table(d/'audit.csv',allrows)
                io.put(d/'progress.json',dict(scan=n,files=files,src=src))
                print('PAIR',n,s,i,j,'CYCLE',*[p['N'] for p in rows if p['part']=='cycle'],round(time.monotonic()-st,1),flush=True)
    assert len(allrows)==288 and len(files)==12
    files['audit.csv']=io.sha(d/'audit.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,source=b27(n,src)[2],code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(allrows),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',default='27A2');p.add_argument('--src',default='27A1')
    a=p.parse_args();precision()
    for n in a.scan:run(n,a.out,a.src)

"""R34B3. Convert measured depth interventions to actual 2D Gaussian replacements.
A proposal changes the 3D center of the active median disk along the indicated camera ray.
Geometry, support size and all learned appearance channels are otherwise kept fixed.
"""
from .r34_switch import *
from .r33_adapt import axes_digest
from .r33_light import signature
def versions(n):
    return ('34ALight','34APhoto') if n in DEV else ('34TLight','34TPhoto')
def arrange(parent,ids,old,dx,selected=None):
    # Append the substitutes in the same order in the union and each restriction.
    x=parent['parent'];G=x['base'];X=G[0];n=len(X)
    assert len(old)==len(dx) and old.numel()==old.unique().numel()
    keep=torch.ones(n,dtype=torch.bool,device=X.device)
    if selected is not None:
        old=old[selected];dx=dx[selected];keep[old]=False
    take=torch.cat((torch.where(keep)[0],old))
    y=X[take].clone()
    if len(old):y[-len(old):]+=dx
    base=(y,*(q[take] for q in G[1:]))
    surf=dict(kind='two',base=base,a=x['a'][:,take].contiguous(),reference=x['reference'][take])
    item=light(surf,parent['c'][take],parent['b'][take],parent['origin'][take])
    return item,ids[take]
def fingerprint(M):
    return [axes_digest(M['parent']),signature(M)]
def load_visibility(n,tag,k):
    d,q,h=receipt(n,tag)
    if q['type']!='switch':
        from .r34_scene import load_scene
        return load_scene(n,tag,k)
    assert receipt(n,q['parent'])[2]==q['lock'][q['parent']][str(n)]
    w,M,ids=load_light(n,q['parent'],'bothrgb')
    u=get(n,tag,'actions');pre='owner' if k=='owner' else 'pivot'
    N,j=arrange(M,ids,T(u[pre+'_old'],torch.long),T(u[pre+'_dx']),T(u[k],torch.bool))
    assert fingerprint(N)==q['states'][k]['digest']
    return w,N,j
def proposed(n,w,M,ids,src,device,link,kind):
    r=get(n,src,'bank');scores=get(n,src,'ranking')['protected']
    idx=np.flatnonzero(r['allow']);order=np.argsort(-scores,kind='stable')
    pix=idx[order[scores[order]>0]]
    assert len(pix)==receipt(n,src)[1]['k'] and len(pix)>0
    pix=T(pix,torch.long);s=T(scores[order[scores[order]>0]])
    v,h,b=r['A'].shape;m=h*b;centers=torch.div(pix,m,rounding_mode='floor')
    rays=None;spots=None;actual=None;uv=uvgrid(h,b).reshape(-1,3)
    A=T(r['A']).flatten()[pix];B=T(r['B']).flatten()[pix]
    for j,(cam,_) in enumerate(cameras(w)):
        q=centers==j;i=(pix[q]%m).int().contiguous()
        U=(uv[i.long()]@torch.linalg.inv(T(w['K'][j])).T)@T(w['E'][j])[:3,:3]
        if rays is None:
            rays=torch.zeros((len(pix),3),device=pix.device)
            spots=pix.clone();actual=A.clone()
        rays[q]=U
        if kind=='pivot':
            ix,z=hit34(device,cam,query(cam,M),i)
            spots[q]=ix.long();actual[q]=z
    ok=(spots>=0)&(abs(actual-A)<.00001)
    unique=np.unique(arr(spots[ok]),return_index=True)[1]
    a=torch.where(ok)[0][T(np.sort(unique),torch.long)]
    original=spots[a]
    change=(B-A)[:,None]*rays
    assert original.numel()>0 and torch.isfinite(change[a]).all()
    link.append(dict(scan=n,kind=kind,requested=len(pix),physical=len(a),wrong_pivot=int((~ok).sum()),
             duplicates=int(ok.sum())-len(a),linked=int((ids[original]!=centers[a]).sum()),
             mean=float(abs(B[a]-A[a]).mean()*1000.),p90=float(torch.quantile(abs(B[a]-A[a]),.90)*1000.)))
    return original,change[a],pix[a],B[a],s[a]
def controllers(w,M,ids,engine,n,views,off,info):
    original,dx,pix,desired,_=off
    item,j=arrange(M,ids,original,dx);N=len(ids);k=len(original)
    act=torch.zeros(N+k,device=pix.device,dtype=torch.int32)
    num=torch.arange(1,k+1,device=pix.device,dtype=torch.int32)
    act[N:]=num;act[original]=-num
    flag=act.new_zeros(k+1);gain=M['c'].new_full((k+1,),-10.)
    for name,i,cam,initial,base in views:
        stats=certify34(engine,n,cam,query(cam,item),act,base,flag,gain)
        info.append(dict(scale=name,view=i,**stats))
        print('CHECK',n,name,i,stats['active'],stats['multiple'],stats['overflow'],stats['drift'],
              stats['coupled_rays'],stats['cancellation'],flush=True)
    return flag[1:],gain[1:]
def make_views(n,w,M,goal,data,bank):
    _,_,pix,z,_=data
    op=goal.new_zeros(goal.numel());op[pix]=torch.arange(1,len(pix)+1,device=goal.device,dtype=goal.dtype)
    alt=torch.zeros_like(op);alt[pix]=z*1000
    views=[]
    for name in ('std','small','full'):
        for i,(cam,im) in enumerate(bank[name]):
            before=render(cam,*query(cam,M))
            if name=='std':v=info34(before,im,goal[i],op.reshape_as(goal)[i],alt.reshape_as(goal)[i])
            elif name=='small':v=info34(before,im,goal[i,1::3,1::3])
            else:v=info34(before,im)
            views.append((name,i,cam,before,v))
    return views
def store_mask(masks,label,sel):
    assert sel.dtype==torch.bool
    masks[label]=sel.detach().clone()
def cases(n,flag,gain,scores,owner):
    m={};keep=lambda k,a:store_mask(m,k,a)
    keep('owner',torch.ones(len(owner[0]),device=flag.device,dtype=torch.bool))
    keep('pivot',torch.ones_like(flag,dtype=torch.bool))
    keep('single',(flag&8)==0);keep('geometry',(flag&1)==0)
    keep('strict',(flag&4)==0);keep('certified',(flag&2)==0)
    keep('effective',m['certified']&(gain>.25))
    keep('isolated',m['single']&(gain>.25))
    keep('actuate',gain>.25)
    same=int(m['effective'].sum())
    keep('equal',torch.arange(len(flag),device=flag.device)<same)
    rnd=torch.Generator(device=flag.device).manual_seed(34030+n)
    keep('random',torch.randperm(len(flag),generator=rnd,device=flag.device)<same)
    # Counterfactual subsets do not need to be optimized or exported as separate geometry files.
    for j in range(3):
        take=torch.rand(len(flag),device=flag.device,generator=rnd)<.5
        keep('subset'+str(j),m['certified']&take)
    assert (m['certified']<=m['single']).all()
    return m
@torch.no_grad()
def solve34(n,tag,src,lock,cap):
    precise();torch.cuda.reset_peak_memory_stats();t=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        q=receipt(n,tag)[1];assert q['lock']==lock and q['cap']==cap
        for name in q['files']:sealed(n,tag,name)
        return
    for k,h in lock.items():assert receipt(n,k)[2]==h[str(n)]
    d=out(n,tag);files={};tests=check_sets()
    device=Device(d,switch_program,('pivots','touch','certify'))
    parent,photo=versions(n)
    w,M,ids=load_light(n,parent,'bothrgb');bank,hs=capture(n,w)
    g,mask=construct(n,photo,None)[-2]['combined']
    goal=torch.where(mask,g,0.)
    links=[];info=[];rates=[];replay=[];states={}
    data={c:proposed(n,w,M,ids,src,device,links,c) for c in ('owner','pivot')}
    if cap>0:
        z=T(get(n,src,'bank')['A']).flatten()
        for name,(old,dx,pix,target,scores) in list(data.items()):
            step=(.001*cap/abs(target-z[pix]).clamp_min(1.e-6)).clamp_max(1.)
            data[name]=(old,dx*step[:,None],pix,target,scores)
    table(d/'links.csv',links)
    off=data['pivot']
    views=make_views(n,w,M,goal,off,bank)
    flags,gain=controllers(w,M,ids,device,n,views,off,info)
    table(d/'bounds.csv',info)
    masks=cases(n,flags,gain,off[-1],data['owner'])
    pack={k:arr(a) for k,a in masks.items()}
    for name,row in data.items():
        for key,u in zip(('old','dx','pixel','desired','score'),row):pack[name+'_'+key]=arr(u)
    archive(d,files,'actions',**pack,flags=arr(flags),gain=arr(gain))
    for k,chosen in masks.items():
        old,dx,pixel,desired,score=data['owner' if k=='owner' else 'pivot']
        F0,dd=arrange(M,ids,old,dx,chosen)
        assert len(dd)==len(ids) and len(F0['c'])==len(ids)
        endpoint=[]
        for name,i,cam,before,base in views:
            after=render(cam,*query(cam,F0))
            y=violations34(before,after,base)
            if name=='std':endpoint.append(depth32(after))
            replay.append(dict(scan=n,arm=k,scale=name,view=i,**y))
        for_src=torch.stack(endpoint)
        oldz=torch.stack([depth32(x[3]) for x in views if x[0]=='std'])
        read=lambda z:torch.minimum((z.flatten()[pixel]-desired).abs()*1000.,z.new_tensor(5.))
        gross=read(oldz)-read(for_src)
        touched=gross[chosen]
        y=replay[-len(views):]
        count=int(chosen.sum());rejected=int((~chosen).sum())
        rate=dict(scan=n,arm=k,count=count,rejected=rejected,effect=float(touched.sum()),all_effect=float(gross.sum()),
            helped=int((touched>.25).sum()),hurt=int((touched<-.25).sum()),hits=int((for_src>0).sum()),
            **{t0:sum(r[t0] for r in y) for t0 in ('geometry','color','either','exact','z1','z5','lost')})
        rates.append(rate);states[k]=dict(digest=fingerprint(F0),count=count,points=len(dd))
        table(d/'rates.csv',rates);table(d/'replay.csv',replay)
        print('APPLY',n,k,count,rate['geometry'],rate['color'],rate['exact'],rate['helped'],round(time.monotonic()-t,1),flush=True)
    for f in (d/'ptx').glob('*.ptx'):files['ptx/'+f.name]=io.sha(f)
    failures=sum(r['either'] for r in rates if r['arm'] in ('certified','effective') or r['arm'].startswith('subset'))
    failures+=sum(r['geometry'] for r in rates if r['arm']=='geometry')
    failures+=sum(r['exact'] for r in rates if r['arm']=='strict')
    finish(n,tag,d,files,__file__,type='switch',cap=cap,overflow_rejected=int(((flags&32)>0).sum()),parent=parent,lock=lock,photos=hs,states=states,arms=list(masks),
           tests=tests,violations=failures,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rates),failures,round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--src',required=True)
    p.add_argument('--cap',type=float,default=0.)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER
    assert set(a.scan)<=set(ns)
    lock={k:freeze(k,ns) for k in (*versions(ns[0]),a.src)}
    for n in a.scan:solve34(n,a.out,a.src,lock,a.cap)

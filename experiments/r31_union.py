"""31B6. Compose independent proposals before rendering. Audit actual source effects
of the full object, then optionally discourage changes to stable virtual first hits.
"""
from .r31_common import *
from .r30_aperture import arc
from .r29_layer import adjoint
POL=('expected','conflict','raw','coverage','hole')
def rank31(n):
    rows0=read31(n,'31A1','choices.csv')
    return {(k,b):[int(x['view']) for x in sorted(rows0,key=lambda x:int(x['rank'])) if x['region']==b and x['score']==k]
        for k in POL for b in ['all','between','near','far']}
def plans(n):
    R=rank31(n)
    A={};put=lambda tag,views,filter='all',mode='paint',guard=False,match=False:A.update(
        {tag:(tuple(sorted(views)),filter,mode,guard,match)})
    for name in POL:
        v=R[name,'all']
        for m in [1,2,4]:put(name+str(m),v[:m])
        put('match'+name,v[:4],match=True)
    r='expected'
    mix=R[r,'between'][:1]+R[r,'near'][:1]+R[r,'far'][:2]
    put('mixed',mix);put('interior',list(range(4)));put('near',list(range(4,8)))
    for i in range(4):
        order=np.random.default_rng(n+310602+i*1024).permutation(16).tolist();put('random'+str(i),order[:4])
    put('full',list(range(16)))
    for label,v in [('one',R[r,'all'][:1]),('four',R[r,'all'][:4]),('mix',mix),('all',list(range(16)))]:
        put(label+'guard',v,guard=True)
        put(label+'tangent',v,mode='tangent')
        put(label+'joint',v,mode='tangent',guard=True)
        put(label+'wrong',v,mode='away')
        put(label+'inside',v,'inside')
        put(label+'partial',v,'partial')
        put(label+'empty',v,'holes')
        put(label+'raw',v,mode='raw')
    assert len(A)==60
    return A
def panels31(w,G):
    u=[]
    for i,j,h,k,e in arc(w,4):
        c=calibration(k,e,H,W)
        a=render(c,*G['prior']);b=render(c,*G['paintonly'])
        valid=(a['alpha']>.8)&(b['alpha']>.8)&(a['depth']>.01)&(b['depth']>.01)
        stable=valid&((a['depth']-b['depth']).abs()<.005)&((a['depth']-a['expected']).abs()<.005)
        u.append((f'{i}_{j}_{h}',c,a['depth'],stable))
    return u
def harvest31(n,s,G,trees):
    core={}
    for i in range(16):
        a=load31(n,s,i);z=masks31(a);m=z['clear']
        B,ix=build31(a,m,'raw','fill',0,{})
        if B is None:
            core[i]=None;continue
        _,pigment,dist,height=transfer31(B,G,trees)
        origin=-a['E'][:3,3]@a['E'][:3,:3];fac=(1.+.03/a['z_raw'].flatten()[ix])[:,None]
        E=(origin+(B[0]-origin)*fac,B[1],B[2]*fac,B[3],B[4])
        core[i]=dict(paint=B,tangent=tint(B,pigment),raw=tint(B,a['raw'].reshape(-1,3)[ix].float()/255.),away=E,
             all=m.flatten()[ix],inside=z['inside'].flatten()[ix],partial=z['partial'].flatten()[ix],
             holes=a['before'].flatten()[ix]<=0.,index=ix+i*H*W)
    return core
def collect31(views,J,key,mode,count,seed):
    items=[];support=[]
    for i in views:
        u=J[i]
        if u is not None and u[key].any():
            items.append(crop(u[mode],u[key]));support.append(u['index'][u[key]])
    if not items:return None,torch.empty(0,device='cuda',dtype=torch.long)
    B=fuse(items);ix=torch.cat(support)
    if count is not None and len(ix)>count:
        rng=torch.Generator(device='cuda').manual_seed(seed)
        k=torch.randperm(len(ix),generator=rng,device='cuda')[:count].sort().values
        B=crop(B,k);ix=ix[k]
    return B,ix
def guard31(panels,parent,B,info):
    u=torch.zeros(len(B[0]),device='cuda',dtype=torch.bool)
    G=fuse([parent,B]);r=[]
    for panel,c,before,stable in panels:
        a=render0(c,G)
        mask=stable&((a['alpha']<.5)|((a['depth']-before).abs()>.005))
        z=adjoint(c,parent,B,mask) if mask.any() else torch.zeros_like(u)
        u|=z
        r.append(dict(**info,panel=panel,valid=int(stable.sum()),affected=int(mask.sum()),remove=int(z.sum()),union=int(u.sum())))
    return ~u,r
@torch.no_grad()
def mix31(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);w,g,h=parent31(n);p,u,q=b31(n,src)
    assert u['prior']==h and sign[str(n)]==q
    A=plans(n);base=g['prior'];restore=digest(base);sources=frame_sources(w,base)
    P=panels31(w,g);J=harvest31(n,src,base,palette31(base))
    states={};files={};receipts=[];rays=[];seen={};history=[];guard=[];parts=[]
    total=lambda ids:sum(len(J[x]['index']) for x in ids if J[x] is not None)
    matched=min(total(A['match'+k][0]) for k in POL)
    print('POOL',n,matched,total(range(16)),round(time.monotonic()-t,1),flush=True)
    for tag,(v,f,k,verify,eq) in A.items():
        B,ix=collect31(v,J,f,k,matched if eq else None,310001+n)
        meta=dict(scan=n,arm=tag,views=','.join(map(str,v)),shots=len(v),domain=f,style=k,guard=int(verify),matched=int(eq))
        used=len(ix);drop=0
        if verify and used:
            keep,r=guard31(P,base,B,meta);guard.extend(r)
            B=crop(B,keep);ix=ix[keep];drop=used-len(ix)
        G,ix0,H0,ok=protect(base,sources,B if len(ix) else None,meta)
        assert ok or not len(ix0)
        history.extend(H0);actual=ix[ix0];state=digest(G) if len(actual) else restore
        key=seen.setdefault(state,tag)
        if key==tag:
            tail=crop(G,slice(len(base[0]),None));assert len(tail[0])==len(actual)
            archive31(d,tag+'.npz',files,index=actual,**dict(zip('XQSCA',tail)))
        count=int(len(actual));r=dict(**meta,initial=used,virtual_drop=drop,count=count,passed=ok,
               before=sum(x['nbad'] for x in H0[:3]),rejected=sum(x['nbad'] for x in H0[-3:]),
               retries=len(H0)//3-1,state=state,canonical=key)
        states[tag]=r;receipts.append(r)
        for j in v:parts.append(dict(scan=n,arm=tag,view=j,count=int((actual//(H*W)==j).sum())))
        for name,z in [('states',receipts),('views',parts),('protection',history),('virtual',guard)]:
            if z:table(d/(name+'.csv'),z)
        io.put(d/'progress.json',dict(last=tag,files=files,states=states,seconds=time.monotonic()-t))
        print('UNION',n,tag,used,drop,count,ok,round(time.monotonic()-t,1),flush=True)
    # Replace receipt reads with an identity check only after all combinations are fixed.
    single=b31(n,'31B2')[1]
    for k in POL:
        z=states[k+'1'];i=z['views'];assert z['state']==single['states']['clear_'+i]['state'],(k,n,i)
    assert len({z['initial'] for z in states.values() if z['matched']})==1 and digest(base)==restore
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,files=files,source=sign,states=states,unique=len(seen),parent=h,restore=restore,
        matched=matched,source_stage=src,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(states),len(seen),len(history),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B6');p.add_argument('--src',default='31B1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:mix31(n,a.out,a.src,sign)
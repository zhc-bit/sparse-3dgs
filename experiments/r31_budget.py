"""31B8: bounded support allocation and position interventions.
Occlusion contribution to new hits is computed in proxy cameras using the
linear color Jacobian, without using any held-out pose, image or depth.
"""
from .r31_union import *
def cameras31(w,P):
    u=[]
    for i,j,h,k,e in arc(w,3):
        c=calibration(k,e,H,W)
        a=render(c,*P['prior']);b=render(c,*P['paintonly'])
        stable=(a['alpha']>.8)&(b['alpha']>.8)&(a['depth']>.01)&(b['depth']>.01)
        stable&=((a['depth']-b['depth']).abs()<.005)&((a['depth']-a['expected']).abs()<.005)
        u.append((f'{i}_{j}_{h}',c,a['depth'],(a['alpha']<.5)|(a['depth']<=.01),stable))
    return u
def credit31(cams,G,B,meta,rows0):
    # The three output channels use the same blending coefficients. A single
    # reverse pass recovers exposure, displacements and proximity to a hit.
    credit=torch.zeros_like(B[3])
    for panel,c,old,hole,stable in cams:
        with torch.enable_grad():
            x=B[3].detach().clone().requires_grad_(True)
            trial=render0(c,fuse([G,tint(B,x)]))
            current=trial['depth'].detach();alpha=trial['alpha'].detach()
            fill=hole&(alpha>=.5)&(current>.01)
            hurt=stable&((alpha<.5)|((current-old).abs()>.005))
            z=torch.stack([fill,hurt,hole],-1).float()
            v=torch.autograd.grad(trial['rgb'],x,z.contiguous())[0]
        assert v.isfinite().all() and float(v.min())>=-1.e-4
        credit+=v.clamp_min(0.)
        rows0.append(dict(**meta,panel=panel,empty=int(hole.sum()),stable=int(stable.sum()),filled=int(fill.sum()),
                          disturbed=int(hurt.sum()),exposed=float(v[:,0].sum()),penalty=float(v[:,1].sum()),
                          partial=float(v[:,2].sum()),affected=int((v[:,1]>1.e-6).sum())))
    return credit
def simple31(a):
    z=a['before'];src=z>.01
    iy,ix=distance_transform_edt((~src).cpu().numpy(),return_distances=False,return_indices=True)
    assert src.any()
    return z[T(iy,torch.long),T(ix,torch.long)]
def change31(B,orig,z,w):
    ratio=(w/z)[:,None]
    return (orig+(B[0]-orig)*ratio,B[1],B[2]*ratio,B[3],B[4])
def assets31(n,s,w):
    D={};random=torch.Generator(device='cuda').manual_seed(8191+n)
    for i in range(16):
        a=load31(n,s,i);m=masks31(a)
        z=simple31(a);a['z_near']=z
        valid=geom31(w,a,'z_near')['clear']&(a['before']<=.01)
        F0,id0=build31(a,valid,'near','fill',0,{})
        B,ix=build31(a,m['clear'],'raw','fill',0,{})
        near=dict(field=F0,index=id0+i*H*W)
        if B is None:D[i]=dict(base=None,near=near);continue
        depth=a['z_raw'].flatten()[ix]
        origin=-a['E'][:3,3]@a['E'][:3,:3]
        inv=torch.randperm(len(ix),generator=random,device='cuda')
        g=dict(raw=B)
        for k,t in [('ahead',depth-.03),('away',depth+.03),('copy',z.flatten()[ix]),('scramble',depth[inv])]:
            assert (t>.01).all();g[k]=change31(B,origin,depth,t)
        conf=a['c_raw'].flatten()[ix];assert conf.isfinite().all()
        D[i]=dict(base=g,idx=ix+i*H*W,near=near,conf=conf,inside=m['inside'].flatten()[ix],holes=a['before'].flatten()[ix]<=.01)
    return D
def projectbank31(D,v):
    use=[D[i] for i in sorted(v) if D[i]['base'] is not None]
    if not use:return {},{}
    G={k:fuse([r['base'][k] for r in use]) for k in use[0]['base']}
    return G,{k:torch.cat([r[k] for r in use]) for k in ['idx','conf','inside','holes']}
def budget31(n):return 3*H*W//20
def designs31(n):
    A=plans(n)
    order={k:A[k+'4'][0] for k in POL}
    for k in ['interior','mixed','random0','random1','random2','random3']:order[k]=A[k][0]
    order['two']=A['expected2'][0];order['one']=A['expected1'][0]
    return order
def pick31(a,merit,cap,perm):
    if a is None:return perm[:0]
    take=perm if merit is None else perm[torch.argsort(merit[perm],descending=True,stable=True)]
    return take[:cap].sort().values
@torch.no_grad()
def cap31(n,out,src,sign):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);p,u,h=b31(n,src);assert h==sign[str(n)]
    w,P,hg=parent31(n);assert u['prior']==hg
    base=P['prior'];restore=digest(base);sources=frame_sources(w,base)
    cams=cameras31(w,P);D=assets31(n,src,w);cap=budget31(n);assert cap==len(base[0])//20==50803
    seen={};states={};files={};records=[];effect=[];hist=[];common=[];extra=[]
    def add(tag,v,B,ix,total,variant,mode='raw',force=None):
        assert tag not in states and len(ix)<=cap
        meta=dict(scan=n,arm=tag,shots=len(v),views=','.join(map(str,v)),domain='clear',style=mode,policy=variant,cap=cap)
        active,keep,H0,ok=protect(base,sources,B if len(ix) else None,meta)
        assert ok or not len(keep)
        hist.extend(H0);actual=ix[keep]
        if force is not None:
            assert ok and torch.equal(force,actual)
        state=digest(active) if len(actual) else restore;key=seen.setdefault(state,tag)
        if key==tag:
            tail=crop(active,slice(len(base[0]),None));assert len(tail[0])==len(actual)
            archive31(d,tag+'.npz',files,index=actual,**dict(zip('XQSCA',tail)))
        r=dict(**meta,eligible=total,initial=len(ix),count=len(actual),passed=int(ok),before=sum(x['nbad'] for x in H0[:3]),
            rejected=sum(x['nbad'] for x in H0[-3:]),retries=len(H0)//3-1,state=state,canonical=key,
            indices=hashlib.sha256(actual.cpu().numpy().tobytes()).hexdigest())
        records.append(r);states[tag]=r
        return actual
    for group,v in designs31(n).items():
        G,a=projectbank31(D,v);total=len(a['idx']) if a else 0
        gen=torch.Generator(device='cuda').manual_seed(31811+n)
        perm=torch.randperm(total,generator=gen,device='cuda')
        merit={'uniform':None}
        if a:
            credit=credit31(cams,base,G['raw'],dict(scan=n,group=group),effect)
            merit['trade']=credit[:,0]-4*credit[:,1]
            if group in ('expected','coverage','raw','conflict','hole','two'):
                merit['fill']=credit[:,0];merit['confidence']=a['conf']
                merit['loose']=credit[:,2]-4*credit[:,1]
                merit['scramble']=merit['trade'][perm]
                merit['fov']=merit['trade']+a['inside'].float()*(1.+merit['trade'].abs().max())*2.
            archive31(d,'credit_'+group+'.npz',files,credit=credit,index=a['idx'],confidence=a['conf'],inside=a['inside'])
        else:
            merit.update(trade=None)
            if group in ('expected','coverage','raw','conflict','hole','two'):
                merit.update(fill=None,confidence=None,loose=None,scramble=None,fov=None)
        for k,arr in merit.items():
            ids=pick31(a or None,arr,cap,perm)
            G0=crop(G['raw'],ids) if a else None;ix=a['idx'][ids] if a else ids
            actual=add(group+'_'+k,v,G0,ix,total,k)
            if a:
                extra.append(dict(scan=n,arm=group+'_'+k,exposure=float(credit[ids,0].sum()),penalty=float(credit[ids,1].sum()),
                  support=int(a['inside'][ids].sum()),holes=int(a['holes'][ids].sum()),active=int((credit[ids,0]>1.e-6).sum())))
            if group in ('expected','two','coverage') and k in ('trade','uniform'):
                fields={q:crop(g,ids) for q,g in G.items()}
                for family,names in [('sign',['raw','ahead','away']),('proxy',['raw','copy','scramble'])]:
                    pool={m:fields[m] for m in names} if a else {}
                    joint=group+'_'+k+'_'+family
                    if pool:
                        keep,r,ok=common31(base,sources,pool,dict(scan=n,arm=joint));common.extend(r)
                    else:keep=ids
                    for m in names:
                        z=ix[keep]
                        add(joint+'_'+m,v,crop(pool[m],keep) if pool else None,z,len(ids),k,m,z)
        if group in ('expected','two','coverage','hole','raw','conflict','interior'):
            near=[D[i]['near'] for i in v if D[i]['near']['field'] is not None]
            if near:
                B=fuse([r['field'] for r in near]);ix=torch.cat([r['index'] for r in near])
                cr=credit31(cams,base,B,dict(scan=n,group=group+'_near'),effect)
                pm=torch.randperm(len(ix),generator=gen,device='cuda')
                for k,arr in [('uniform',None),('trade',cr[:,0]-4*cr[:,1])]:
                    ids=pick31(True,arr,cap,pm)
                    add(group+'_near_'+k,v,crop(B,ids),ix[ids],len(ix),k,'nearest')
            else:
                for k in ('uniform','trade'):add(group+'_near_'+k,v,None,perm[:0],0,k,'nearest')
        for name,z in [('states',records),('panels',effect),('protection',hist),('common',common),('allocation',extra)]:
            if z:table(d/(name+'.csv'),z)
        io.put(d/'progress.json',dict(scan=n,last=group,states=states,files=files,seconds=time.monotonic()-t))
        print('CAP',n,group,total,len(states),len(seen),round(time.monotonic()-t,2),flush=True)
    assert digest(base)==restore and len(states)==106
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,source=sign,source_stage=src,parent=hg,restore=restore,states=states,unique=len(seen),cap=cap,
        files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(states),len(seen),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31B8');p.add_argument('--src',default='31B1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args();sign=lock31(a.src)
    for n in a.scan:cap31(n,a.out,a.src,sign)
"""32C2. From independent calibrated matches to the metric field of three surface charts.
No GT, fitted evaluation offsets, external images, or historical reconstructions.
"""
from .r32_response import *

def reduce32(w,measure,kind='zero'):
    z=T(w['z']);k=T(w['K']);e=T(w['E']);h,b=z.shape[-2:];edge=[];status=[]
    for i in range(3):
        items=[]
        for j in range(3):
            if j==i:continue
            m=measure[i,j]
            if kind=='direct':
                X=m['direct'];ok=m['direct_ok'];weight=(1.+(m['direct_fb']/.6).square()+(m['direct_epi']/.45).square()).reciprocal()
            elif kind=='plane':
                X=m['plane'];ok=m['plane_ok'];weight=torch.ones_like(X)*.5
            else:
                X=m['zero'] if kind not in ('fix','mean') else m['fix' if kind=='fix' else 'avg']
                ok=m['neutral'] if kind=='zero' else m['support']&m['same']
                weight=m[dict(response='rank',scatter='scatter_score').get(kind,'cycle_score')]
            dz=1000.*(X/z[i]).log()
            ok=ok&(abs(dz)<105.)&(weight>.03)
            items.append((X,dz,weight,ok,j))
        # A single unambiguous match is allowed. Conflicting independent cameras are deferred.
        q,r=items
        both=q[3]&r[3];conflict=both&(abs(q[0]-r[0])>.003)
        W=torch.stack([v[2]*v[3]*(~conflict) for v in items]);tot=W.sum(0)
        center=(W*torch.stack([v[1] for v in items])).sum(0)/tot.clamp_min(1.e-7)
        kept=tot>0
        status.append(dict(single=(kept&~both),paired=both&~conflict,conflict=conflict,
                           keep=kept,delta=center,weight=tot))
        for no,(X,dz,weight,ok,j) in enumerate(items):
            P=geometry32(k,e,i,j,z);projected,actual=warp(P,X)
            # At the triangulated world point, log-depth slopes are transformed, not copied.
            A=P[0][...,2]*X/actual.clamp_min(.01)
            far=sample(z[j],projected)
            on=inside(projected,h,b)&(actual>.1)&(A>.25)&(A<3.)
            dst=1000*(actual.clamp_min(.01)/far).log()
            good=on&(abs(dst)<105.)&(W[no]>0)
            edge.append((i,j,projected,weight*good,dz,dst,A.clamp(.25,3.)))
    fields={name:torch.stack([v[name] for v in status]) for name in status[0]}
    valid=fields['keep'];u=fields['delta'];median=u[valid].median() if valid.sum()>=256 else z.new_zeros(())
    per=torch.stack([v[g].median() if g.sum()>=256 else median for v,g in zip(u,valid)])
    return fields,edge,median,per
def resize32(x,size,area=False):
    if tuple(x.shape[-2:])==tuple(size):return x
    return F.interpolate(x[None],size=size,mode='area' if area else 'bilinear',
                         align_corners=None if area else False)[0]
def coeff32(rgb,depth,step,smooth):
    D=torch.cat([depth[:,None],rgb],1)
    edges=[]
    for ax in [1,2]:
        diff=abs(D-D.roll(1,ax+1));a=diff[:,0];c=diff[:,1:].mean(1)
        w=(1.+(a/(.005*step**.5))**2+(c/.09)**2).reciprocal()
        w=torch.where(a>.014*step**.5,w*.02,w)
        if smooth:w=torch.ones_like(w)
        if ax==1:w[:,0]=0.
        else:w[:,:,0]=0.
        edges.append((ax,w,w.roll(-1,ax)))
    return edges
def tie32(x,links):
    # Diagonal normal-equation terms of (x_j-r_j)-A*(x_i-r_i).
    D=torch.zeros_like(x);N=torch.zeros_like(x)
    for i,j,uv,w,src,dst,A in links:
        val=sample(x[j],uv)
        D[i]+=w*A*A;N[i]+=w*A*(val-dst+A*src)
    return N,D
def diffuse32(w,fields,links,offset,smooth=False,cross=False,swap=False):
    z=T(w['z']);rgb=T(w['rgb']).permute(0,3,1,2)/255.;h,b=z.shape[-2:]
    weight=fields['weight'];obs=fields['delta'];base=offset.reshape(-1,1,1).expand_as(obs)
    if swap:
        # Same support and displacement multiset, assigned to different observations within each view.
        obs=obs.clone()
        for v,m in zip(obs,fields['keep']):v[m]=v[m].roll(int(m.sum())//2)
    x=None
    for step in (16,8,4,2,1):
        res=((h+step-1)//step,(b+step-1)//step)
        g=resize32(weight,res,True)
        center=resize32(base,res,True);signal=resize32(weight*obs,res,True)
        Y=resize32(rgb.reshape(-1,h,b),res,True).reshape(3,3,*res)
        S=resize32(z,res,True)
        adj=coeff32(Y,S,step,smooth)
        x=center.clone() if x is None else resize32(x,res)
        # The coarse prior weakens towards high resolution. Keep the measured depths sharp.
        fidelity=4. if step==1 else 1.5
        prior=.0015*step**.5
        den=fidelity*g+prior+sum(a+b0 for _,a,b0 in adj)
        num=fidelity*signal+prior*center
        for l in range(32):
            total=sum(x.roll(1,ax)*wa+x.roll(-1,ax)*wb for ax,wa,wb in adj)
            if cross and step==1:
                extra,wd=tie32(x,links)
                nxt=(total+num+1.5*extra)/(den+1.5*wd)
            else:nxt=(total+num)/den
            x=(x*.2+nxt*.8).clamp(-105,105)
    return x
def load32(n,src):
    p,r,ref=receipt(n,src);source=r['inputs']
    assert r['initial']=='full_std' and r['source']==receipt(n,source)[2]
    w=get(n,source,r['initial']);pairs={(i,j):paired(n,src,i,j) for i,j in permutations(range(3),2)}
    return w,pairs,source,ref
BASIC=('raw','global','axis','local','offset','smooth','within','cross','permuted')
EXTRA=('direct','plane','neutral','mean','scatter','response','fix')
def estimate32(w,pairs,keys):
    z=T(w['z']);info=[];grids={};masks={}
    for name in ('zero',)+EXTRA:
        if name!='zero' and name not in keys:continue
        f,links,base,per=reduce32(w,pairs,name)
        if name=='zero':
            masks=f
            for k in keys:
                if k in EXTRA:continue
                if k=='raw':x=z*0
                elif k=='global':x=torch.zeros_like(z)+base
                elif k=='axis':x=per[:,None,None].expand_as(z)
                elif k=='local':x=f['delta']
                elif k=='offset':x=torch.where(f['keep'],f['delta'],per[:,None,None])
                else:
                    assert k in ('smooth','within','cross','permuted')
                    x=diffuse32(w,f,links,per,smooth=k=='smooth',cross=k=='cross',swap=k=='permuted')
                grids[k]=z*torch.exp(.001*x)
        else:grids[name]=z*torch.exp(.001*diffuse32(w,f,links,per,cross=True))
        for j in range(3):
            row=dict(support=name,camera=int(SOURCES[j]),**{k:int(f[k][j].sum()) for k in ('keep','paired','single','conflict')},
                scene_scale=float(torch.exp(.001*base)),cam_scale=float(torch.exp(.001*per[j])),
                links=sum(int((a[3]>0).sum()) for a in links if a[0]==j))
            info.append(row)
    return grids,masks,info

def self32(w):
    k,e,z=map(T,(w['K'],w['E'],w['z']));p=geometry32(k,e,0,1,z)
    q,a=warp(p,z[0]);_,b=warp(p,z[0]*torch.exp(T(.001)))
    deriv=p[0][...,2]*z[0]/a.clamp_min(.01)
    valid=(a>.25)&(deriv>.25)&(deriv<3.)
    res=abs(1000*(b[valid]/a[valid]).log()-deriv[valid])
    assert res.median()<.003 and valid.sum()>500
    # Constant log-scale transport has no change where the cross-view target is already satisfied.
    delta=torch.ones_like(z)*2.;one=torch.ones_like(z[0]);t=[(0,1,q,one,delta[0],delta[1],deriv)]
    N,D=tie32(delta,t)
    assert (N-D*delta).abs().max()<.01
    return dict(A_med=float(res.median()),A_max=float(res.max()))
def output32(n,d,w,key,z,files,states,color=None,extra=None):
    im=T(w['rgb'])/255. if color is None else T(color);z=T(z)
    assert z.shape==T(w['z']).shape and z.min()>.01 and torch.isfinite(z).all()
    assert im.shape==w['rgb'].shape and im.min()>=0 and im.max()<=1
    archive(d,files,key,z=arr(z),rgb=arr(im))
    G=build(w,z,im);mesh=r7_mesh.write_mesh(d/(key+'.ply'),grid(w,arr(z)))
    files[key+'.ply']=mesh['sha'];states[key]=dict(digest=digest(G),mesh=mesh,**(extra or {}))
    return G
@torch.no_grad()
def run32(n,src,stage,keys):
    precise();t=time.monotonic();torch.cuda.reset_peak_memory_stats()
    w,pairs,source,ref=load32(n,src);z=T(w['z']);test=self32(w)
    d=out(n,stage);files={};states={};rows=[]
    grids,f,info=estimate32(w,pairs,keys)
    table(d/'edge.csv',[dict(scan=n,**v) for v in info])
    archive(d,files,'anchors',**{k:arr(v) for k,v in f.items()})
    assert set(keys)==set(grids)
    if 'raw' in grids:assert torch.equal(z,grids['raw'])
    print('ANCHORS',n,int(f['keep'].sum()),int(f['paired'].sum()),test,round(time.monotonic()-t,2),flush=True)
    for k in keys:
        u=grids[k];g=output32(n,d,w,k,u,files,states)
        dx=1000*abs(u-z);norm=lambda a:float(dx[a].mean()) if a.any() else 0.
        v=dict(scan=n,arm=k,points=len(g[0]),vertices=states[k]['mesh']['vertices'],faces=states[k]['mesh']['faces'],
            mean=float(dx.mean()),max=float(dx.max()),on=norm(f['keep']),outside=norm(~f['keep']),conflict=norm(f['conflict']))
        rows.append(v);table(d/'fit.csv',rows)
        print('OUTPUT',n,k,round(v['mean'],3),round(v['on'],3),round(v['outside'],3),round(time.monotonic()-t,1),flush=True)
    finish(n,stage,d,files,__file__,inputs=source,source=receipt(n,source)[2],response=src,parent=ref,arms=list(keys),
        states=states,tests=test,seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=SPLIT)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True)
    p.add_argument('--arms',nargs='+',choices=BASIC+EXTRA,default=BASIC+EXTRA);a=p.parse_args()
    for n in a.scan:run32(n,a.src,a.out,a.arms)

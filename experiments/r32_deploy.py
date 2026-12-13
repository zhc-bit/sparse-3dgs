"""32C5. Real three-view rendering and transactional commits of unseen-layer proposals.
Only frozen source and query data enter here. Native DL geometry and the first layer stay immutable.
"""
from .r32_ask import *

def detect(parent,trial):
    a,b=parent,trial;ok=(a['alpha']>=.5)&(a['depth']>.01)
    live=(b['alpha']>=.5)&(b['depth']>.01)
    dz=(a['depth']-b['depth']).abs()*1000.
    dc=(a['rgb']-b['rgb']).abs().amax(-1)*255.
    da=(a['alpha']-b['alpha']).abs()
    fail=(ok!=live)|(ok&live&(dz>.2))|(dc>2.)|(ok&(da>.05))
    return fail,dict(nbad=int(fail.sum()),boundary=int((ok!=live).sum()),m02=int((ok&live&(dz>.2)).sum()),
        m5=int((ok&live&(dz>5.)).sum()),rgb2=int((dc>2.).sum()),alpha05=int((ok&(da>.05)).sum()),
        dmax=float((dz*ok*live).max()),rgbmax=float(dc.max()),alpha_max=float((da*ok).max()))
def adjoint(camera,parent,B,failed):
    with torch.enable_grad():
        pigment=B[3].detach().clone().requires_grad_(True)
        trial=fuse([parent,(*B[:3],pigment,B[4])])
        y=draw(camera,*trial)['rgb']
        val=torch.autograd.grad(y,pigment,failed.float()[...,None].expand_as(y).contiguous())[0]
        assert torch.isfinite(val).all()
        return val.abs().amax(-1)>1.e-9
def safeguard32(cameras,G,layers,meta):
    # Return the common no-change set only for a controlled comparison.
    # Independently deployed variants always run with a SINGLE layer in this list.
    ids=torch.arange(len(layers[0][0]),device='cuda');events=[];okay=False
    for iteration in range(5):
        if not len(ids):break
        remove=torch.zeros_like(ids,dtype=torch.bool);okay=True
        for i,X in enumerate(layers):
            B=take32(X,ids);A=fuse([G,B])
            for cam,view,old in cameras:
                after=draw(cam,*A);bad,row=detect(old,after)
                events.append(dict(**meta,iteration=iteration,treatment=i,view=int(view),left=len(ids),**row))
                if row['nbad']:
                    okay=False
                    if iteration<4:remove|=adjoint(cam,G,B,bad)
        if okay:break
        if not remove.any():break
        ids=ids[~remove]
    if not okay:ids=ids[:0]
    return ids,events

def bank32(n,src):
    q=receipt(n,src)[1];stage=q['plan'];s=receipt(n,stage)[1]
    assert q['parent']==receipt(n,stage)[2] and s['model']==receipt(n,s['policy'])[2]
    assert s['parent']==receipt(n,s['inputs'])[2]
    a,b,w,G=input32(n,s['inputs'],s['arm'])
    h,r=w['z'].shape[-2:];unit=h*r
    camera=get(n,stage,'cameras')
    models=field32(n,s['policy']);D={}
    for i in q['views']:
        key='cam'+str(i);p=get(n,stage,key);net=get(n,src,key)
        idx=T(p['idx'],torch.long);assert len(idx)>0
        U=T(p['pre']);V,ok=query32(w,p,net,idx,U,a['z'])
        scores=compare32(models,U,V,ok,idx,h,r)
        C=layer(p,T(p['copy']),idx);M=layer(p,T(net['z'][-1]),idx)
        assert torch.equal(C[3],M[3])
        cn=T(net['conf'][-1]).flatten()[idx]
        picks=choose32(scores,ok,cn)
        data=dict(id=idx+i*unit,base=T(p['copy']).flatten()[idx],read=T(net['z'][-1]).flatten()[idx],
            predicted=scores['pre_read'],cheap=scores['pre_copy'],readout=scores['post'],allowed=ok,
            rivals=U[:,10],confidence=cn,**picks)
        D[i]=(data,C,M)
    return D,G,a,b,s,q,camera
def proposal32(n,D,views,shape,select):
    h,r=shape;cap=3*h*r//20
    if not views:return None
    I=[i for i in sorted(views) if i in D]
    if not I:return None
    first=D[I[0]][0]
    A={k:torch.cat([D[i][0][k] for i in I]) for k in first}
    C=fuse([D[i][1] for i in I]);M=fuse([D[i][2] for i in I])
    assert len(A['id'].unique())==len(C[0])
    idx=A['id']
    # Block priority is fixed by scene seed. Randomize the final incomplete block only.
    random=torch.Generator(device='cuda').manual_seed(601+n)
    n0=(h+7)//8;n1=(r+7)//8
    cells=((idx//(h*r))*n0+idx//r%h//8)*n1+(idx%r)//8
    priority=torch.rand(16*n0*n1,generator=random,device='cuda')[cells].double()
    frac=((idx//r)%8*8+(idx%r)%8)*1.e-10
    score=priority+frac
    if select!='spatial':
        if select=='cheap':score=A['cheap'].double()+score*1.e-5
        elif select=='expect':score=A['predicted'].double()+score*1.e-5
        else:raise ValueError(select)
    sel=torch.argsort(score,descending=True,stable=True)[:cap]
    return {k:v[sel] for k,v in A.items()},take32(C,sel),take32(M,sel)
def layers32(a,methods):
    if a is None:return None
    x,C,M=a
    return [swap32(C,M,x[k]) for k in methods]
def new_mesh32(d,name,orig,idx,z,cameras,shape):
    h,r=shape;blocks=list(orig);ids=arr(idx);v=arr(z)
    for i in np.unique(ids//(h*r)):
        take=ids//(h*r)==i
        if take.sum()<3:continue
        depth=np.zeros((h,r),'f4');depth.ravel()[ids[take]%(h*r)]=v[take]
        pair=r7_mesh.grid_mesh(dict(K=cameras['K'][i],w2c=cameras['E'][i]),depth)
        if len(pair[1]):blocks.append(pair)
    return r7_mesh.write_mesh(d/(name+'.ply'),blocks)
def loadadd32(n,stage,arm):
    q=receipt(n,stage)[1]
    assert receipt(n,q['inputs'])[2]==q['parent']
    a,b,P=payload(n,q['inputs'],q['start'])
    if arm!='raw':
        x=get(n,stage,arm)
        if len(x['id']):P=fuse([P,tuple(T(x[k]) for k in 'XQSCA')])
    assert digest(P)==q['states'][arm]['digest']
    return a,b,P

# Each policy uses at most four of the preregistered views.
INDEPENDENT=[('cover','copy'),('cover','inference'),('cover','post'),('benefit','copy'),('benefit','inference'),
    ('benefit','post'),('benefit','blocks'),('exposure','post'),('spread','post'),('gross','post'),
    ('valid','copy'),('reverse','post'),('fixed','copy'),('fixed','post'),('interp','post'),('near','post'),('skip','post')]
MATCHED={'benefit':['copy','inference','post','blocks','shuffle','conf'],'cover':['copy','inference','post']}
@torch.no_grad()
def deploy32(n,src,stage):
    precise();t=time.monotonic();d=out(n,stage);f={};rows=[];events=[];states={}
    D,G,a,b,s,q,camera=bank32(n,src);h,r=a['z'].shape[-2:];cap=len(G[0])//20
    orig=grid(a,b['z']);reference=receipt(n,s['inputs'])[1]['states'][s['arm']]
    states['raw']=dict(digest=digest(G),mesh=reference['mesh'])
    assert states['raw']['digest']==reference['digest']
    current=[]
    for v,k,e in zip(SOURCES,a['K'],a['E']):
        cam=calibration(k,e,h,r);current.append((cam,v,draw(cam,*G)))
    def one(route,methods,paired=False,select='spatial'):
        views=s['routes'][route];assert len(views)<=4 and route in q['arms']
        label=('tie_' if paired else (select+'_' if select!='spatial' else ''))+route
        item=proposal32(n,D,views,(h,r),select)
        if item is None:
            size=0;keep=torch.empty(0,dtype=torch.long,device='cuda')
        else:
            layers=layers32(item,methods);info=item[0];size=len(info['id'])
            keep,trace=safeguard32(current,G,layers,dict(scan=n,group=label,method=methods[-1]))
            events.extend(trace)
        assert len(keep)<=size<=cap
        shadow=[]
        for j,method in enumerate(methods):
            name=label+'_'+method
            if size:
                pick=info[method][keep]
                idx=info['id'][keep];z=torch.where(pick,info['read'][keep],info['base'][keep])
                changed=int(pick.sum());candidate=int(info[method].sum())
            else:
                idx=keep;z=keep.float();pick=keep.bool();changed=candidate=0
            if len(keep):
                B=take32(layers[j],keep);signature=digest(fuse([G,B]))
                mesh=new_mesh32(d,name,orig,idx,z,camera,(h,r));f[name+'.ply']=mesh['sha']
                data={k:arr(x) for k,x in zip('XQSCA',B)}
            else:
                signature=states['raw']['digest'];mesh=reference['mesh'];data={}
            archive(d,f,name,id=arr(idx),z=arr(z),switched=arr(pick),**data)
            ids=hashlib.sha256(arr(idx).tobytes()).hexdigest();shadow.append(ids)
            key=dict(scan=n,arm=name,views='-'.join(map(str,views)),paired=int(paired),selection=select,
                request=len(views) if method!='copy' or paired else 0,offered=size,candidate=candidate,
                accepted=len(idx),replaced=changed,cap=cap,ids=ids,added_faces=mesh['faces']-reference['mesh']['faces'])
            states[name]=dict(mesh=mesh,digest=signature,**key)
            rows.append(key)
        assert len(set(shadow))==1
        if events:table(d/'guard.csv',events)
        table(d/'added.csv',rows)
        print('COMMIT',n,label,methods,size,len(keep),len(rows),round(time.monotonic()-t,2),flush=True)
    for route,method in INDEPENDENT:one(route,[method])
    one('cover',['copy'],False,'cheap')
    one('benefit',['post'],False,'expect')
    for route,methods in MATCHED.items():one(route,methods,True)
    finish(n,stage,d,f,__file__,inputs=s['inputs'],parent=s['parent'],start=s['arm'],plans=q['parent'],
        queries=src,reads=receipt(n,src)[2],states=states,arms=list(states),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated())
    for name in states:loadadd32(n,stage,name)
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    for n in a.scan:deploy32(n,a.src,a.out)

"""31C2: optimize the three real source surfaces under controlled occlusion interventions.
The new layer is fixed. Its color is replaced by an indicator for the backward pass.
No synthetic RGB or GT is treated as another observation.
"""
from .r31_train import *
from .r31_budget import parent31,arc,calibration,render,fuse,tint,crop,digest,designs31,load31,normal31,H,W
from .r27_train import robust
TASK_C=('prior','stay','open','block','balance','reversevis','backvis','query','direct','uniformvis')
def readlayer31(n,stage,key):
    d,p,h=b31(n,stage);r=p['states'][key];f=r['canonical']+'.npz'
    with np.load(verified31(n,stage,f)) as a:
        return tuple(T(a[k]) for k in 'XQSCA'),T(a['index'],torch.long),r
def tag31(G,v):return tint(G,torch.full_like(G[3],v))
def displaced31(n,B,idx):
    O=torch.zeros((16,3),device='cuda')
    for i in designs31(n)['expected']:
        with np.load(verified31(n,'31A1',f'view{i}.npz')) as f:E=T(f['E'])
        O[i]=-E[:3,3]@E[:3,:3]
    centers=O[idx//(H*W)]
    assert torch.all(centers.norm(dim=-1)>.01)
    direction=torch.nn.functional.normalize(B[0]-centers,dim=-1)
    return (B[0]+.03*direction,*B[1:])
@torch.no_grad()
def references31(n):
    w,pg,h=parent31(n);G=pg['prior'];views=designs31(n)['expected']
    panels=[]
    for i,j,t,k,e in arc(w,3):
        panels.append((f'a{i}{j}{t}',calibration(k,e,H,W),None))
    for i in views:
        a=load31(n,'31B1',i)
        panels.append((f'q{i}',calibration(a['K'].cpu().numpy(),a['E'].cpu().numpy(),H,W),a['z_raw']))
    rows=[];arm={};layers={}
    for key in ['trade','uniform']:
        B,idx,r=readlayer31(n,'31B8','expected_'+key)
        assert r['state']==digest(fuse([G,B])) and 0<len(idx)<=len(G[0])//20
        marked=tag31(B,1.);P=fuse([tag31(G,0.),marked]);layers[key]=marked
        if key=='trade':layers['back']=displaced31(n,marked,idx)
        refs=[]
        for ident,c,z in panels:
            a=render(c,*G);b=render(c,*P);o=render(c,*pg['paintonly'])
            hole=(a['alpha']<.5)|(a['depth']<=.01)
            V=b['rgb'][...,0]
            assert torch.isfinite(V).all() and V.min()>=0. and V.max()<=1.0001
            trust=(a['alpha']>.8)&(o['alpha']>.8)&((a['depth']-o['depth']).abs()<.005)&((a['depth']-a['expected']).abs()<.005)
            protection=trust&(V>.001)
            created=hole&(b['alpha']>=.5)&(V>.04)
            near=torch.nn.functional.max_pool2d((V>.001).float()[None,None],9,1,4)[0,0]>.5
            old=trust&near
            refs.append((ident,c,V,created,protection,a['expected'],old,z))
            rows.append(dict(scan=n,allocation=key,panel=ident,fill=int(created.sum()),conflict=int(protection.sum()),guard=int(old.sum()),
                 mass=float(V.sum()),visible=float(V[created].sum()),risk=float(V[protection].sum())))
        arm[key]=refs
    return arm,layers,rows
def avg31(v,s):
    return (v*s).sum()/s.sum().clamp_min(1)
def penalty31(m,o,delta,j):
    cost=extra(m,o,delta,j);k=m.test_case
    if k=='prior':m.step_seen+=1;return cost
    i=m.step_seen;m.step_seen+=1
    name,c,V,new,protect,z0,old,z=m.refs[i%len(m.refs)]
    G=tag31(m.bundle(delta,m.rgb,0,False),0.)
    if k in ('stay','direct'):
        x=render(c,*G)
        mask=old if k=='stay' else (old|new)
        target=z0 if k=='stay' else z
        val=avg31(robust((x['expected']-target)*1.e3),mask)*.003
        pos=neg=val.new_zeros(())
    else:
        x=render(c,*fuse([G,m.layer]));v=x['rgb'][...,0]
        if k=='reversevis':
            pos=avg31(v,new);neg=avg31((1.-v),protect)
        else:
            pos=avg31((V-v).relu(),new);neg=avg31(v,protect)
        val=.003*((0. if k=='block' else pos)+(0. if k=='open' else neg))
    if (i+1)%9==0 or i<10:
        m.logvis.append(dict(scan=m.n,arm=k,step=i+1,panel=name,expose=float(pos),risk=float(neg),
                             aux=float(val),base=float(cost),fill=int(new.sum()),protect=int(protect.sum())))
    return cost+val
def runner(n,out,arms):
    precision();torch.set_num_threads(2);torch.manual_seed(601);np.random.seed(601);test27()
    d=out31(n,out);t0=time.monotonic();fields=scene27(n,'27B0')
    rig=r22_fit.views(n);w,gate,agree,old=photos26(n);Z=fields['Z'];D=collect30(n)
    with np.load(verified28(n,'28C7','full.npz')) as a:
        Z['simple']=a['z_init'];np.testing.assert_array_equal(Z['std'],a['z_std'])
    base=T(Z['simple'])
    refs,layers,meta=references31(n);table(d/'panels.csv',meta)
    ctx={'31B8':b31(n,'31B8')[2],'31B1':b31(n,'31B1')[2],'31A1':b31(n,'31A1')[2],
         '27B0':b27(n,'27B0')[2],'23A2':old,'28C7':b28(n,'28C7')[2],'30A2':b30(n,'30A2')[2],
         'code':io.sha(Path(__file__)),'optimizer':io.sha(Path(r23_fit.__file__)),'coupling':io.sha(Path(__file__).with_name('r27_train.py'))}
    zc=dict(std=Z['std'],init=Z['simple']);colors={};files=['panels.csv'];A=[];R=[]
    for k in arms:
        TASKS[k]=('simple',None)
        m=setup_fit(n,k,fields,w,rig,gate,gate);start=m.z.cpu().numpy()
        u0=D['valid'].bool();m.added='render';m.flow=[]
        for j in range(3):
            a=u0[j]&m.anchors[j];wt=D['weight'][j].clamp(.1,1.)[a]
            m.flow.append((a,wt,torch.zeros_like(wt)))
        block='uniform' if k=='uniformvis' else 'trade'
        m.refs=refs[block][6:] if k in ('direct','query') else refs[block][:6]
        m.layer=layers['back' if k=='backvis' else block]
        m.test_case=k;m.logvis=[]
        ck=d/k/'latest.pt';m.step_seen=0
        if ck.exists():
            m.step_seen=int(torch.load(ck,weights_only=True,map_location='cpu')['iteration'])
        with patch.object(r23_fit,'coupling',penalty31):train(m,d,k,180,ctx)
        if m.logvis:table(d/k/'intervention.csv',m.logvis)
        if (d/k/'intervention.csv').exists():files.append(k+'/intervention.csv')
        for j,(a,wt,g) in enumerate(m.flow):
            R.append(dict(scan=n,arm=k,camera=int(IDS[j]),active=int(a.sum()),mask=sha30(a),weights=sha30(wt),nonzero=0,
               queries=len(m.refs) if k!='prior' else 0,passes=m.step_seen,layer=block))
        done=io.read(d/k/'done.json')
        for f,h in done['files'].items():io.verified(d/k/f,h)
        files.append(k+'/done.json')
        with np.load(d/k/'state.npz') as p:
            zc[k]=start+.001*p['delta'];colors[k]=p['rgb']
        move=lambda a,b:float(abs(a-b).mean()*1000.)
        A.append(dict(scan=n,arm=k,active=sum(r['active'] for r in R[-3:]),nonzero=sum(r['nonzero'] for r in R[-3:]),
            moved=0,initial=move(start,Z['simple']),step=move(zc[k],start),
            total=move(zc[k],Z['std']),seconds=done['seconds'],state=done['files']['state.npz']))
        table(d/'arms.csv',A);table(d/'updates.csv',R);io.put(d/'trained.json',{a:io.sha(d/a/'done.json') for a in colors})
        print('FIT',n,k,A[-1]['active'],A[-1]['nonzero'],round(A[-1]['step'],5),round(time.monotonic()-t0,2),flush=True)
        del m
    seal23(n,d,w,zc,dict(priors=ctx,arms=arms,steps=180,code=io.sha(Path(__file__)),seconds=time.monotonic()-t0,
        peak=torch.cuda.max_memory_allocated()),files+['arms.csv','updates.csv','trained.json'],colors)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--out',default='31C2');p.add_argument('--arms',nargs='+',choices=TASK_C,default=list(TASK_C))
    a=p.parse_args()
    for n in a.scan:runner(n,a.out,a.arms)

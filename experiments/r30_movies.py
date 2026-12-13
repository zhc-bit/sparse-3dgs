"""30B0. Freeze camera-indexed, competing full-field image sequences.
Only known photographs, calibrated cameras and archived feasible Gaussian states.
"""
from .r29_control import *
from .r29_pilot import ROUTES,variants
from .r28_readout import picture,move27,replace,alternatives
from .r28_tracks import verified28
from .r30_axis import out30

def family30(E):
    C=E@np.linalg.inv(E[0]);C[0]=np.eye(4)
    t=np.r_[0,np.arange(15,0,-1)]
    v=variants(C)
    return dict(ask=C,opposite=v[1],still=v[2],rotate=v[3],reverse=C[t])
def sequence(K,E,G,ref):
    imgs=[];depth=[];opacity=[]
    for e in E:
        s=render0(calibration(K,e,256,256),G)
        imgs.append(picture(s));opacity.append((s['alpha']>=.5).cpu().numpy())
        depth.append(s['depth'].cpu().numpy())
    a=np.stack(imgs);a[0]=ref.copy()
    assert a.dtype==np.uint8 and a.shape==(16,256,256,3)
    return a,np.stack(depth),np.stack(opacity)
def stats(x):
    a=x.astype(float);p=np.abs(np.diff(a,axis=0))
    return dict(identity=hashlib.sha256(x.tobytes()).hexdigest(),mean=float(a.mean()),sigma=float(a.std()),motion=float(p.mean()),
          flicker=float(np.abs(np.diff(a,n=2,axis=0)).mean()),texture=float(np.abs(np.diff(a,axis=2)).mean()))
def save30(d,f,files,**kv):
    io.npz_atomic(d/f,**kv);files[f]=io.sha(d/f)

@torch.no_grad()
def run(n,out):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out30(n,out);t=time.monotonic();w,z0,G,Q=seed_scene(n);parent=digest(G)
    C=frame_sources(w,G);K,E=specs(n);R,V,J=sets(n)
    assert b29(n,'29A2')[1]['parent']==parent
    tasks={j:(B,X,r) for j,B,X,r in tasks_d(n)}
    with np.load(verified28(n,'28A1','sources.npz')) as a:ref=a['rgb'][1].copy()
    def wp(key):return int(next(x['route'] for x in J if x['rule']==key))
    fixed=ROUTES[n][0] if n in ROUTES else wp('joint')
    groups=dict(pilot=fixed,joint=wp('joint'),cover=wp('cover'),short=wp('short'),depth=wp('depth'))
    files={};records=[];actions=[];safety=[];index=[]
    for i in dict.fromkeys(groups.values()):
        names=[k for k,r in groups.items() if r==i];route=R[i]
        poses=family30(E[i])
        np.testing.assert_allclose(poses['ask']@E[i,0],E[i],atol=1.e-6)
        if n in ROUTES and i==fixed:
            with np.load(verified29(n,'29D0','inputs.npz')) as f:
                np.testing.assert_array_equal(f['reference'],ref)
                np.testing.assert_allclose(f['command'][0],poses['ask'],atol=1.e-6)
        seqs={};identity=identity29(G,tasks,route)
        for mode,cmd in poses.items():
            x,z,o=sequence(K,cmd@E[i,0],G,ref);seqs['v_'+mode]=x
            records.append(dict(scan=n,route=i,case=mode,amount=int((~o).sum()),**stats(x)))
        assert np.array_equal(seqs['v_ask'][1:][::-1],seqs['v_reverse'][1:])
        # Same endpoints and histogram, incorrect order for frames 1...14.
        perm=np.r_[0,np.random.default_rng(n*31+i).permutation(np.arange(1,15)),15]
        v=seqs['v_ask'];seqs['v_permute']=v[perm];seqs['v_loop']=np.repeat(ref[None],16,0)
        color=v.copy();color[1:]=np.clip(.85*v[1:].astype(float)+np.array([28.,6.,14.]),0,255).astype('u1')
        seqs['v_tone']=color
        for label in ['permute','loop','tone']:
            records.append(dict(scan=n,route=i,case=label,amount=-1,**stats(seqs['v_'+label])))
        save30(d,f'route{i}.npz',files,reference=ref,K=K,E=E[i],order=perm,**seqs,**{'C_'+k:v for k,v in poses.items()})
        chosen=ids(route)
        for j in chosen:
            less=leave_one(G,tasks,route,j)
            B,X,attr=tasks[j];gen=Q[int(attr['cam'])][-1]
            base=sequence(K,E[i],less,ref);x0,z0,m0=base
            rgb={'empty':x0};regions={}
            fresh=alternatives(B,gen)['texture']
            for case,el in [('add',B),('texture',fresh)]:
                for shift,key in [(-30,'near'),(0,'add'),(30,'far')]:
                    k=key if case=='add' else 'tex'+key
                    layer=move27(el,gen,shift) if shift else el
                    field=fuse([less,layer])
                    if k=='add':
                        expected=sequence(K,E[i],identity,ref)
                    ok,src,signature,amount=guard29(n,j,G,[tasks[u][0] for u in chosen if u!=j]+[layer],C)
                    for row in src:safety.append(dict(row,route=i,case=k))
                    assert signature==digest(field)
                    if k=='add':assert ok
                    rgb[k],z,m=sequence(K,E[i],field,ref)
                    if k=='add':np.testing.assert_array_equal(rgb[k],expected[0])
                    regions[k]=m&(~m0|(z0-z>.005));regions[k][0]=False
                    actions.append(dict(scan=n,route=i,task=j,case=k,allowed=int(ok),sig=signature,
                        restore=parent,less=digest(less),area=int(regions[k].sum()),num=amount,**stats(rgb[k])))
            # Same last-frame new pixels pasted on every exposed frame. A nonrigid distractor.
            paint=x0.copy();last=regions['add'][-1]
            paint[1:,last]=rgb['add'][-1,last][None]
            rgb['paint']=paint
            blink=rgb['add'].copy();blink[1::2]=x0[1::2]
            rgb['blink']=blink
            region=regions['add']|regions['near']|regions['far']
            region[1:]|=last[None]
            region[0]=False
            assert region.any()
            save30(d,f'task{i}_{j}.npz',files,mask=region,changed=regions['add'],
                **{'v_'+key:imgs for key,imgs in rgb.items()})
            index.append(dict(scan=n,route=i,task=j,focus=int(n in ROUTES and i==fixed and j in ROUTES[n][1]),
                       region=int(region.sum()),nominal=int(regions['add'].sum()),f1=int(regions['add'][10].sum()),
                       f2=int(regions['add'][15].sum()),joint=route['composite']))
            table(d/'actions.csv',actions);table(d/'tasks.csv',index);table(d/'safety.csv',safety)
            print('LAYER',n,i,j,int(region.sum()),round(time.monotonic()-t,1),flush=True)
        table(d/'motion.csv',records)
        io.put(d/'progress.json',dict(scan=n,names=names,route=i,files=files,elapsed=time.monotonic()-t))
        print('ROUTE',n,i,names,chosen,round(time.monotonic()-t,1),flush=True)
    if n in ROUTES:assert sum(x['focus'] for x in index)==2
    assert digest(G)==parent and len(actions)==6*len(index)
    for p in d.glob('*.csv'):files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,files=files,input=b29(n,'29A2')[2],code=io.sha(Path(__file__)),parent=parent,
        routes=groups,reference=hashlib.sha256(ref.tobytes()).hexdigest(),tasks=len(index),seconds=time.monotonic()-t))
    print('DONE',n,len(records),len(index),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    p.add_argument('--out',default='30B0');a=p.parse_args()
    for n in a.scan:run(n,a.out)

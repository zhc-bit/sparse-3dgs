"""31C3. Full source training and occluded-layer actions, under the same one-round budget.
Only accepted camera-space indices are eligible for triangles; reject long edges.
"""
from .r31_bridge import readlayer31
from .r31_budget import *
from .r30_attach import export30
from .r7_mesh import grid_mesh
PARENTS={x:'31C2a' for x in ('prior','balance','uniformvis')}
ACTIONS={'hold':None,
         'uniform':('31B8','expected_uniform'),
         'trade':('31B8','expected_trade'),
         'cover':('31B8','coverage_uniform'),
         'nearest':('31B8','expected_near_uniform'),
         'copy':('31B8','expected_uniform'),
         'tradecopy':('31B8','expected_trade'),
         'resize':('31D3','expected_resize_both'),
         'image1':('31D3','expected_near310601_masked_both'),
         'image7':('31D3','expected_near310607_masked_both')}
METHODS=tuple(ACTIONS)
def cparents(n):
    raw={};bases={};proof={}
    for k,stage in PARENTS.items():
        if stage not in raw:
            d,q,h=b31(n,stage)
            with np.load(verified31(n,stage,'full.npz')) as f:
                w=dict(ids=f['ids'],K=f['K'],E=f['E'],rgb=f['rgb'],Z={u[2:]:f[u] for u in f if u.startswith('z_')})
            raw[stage]=w,d,q;proof[stage]=h
        w,d,q=raw[stage];entry=q['states']['full_'+k]
        G=reconstruct(w,entry,d,{});assert digest(G)==entry['state']
        bases[k]=G
    return raw,bases,proof
def triangles31(X,ix,E):
    # Native 2x2 cells. Never link different charts or bridge removed points.
    faces=[];ids=ix//(H*W);assert len(set(ix.tolist()))==len(ix)
    for i in np.unique(ids):
        selected=np.where(ids==i)[0];at=ix[selected]%(H*W)
        inv=np.full(H*W,-1,np.int32);inv[at]=selected
        z=X@E[i,2,:3]+E[i,2,3]
        a=at[(at%W<W-1)&(at//W<H-1)];b=a+1;c=a+W;d=c+1
        a,b,c,d=[inv[k] for k in [a,b,c,d]]
        dist=lambda x,y:np.where((x>=0)&(y>=0),abs(z[x]-z[y]),np.inf)
        ok=dist(a,d)<=dist(b,c)
        f=np.concatenate([np.stack(t,1) for t in ((a[ok],c[ok],d[ok]),(a[ok],d[ok],b[ok]),
                    (a[~ok],c[~ok],b[~ok]),(b[~ok],c[~ok],d[~ok]))],0)
        f=f[(f>=0).all(1)]
        edge=np.linalg.norm(X[f]-X[f[:,[1,2,0]]],axis=-1)
        faces.append(f[(np.ptp(z[f],axis=1)<=.006*512/H)&(edge<=.008).all(1)])
    return np.concatenate(faces,0) if faces else np.empty((0,3),np.int32)
def recollect31(n,method,D,C,E):
    if method=='hold':return None,torch.empty(0,dtype=torch.long,device='cuda'),0
    stage,key=ACTIONS[method];B,index,rec=readlayer31(n,stage,key)
    count=len(index)
    assert count<=budget31(n)
    if not count:return None,index,0
    if method in ('copy','tradecopy'):
        layer=[];source=[]
        for i in sorted(D):
            choose=index//(H*W)==i
            if not choose.any():continue
            ix=index[choose]%(H*W);a=D[i]
            ok=C[i][1].flatten()[ix];ix=ix[ok]
            if not len(ix):continue
            origin=-a['E'][:3,3]@a['E'][:3,:3]
            v=crop(crop(B,choose),ok)
            layer.append(change31(v,origin,a['z_raw'].flatten()[ix],C[i][0].flatten()[ix]))
            source.append(ix+i*H*W)
        if not layer:return None,index[:0],count
        B=fuse(layer);index=torch.cat(source)
    return B,index,count
@torch.no_grad()
def build(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out31(n,out);raw,bases,proof=cparents(n)
    for k in ('31B1','31B8','31D3','31A1'):proof[k]=b31(n,k)[2]
    assert b31(n,'31B8')[1]['parent']==b31(n,'31D3')[1]['parent']
    with np.load(verified31(n,'31A1','poses.npz')) as f:E=f['E']
    X0,_=input31(n);D={i:load31(n,'31B1',i) for i in designs31(n)['expected']}
    C={}
    for i,a in D.items():
        near=simple31(a)
        x=geom31(X0,dict(a,z_copy=near),'z_copy')['clear']
        C[i]=(near,x)
    bank={m:recollect31(n,m,D,C,E) for m in METHODS}
    states={};files={};records=[];hist=[];seen={};events=[]
    for parent,stage in PARENTS.items():
        G=bases[parent];w=raw[stage][0];restore=digest(G)
        blocks=[grid_mesh(dict(K=k,w2c=e),z) for k,e,z in zip(w['K'],w['E'],w['Z'][parent])]
        sources=frame_sources(w,G)
        for method in METHODS:
            B,index,total=bank[method];tag=parent+'_'+method
            spec=dict(scan=n,parent=parent,method=method,arm=tag)
            active,keep,history,ok=protect(G,sources,B,spec);hist.extend(history)
            assert ok or not len(keep)
            ix=index[keep];state=digest(active);canonical=seen.setdefault((parent,state),tag)
            tail=crop(active,slice(len(G[0]),None));assert len(tail[0])==len(ix)
            X=tail[0].cpu().numpy();f=triangles31(X,ix.cpu().numpy(),E)
            if canonical==tag:
                archive31(d,tag+'.npz',files,index=ix,tri=f,**dict(zip('XQSCA',tail)))
                mesh=export30(d,tag,blocks,X,f);files[tag+'.ply']=mesh['sha']
            else:
                mesh=states[canonical]['mesh'];assert states[canonical]['faces']==len(f)
            rec=dict(**spec,canonical=canonical,mesh=mesh,state=state,restore=restore,eligible=total,initial=len(index),
                  count=len(ix),faces=len(f),tri_used=len(np.unique(f)),before=sum(x['nbad'] for x in history[:3]),
                  rejected=sum(x['nbad'] for x in history[-3:]),passed=int(ok))
            states[tag]=rec;records.append({a:b for a,b in rec.items() if a!='mesh'})
            for j,(v,c,y) in enumerate(sources):
                o=render0(c,active);mask,m=detect(y,o)
                assert not m['nbad']
                im=T(w['rgb'][j])/255.
                events.append(dict(**spec,view=int(v),psnr=float(-10*torch.log10(((o['rgb'].clamp(0.,1.)-im)**2).mean())),**m))
            table(d/'states.csv',records);table(d/'protection.csv',hist);table(d/'origin.csv',events)
            io.put(d/'progress.json',dict(last=tag,files=files,states=states,seconds=time.monotonic()-t))
            print('STATE',n,tag,total,len(index),len(ix),len(f),int(ok),round(time.monotonic()-t,1),flush=True)
        assert digest(G)==restore
    files.update({f.name:io.sha(f) for f in d.glob('*.csv')})
    io.put(d/'sealed.json',dict(scan=n,states=states,files=files,proof=proof,code=io.sha(Path(__file__)),
          unique=len(seen),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(records),len(seen),round(time.monotonic()-t,2),flush=True)
def freeze(src):
    r=folder('R31');dest=r/('6F'+src)/'frozen.json';assert not dest.exists()
    locks=lock31(src);bank={}
    for n in NS:
        d,q,h=b31(n,src);assert h==locks[str(n)]
        bank[f'scan{n}']={k:v['mesh'] for k,v in q['states'].items()}
        assert len(q['states'])==len(PARENTS)*len(METHODS)
        for p in q['states'].values():
            assert p['passed'] or p['count']==0
            assert p['state']==q['states'][p['canonical']]['state']
    io.put(dest,bank)
    print('FROZEN',src,io.sha(dest),len(bank),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='31C3')
    p.add_argument('--scan',type=int,nargs='+',choices=NS);p.add_argument('--seal',action='store_true');a=p.parse_args()
    if a.seal:freeze(a.out)
    else:
        for n in a.scan:build(n,a.out)
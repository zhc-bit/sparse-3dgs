"""22D2 post-freeze evaluation on entirely different cameras."""
from .r22_acquire import *
from .r22_evaluate import external,score_render,post,grid_mesh,write_mesh
MESH={'std','first','second','full','conditional_5','conditional_20','rnd601_5','rnd607_5','negative'}
@torch.no_grad()
def run(n,out,src,sigs):
    st=time.monotonic();assert out.isalnum()
    d=folder('R22')/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    a=folder('R22')/src/f'scan{n}';reg=io.read(io.verified(a/'sealed.json',sigs[str(n)]))
    assert reg['prior']==preflight(reg['src'],'r22_propose.py')
    R,A,Y,P,meta,sides,keep=external(n,d)
    rr=[];rp=[];files={}
    for v in IDS:
        K,E,rgb,Z,srcs=pair(n,v);f=f'p{v}.npz';data={}
        with np.load(io.verified(a/f,reg['files'][f])) as b:
            names=b['names'].tolist();actions=T(b['actions'],torch.bool)
        assert MESH<=set(names) and len(actions)==len(names)
        for name,flag in zip(names,actions):
            key=f'p{v}_'+name
            z,G=surface(K,E,rgb,Z,flag)
            assert digest(G)==reg['states'][str(v)][name],name
            rows,z1,z2=score_render(n,key,G,sides,keep,d)
            files[key+'.npz']=io.sha(d/(key+'.npz'))
            for r in rows:r.update(arm=name,fold=v)
            rr.extend(rows);data['median',name]=z1;data['expected',name]=z2
            if name in MESH:
                rec=write_mesh(d/(key+'.ply'),[grid_mesh(dict(K=k,w2c=e),zz) for k,e,zz in zip(K,E,z.cpu().numpy())])
                files[key+'.ply']=rec['sha']
                mesh,S=io.mesh_scene(io.verified(scoped(rec['path']),rec['sha']),2)
                y=io.cast(S,R,2)[0].astype(float)*1000.;del mesh,S
                data['mesh',name]=T(np.where(np.isfinite(y)&(y>0),y,np.inf),torch.float64)
            del G
            table(d/'rgb.csv',rr)
            print('READ',n,v,name,round(float((Y-z1).abs().clamp_max(200).mean()),6),round(time.monotonic()-st,2),flush=True)
        refs={k:data[k,'std'] for k in ('median','expected','mesh')}
        rows=post(n,data,Y,P,refs)
        for r in rows:r.update(fold=v)
        rp.extend(rows);table(d/'pair.csv',rp)
        f=f'hits{v}.npz';io.npz_atomic(d/f,**{k+'_'+t:z.cpu().numpy() for (k,t),z in data.items()})
        files[f]=io.sha(d/f);io.put(d/'progress.json',files)
        print('FOLD',n,v,len(rr),len(rp),round(time.monotonic()-st,2),flush=True)
    for f in ['pair.csv','rgb.csv','knn-cost.json']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,reference=meta,source=sigs,
           code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(rr),len(rp),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22D2Eval');a.add_argument('--src',default='22D2');b=a.parse_args()
    sigs=preflight(b.src,'r22_acquire.py');print('FROZEN',sigs,flush=True)
    for n in b.scan:run(n,b.out,b.src,sigs)

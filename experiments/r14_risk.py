"""14E. Re-rank unused candidates by multi-resolution diffuse footprint risk before exact replay."""
from .r14_audit import *
import torch.nn.functional as F
def bank(s):
    out=[]
    for c,side,cam,old in s.frames:
        G=None
        if side==256:
            parent=s.G.parent[c]
            depth=to(parent['z']).nan_to_num(nan=10.)
            alpha=to(parent['alpha'])
            G=(F.max_pool2d(depth[None],3,1,1)[0],(-F.max_pool2d(-alpha[None],3,1,1))[0])
        out.append((side,to(cam['K']),to(cam['w2c']),to(old),G))
    return out
@torch.no_grad()
def risk(buf,raw,V,L,group,w):
    # Uniform 32 cross-strip probes at each 512-row axial midpoint. Preserve piecewise depth.
    c=raw[0]['c'];assert all(x['c']==c for x in raw)
    K=to(V[c]['K']);E=to(V[c]['w2c'])
    start=to(np.stack([q['line'][0] for q in raw]))
    z=to(np.stack([q['z'] for q in raw]))
    dx=to(np.stack([seam.DIRECTIONS[q['i']] for q in raw]))
    width,shear,bend=to(group[:,1:4]).unbind(1)
    side=dx.flip(1).abs()
    v0=(torch.arange(32,device='cuda')+.5)/32
    u=v0*w;i=u.long()
    dep=z[:,i]*(i+1-u)+z[:,i+1]*(u-i)
    t=((torch.arange(L,device='cuda')+.5)/L)[None,None]
    p=start[:,None,None,:]+(4+t*L)[...,None]*dx[:,None,None,:]
    offset=u[None,:,None]+(shear[:,None,None]+(v0[None,:,None]-.5)*(width-w)[:,None,None])*t
    uv=p+offset[...,None]*side[:,None,None,:]
    ray=torch.cat((uv,torch.ones_like(uv[...,:1])),3)@torch.linalg.inv(K).T
    X=(dep[:,:,None]+bend[:,None,None]*.001*t.square())[...,None]*ray
    X=(torch.stack((X,X+.020*ray),1).reshape(-1,3)-E[:3,3])@E[:3,:3]
    m=torch.zeros(len(X),device='cuda');g=m.clone();trans=m.clone()
    for n,K,E,D,G in buf:
        pt=X@E[:3,:3].T+E[:3,3];p=pt@K.T
        x,y=(p[:,:2]/p[:,2:3]).round().long().unbind(1)
        live=(x>=0)&(x<n)&(y>=0)&(y<n)
        x=x.clamp(0,n-1);y=y.clamp(0,n-1);front=D[y,x]
        m+=live&(~torch.isfinite(front)|(front>pt[:,2]+.0002))
        if G is not None:
            g+=live&(G[0][y,x]>pt[:,2]-.005)
            trans+=live*(1.-G[1][y,x]).clamp(0.,.1)
    def sums(x):return x.reshape(len(group),-1).sum(1)*(w+width)/64
    return torch.stack([sums(m),sums(g),sums(trans)],1).cpu().numpy()
def select(n,s,d):
    torch.backends.cuda.matmul.allow_tf32=False
    buf=bank(s);Z,R,box,V,orig,mesh=catalog(n)
    base=folder('R14')/'14B2'/f'scan{n}';sig=io.read(base/'sealed.json')
    assert v.clean(R)==io.read(io.verified(base/'roots.json',sig['files']['roots.json']))
    old=folder('R14')/'14C1'/f'scan{n}'
    sp=io.read(old/'sealed.json');seen=[q['ix'] for q in sp['rows']]
    start=0;A=[];K=[];P=[];I=[]
    for fn,h in sorted(sig['files'].items()):
        if not fn.endswith('.npz'):continue
        with np.load(io.verified(base/fn,h)) as z:
            a=z['metrics'];k=z['case'];L=int(fn.split('-l')[-1][:-4])
        idx=np.arange(len(a))+start;start+=len(a)
        ok=(a[:,0]==1)&(a[:,1]==1)&(a[:,4]==1)&(a[:,7]>0)&~np.isin(idx,seen)
        if not ok.any():continue
        k=k[ok];w=R[k[0,0]]['w'];A.append(a[ok]);I.append(idx[ok])
        K.append(np.column_stack([k,np.full(len(k),L)]))
        for i in range(0,len(k),192):
            group=k[i:i+192]
            P.append(risk(buf,[Z[x] for x in group[:,0]],V,L,group,w))
    assert A
    A=np.vstack(A);K=np.vstack(K);P=np.vstack(P);I=np.concatenate(I)
    w=np.asarray([R[r]['w'] for r in K[:,0]])
    expand=np.maximum(1.,K[:,1]/w)
    orig=A[:,11]
    small=orig/expand
    M=small/(1+P[:,0])
    score=M/(1+P[:,1]+10*P[:,2])
    assert np.isfinite(P).all()
    io.npz_atomic(d/'pool.npz',index=I,case=K,initial=A,risk=P,scores=np.stack([orig,small,M,score]))
    out={};orders={}
    for name,val in zip(['motion','shape','mesh','both'],[orig,small,M,score]):
        ix=np.lexsort((I,-val));rid=K[ix,0]
        unique=ix[np.sort(np.unique(rid,return_index=True)[1])]
        chosen=[];more=[];pts=[]
        for j in unique.tolist():
            r=int(K[j,0]);pt=np.asarray(R[r]['mean'])
            if any(np.linalg.norm(pt-x)<.03 for x in pts):more.append(j);continue
            chosen.append(j);pts.append(pt)
            if len(chosen)==24:break
        pick=(chosen+more)[:24];orders[name]=I[pick].tolist()
        for j in pick:
            i=int(I[j]);root,width,skew,bend,L=map(int,K[j])
            out[i]=dict(ix=i,root_id=root,width=width,skew=skew,offset_mm=bend,L=L,scores=A[j].tolist(),risk=P[j].tolist())
    print('POOL',n,len(I),len(set(K[:,0])),len(out),flush=True)
    return R,out,orders,io.sha(base/'sealed.json')

def solve(n):
    t=time.monotonic()
    d=folder('R14')/'14E1'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d)
    R,out,orders,parent=select(n,s,d)
    v.write(d/'planned.json',dict(orders=orders,cases=list(out.values()),parent=parent,pool=io.sha(d/'pool.npz'),columns=COLS))
    print('PLAN',n,len(out),flush=True)
    ref=seam.prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short'];lab=seam.end_table(n,ref,s.mesh,s.maps)
    rows=[];audit={};existing={}
    for ix,data in out.items():
        root=data['root_id'];r=R[root];amp=data['offset_mm']
        p=d/f'task{ix}';p.mkdir(exist_ok=True)
        raw=seam.item(lab,np.array(r['k']),0,s.verts,s.maps)
        a=geometry(raw,s.maps,data['L'],data['width'],data['skew'],amp)
        assert a['root']==r['w'] and a['c']==r['camera']
        shape=dict(max_step=float(max(np.linalg.norm(np.diff(a['E'],axis=j),axis=-1).max() for j in (0,1))))
        task=dict(data,**{k:r[k] for k in ['camera','direction','w','first','end']},root_fraction=1.,center=a['E'].mean((0,1)).tolist(),shape=shape)
        ps={};checks={};h={}
        for mode in ('E','B'):
            pp=p/mode
            if (pp/'audit.json').exists():
                rec=io.read(pp/'audit.json')
                assert rec['task']==task and not rec['generation']
                io.verified(pp/'patch.ply',rec['patch'])
                io.verified(pp/'delta.npz',rec['gaussian']['delta_sha256'])
            else:rec=evaluate(s,task,a[mode],a['faces'],a['ids'],mode,pp)
            h[mode]=io.sha(pp/'audit.json');ps[mode]=pp;checks[mode]=rec
        joint=test_joint(s,task,a,p,ps,checks,v.route(s.views,task['camera']))
        v.write(p/'joint.json',dict(task=task,checks=h,**joint));audit[str(ix)]=io.sha(p/'joint.json')
        row=dict(ix=ix,root_id=root,offset_mm=amp,shape=shape,c=task['camera'],center=task['center'],reused=existing.get(ix),guard=[bool(checks[q]['isolated']) for q in ('E','B')],
          ideal=[len(checks[q]['ideal']) for q in ('E','B')],ready=[checks[q]['screen_pass'] for q in ('E','B')],
          fail=[checks[q]['failures'] for q in ('E','B')],cert=joint['certificate'],gates=joint['gates'],motion=joint['median'])
        rows.append(row)
        if row['cert'] or len(rows)%10==0:print('PAIR',n,len(rows),ix,row['guard'],row['ideal'],row['gates'],round(row['motion'],3),flush=True)
    v.write(d/'sealed.json',dict(scan=n,source=io.sha(s.base/'sealed.json'),files=audit,rows=rows,code=io.sha(Path(__file__)),
       method='risk_shaped',plan=io.sha(d/'planned.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(all(q['guard']) for q in rows),sum(all(q['ideal']) for q in rows),sum(q['cert'] for q in rows),time.monotonic()-t)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    torch.set_num_threads(2)
    for n in parser.parse_args().scan:solve(n)

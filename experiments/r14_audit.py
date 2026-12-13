"""R14C1. Budget-matched true mesh, input and Gaussian replay of inverse proposals."""
from .r14_fans import *
from .r12_verify import load,evaluate,test_joint

def plan(n):
    base=folder('R14')/'14B2'/f'scan{n}';sig=io.read(base/'sealed.json')
    R=io.read(io.verified(base/'roots.json',sig['files']['roots.json']))
    A=[];K=[]
    for fn,h in sorted(sig['files'].items()):
        if not fn.endswith('.npz'):continue
        with np.load(io.verified(base/fn,h)) as z:
            assert z['columns'].tolist()==COLS
            A.append(z['metrics'])
            K.append(np.column_stack([z['case'],np.full(len(A[-1]),int(fn.split('-l')[-1][:-4]))]))
    A=np.vstack(A);K=np.vstack(K);ok=(A[:,0]==1)&(A[:,1]==1)
    same=(K[:,1]==np.array([q['w'] for q in R])[K[:,0]])&(K[:,2]==0)
    out={};orders={}
    for name,col in zip(['margin','strip','area','route','pair','pair3','motion'],[14,7,7,12,9,10,11]):
        ids=np.where(ok&same if name=='strip' else ok)[0]
        ix=ids[np.lexsort((ids,-A[ids,col],-A[ids,4]))]
        rid=K[ix,0]
        unique=ix[np.sort(np.unique(rid,return_index=True)[1])]
        chosen=[];more=[];pts=[]
        for i in unique.tolist():
            r=int(K[i,0]);pt=np.asarray(R[r]['mean'])
            if any(np.linalg.norm(pt-x)<.03 for x in pts):more.append(i);continue
            chosen.append(i);pts.append(pt)
            if len(chosen)==24:break
        orders[name]=(chosen+more)[:24]
        for i in orders[name]:
            if i not in out:
                root,width,skew,bend,L=map(int,K[i])
                out[i]=dict(ix=i,root_id=root,width=width,skew=skew,offset_mm=bend,L=L,scores=A[i].tolist())
    return R,out,orders,io.sha(base/'sealed.json')

def solve(n):
    t=time.monotonic()
    d=folder('R14')/'14C1'/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    R,out,orders,parent=plan(n)
    v.write(d/'planned.json',dict(orders=orders,cases=list(out.values()),parent=parent,columns=COLS))
    print('PLAN',n,len(out),flush=True)
    s=load(n,d)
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
       method='inverse_v1',plan=io.sha(d/'planned.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(all(q['guard']) for q in rows),sum(all(q['ideal']) for q in rows),sum(q['cert'] for q in rows),time.monotonic()-t)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--scan',type=int,nargs='+',choices=NS,required=True)
    torch.set_num_threads(2)
    for n in parser.parse_args().scan:solve(n)

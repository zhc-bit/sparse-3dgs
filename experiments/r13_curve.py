"""R13A. Calibrated depth profiles sharing true open 4px terminals, full input and 2DGS audits."""
from .r12_verify import *
from .r12_seams import DIRECTIONS,back
AMPLITUDES=(-12,-6,6,12,24)
def curved(a,V,amp,L):
    line=a['line'];ray=DIRECTIONS[a['i']];v0=V[a['c']]
    uv=line[:,None,:]+np.arange(4,5+L)[None,:,None]*ray
    delta=.001*amp*np.linspace(0.,1.,L+1)**2
    out={**a}
    diag={}
    for mode,off in [('E',0.),('B',.020)]:
        x=back(v0,uv,a['z'][:,None]+delta[None,:]+off)
        x[:,0]=a[mode][:,0]
        u=np.diff(x,axis=1);old=np.diff(a[mode],axis=1)
        norm=lambda y:np.linalg.norm(y,axis=-1)
        dot=np.sum(u*old,-1)/np.maximum(1.e-16,norm(u)*norm(old))
        angle=np.degrees(np.arccos(np.clip(dot,-1.,1.)))
        diag[mode]=dict(max_stretch=float((norm(u)/norm(old)).max()),entry=float(angle[:,0].max()),peak=float(angle.max()))
        out[mode]=x
    return out,diag
def solve(n,rank):
    t=time.monotonic()
    d=folder('R13')/'13A'/f'scan{n}'/f'rank{rank}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    s=load(n,d)
    ref=prior10(n,'10B',['direct','flat_short']);ref['flat']=ref['flat_short'];lab=end_table(n,ref,s.mesh,s.maps)
    universe=io.read(io.verified(s.base/'census.json',s.seal['census']))
    existing={}
    keys={(w,int(k[0])):k for w,L in SIZES for k in chunks(lab,w)}
    rows=[];audit={}
    tasks=[x for x in universe if x['root_fraction']==1. and x['box_fraction']==1.]
    tasks=[(task,j,amp) for task in tasks for j,amp in enumerate(AMPLITUDES)][rank::2]
    v.write(d/'planned.json',dict(census=s.seal['census'],ids=[10*q['ix']+j+1 for q,j,a in tasks],gates=GATES,amplitudes=AMPLITUDES))
    print('PLAN',n,len(tasks),len(existing),flush=True)
    for task,j,amp in tasks:
        root=task['ix'];ix=10*root+j+1;w,L=task['w'],task['L']
        p=d/f'task{ix}';p.mkdir(exist_ok=True)
        k=keys[w,task['first']];assert int(k[-1])==task['end']
        a=item(lab,k,L,s.verts,s.maps)
        assert a['root']==w and a['c']==task['camera'] and a['i']==task['direction']
        a['faces']=topology(w,L,a['i'])
        np.testing.assert_allclose(a['E'].mean((0,1)),task['center'],atol=1.e-10)
        a,shape=curved(a,s.maps,amp,L)
        task=dict(task,ix=ix,root_id=root,offset_mm=amp,center=a['E'].mean((0,1)).tolist(),parent_center=task['center'],shape=shape)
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
       method='quadratic_short',plan=io.sha(d/'planned.json'),seconds=time.monotonic()-t,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),sum(all(q['guard']) for q in rows),sum(all(q['ideal']) for q in rows),sum(q['cert'] for q in rows),time.monotonic()-t)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--rank',type=int,choices=[0,1],required=True);opts=a.parse_args()
    torch.set_num_threads(2)
    for n in opts.scan:solve(n,opts.rank)


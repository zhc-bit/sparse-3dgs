"""20C2. Convex, contact-aware chart motion under a shared ray displacement budget."""
from .r20_graph import *
CONFIG={'intra':('one','intra',.12),'copy':('one','copy',.12),'share':('one','share',.12),'scramble':('one','scramble',.12),
    'align':('one','align',.12),'front':('one','front',.12),'anchor':('one','anchor',.12),
    'both':('one','both',.12),'back':('one','back',.12),'alone':('one','anchor',0.),
    'sintra':('slope','intra',.12),'sshare':('slope','share',.12),'salign':('slope','align',.12),'sanchor':('slope','anchor',.12)}
def graph(n,src='20C1'):
    d=folder('R20')/src/f'scan{n}';q=io.read(d/'sealed.json')
    f=lambda k:io.verified(d/k,q['files'][k])
    with np.load(f('base.npz')) as z:b={k:to(z[k]) for k in z.files}
    a={k:[] for k in ['index','jac','residual','weight','face']}
    for v in q['groups']:
        with np.load(f(v['file'])) as z:
            for k in a:a[k].append(to(z[k]))
    a={k:torch.cat(m) for k,m in a.items()}
    assert len(a['index'])==q['links'] and len(b['edge'])==q['inner']
    a['index']=a['index'].long();b['edge']=b['edge'].long()
    d0=folder('R20')/q['from_stage']/d.name
    assert io.sha(d0/'sealed.json')==q['parent']
    assert io.sha(folder('R20')/('6F'+q['from_stage'])/'frozen.json')==q['bank']
    return a,b,q,io.sha(d/'sealed.json')
def link(a,kind,x0,info=None):
    I,J,r=a['index'],a['jac'],a['residual']
    if kind=='intra':return None
    if kind=='copy':
        J=torch.cat((torch.ones_like(J[:,:1]),-a['weight']),dim=1)
    if kind=='scramble':
        I=I.clone();J=J.clone()
        for m in info['groups']:
            b,e=m['begin'],m['end'];s=max(1,(e-b)//3)
            I[b:e,1:]=I[b:e,1:].roll(s,0)
            J[b:e,1:]=J[b:e,1:].roll(s,0)
    if kind in ('copy','share','scramble'):r=torch.zeros_like(r)
    if kind in ('anchor','both','back'):
        r=r+dot(x0[I[:,1:]],J[:,1:]);J=J[:,:1].contiguous();I=I[:,:1].contiguous()
    side={'front':'lower','anchor':'lower','both':'two','back':'upper'}.get(kind,'equal')
    assert side!='equal' or kind in ['copy','share','align','scramble']
    return I,J,r,side
def diag(edge,coef,rel,x0):
    d=torch.ones_like(x0)
    if coef:
        i=edge.flatten();d.index_add_(0,i,torch.full(i.shape,2.*coef,dtype=x0.dtype,device=x0.device))
    if rel is not None:
        I,J,_,_=rel;A=J.abs()
        d.index_add_(0,I.flatten(),(A*A.sum(1,keepdim=True)).flatten())
    return d
def robust(y,side='equal'):
    if side=='lower':y=(y+.5).clamp_max(0)
    elif side=='upper':y=(y-.5).clamp_min(0)
    elif side=='two':y=y-y.clamp(-.5,.5)
    else:assert side=='equal'
    g=y.clamp(-.6,.6)
    return ((y-.5*g)*g).sum(),g
def value_grad(x,x0,edge,coef,rel):
    g=x-x0;data=.5*dot(g,g);E=data;local=data*0;other=data*0
    if coef:
        i,j=edge[:,0],edge[:,1]
        e,v=robust(x[i]-x[j]);local=coef*e
        t=v*coef;g.index_add_(0,i,t);g.index_add_(0,j,-t)
        E=E+local
    if rel is not None:
        I,J,r,side=rel
        other,b=robust(r+dot(x[I],J),side)
        g.index_add_(0,I.flatten(),(J*b[:,None]).flatten())
        E=E+other
    return E,g,torch.stack((data,local,other))
def solve(x0,edge,coef,rel,start=None,steps=40,box=None):
    x=x0.clone() if start is None else start.clone()
    d=diag(edge,coef,rel,x0);history=[]
    for i in range(steps+1):
        E,g,terms=value_grad(x,x0,edge,coef,rel)
        y=(x-.95*g/d).clamp(-3.,3.)
        if box is not None:y=torch.max(torch.min(y,box[1]),box[0])
        history.append(torch.cat((terms,torch.stack((E,(x-y).abs().max(),(x-y).abs().mean())))))
        if i<steps:x=y
    H=torch.stack(history).cpu().numpy()
    assert np.isfinite(H).all() and (np.diff(H[:,3])<=1.e-7+H[:-1,3]*1.e-10).all()
    return x,H
def check():
    a=to(np.array([-.7,.4,1.3,-2.,.1]));e=to(np.array([[0,3],[0,2],[3,4],[1,2]],dtype='i8'))
    x0=a*.73;I=to(np.array([[0,1,2,3],[3,0,2,4],[4,2,1,0]],dtype='i8'))
    w=to(np.array([[.1,.4,.5],[.3,.6,.1],[.2,.2,.6]]));J=torch.cat((torch.ones_like(w[:,:1]),-w),1)
    values=dict(jac=J,index=I,weight=w,residual=to(np.array([-1.9,.1,2.])))
    worst=0.
    for k in ['intra','copy','share','align','front','anchor','both','back']:
        p=link(values,k,x0);E,g,_=value_grad(a,x0,e,.12,p)
        for i in range(5):
            v=a*0;v[i]=1.e-5
            score=lambda b:value_grad(b,x0,e,.12,p)[0]
            numeric=(score(a+v)-score(a-v))/2.e-5
            worst=max(worst,float(abs(g[i]-numeric)))
        y,H=solve(x0,e,.12,p)
        assert H[-1,3]<=H[0,3]+1.e-10
    for k in ['lower','upper','two']:assert float(robust(a*0,k)[0])==0.
    assert worst<1.e-6,worst
    return worst
def export(d,bank,k,X,T,L,D,y,files):
    offset=y.cpu().numpy();p=X.copy();p[:L]+=D*offset[:,None]*.001
    assert np.isfinite(p).all() and abs(offset).max()<=3.000001
    bank[k]=write_mesh(d/(k+'.ply'),[(p,T)])
    assert bank[k]['vertices']==len(X) and bank[k]['faces']==len(T)
    io.put(d/'progress.json',bank)
    name=k+'.npz';io.npz_atomic(d/name,step=offset);files[name]=io.sha(d/name)
def add_history(rows,n,k,H,cycle=0):
    for i,row in enumerate(H):
        rows.append(dict(scan=n,arm=k,cycle=cycle,iteration=i,
                         **dict(zip(['data','local','other','energy','maxstep','meanstep'],row))))
def stats(n,k,Y,x0,a):
    I,J,r=a['index'],a['jac'],a['residual']
    off=Y-x0;z=r+dot(J,Y[I])
    return dict(scan=n,arm=k,moved=int((Y.abs()>.05).sum()),added=int(((x0.abs()<=.05)&(Y.abs()>.05)).sum()),
       displacement=float(Y.abs().mean()),bias=float(Y.mean()),changed=float(off.abs().mean()),delta=float(off.abs().max()),
       contact=float(z.abs().mean()),over=int((z.abs()>3.).sum()),early=int((z<-.5).sum()),late=int((z>.5).sum()))
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);st=time.monotonic();d=folder('R20')/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test=check();print('GRAD',n,test,flush=True)
    a,b,q,h=graph(n,src);bank=base(n);X,T=original(bank['x_pair_mix']);L=q['points'];D=b['direction'].cpu().numpy()
    rows=[];traces=[];files={}
    for k,(source,kind,coef) in CONFIG.items():
        x0=b[source];rel=link(a,kind,x0,q);y,H=solve(x0,b['edge'],coef,rel)
        export(d,bank,k,X,T,L,D,y,files);add_history(traces,n,k,H)
        row=stats(n,k,y,x0,a);rows.append(row)
        table(d/'energy.csv',traces);table(d/'motion.csv',rows)
        print('SOLVE',n,k,round(row['changed'],5),round(row['contact'],5),round(H[-1,4],7),round(time.monotonic()-st,2),flush=True)
    for nm in ['energy.csv','motion.csv']:files[nm]=io.sha(d/nm)
    io.put(d/'sealed.json',dict(scan=n,bank=bank,source=h,graph=src,config=CONFIG,grad=test,files=files,
       code=io.sha(Path(__file__)),seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(rows),round(time.monotonic()-st,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='20C1');p.add_argument('--out',default='20C2')
    p.add_argument('--scan',nargs='+',required=True,type=int,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)

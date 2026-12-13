"""20C3. Re-estimate visibility under displaced surfaces; retain the original unary proposal."""
from .r20_fit import *
ARMS=[k+'_'+m for k in ('share','align','front','anchor','both') for m in ('free','box')]
def update(n,k,it,X,T,C,D,offset,x0,baseline,prev,rows):
    st=time.monotonic();fixed=k.startswith(('anchor_','both_'))
    bx=x0 if fixed else offset
    Xs=X+D*offset[:,None];Xt=X+D*bx[:,None]
    x= Xs.cpu().numpy()*.001;z=Xt.cpu().numpy()*.001
    result={key:[] for key in ['index','jac','residual','weight','face']}
    new=np.full_like(baseline,-1)
    for t in C:
        first,end=t['begin'],t['end'];face,stop=t['face'],t['stop'];camera=t['cam'];j=IDS.index(camera)
        S=geometry(z[first:end],T[face:stop]-first)
        for s in C:
            if s['cam']==camera:continue
            a,b=s['begin'],s['end']
            depth,idx,delta=to_target(x[a:b],t['center'],t['axis'],S)
            near=np.flatnonzero((abs(delta)<=6.)&(idx>=0))
            W=to(T[face+idx[near]]).long();U=to(near+a);Y=Xs[U];Q=Xt[W]
            c=to(t['center']*1000.)
            w,inside,N,J,r=terms(Y,Q,c,D[U],D[W])
            good=inside&(dot(N,unit(D[U]))>.25)&(dot(N,unit(Y-c))>.25)
            use=near[good.cpu().numpy()]
            assert len(use)
            f=face+idx[use]
            new[j,use+a]=f
            I=torch.cat((U[:,None],W),dim=1)[good]
            J=J[good];r=r[good];w=w[good]
            at=torch.cat((offset[I[:,0:1]],bx[I[:,1:]]),dim=1)
            zero=r-dot(J,at)
            assert float((zero+dot(J,at)-r).abs().max())<1.e-9
            for name,G in [('index',I),('jac',J),('residual',zero),('weight',w),('face',to(f))]:
                result[name].append(G)
            last=prev[j,a:b];v=new[j,a:b];ori=baseline[j,a:b]
            rows.append(dict(scan=n,arm=k,cycle=it,cam=s['cam'],target=camera,links=len(use),previous=int((last>=0).sum()),
                retained=int(((last>=0)&(last==v)).sum()),switched=int(((last>=0)&(v>=0)&(last!=v)).sum()),
                lost=int(((last>=0)&(v<0)).sum()),new=int(((last<0)&(v>=0)).sum()),
                original=int(((ori>=0)&(v==ori)).sum()),distance=float(r.abs().mean()),front=int((r<-.5).sum()),
                far=int((r>.5).sum()),actual_depth=float(abs(delta[use]).mean()),seconds=time.monotonic()-st))
        del S
    return {key:torch.cat(v) for key,v in result.items()},new
def reference(a,q):
    f=np.full((len(IDS),q['points']),-1,'i8')
    for row in q['groups']:
        j=IDS.index(row['target']);v=slice(row['begin'],row['end'])
        f[j,a['index'][v,0].cpu().numpy()]=a['face'][v].cpu().numpy()
    assert (f>=0).sum()==q['links']
    return f
@torch.no_grad()
def run(n,src,out):
    torch.set_num_threads(2);st=time.monotonic();r=folder('R20');d=r/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    p=r/src/d.name;m=io.read(p/'sealed.json')
    assert m['bank']==io.read(r/('6F'+src)/'frozen.json')[d.name]
    a,b,q,h=graph(n,m['graph']);assert h==m['source']
    X,T,L,M,V,_,C,h1,h2=assets(n,q['from_stage'])
    assert q['bank']==h1 and q['parent']==h2 and L==q['points'] and np.array_equal(V,b['direction'].cpu().numpy())
    base_id=reference(a,q);P=to(X[:L]*1000.);D=b['direction'];x0=b['one']
    bank=base(n);rows=[];report=[];trace=[];files={}
    for key in ARMS:
        kind,mode=key.split('_');name=kind+'.npz'
        with np.load(io.verified(p/name,m['files'][name])) as v:y=to(v['step'])
        old=base_id;initial=y.clone()
        for it in range(1,5):
            rel,cur=update(n,key,it,P,T,C,D,y,x0,base_id,old,rows)
            table(d/'switch.csv',rows);old=cur
            if it==4:
                del rel
                break
            term=link(rel,kind,x0)
            box=(y-.25,y+.25) if mode=='box' else None
            z,H=solve(x0,b['edge'],.12,term,start=y,box=box)
            dx=float((z-y).abs().max());mini=float((z-y).abs().mean())
            if box is not None:assert dx<=.2500001
            add_history(trace,n,key,H,it);table(d/'energy.csv',trace)
            print('UPDATE',n,key,it,round(dx,6),round(mini,6),len(rel['index']),round(time.monotonic()-st,1),flush=True)
            y=z;del term,rel
        export(d,bank,key,X,T,L,V,y,files)
        row=stats(n,key,y,x0,a)
        row.update(change_fixed=float((y-initial).abs().mean()),large=int(((y-initial).abs()>.5).sum()),initial=kind)
        report.append(row);table(d/'motion.csv',report)
        print('SEALED ARM',n,key,round(row['change_fixed'],6),round(time.monotonic()-st,1),flush=True)
    for f in ['energy.csv','motion.csv','switch.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,source=io.sha(p/'sealed.json'),initial=src,graph=h,bank=bank,arms=ARMS,
        files=files,code=io.sha(Path(__file__)),seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(report),len(rows),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',default='20C2');p.add_argument('--out',default='20C3')
    p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.source,a.out)

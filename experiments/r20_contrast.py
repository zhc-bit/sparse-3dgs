"""20D1. Factorial cross of frozen predictions, optimistic per-ray limits and union audit.
No hypothetical result is used to choose or write geometry.
"""
from .r20_combine import *
from .r18_matcheval import cleanref,regions,rays,summaries,table
def saved(n,env,stage):
    r=folder(env);p=r/stage/f'scan{n}'/'actual';a=io.read(p/'verified.json')
    assert a['bank']==io.sha(r/('6F'+stage)/'frozen.json')
    with np.load(io.verified(p/'hits.npz',a['files']['hits.npz'])) as v:
        hit={k:to(v[k]).double() for k in v.files}
    assert all(not z.isnan().any() for z in hit.values())
    return hit,io.sha(p/'verified.json')
def check(n,key,left,right):
    valid=left.isfinite()&right.isfinite()
    status=int((left.isfinite()!=right.isfinite()).sum());e=(left[valid]-right[valid]).abs()
    return dict(scan=n,arm=key,count=len(left),miss=status,wrong=int((e>.1).sum()),max=float(e.max()))
@torch.no_grad()
def run(n,out):
    torch.set_num_threads(2);d=folder('R20')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True);st=time.monotonic()
    if (d/'sealed.json').exists():raise FileExistsError(d)
    test,y,weak,_,held=rays(n);y=y.astype(float);Y=to(y)
    ref,sha=cleanref(n,None);old=ref['x_pair_mix'];A=to(old).double()
    np.testing.assert_array_equal(ref['gt'],y)
    groups,g=regions(n,d,test,y,weak,old)
    parts={k:to(m) for k,m in groups.items()};P={'raw':A};history={}
    for stage in STAGES:
        data,history[stage]=saved(n,'R20',stage)
        assert not set(P).intersection(data)
        P.update(data)
    assert len(P)==40
    tail,h,_=tails(n);ext={'none':torch.full_like(Y,torch.inf)}
    for key,mesh in tail.items():ext[key]=to(cast(geometry(*mesh),test)).double()
    D,history['18D']=saved(n,'R18','18D')
    E,history['19E1']=saved(n,'R19','19E1')
    G,history['19E2']=saved(n,'R19','19E2')
    F,history['20D2']=saved(n,'R20','20D2')
    assert set(F)==set(COMBOS)
    join=lambda p,k:torch.minimum(P[p],ext[k])
    proof=[]
    for p in ['flat','one','raw']:
        key=('pair' if p=='raw' else p)+'_quad'
        proof.append(check(n,'18D_'+key,join(p,'quad'),D[key]))
    proof.append(check(n,'19E1_flat_phase',join('flat','phase'),E['allthree_phase']))
    proof.append(check(n,'19E2_flat_buffer',join('flat','buffer'),G['allthree_buffer_full']))
    for k,z in F.items():proof.append(check(n,'20D2_'+k,join(*k.split('_')),z))
    table(d/'proof.csv',proof)
    print('PROOF',n,len(proof),sum(x['wrong']+x['miss'] for x in proof),flush=True)
    rows=[];bounds=[];best_all=torch.full_like(Y,torch.inf)
    loss=lambda z:(z-Y).abs().clamp_max(200.)
    def add_bound(key,e,e0):
        for part,m in parts.items():
            if not m.any():continue
            v=e[m];w=e0[m]
            bounds.append(dict(scan=n,arm=key,part=part,m=len(v),N=len(Y),L=float(v.mean()),base=float(w.mean()),
                 improve=float((w-v).mean()),global_gain=float((w-v).sum()/len(Y)),rel=float((w-v).sum()/w.sum().clamp_min(1.e-8)),
                 under5=int((v<=5.).sum()),over20=int((v>20.).sum())))
    fixed=join('flat','phase');e0=loss(fixed);best_tail={}
    for k,T in ext.items():
        a=join('flat',k);b=join('one',k);best=torch.full_like(Y,torch.inf)
        for name,U in P.items():
            Z=torch.minimum(U,T);e=loss(Z);best=torch.minimum(best,e)
            best_tail[name]=e if name not in best_tail else torch.minimum(best_tail[name],e)
            q=summaries(n,name,Z,Y,fixed,parts)
            for v in q:v.update(added=k,net5=v['save5']-v['hurt5'])
            eA=loss(a);eB=loss(b);eQ=loss(join(name,'quad'))
            for v in q:
                if v['part']!='all':continue
                for label,ref0 in [('flat',eA),('one',eB),('quad',eQ),('phase',e0)]:
                    v['rel_'+label]=float(1-e.mean()/ref0.mean())
                    v['net_'+label]=int((e<=5).sum()-(ref0<=5).sum())
                    v['harm_'+label]=float(((ref0<=20)&(e>20)).sum()/len(e))
            rows.extend(q)
        add_bound('parents_'+k,best,loss(a))
        best_all=torch.minimum(best_all,best)
        print('TAIL',n,k,round(float(best.mean()),6),round(time.monotonic()-st,1),flush=True)
    for k in ['raw','flat','one','both']:
        add_bound('additions_'+k,best_tail[k],loss(join(k,'phase')))
    add_bound('unrestricted',best_all,e0)
    assert all(x['improve']>=-1.e-7 for x in bounds)
    cols=list(dict.fromkeys(key for row in rows for key in row))
    table(d/'factor.csv',[{k:q.get(k) for k in cols} for q in rows]);table(d/'bounds.csv',bounds)
    io.npz_atomic(d/'added.npz',**{k:v.cpu().numpy() for k,v in ext.items() if k!='none'})
    io.put(d/'sealed.json',dict(scan=n,tail=h,source=history,held=held,reference=sha,groups=g,parents=list(P),
         files={k:io.sha(d/k) for k in ['proof.csv','factor.csv','bounds.csv','added.npz','knn-cost.json']},
         code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(rows),len(bounds),round(time.monotonic()-st,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='20D1')
    p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=p.parse_args()
    for n in a.scan:run(n,a.out)

"""25B1. Three-photo multi-query fusion. No true extra camera, scanner or evaluation rays."""
from .r25_options import *
from .r22_binding import reconstruct
from itertools import product
PARENTS=('std','trained')
RULES=('all','unique','support','two','stable','joint','confidence','rank_support','rank_stable','reverse','random','spatial')
GROUPS=[(v,) for v in TARGETS]+list(product(*PAIRS))+[TARGETS]
def parents(n,w,G):
    src='23B1a';d,q,h=bundle23(n,src)
    a=charts23(n,'full',src);desc=q['states']['full_unsigned_reg']
    assert list(a['ids'])==list(IDS)
    for k in ('K','E','rgb'):np.testing.assert_array_equal(a[k],w[k])
    trained=reconstruct(a,desc,d,{})
    assert digest(trained)==desc['state']
    return dict(std=G,trained=trained),h
def ids3(a,size):
    q=np.floor(a.astype(np.float64)/size).astype('i8')
    assert np.abs(q).max()<100000
    return ((q[:,0]*200003)+q[:,1])*200003+q[:,2]
def pool25(n,src):
    w,z0,G,Q=seed_scene(n);models,up=parents(n,w,G);bank=layerbank(Q)
    p=[];L=[]
    for v in TARGETS:
        with np.load(verified25(n,src,f'field{v}.npz')) as m:
            ix=np.flatnonzero(m['reveal'])
            part=crop(bank[v],ix);L.append(part)
            get=lambda k:m[k].reshape(-1)[ix]
            change=np.median(np.stack([get(k) for k in ('first','alternative','interior','appearance')]),axis=0)
            p.append(dict(cam=np.full(len(ix),v),pix=ix,support=get('hit'),conflict=get('front'),
              tight=get('tight'),wide=get('baseline'),sens=change,confidence=get('confidence')))
    A={k:np.concatenate([t[k] for t in p]) for k in p[0]}
    X=fuse(L);pos=X[0].cpu().numpy();assert len(pos)==len(A['cam']) and len(pos)>0
    A.update(vox=ids3(pos,.002),zone=ids3(pos,.010),xyz=pos)
    return w,models,up,X,A
def select25(A,g,n,idx):
    allx=np.flatnonzero(np.isin(A['cam'],g))
    uniq=allx[np.sort(np.unique(A['vox'][allx],return_index=True)[1])]
    hit=A['support'][uniq].astype(float);s=A['sens'][uniq];f=A['conflict'][uniq].astype(float)
    ok=(hit>=1)&(s<=5)&(f<=hit)
    goal=uniq[ok];k=len(goal);rng=np.random.default_rng(2501000+100*n+idx)
    pick=lambda score:np.sort(uniq[np.argsort(score,kind='stable')[:k]])
    # Shuffle inside each occupied region, retain exactly the original region counts.
    zone=A['zone'][uniq];labels,inv=np.unique(zone,return_inverse=True)
    want=np.bincount(inv[ok],minlength=len(labels));random_order=rng.permutation(len(uniq))
    m=random_order[np.argsort(inv[random_order],kind='stable')]
    vals=inv[m];rank=np.arange(len(vals))-np.maximum.accumulate(np.where(np.r_[True,vals[1:]!=vals[:-1]],np.arange(len(vals)),0)) if len(vals) else vals
    space=np.sort(uniq[m[rank<want[vals]]])
    assert np.array_equal(np.sort(A['zone'][space]),np.sort(A['zone'][goal]))
    options=dict(all=allx,unique=uniq,support=uniq[hit>=1],two=uniq[hit>=2],stable=uniq[s<=5.],joint=goal,
        confidence=pick(-A['confidence'][uniq]),rank_support=pick(-hit),rank_stable=pick(s),reverse=pick(-s),
        random=np.sort(rng.permutation(uniq)[:k]),spatial=space)
    assert list(options)==list(RULES) and all(len(options[q])==k for q in RULES[5:])
    return options
def plans25(n,A):
    s={int(r['cam']):r for r in rows(valid24(n,'24B1','scores.csv'))}
    fields='coverage parallax risk20 previous'.split();records=[];save=[]
    for i,g in enumerate(GROUPS):
        a=select25(A,g,n,i)
        m=a['unique'];u=a['joint']
        info={k:sum(float(s[v][k]) for v in g) for k in fields}
        info.update(unique=len(m),support=len(a['support']),stable=len(a['stable']),joint=len(u),
              confidence=float(np.mean(A['confidence'][m])) if len(m) else 0.,
              wide=int((A['wide'][m]>0).sum()),novel=int(len(np.unique(A['zone'][u]))))
        records.append(dict(scan=n,idx=i,budget=len(g),cameras='-'.join(map(str,g)),**info));save.append(a)
    decisions=[]
    for b in (1,4,8):
        cand=[r for r in records if r['budget']==b]
        for k in [*fields,'unique','support','stable','joint','confidence','wide','novel','left','right']:
            best=cand[0] if k=='left' else cand[-1] if k=='right' else max(cand,key=lambda x:x[k])
            decisions.append(dict(scan=n,budget=b,policy=k,idx=best['idx'],cameras=best['cameras']))
    return records,save,decisions
@torch.no_grad()
def run(n,out,src,prior):
    st=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,out);w,models,up,L,A=pool25(n,src)
    print('POOL',n,len(A['cam']),up,flush=True)
    assert digest(models['std'])==b25(n,src)[1]['parent']
    plans,sets,choices=plans25(n,A)
    table(d/'plans.csv',plans);table(d/'choices.csv',choices);io.npz_atomic(d/'pool.npz',**A)
    files={f:io.sha(d/f) for f in ['plans.csv','choices.csv','pool.npz']}
    C={k:frame_sources(w,G) for k,G in models.items()}
    records=[];traces=[];memo={}
    def test(parent,i,key,ix):
        name=f'{parent}_{i}_{key}';token=hashlib.sha256(ix.astype('i8').tobytes()).hexdigest()
        if (parent,token) not in memo:
            full=fuse([models[parent],crop(L,ix)]) if len(ix) else models[parent]
            sig=digest(full)
            report=source_risk(n,0,C[parent],full)
            memo[parent,token]=name,sig,report
        canonical,sig,report=memo[parent,token]
        common=dict(scan=n,idx=i,budget=len(GROUPS[i]) if i>=0 else 0,parent=parent,arm=key,tag=name,canonical=canonical)
        records.append(dict(**common,state=sig,selection=token,N=len(models[parent][0])+len(ix),added=len(ix),safe=int(good_source(report))))
        for row in report:traces.append(dict(**common,**{k:v for k,v in row.items() if k not in ('scan','task')}))
    for par in PARENTS:test(par,-1,'hold',np.array([],np.int64))
    for i,a in enumerate(sets):
        f=f'insert{i}.npz';io.npz_atomic(d/f,**a);files[f]=io.sha(d/f)
        for par in PARENTS:
            for k,ix in a.items():test(par,i,k,ix)
        table(d/'states.csv',records);table(d/'source.csv',traces)
        io.put(d/'progress.json',dict(scan=n,last=i,files=files,prior=prior))
        print('JOINT',n,i,len(a['all']),len(a['joint']),len(memo),round(time.monotonic()-st,2),flush=True)
    assert len(records)==len(PARENTS)*(1+len(RULES)*len(GROUPS)) and len(traces)==3*len(records)
    for f in ['states.csv','source.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,prior=prior,src=src,files=files,code=io.sha(Path(__file__)),
        upstream=up,score=b24(n,'24B1')[2],arms=RULES,groups=GROUPS,states=len(records),unique=len(memo),
        seconds=time.monotonic()-st,peak=torch.cuda.max_memory_allocated()))
    print('DONE',n,len(records),len(memo),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='25A1');p.add_argument('--out',default='25B1');a=p.parse_args()
    prior=lock25(a.src)
    for n in a.scan:run(n,a.out,a.src,prior)

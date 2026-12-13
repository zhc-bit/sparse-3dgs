"""21E2. Equal-area root evidence test, strictly input only."""
from .r21_decisions import *
from .r21_sweep import FIELDS,PAIRS,SCALES,FACES
NAMES={'a':'am_allhit','t':'tm_allhit','g':'ag_all'}
FI=[0,1,3];RI=[2,4,5]
INVALID=-10.
def features(x,y):
    assert x.ndim==5 and x.shape[1:]==(2,6,4,8) and y.shape[1:]==(3,5)
    assert [PAIRS[i] for i in FI]==[(0,1),(0,2),(1,2)] and [PAIRS[i] for i in RI]==[(1,0),(2,0),(2,1)]
    ia=[a for a,b in PAIRS];ib=[b for a,b in PAIRS]
    near=y[:,:,1].astype(bool);gap=np.abs(y[:,:,2]);lum=y[:,:,3]
    joint=near[:,ia]&near[:,ib]
    raw=np.where(near,gap,1.e3);anchor=np.argmin(raw,axis=1)
    valid=joint&((x[:,0,:,0,2])>-1.5)
    zero=x[:,0,:,0,2]
    out={'views':near.sum(1).astype(float),
         'luma':np.where(joint,-np.abs(lum[:,ia]-lum[:,ib])/255,INVALID).max(1),
         'one':np.where(valid&(anchor[:,None]==np.array(ia)[None,:]),zero,INVALID).max(1),
         'zero':np.where(valid,zero,INVALID).max(1)}
    local=x[:,:,:,:,5];far=x[:,:,:,:,6]
    score=np.where(joint[:,None,:,None]&(local>-1.5)&(far>-1.5),local-far,INVALID)
    for j,key in enumerate(('whole','inner','outer','near')):
        out[key]=score[:,0,:,j].max(1)
    reciprocal=np.minimum(score[:,:,FI,1],score[:,:,RI,1])
    out['both']=reciprocal[:,0].max(1)
    out['multi']=reciprocal.min(1).max(1)
    assert np.all(out['multi']<=out['both']) and np.all(out['both']<=out['inner'])
    return out
def read(n,h,src):
    d=folder('R21')/src/f'scan{n}';a=io.read(d/'sealed.json')
    assert a['source']==h and a['fields']==FIELDS and a['regions']==FACES and a['pairs']==[list(x) for x in PAIRS]
    stats={}
    for c in a['chunks']:
        f=c['path']
        with np.load(io.verified(d/f,a['files'][f])) as z:
            q=features(z['features'].astype('f4'),z['support'])
            for k,v in q.items():
                assert len(v)==c['hi']-c['lo'] and np.isfinite(v).all()
                stats.setdefault(k,[]).append(v)
    return {k:np.concatenate(v) for k,v in stats.items()},io.sha(d/'sealed.json')
def top(w,L,ids,score,tie,ratio):
    order=ids[np.lexsort((tie[ids],-score[ids]))]
    mass=(w[order]*L[order]).astype(float)
    tot=mass.sum();limit=tot*ratio
    if not tot:return order,np.zeros(len(order))
    cum=np.cumsum(mass);remain=np.maximum(0.,limit-(cum-mass))
    u=np.minimum(mass,remain)/L[order]
    assert np.all(u<=w[order]+1.e-8)
    return order,u.clip(0.,w[order])
def test():
    x=np.zeros((2,2,6,4,8));y=np.zeros((2,3,5));y[0,:,1]=1
    x[0,:,0,1,5]=.9;x[0,:,2,1,5]=.5;x[0,1,2,1,5]=.4
    q=features(x,y);assert q['both'][0]==.5 and q['multi'][0]==.4 and q['inner'][1]==INVALID
    w=np.array([1.,2.,1.]);L=np.array([2.,3.,4.])
    k,r=top(w,L,np.arange(3),np.array([2.,4.,1.]),np.arange(3),.25)
    assert k[0]==1 and abs(r@L[k]-3.)<1.e-9 and r[0]==1.
def run(n,out,src):
    test();torch.set_num_threads(2);st=time.monotonic();d=folder('R21')/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    _,p,_,h=load21(n);w,a,baseh=decisions(n,'21C2b');assert h==a['pool']
    data,sig=read(n,h,src)
    L=p['length'].astype(float);N=len(L);assert all(len(v)==N for v in data.values())
    data['rng']=np.random.default_rng(601).random(N)
    data['rng2']=np.random.default_rng(607).random(N)
    data['thin']=np.ones(N)
    tie=np.random.default_rng(3103+n).random(N)
    source=p['source'];outvals={};rows=[];quality=[]
    for name,basekey in NAMES.items():
        W=w[basekey].astype(float);ids=[np.flatnonzero((source==j)&(W>0)) for j in range(3)]
        assert sum(len(u) for u in ids)==np.count_nonzero(W)
        sham=data['multi'].copy();gen=np.random.default_rng(941+n)
        for u in ids:sham[u]=gen.permutation(sham[u])
        for key,score in dict(**data,sham=sham).items():
            budgets=[25,50,75] if name in ['a','t'] and key in ['rng','zero','multi'] else [50]
            for budget in budgets:
                Z=np.zeros(N,dtype=float);arm=name+str(budget)+'_'+key
                for j,u in enumerate(ids):
                    if key=='thin':Z[u]=W[u]*(budget*.01)
                    else:
                        order,v=top(W,L,u,score,tie,budget*.01);Z[order]=v
                    before=float((W[u]*L[u]).sum());area=Z[u]*L[u];after=float(area.sum())
                    assert abs(after-before*budget*.01)<1.e-5
                    ok=score[u]!=INVALID
                    if key=='views':ok=score[u]>=2.
                    quality.append(dict(scan=n,arm=arm,carrier=basekey,rule=key,pct=budget,group=j,
                           prior=before,area=after,total=len(u),keep=int((Z[u]>0).sum()),avail=int(ok.sum()),usable=float(area[ok].sum()),
                           missing=float(area[~ok].sum()),partial=int(((Z[u]>1.e-6)&(Z[u]<W[u]-1.e-6)).sum())))
                record(n,arm,a['arms'][basekey],to(Z),p,rows,outvals)
        table(d/'budget.csv',quality)
        print('CARRIER',n,name,len(outvals),round(time.monotonic()-st,2),flush=True)
    assert len(outvals)==54
    io.npz_atomic(d/'rank.npz',**{k:v.astype('f4') for k,v in data.items()})
    io.put(d/'input.json',dict(features=sig,widths=baseh,source=src,files={f:io.sha(d/f) for f in ['rank.npz','budget.csv']},
                                seeds=[601,607,3103+n,941+n]))
    seal_widths(n,d,io.sha(d/'input.json'),h,rows,outvals,st,Path(__file__))
if __name__=='__main__':
    q=argparse.ArgumentParser();q.add_argument('--out',default='21E2');q.add_argument('--src',default='21E1R')
    q.add_argument('--scan',type=int,nargs='+',required=True,choices=NS);a=q.parse_args()
    for n in a.scan:run(n,a.out,a.src)

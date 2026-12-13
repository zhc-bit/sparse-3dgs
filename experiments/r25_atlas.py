"""25A1. Cross-direction prediction from a shared three-image prior only.
Nothing is fit against a fourth photograph, scanner, validation ray or historical score.
"""
from .r24_layers import *
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
def out25(n,name):
    assert name.isalnum()
    d=folder('R25')/name/f'scan{n}'
    d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b25(n,stage):return bundle23(n,stage,'R25')
def verified25(n,stage,f):
    d,q,h=b25(n,stage)
    return io.verified(d/f,q['files'][f])
def lock25(stage):
    hashes={}
    for n in NS:
        d,q,h=b25(n,stage)
        for f,g in q['files'].items():io.verified(d/f,g)
        hashes[str(n)]=h
    return hashes
def label_graph(z,m):
    ids=np.flatnonzero(m);a=np.full(z.shape,-1,np.int32);a.flat[ids]=np.arange(len(ids))
    if len(ids)==0:return a,0
    s=[];t=[]
    for j in (0,1):
        b=np.roll(a,1,j)
        ok=(a>=0)&(b>=0)&(abs(z-np.roll(z,1,j))<=.005)
        if j:ok[:,0]=False
        else:ok[0,:]=False
        s.extend(a[ok]);t.extend(b[ok])
    g=coo_matrix((np.ones(len(s),np.int8),(s,t)),shape=(len(ids),)*2)
    num,labels=connected_components(g,directed=False)
    a.flat[ids]=labels
    return a,int(num)
def support(t,u):
    z,_,_,k,e=t;zt,_,_,kt,et=u
    prj=transform(T(k),T(e),T(kt),T(et),H,W)
    uv,d=warp(prj,z);u2,d2=warp(prj,z+.030)
    ok=(d>.01)&(uv>=1.).all(-1)&(uv<=T([W-2,H-2])).all(-1)
    ok2=(d2>.01)&(u2>=1.).all(-1)&(u2<=T([W-2,H-2])).all(-1)
    gap=d-sampler(zt,uv);par=(u2-uv).norm(dim=-1)
    v=ok&ok2&(par>=4)
    hit=ok&(gap.abs()<=.005)
    return dict(hit=hit,tight=hit&(gap.abs()<=.002),front=ok&(gap<-.005),back=ok&(gap>.005),
                possible=ok,px4=v,baseline=hit&v)
def view(n,v,w,z0,z3,G,t):
    z,c,col,k,e=t
    geo=projection(w,z0,z3,t)
    r=render(calibration(k,e,H,W),*G)
    hole=(r['alpha']<.5)|(r['depth']<=.01)|(z<r['depth']-.005)
    reveal=geo['hidden']&hole
    A={j:(depth(n,j+str(v))[3]-z).abs()*1000. for j in ('first','alternative','interior','appearance')}
    assert all(torch.isfinite(a).all() for a in A.values())
    return dict(safe=geo['safe'],hidden=geo['hidden'],reveal=reveal,confidence=c,**A)
def seed_scene(n):
    w,z=scene(n);g=build(w,z['unchanged'])
    bank={v:read4(n,v,'null','24A2') for v in TARGETS}
    return w,z['unchanged'],g,bank
def extract(n,w,z0,G,Q):
    z3=depth(n,'base')[:3]
    for v,t in Q.items():
        maps=view(n,v,w,z0,z3,G,t);flags=maps['reveal']
        out={};pairs=[]
        for j,u in Q.items():
            if v==j:continue
            a=support(t,u)
            assert torch.equal(a['possible'].int(),a['hit'].int()+a['front'].int()+a['back'].int())
            for key,x in a.items():out[key]=out.get(key,0)+x.byte()
            pairs.append(dict(scan=n,cam=v,peer=j,**{k:int((flags&b).sum()) for k,b in a.items()}))
        maps.update(out)
        assert torch.all(maps['hit']<=7)
        C,num=label_graph(t[0].cpu().numpy(),flags.cpu().numpy())
        def count(x):return int((flags&x).sum())
        def avg(x):return float(x[flags].float().mean()) if flags.any() else 0.
        rec=dict(scan=n,cam=v,safe=int(maps['safe'].sum()),hidden=int(maps['hidden'].sum()),N=int(flags.sum()),
                 parts=num,c16=int((np.bincount(C[C>=0])>=16).sum()),support=count(out['hit']>=1),
                 confirm=count(out['hit']>=2),tight=count(out['tight']>=1),clash=count(out['front']>=1),
                 visible=count(out['px4']>=2),wide=count(out['baseline']>=1),multi=count(out['baseline']>=2),
                 **{k:avg(maps[k]) for k in ('first','alternative','interior','appearance','confidence')})
        yield v,dict(component=C,**{k:r.cpu().numpy() for k,r in maps.items()}),rec,pairs
@torch.no_grad()
def run(n,stage,prior):
    st=time.monotonic();precision();torch.set_num_threads(2);cv2.setNumThreads(1)
    d=out25(n,stage);w,z0,G,Q=seed_scene(n);sig=digest(G)
    files={};cur=[];p=[]
    for v,m,rec,pairs in extract(n,w,z0,G,Q):
        f=f'field{v}.npz';io.npz_atomic(d/f,**m);files[f]=io.sha(d/f)
        cur.append(rec);p.extend(pairs)
        table(d/'views.csv',cur);table(d/'pair.csv',p)
        io.put(d/'progress.json',dict(files=files,cam=v,parent=sig))
        print('VIEW',n,v,rec['N'],rec['support'],rec['multi'],round(time.monotonic()-st,2),flush=True)
    assert len(cur)==8 and len(p)==56
    for f in ['views.csv','pair.csv']:files[f]=io.sha(d/f)
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=prior,parent=sig,seconds=time.monotonic()-st,
      code=io.sha(Path(__file__)),thresholds_mm=[2,5,12,30],minpx=4,inputs=[int(x) for x in IDS]))
    print('DONE',n,sum(q['N'] for q in cur),sum(q['support'] for q in cur),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='25A1');a=p.parse_args()
    prior={k:lock24(k) for k in ['24A1','24A2']}
    for n in a.scan:run(n,a.out,prior)

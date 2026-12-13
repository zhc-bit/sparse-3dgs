"""22D2. Open the frozen acquisition union once, replay each budget in isolation."""
from .r22_propose import *
def preflight(stage,code):
    assert stage.isalnum()
    out={}
    for n in NS:
        d=folder('R22')/stage/f'scan{n}';p=d/'sealed.json'
        rec=io.read(p);assert rec['scan']==n and rec['code']==io.sha(Path(__file__).with_name(code))
        for f,h in rec['files'].items():io.verified(d/f,h)
        out[str(n)]=io.sha(p)
    return out
def held_rgb(n,v,kt,et):
    # Obtain the resized source photograph only. No three-input prediction is opened.
    images=[];src={}
    for other in IDS:
        if other==v:continue
        d=folder('R22')/'22A'/f'scan{n}';rec=io.read(d/'sealed.json')['frames'][f'p{other}_std']
        f=f'p{other}_std.npz';src[f]=rec['data']
        with np.load(io.verified(d/f,rec['data'])) as a:
            idx=list(a['views']).index(v)
            np.testing.assert_allclose(a['K_processed'][idx],kt,rtol=1.e-6,atol=.0002)
            np.testing.assert_allclose(a['w2c_input'][idx],et,atol=.000002)
            images.append(a['processed_rgb'][idx])
    np.testing.assert_array_equal(*images)
    return T(images[0])/255.,src
def surface(K,E,rgb,Z,decision):
    flag=expand(decision)
    z=torch.where(flag,Z[1],Z[0])
    G=fuse([form(z[i],K[i],E[i],rgb[i])[0] for i in range(2)])
    assert len(G[0])==2*H*W
    return z,G
def fold(d,reg,n,v):
    K,E,rgb,Z,src=pair(n,v)
    assert src==reg['inputs'][str(v)]
    f=f'p{v}.npz'
    with np.load(io.verified(d/f,reg['files'][f])) as a:
        assert list(a['order'])==list(POL)
        np.testing.assert_array_equal(a['views'],[x for x in IDS if x!=v])
        R=T(a['ranks'],torch.long);init=T(a['init'],torch.bool);cost=T(a['costs'])
        uv=T(a['xy']);mask=T(a['query'],torch.bool);nq=T(a['nq'],torch.long)
        assert torch.equal(nq,blocks(mask).sum(1))
        assert torch.equal(init,cost[0]-cost[1]>EPS)
        eligible=nq>=32
        assert torch.equal((R<N),eligible.expand_as(R))
        image,h=held_rgb(n,v,a['K'],a['E'])
    def read(i):
        a=uv[i];good=mask&expand(eligible)
        v=a[good]
        target=sample(image,v.view(-1,1,2)).squeeze(1)
        out=torch.zeros_like(mask,dtype=torch.float)
        out[good]=dist(target,rgb[good])
        return avg(out,good)
    measurement=torch.stack([read(i) for i in (0,1)])
    before=cost[0]-cost[1]
    def act(m,s=1.):
        delta=before+torch.where(m,s*(measurement[0]-measurement[1]),0.)
        accepted=torch.where(init,delta < -EPS,delta > EPS)&m
        return init^accepted
    bank=dict(std=init,first=torch.zeros_like(init),second=torch.ones_like(init),
              full=act(eligible),negative=act(eligible,-1.))
    chosen=dict(std=eligible&False,first=eligible&False,second=eligible&False,full=eligible,negative=eligible)
    for j,k in enumerate(POL):
        for b in (5,20):
            t=k+'_'+str(b);m=R[j]<(N*b+99)//100
            bank[t]=act(m);chosen[t]=m
            assert int(m.sum())==min((N*b+99)//100,int(eligible.sum()))
            if k=='conditional':
                bank['inverse_'+str(b)]=act(m,-1.)
                chosen['inverse_'+str(b)]=m
    rows=[];hashes={}
    for k,flag in bank.items():
        change=flag^init;m=chosen[k]
        if k not in ('first','second'):assert not bool((change&~m).any())
        z,G=surface(K,E,rgb,Z,flag);hashes[k]=digest(G)
        rows.append(dict(scan=n,fold=v,arm=k,selected=int(m.sum()),paid=int(nq[m].sum()),
            second=int(flag.sum()),changed=int(change.sum()),a2b=int((change&flag).sum()),
            b2a=int((change&init).sum()),deep=int(((z-torch.where(expand(init),Z[1],Z[0])).abs()>=.03).sum()),
            mm=float(((Z[1]-Z[0]).abs()*expand(change)).mean()*1000.),state=hashes[k]))
        del G
    return dict(actions=torch.stack(list(bank.values())).cpu().numpy(),names=np.array(list(bank)),
                read=measurement.cpu().numpy(),previous=cost.cpu().numpy(),eligible=eligible.cpu().numpy()),rows,h,hashes
@torch.no_grad()
def run(n,out,src,sigs):
    st=time.monotonic();assert out.isalnum()
    d=folder('R22')/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    a=folder('R22')/src/f'scan{n}';reg=io.read(io.verified(a/'sealed.json',sigs[str(n)]))
    rows=[];files={};inputs={};states={}
    for v in IDS:
        obj,r,h,sign=fold(a,reg,n,v)
        f=f'p{v}.npz';io.npz_atomic(d/f,**obj);files[f]=io.sha(d/f)
        inputs[str(v)]=h;states[str(v)]=sign
        rows.extend(r);table(d/'actions.csv',rows)
        io.put(d/'progress.json',dict(files=files,states=states))
        print('APPLY',n,v,len(r),r[3]['changed'],round(time.monotonic()-st,2),flush=True)
    files['actions.csv']=io.sha(d/'actions.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,inputs=inputs,states=states,src=src,prior=sigs,
        code=io.sha(Path(__file__)),seconds=time.monotonic()-st))
    print('DONE',n,len(rows),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    a.add_argument('--out',default='22D2');a.add_argument('--src',default='22D1');b=a.parse_args()
    sigs=preflight(b.src,'r22_propose.py');print('FROZEN',sigs,flush=True)
    for n in b.scan:run(n,b.out,b.src,sigs)

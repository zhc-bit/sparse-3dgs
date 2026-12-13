"""18C3a. Compare selectors with identical discrete displacement actions.
Every budget is matched over camera, sign, quarter-mm amplitude and depth boundary.
Training-time only. All nontrivial vertex endpoints are reused from the 18C2 one arm.
"""
from .r18_transport import *
from .r7_mesh import reproject
LABELS='peak forward other original backproject reverse shuffled bad random1 random2 random3'.split()
BUDGET=[25,50,75]

def reverse_read(d,back,u,v,t,shift):
    shape=t.shape;H,W=shape
    x=u.floor().long();y=v.floor().long();V=back.permute(1,2,0)
    peak,ix=back.max(0)
    mass=torch.zeros_like(u);cost=mass.clone();gain=mass.clone();error=mass.clone();gap=mass.clone()
    for dx in [0,1]:
        for dy in [0,1]:
            a=x+dx;b=y+dy
            ok=(a>=0)&(a<W)&(b>=0)&(b<H)&(t>.01)
            w=(1-(a-u).abs()).clamp_min(0)*(1-(b-v).abs()).clamp_min(0)
            a=a.clamp(0,W-1);b=b.clamp(0,H-1)
            q=(a+shift)%W
            id0=(t-d['direct'][b,a])*4000+48
            ok&=(id0>=0)&(id0<=96)&(peak[b,q]>-1.5)
            left=id0.floor().long().clamp(0,95)
            y1=torch.lerp(V[b,q,left],V[b,q,left+1],(id0-left).clamp(0,1))
            weight=w*ok
            mass+=weight;cost+=weight*(y1-peak[b,q]);gain+=weight*(y1-V[b,q,48])
            error+=weight*(id0-ix[b,q]).abs();gap+=weight*(id0-48).abs()
    # No reverse support places the vertex below any supported candidate.
    def normalize(v):return torch.where(mass>=.5,v/mass.clamp_min(.5),-1.e3)
    return normalize(cost+.5*gain),normalize(-error),normalize(-gap),mass
def score(cameras,curves,j,step):
    kk=[k for k in IDS if k!=j];c=cameras[j]
    result=[]
    for k in kk:
        d=cameras[k];f=curves[j,k];z=c['direct']+.001*step
        u,v,t=project(cross_model(c,d),z)
        pos=step*4+48;l=pos.floor().long()
        def read(i):return f.gather(0,i[None])[0]
        val=torch.lerp(read(l),read(l+1),pos-l)
        gain=torch.where(val>-1.5,val-f[48],-1.e3)
        rev,back,depth,supp=reverse_read(d,curves[k,j],u,v,t,0)
        sham=reverse_read(d,curves[k,j],u,v,t,37)[0]
        result.append(dict(peak=val,forward=gain,reverse=rev,backproject=back,original=depth,shuffled=sham))
    a,b=result;take=b['peak']>a['peak']
    out={k:torch.where(take,b[k],a[k]) for k in a}
    out['other']=torch.where(take,a['forward'],b['forward'])
    out['bad']=-out['reverse']
    assert (out['peak'][step.abs()>.05]>-1.5).all()
    return {k:v.cpu().numpy() for k,v in out.items()}
def by_block(group,rank,tie,pct):
    order=np.lexsort((tie,-rank,group))
    label=group[order]
    _,first,count=np.unique(label,return_index=True,return_counts=True)
    take=np.rint(count*pct/100.).astype(int)
    valid=np.arange(len(label))-np.repeat(first,count)<np.repeat(take,count)
    out=np.zeros(len(label),bool);out[order[valid]]=True
    assert np.array_equal(np.bincount(group[out],minlength=group.max()+1),
                          np.bincount(label[first],weights=take,minlength=group.max()+1))
    return out
def edge(z):
    a=np.pad(z,1,mode='edge')
    boxes=[abs(z-a[i:i+len(z),j:j+z.shape[1]])>.006 for i,j in [(0,1),(1,0),(2,1),(1,2)]]
    return np.logical_or.reduce(boxes)
def get_assets(n,stage='18C2'):
    r=folder('R18');d=r/stage/f'scan{n}';p=r/('6F'+stage)/'frozen.json'
    bank=io.read(p)[d.name];q=io.read(d/'sealed.json')
    assert q['bank']==bank
    X,T=original(bank['x_pair_mix']);Y,F=original(bank['one'])
    assert np.array_equal(T,F) and X.shape==Y.shape
    return X,T,Y,q,io.sha(p)
@torch.no_grad()
def run(n,out):
    t=time.monotonic();r=folder('R18');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    X,T,Y,q,h=get_assets(n);N=len(X)
    b=r/'18C2'/d.name
    p=r/'18C1R'/d.name;tag=io.read(io.verified(p/'sealed.json',q['source']))
    M,_,_,r11=origin(n);assert tag['source']==r11
    curves={(j,k):mean(torch.stack(list(likelihood(p,tag,j,k).values()))) for j in IDS for k in IDS if j!=k}
    rows=[];data={f'{label}_{pct}':np.zeros(N,bool) for pct in BUDGET for label in LABELS}
    allsel=np.zeros(N,bool);start=0;facestart=0
    for j in IDS:
        name=f'cam{j}.npz'
        with np.load(io.verified(b/name,q['files'][name])) as v:step=v['one']
        weights=score(M,curves,j,tensor(step,'cuda'))
        v=readmap(n,j);x,f=grid_mesh(v,v['direct'])
        end=start+len(x);b1=facestart+len(f)
        assert np.array_equal(f+start,T[facestart:b1])
        uv,_,val=reproject(v,x);assert val.all();i,jj=uv.T
        movement=step[jj,i];ed=edge(M[j]['direct'].cpu().numpy())[jj,i]
        idx=np.flatnonzero(abs(movement)>.05)
        eligible=idx+start;allsel[eligible]=True
        z=movement[idx]
        group=(np.floor(abs(z)*4+1.e-5).astype(int)*4+2*(z>0)+ed[idx])
        scores={name:val[jj[idx],i[idx]] for name,val in weights.items()}
        for ix,seed in enumerate([1891,1897,1913]):scores['random'+str(ix+1)]=np.random.default_rng(seed+100*n+j).random(len(idx))
        assert sorted(scores)==sorted(LABELS)
        tie=np.random.default_rng(n*100+j).random(len(idx))
        norm=1000.*np.linalg.norm(Y[eligible]-X[eligible],axis=1)
        assert np.all(norm>=abs(z)-.001)
        np.testing.assert_allclose((Y[eligible]-X[eligible])@v['w2c'][2,:3]*1000.,z,atol=.00005)
        for pct in BUDGET:
            ref=None
            for label in LABELS:
                rank=scores[label];assert np.isfinite(rank).all()
                k=label+'_'+str(pct);take=by_block(group,rank,tie,pct)
                data[k][eligible[take]]=True
                freq=np.bincount(group[take],minlength=64)
                if ref is None:ref=freq
                else:assert np.array_equal(freq,ref)
                m=np.zeros(len(x),bool);m[idx[take]]=True
                rows.append(dict(scan=n,cam=j,rule=label,arm=k,coverage=pct,candidates=len(idx),selected=int(take.sum()),
                    shift=float(abs(z[take]).sum()),distance=float(norm[take].sum()),positive=int((z[take]>0).sum()),
                    edge=int(ed[idx][take].sum()),faces=int(m[f].any(1).sum()),unavailable=int((scores['reverse'][take]<-500).sum())))
        table(d/'votes.csv',rows)
        print('LOCK',n,j,len(idx),int((scores['reverse']>-500).sum()),round(time.monotonic()-t,1),flush=True)
        start=end;facestart=b1
    assert np.array_equal(X[start:],Y[start:])
    for label in LABELS:
        for a,b in zip(BUDGET,BUDGET[1:]):assert not np.any(data[label+'_'+str(a)]&~data[label+'_'+str(b)])
    data['eligible']=allsel
    io.npz_atomic(d/'marks.npz',**{k:np.packbits(v) for k,v in data.items()})
    io.put(d/'sealed.json',dict(scan=n,source=h,point_count=N,bank=list(data),code=io.sha(Path(__file__)),
        files={k:io.sha(d/k) for k in ['marks.npz','votes.csv']},peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(data),len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    p=argparse.ArgumentParser();p.add_argument('--out',default='18C3');p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True)
    a=p.parse_args()
    for n in a.scan:run(n,a.out)

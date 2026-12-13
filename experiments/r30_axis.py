"""30A1. Matched pixel coordinates under changes of image axes, conditional on a plane warp.
No new optical centers. Preserve every proposal and the historical untransformed control.
"""
from .r27_match import *
from .r27_edges import line27
from hashlib import sha256

def out30(n,stage):
    assert stage.isalnum()
    d=folder('R30')/stage/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    return d
def b30(n,stage):return bundle23(n,stage,'R30')
def verified30(n,stage,f):
    d,q,h=b30(n,stage);return io.verified(d/f,q['files'][f])
def lock30(stage):
    pub={}
    for n in NS:
        d,q,h=b30(n,stage)
        for f,a in q['files'].items():io.verified(d/f,a)
        pub[str(n)]=h
    return pub
def permute(a,m,inv=False):
    # x is flipped before transpose. Inverse operations are in reverse order.
    if inv and (m&4):a=a.transpose(0,1)
    if m&1:a=a.flip(1)
    if m&2:a=a.flip(0)
    if not inv and (m&4):a=a.transpose(0,1)
    return a.contiguous()
def back_flow(f,m):
    f=permute(f,m,True)
    if m&4:f=f.flip(-1)
    return f*T([-1. if m&1 else 1.,-1. if m&2 else 1.])
def checks():
    g=xy(40,64);h,w=g.shape[:2]
    for m in range(8):
        pos=permute(g,m)
        torch.testing.assert_close(permute(pos,m,True),g,atol=0.,rtol=0.)
        for a,b in [(1,0),(0,1),(2,-1)]:
            df=torch.zeros_like(pos);df[:]=T([a,b])
            d=back_flow(df,m)
            t=pos.roll((-b,-a),(0,1))-pos
            torch.testing.assert_close(permute(t,m,True)[3:-3,3:-3],d[3:-3,3:-3],atol=0.,rtol=0.)
def read_edge(n,i,j,s,h):
    with np.load(verified27(n,'27A1',fname(i,j,s,h))) as q:
        return T(q['q']),T(q['inframe'],torch.bool)
def group_name(i,j,s,h):return f'edge_{i}_{j}_{s}_{h}.npz'
def collect(net,a,b,M,s):
    h,w=a.shape[:2];g=xy(h,w);u=mapxy(M,g/s)*s
    bp=torch.where(inside(u,h,w,0)[...,None],colorat(b,u),.5)
    for m in range(1,8):
        def inp(x):return (permute(x,m)*2.-1.).permute(2,0,1)[None].contiguous()
        flow=net(inp(a),inp(bp),num_flow_updates=12)[-1][0].permute(1,2,0)
        f=back_flow(flow,m)
        assert f.shape==g.shape and torch.isfinite(f).all()
        p=(g+f)[::s,::s].contiguous()/s
        q=mapxy(M,p)
        yield q,inside(p,H,W)&inside(q,H,W)
@torch.inference_mode()
def action(n,out,net):
    t=time.monotonic();d=out30(n,out);checks();torch.cuda.reset_peak_memory_stats()
    w=charts23(n,'full','23A2');K=T(w['K']);E=T(w['E']);assert list(w['ids'])==list(IDS)
    raw=images27(n);ref=bundle23(n,'23A2')[2];prev=b27(n,'27A1')
    assert prev[1]['charts']==ref and prev[1]['model']==SHA
    age=dict(scan=n,model=SHA,charts=ref,control=prev[2],code=io.sha(Path(__file__)),axes=8,images=HASHES[n][1:4])
    files={};rows=[]
    for s in LEVELS:
        g=xy(H*s,W*s)/(s*SCALE);img=[colorat(a,g) for a in raw]
        for i in range(3):
            for j in range(3):
                if i==j:continue
                P=transform(K[i],E[i],K[j],E[j],H,W)
                for h in DEPTHS:
                    f=group_name(i,j,s,h)
                    if (d/'progress.json').exists():
                        q=io.read(d/'progress.json')
                        if f in q['files']:
                            assert all(q[k]==v for k,v in age.items() if k!='images')
                            io.verified(d/f,q['files'][f]);files[f]=q['files'][f]
                            rows.extend(q['stats'][f]);continue
                    M=induced(K[i],E[i],K[j],E[j],h*.001)
                    a0,v0=read_edge(n,i,j,s,h);allq=[a0];valid=[v0]
                    for a,v in collect(net,img[i],img[j],M,s):allq.append(a);valid.append(v)
                    Q=torch.stack(allq);V=torch.stack(valid)
                    assert Q.shape==(8,H,W,2)
                    piece=[]
                    for m,(a,v) in enumerate(zip(Q,V)):
                        z,epi,sens,good=line27(P,a);b=v&good&(epi<=.75)
                        loss=(a-a0).norm(dim=-1);ok=b&v0
                        piece.append(dict(scan=n,origin=int(IDS[i]),dest=int(IDS[j]),scale=s,plane=h,axis=m,
                            bounded=int(v.sum()),good=int(b.sum()),agreement=int((ok&(loss<=.8)).sum()),
                            compared=int(ok.sum()),p50=float(loss[ok].median()) if ok.any() else None))
                    rows.extend(piece)
                    io.npz_atomic(d/f,q=Q.cpu().numpy(),v=V.cpu().numpy())
                    files[f]=io.sha(d/f)
                    table(d/'axis.csv',rows)
                    cache={group_name(i0,j0,int(r['scale']),int(r['plane'])):rows[a:a+8]
                           for a in range(0,len(rows),8) for r in [rows[a]]
                           for i0,j0 in [(list(IDS).index(r['origin']),list(IDS).index(r['dest']))]}
                    io.put(d/'progress.json',dict(**age,stats=cache,files=files,seconds=time.monotonic()-t))
                    print('AXIS',n,s,i,j,h,len(files),round(time.monotonic()-t,1),flush=True)
    assert len(files)==48 and len(rows)==384
    table(d/'axis.csv',rows);files['axis.csv']=io.sha(d/'axis.csv')
    io.put(d/'sealed.json',dict(**age,files=files,rows=len(rows),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t))
    print('DONE',n,len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',required=True,choices=NS)
    p.add_argument('--out',default='30A1');a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    net=getnet()
    for n in a.scan:action(n,a.out,net)

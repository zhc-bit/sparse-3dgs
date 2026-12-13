"""19E: Actual surfaces for full scoring. No post-hoc face selection."""
from .r19_select import *
from .r7_mesh import write_mesh
ARMS='allthree_phase allthree_cont allthree_meet allthree_ratio allthree_matchphase allthree_large combined_cont combined_phase'.split()
def checked(d,k,b,body,tails):
    b[k]=write_mesh(d/(k+'.ply'),[body,*tails])
    X,T=body
    m,S=tri(b[k]);del S
    x=np.asarray(m.vertices);f=np.asarray(m.triangles)
    assert np.array_equal(x[:len(X)],X) and np.array_equal(f[:len(T)],T)
    offset=len(X);begin=len(T)
    for v,w in tails:
        if not len(w):continue
        assert np.array_equal(x[offset:offset+len(v)],v)
        assert np.array_equal(f[begin:begin+len(w)]-offset,w)
        offset+=len(v);begin+=len(w)
    assert len(x)==offset and len(f)==begin
    io.put(d/'progress.json',b)
def run(n,src,out):
    torch.set_num_threads(2);t=time.monotonic();r=folder('R19');d=r/out/f'scan{n}'
    d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    v,M,tag,h=masks19(n,src);b=base(n);p=tag['parents']['flat'];body=original(p)
    for arm in ARMS:
        keep=M['flat'][arm]
        checked(d,arm,b,body,[compact(v['X'],v['F'][keep])])
        print('EXPORT',n,arm,b[arm]['faces'],round(time.monotonic()-t,1),flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,parent=p,source=h,files={},arms=ARMS,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(ARMS),round(time.monotonic()-t,2),flush=True)
def seal(out):
    r=folder('R19');dst=r/('6F'+out)/'frozen.json';assert not dst.exists()
    records={}
    for n in NS:
        name=f'scan{n}';d=r/out/name;q=io.read(d/'sealed.json');b=q['bank']
        assert q['scan']==n and all(b[k]==v for k,v in base(n).items())
        for f,h in q['files'].items():io.verified(d/f,h)
        for item in b.values():io.verified(scoped(item['path']),item['sha'])
        records[name]=b
        ctl=r/'controls'/name/'registered.json';old=io.read(folder('R6')/'controls'/name/'registered.json')
        if not ctl.exists():io.put(ctl,old)
        assert io.read(ctl)==old
    io.put(dst,records);print('SEALED',out,io.sha(dst),list(records[name]),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='19E1');p.add_argument('--source',default='19C1')
    p.add_argument('--scan',type=int,nargs='+',choices=NS);p.add_argument('--seal',action='store_true')
    a=p.parse_args()
    if a.seal:seal(a.out)
    else:
        for n in a.scan:run(n,a.source,a.out)

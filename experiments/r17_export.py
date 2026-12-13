"""17D3: Export actual selected triangle subsets; no label-based per-scene decisions."""
from .r17_arc import *
from .r7_mesh import write_mesh,merge
from .r9_connect import compact
ARMS={'front':('request',None),'longreal':(None,'real'),'longtilt':(None,'tilt'),
      'real':('real','real'),'request':('request','request'),'demand':('demand','demand'),
      'tilt':('tilt','tilt'),'hybrid':('request','tilt')}
def load(n,stage,keys):
    d=folder('R17')/stage/f'scan{n}'
    tag=io.read(d/'sealed.json')
    assert tag['parent']==parent(n)[0]
    tot=sum(r['faces'] for r in tag['splits'])
    with np.load(io.verified(d/'masks.npz',tag['files']['masks.npz'])) as q:
        masks={k:np.unpackbits(q[k],count=tot).astype(bool) for k in keys if k}
    start=0;out={k:[] for k in masks}
    for rec in tag['splits']:
        nm=rec['name']+'.npz'
        with np.load(io.verified(d/nm,tag['files'][nm])) as q:
            x,f=q['X'],q['F']
        assert len(f)==rec['faces']
        for k,v in masks.items():
            use=v[start:start+len(f)]
            if use.any():out[k].append(compact(x,f[use]))
        start+=len(f)
    for k,v in masks.items():assert sum(len(b[1]) for b in out[k])==v.sum()
    return out,io.sha(d/'sealed.json')
def base(n):
    b=io.read(folder('R11')/'6F11C2'/'frozen.json')[f'scan{n}']
    sub={k:b[k] for k in ['A0','clean','x_pair_mix','x_raw_one']}
    for r in sub.values():io.verified(scoped(r['path']),r['sha'])
    return sub
def original(b):
    m,s=tri(b);del s
    return (np.asarray(m.vertices).copy(),np.asarray(m.triangles).copy())
def run(n):
    t=time.monotonic();d=folder('R17')/'17D3'/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    b=base(n);src=original(b['x_pair_mix'])
    B,ab=load(n,'17B2',set(u for u,v in ARMS.values()));C,ac=load(n,'17C1',set(v for u,v in ARMS.values()))
    for k,(first,second) in ARMS.items():
        tail=(B[first] if first else [])+(C[second] if second else [])
        b[k]=write_mesh(d/(k+'.ply'),[src,*tail])
        m,S=tri(b[k]);del S
        assert np.array_equal(np.asarray(m.vertices)[:len(src[0])],src[0])
        assert np.array_equal(np.asarray(m.triangles)[:len(src[1])],src[1])
        assert b[k]['faces']==len(src[1])+sum(len(a[1]) for a in tail)
        del m
        io.put(d/'progress.json',b)
        print('EXPORT',n,k,b[k]['faces'],round(time.monotonic()-t,2),flush=True)
    io.put(d/'sealed.json',dict(scan=n,bank=b,arms=ARMS,B=ab,C=ac,code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(ARMS),round(time.monotonic()-t,2),flush=True)
def seal(stage='17D3'):
    r=folder('R17');dst=r/('6F'+stage)/'frozen.json'
    assert not dst.exists()
    rows={}
    for n in NS:
        name=f'scan{n}';p=r/stage/name
        z=io.read(p/'sealed.json');assert z['scan']==n
        b=z['bank'];assert all(b[k]==v for k,v in base(n).items())
        for item in b.values():io.verified(scoped(item['path']),item['sha'])
        if rows:assert set(next(iter(rows.values())))==set(b)
        q=r/'controls'/name/'registered.json';orig=folder('R6')/'controls'/name/'registered.json'
        if not q.exists():io.put(q,io.read(orig))
        assert io.read(q)==io.read(orig)
        rows[name]=b
    io.put(dst,rows);print('SEALED',stage,io.sha(dst),list(b),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',type=int,nargs='+',choices=NS);a.add_argument('--seal',action='store_true')
    a.add_argument('--stage',default='17D3');p=a.parse_args()
    if p.seal:seal(p.stage)
    else:
        for n in p.scan:run(n)

"""48B: matched 47C6 split, all eight source-only fields and mesh exports.
Original 47C6 movement and front identities are mandatory. No access to scoring
assets at prediction time. ETH3D mesh positions in normalized unit; divide by unit.
"""
import r48_factor as B
from r48_factor import *
import r48_front as F
PROT=R.base(46)/'results/46VEX-six/p1/protocol22121836'
XLOCK='363e3ba7c7cc81addca841d924b5ef4fe3f67e0fb6a5114480b1f59854ac7d47'
OLD=PROT.parent/'factor22121836/d1'
verified_old=read(OLD/'lock/verified.json',XLOCK)['request']
for name,h in verified_old['code'].items():R.match(PROT/name,h)
sys.path.insert(0,str(PROT))
import factor_common as X
U=X.U
NAMES=X.NAMES
ROOT=J/'results/48B-ETH'
VERSION=sha(Path(__file__).resolve())
def build_front(name,trip,profile,original,d,config):
    if (d/'verified.json').exists():
        R.verify(d,config);w=load(d/'evidence.npz')
    else:
        d.mkdir(exist_ok=True,parents=True)
        model,api,_=k.setup();net=k.getnet();k.reset39();torch.cuda.reset_peak_memory_stats();t=N.sync()
        raw={};links={};edges=[];order=[];pairs={}
        net0,warp0,evid0=front.run_network39,front.readwarp,front.prepare_evidence39
        def network(m,a,tr,rows,hook):
            def capture(r,ii,res):
                hook(r,ii,res)
                for key,x in r.items():raw[f'p{len(order)}_{key}']=np.asarray(x).copy()
                order.append(dict(order=list(ii),res=res))
            return net0(m,a,tr,rows,capture)
        def warp(*a):
            q,valid=warp0(*a);edges.append((q,valid));return q,valid
        def evidence(w,signals):
            pairs.update(signals);return evid0(w,signals)
        with patch.object(front,'run_network39',network),patch.object(front,'readwarp',warp),patch.object(front,'prepare_evidence39',evidence):
            w,summary,peak=N.estimate(trip,api,model,net,None,d)
        sec=N.sync()-t;assert len(order)==8 and len(edges)==len(pairs)==6
        assert sig(w)==original['front'],[v for v in w if k.rawsha(w[v])!=original['front'][v]]
        del net,model;gc.collect()
        K0,E,z=map(k.T,(w['K'],w['E'],w['z']))
        with torch.no_grad():
            for (i,j),(q,valid) in zip(permutations(range(3),2),edges):
                P=front.geometry32(K0,E,i,j,z)
                center,u,v,t0=front.axis(P,z[i])
                for key,x in dict(q=q,valid=valid,epi=((q-center)*v).sum(-1),t0=t0,**pairs[i,j]).items():links[f'e{i}{j}_{key}']=k.arr(x)
        save(d/'evidence.npz',**w);save(d/'depth8.npz',**raw);save(d/'pairs.npz',**links)
        R.put(d/'orders.json',order)
        R.seal(d,config,allfiles(d),seconds=sec,summary=summary,peak=peak,front=sig(w))
    assert sig(w)==original['front']
    print('INPUT_EXACT',name,sha(d/'verified.json'),flush=True)
    return w
def build(scene,lock):
    d=ROOT/scene
    req0,trip,K0,E,q,_=X.state(scene)
    parent=U.P2/scene/'paired';R.match(parent/'verified.json',lock['pins'][scene])
    orig=R.verify(parent,req0)
    r=dict(scene=scene,scan=scene,old=lock['pins'][scene],program=VERSION,profile=req0['profile'],backend=B.PROGRAM,
           unit=req0['unit'],border='47C6 reduced 2.499->2.5 all cells',seed=601,source=req0['names'][:3])
    if (d/'sealed.json').exists():
        t=read(d/'sealed.json');assert t['request']==r
        for tag,h in t['cells'].items():R.match(d/tag/'verified.json',h);R.verify(d/tag)
        return
    R.put(d/'request.json',r)
    w=build_front(scene,trip,req0['profile'],orig,d/'inputs',r)
    np.testing.assert_allclose(w['K'],K0[:3],rtol=0,atol=.0005);np.testing.assert_allclose(w['E'],E[:3],rtol=0,atol=1.e-7)
    with np.load(parent/'initial.npz',allow_pickle=False) as f:
        assert all(k.rawsha(f[t])==orig['front'][t] for t in ('K','E','center'))
        moved=f['move'].copy()
    assert k.rawsha(moved)==orig['motion']['z']
    prop={'0':dict(z=w['center']),'1':dict(z=moved)}
    goals=original(w);cells={}
    def cell(tag):
        m,t,s=tag
        a=step if s=='1' else prop[m]
        oracle=step if t=='1' else goals
        data=dict(z=a['z'],target=oracle['target'],mask=oracle['mask'])
        with patch.object(U.A,'assemble',U.reduced),patch.object(D,'identity',lambda:req0['profile']):
            cells[tag]=field(trip,w,data,d/tag,dict(r,cell=tag,snapshot=sha(d/('snapshot'+m)/'verified.json') if t+s!='00' else None))
        assert sig(w)==orig['front'] and k.rawsha(moved)==orig['motion']['z']
    cell('000');cell('100')
    for m in '01':
        step,_=snapshot(trip,w,prop[m],d/('snapshot'+m),dict(r,M=m))
        for suffix in ('01','10','11'):cell(m+suffix)
    proof=check_cells(cells)
    assert tuple(cells)==SCHEDULE
    old=OLD/scene/'frozen';R.match(old/'verified.json',verified_old['pins'][scene])
    traces=R.verify(old)['branches']
    comparison={}
    for a,b in [('010','C0'),('011','C1'),('110','M0'),('111','K5r')]:
        tr=traces[b]['trace'];obs=cells[a]['request']['data'];q=read(d/f'snapshot{a[0]}/verified.json')
        comparison[a]=dict(old=b,initial=k.rawsha(prop[a[0]]['z'])==tr['initial'],solution=q['hashes']['z']==tr['solution'],
            mask=obs['mask']==tr['mask'],target=obs['target']==tr['target'],used=obs['z']==tr['used'])
        assert comparison[a]['initial']
    R.put(d/'sealed.json',dict(request=r,proof=proof,cells={a:sha(d/a/'verified.json') for a in SCHEDULE},old=comparison,
            snapshots=[sha(d/f'snapshot{m}/verified.json') for m in '01'],front=sha(d/'inputs/verified.json')))
    print('ETH-CELLS',scene,*[sum(v is True for v in c.values()) for c in comparison.values()],sha(d/'sealed.json'),flush=True)
def main():
    lock=X.check()
    R.put(ROOT/'plan.json',dict(backend=B.PROGRAM,program=VERSION,code=U.CODE,primary=X.PIN,source=XLOCK,names=list(NAMES),arms=list(SCHEDULE),no_new_motion=True))
    for name in NAMES:build(name,lock);gc.collect()
    R.put(ROOT/'sealed.json',{name:sha(ROOT/name/'sealed.json') for name in NAMES})
    print('ETH-LOCKED',sha(ROOT/'sealed.json'),flush=True)
if __name__=='__main__':main()

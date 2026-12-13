"""22C2. Serialize trained joint endpoints, freeze and check both tangent frames."""
from .r22_fit import *
from .r22_evaluate import make

def reconstruct(w,state,d,cache):
    if 'binding' not in state:return make(w,state)
    name=state['z']
    base=w['Z'][state['binding']];rgb=T(w['rgb'])/255.
    if state['hascolor']:
        with np.load(io.verified(d/(name+'.npz'),state['sha'])) as z:rgb=T(z['rgb'])
    K=w['K'];E=w['E'];colors=[]
    if state['mode']=='frozen':
        if state['binding'] not in cache:
            g=fuse([form(base[j],K[j],E[j],T(w['rgb'][j])/255.)[0] for j in range(len(K))])
            centers=T(np.stack([-e[:3,3]@e[:3,:3] for e in E]))
            dx=(g[0].reshape(len(K),-1,3)-centers[:,None,:])/T(base).reshape(len(K),-1,1)*.001
            cache[state['binding']]=(g,dx.reshape(-1,3))
        (x,q,s,_,a),dx=cache[state['binding']]
        with np.load(io.verified(d/(name+'.npz'),state['sha'])) as z:delta=T(z['delta'])
        return (x+delta.reshape(-1,1)*dx,q,s,rgb.reshape(-1,3),a)
    return fuse([form(w['Z'][name][j],K[j],E[j],rgb[j])[0] for j in range(len(K))])
@torch.no_grad()
def bind(n,out,src='22C1',start='c3'):
    t=time.monotonic();r=folder('R22');d=r/out/f'scan{n}';d.mkdir(exist_ok=True,parents=True)
    if (d/'sealed.json').exists():raise FileExistsError(d)
    p=r/src/f'scan{n}';m=io.read(p/'sealed.json');assert m['scan']==n
    w=charts(n,'full','22B3');b=io.read(r/'22B3'/f'scan{n}'/'sealed.json')
    z0=w['Z'][start];zfix=w['Z']['fix25']
    w['Z']={'std':z0,'fix25':zfix}
    state={};files={};rows=[]
    for k in m['arms']:
        a=p/k;v=io.read(io.verified(a/'done.json',m['files'][k+'/done.json']))
        for f,h in v['files'].items():io.verified(a/f,h)
        assert v['identity']['scan']==n and v['identity']['arm']==k
        with np.load(a/'state.npz') as q:
            delta=q['delta'];col=q['rgb']
        z=z0+.001*delta
        assert np.isfinite(z).all() and np.all(z>.01) and np.isfinite(col).all()
        if k=='paint':np.testing.assert_array_equal(z,z0)
        w['Z'][k]=z
        change=not np.array_equal(col,w['rgb'].astype(np.float32)/np.float32(255))
        info=dict(delta=delta)
        if change:info['rgb']=col
        io.npz_atomic(d/(k+'.npz'),**info);files[k+'.npz']=io.sha(d/(k+'.npz'))
        for mode in ('refresh','frozen'):
            s=k if mode=='refresh' else 'lock_'+k
            state['full_'+s]=dict(binding='std',z=k,hascolor=change,mode=mode,sha=files[k+'.npz'])
    for k in ('std','fix25'):
        state['full_'+k]=dict(z=k,foot=.66,flat=False)
    files['full.npz']=encode(d,'full',w);cache={}
    rc=[calibration(K,E,*z0.shape[1:]) for K,E in zip(w['K'],w['E'])]
    for k,rule in state.items():
        key=k[5:];g=reconstruct(w,rule,d,cache);rule.update(state=digest(g),N=len(g[0]))
        if key in ('std','fix25'):assert rule['state']==b['states']['full_'+(start if key=='std' else 'fix25')]['state']
        for j,v in enumerate(w['ids']):
            rows.append(dict(scan=n,arm=key,view=int(v),**stats(render(rc[j],*g),T(w['rgb'][j])/255.,T(z0[j]))))
        print('BIND',n,key,round(np.mean([x['psnr'] for x in rows[-3:]]),5),round(time.monotonic()-t,1),flush=True)
        table(d/'source.csv',rows)
    files['source.csv']=io.sha(d/'source.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,prior=io.sha(p/'sealed.json'),stage=src,reference=start,states=state,
        code=io.sha(Path(__file__)),surfel=io.sha(Path(__file__).with_name('r22_surfel.py')),seconds=time.monotonic()-t))
    print('DONE',n,len(state),len(rows),round(time.monotonic()-t,1),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',required=True,choices=NS,type=int)
    p.add_argument('--out',default='22C2');p.add_argument('--src',default='22C1');p.add_argument('--start',default='c3')
    a=p.parse_args()
    for n in a.scan:bind(n,a.out,a.src,a.start)

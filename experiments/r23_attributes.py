"""23D1. Freeze the full factorial of real positions, tangent rotations and footprint scales.
Each component is an actual Gaussian parameter. No evaluation data in this module.
"""
from .r23_route import *
from .r23_correct import readfile
SOURCES={'original':'23C2','adjusted':'23C4b'}
POLICIES={'original':'23C1','adjusted':'23C4a'}
CODES=tuple('b'+format(i,'03b') for i in range(8))+('transport','local','thin')
def opacity(g):
    return (*g[:4],torch.full_like(g[4],.55))
def attributes(w,z,z0,base):
    # Form geometric derivatives from the measured edit, without touching the colors.
    G=build(w,z)
    v=(z-z0)*1000.
    good=z0>.01
    for _ in range(3):v=smooth(v,good,z0)
    S=build(w,z0+.001*v)
    assert torch.equal(base[3],G[3]) and torch.equal(base[4],G[4])
    out={k:tuple(G[j] if b=='1' else base[j] for j,b in enumerate(k[1:]))+base[3:] for k in CODES[:8]}
    out.update(transport=(G[0],S[1],S[2],*G[3:]),local=S,thin=opacity(G))
    assert tuple(out)==CODES
    return out
def getbase(n):
    w=charts23(n,'full','23A2')
    z0=T(w['Z']['half']);g=build(w,z0)
    return w,z0,g
def list_states(n,w,z0,g):
    for label,stage in SOURCES.items():
        a,q,h=bundle23(n,stage);p,c,s=bundle23(n,POLICIES[label])
        assert q['context']['choices'][str(n)]==s
        assert q['context']['initial']==digest(g)==q['states']['full_std']['state']
        for v in TARGETS:
            u=readfile(a,q,v,'actual')
            x=attributes(w,z0+.001*u,z0,g)
            assert q['states']['full_cam'+str(v)]['state']==digest(x['b111'])
            yield label,v,x
@torch.no_grad()
def run(n,out):
    t=time.monotonic();precision();torch.set_num_threads(2)
    d=output(n,out);w,z0,g=getbase(n)
    ref={'normal':digest(g),'thin':digest(opacity(g))}
    for k,v in attributes(w,z0,z0,g).items():assert digest(v)==ref['thin' if k=='thin' else 'normal'],k
    prior={s:bundle23(n,s)[2] for s in [*SOURCES.values(),*POLICIES.values(),'23A2']}
    rows=[];traces=[];rgb=T(w['rgb'])/255.
    camera=[calibration(k,e,H,W) for k,e in zip(w['K'],w['E'])]
    for label,v,X in list_states(n,w,z0,g):
        for name,obj in X.items():
            info=dict(scan=n,mode=label,cam=v,attribute=name)
            rows.append(dict(**info,N=len(obj[0]),state=digest(obj)))
            for i,j in enumerate(IDS):
                a=stats(render(camera[i],*obj),rgb[i],z0[i])
                traces.append(dict(**info,view=int(j),**a))
        table(d/'states.csv',rows);table(d/'source.csv',traces)
        print('FREEZE',n,label,v,len(rows),round(time.monotonic()-t,2),flush=True)
    assert len(rows)==2*len(TARGETS)*len(CODES)
    io.put(d/'sealed.json',dict(scan=n,prior=prior,code=io.sha(Path(__file__)),base=ref,
           files={f:io.sha(d/f) for f in ('states.csv','source.csv')},seconds=time.monotonic()-t))
    print('DONE',n,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='23D1');a=p.parse_args()
    for n in a.scan:run(n,a.out)

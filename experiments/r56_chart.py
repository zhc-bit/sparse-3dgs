"""R56A: decouple the depth at which stereo is measured and its use as
a geometric reference in S. Work in absolute camera depth. Four source-only
development crosses, no support tuning or selection.
"""
import sys,torch
from pathlib import Path
from r53_diffuse import build,sha,J,R,read,load,B,T,k,solve
from r53_build import A,PIN
from r55_original import origin
P=sha(Path(__file__).resolve());TAGS=['CA','AC','UA','AU']
def sources(n,w,src,u,v,b):
    a,y,d=origin(n,src)
    root=B.BASE/f'scan{n}'
    link=read(src/'sealed.json',read(A.ROOT/'dev-sealed.json',PIN)[str(n)])['request']['parent']
    ref=read(root/'sealed.json',link)
    h=root/'snapshot0';R.match(h/'verified.json',ref['snapshots']['0']);R.verify(h)
    R.match(root/'011/verified.json',ref['cells']['011'])
    data=load(h/'update.npz');obs=load(h/'measurement.npz')
    assert B.sig(data)==R.verify(root/'011')['request']['data']
    packs=dict(A=(dict(z=w['center']),data,obs),C=(a,y,d),U=(u,v,b))
    for name,(move,state,o) in packs.items():
        dz=T(o['d']);m=T(o['valid']).bool()
        z,t,valid,counts=k.refine39(0,w,move,dict(cycle=dz,cycle_valid=m),[])
        for x,l in zip((z,t,valid),('z','target','mask')):assert torch.equal(x,T(state[l],x.dtype)),(n,name,l)
        assert R.verify(h)['request']['proposal']==k.rawsha(w['center'])
    return packs
def transport(src,dst,obs):
    # z is stored in metres. Keep the sub-mm movement in FP64 for the conversion.
    mask=T(obs['valid']).bool()
    source=T(src['z']).double()*1000.;end=T(dst['z']).double()*1000.
    y=source+T(obs['d']).double()
    shift=torch.where(mask,y-end,0.).float()
    e=float((y-end-shift.double()).abs()[mask].max());assert e<1.e-5
    return shift,mask,e
def maker(n,trip,w,src,u,v,b):
    packs=sources(n,w,src,u,v,b)
    results={};details={}
    for tag in TAGS:
        f,state,obs=packs[tag[0]];g,_,_=packs[tag[1]]
        dz,mask,e=transport(f,g,obs)
        response,tr=solve(w,g,dz,mask);z=T(g['z'])+.001*response
        data=dict(state,z=k.arr(z))
        assert state['mask'] is data['mask'] and state['target'] is data['target']
        logs=dict(n=int(mask.sum()),outside=int((dz.abs()>12).sum()),atcap=int((response.abs()>=12.).sum()),
                  max_input=float(dz.abs().max()),conversion=e,step=float(response.abs().mean()),
                  change=float((1000.*(z-T(state['z']))).abs().mean()))
        results[tag]=(data,logs)
        details[tag]=dict(info=logs,observed=k.rawsha(obs['d']),valid=k.rawsha(obs['valid']),ref=k.rawsha(g['z']),
                          search=k.rawsha(f['z']),record=B.sig(data),trace=tr)
    print('SWAP',n,[(t,x[1]['outside'],x[1]['atcap']) for t,x in results.items()],flush=True)
    return results,details
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R56A',P,TAGS,maker,'A=D7, C=trained, U=scaled. First character fixes reads and T. Second fixes S reference and edges. No selection.','56limitA',2800000000)

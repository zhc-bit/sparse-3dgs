"""24D2. Frozen update on the historical 24 clips, independent exposures with counterfactual time controls."""
from .r24_vfront import *
OP=('layer','move')
TESTS=tuple(k+'_'+mode for k in BLOCKS for mode in OP)
def camera_states(n,v,record,src,w,G,z0,z3):
    inputs={};renders={};actions=[]
    for name in BLOCKS:
        q=record[v,name]
        if int(q['used']):
            with np.load(valid24(n,src,q['file'])) as f:
                Z=T(f['z']);K=f['K'][3];E=f['E'][3];rgb=T(f['rgb'])/255.
                inputs[name]=(Z,T(f['confidence'][3]),rgb,K,E)
    for name in BLOCKS:
        q=record[v,name]
        blank=name in ('command_replay','replay')
        tag=dict(scan=n,seed=int(q['seed']),motion=q['motion'],frame=int(q['frame']),cam=v,pose=q['pose'],used=int(q['used']),
              valid=int(q['valid']),availability='parent' if not int(q['used']) else ('replay' if blank else 'video'),
              readout=name,frame_source=int(q['source']))
        if name not in inputs:
            assert tag['pose']=='fit' and not tag['valid']
            for op in OP:yield dict(**tag,op=op,arm=name+'_'+op,added=0,eligible=0,move=0.,over5=0),G
            continue
        Z,c,rgb,K,E=inputs[name]
        base=inputs['replay' if tag['pose']=='fit' else 'command_replay']
        np.testing.assert_array_equal(K,base[-2]);np.testing.assert_array_equal(E,base[-1])
        if tag['pose'] not in renders:
            renders[tag['pose']]=render(calibration(K,E,H,W),*G)
        prev=renders[tag['pose']]
        geo=projection(w,z0,z3,(Z[3],c,rgb,K,E))
        hidden=geo['hidden'].clone();hidden[:,:X0]=False;hidden[:,X0+H:]=False
        reveal=hidden&((prev['alpha']<.5)|(prev['depth']<=.01)|(Z[3]<prev['depth']-.005))
        size=int(reveal.sum());eligible=int(hidden.sum())
        if size:
            g=form(Z[3],K,E,rgb)[0];new=tuple(x[reveal.flatten()] for x in g)
            assert len(new[0])==size
            obj=fuse([G,new])
        else:obj=G
        yield dict(**tag,op='layer',arm=name+'_layer',added=size,eligible=eligible,move=0.,over5=0),obj
        delta=.5*plane(signal(Z,base[0],z0).clamp(-12.,12.),z0)
        if blank:
            assert int((delta!=0.).sum())==0
            moved=G
        else:moved=build(w,z0+delta*.001)
        yield dict(**tag,op='move',arm=name+'_move',added=0,eligible=eligible,move=float(delta.abs().mean()),
            over5=int((delta.abs()>5.).sum())),moved
def bank(n,src):
    w,z=scene(n);z0=z['unchanged'];z3=depth(n,'base')[:3]
    G=build(w,z0);D=rows(valid24(n,src,'readout.csv'))
    record={(int(x['cam']),x['arm']):x for x in D}
    assert len(record)==len(D)==144
    yield dict(scan=n,seed=-1,motion='none',frame=-1,cam=-1,pose='none',used=0,valid=0,availability='parent',
          readout='none',frame_source=-1,op='none',arm='std',added=0,eligible=0,move=0.,over5=0),G
    for v in sorted({int(r['cam']) for r in D}):
        yield from camera_states(n,v,record,src,w,G,z0,z3)
@torch.no_grad()
def commit(n,out,src,prior):
    t=time.monotonic();torch.set_num_threads(2);precision();d=outdir(n,out)
    w,z=scene(n);z0=z['unchanged'];N=int(z0.numel())
    cameras=[calibration(k,e,H,W) for k,e in zip(w['K'],w['E'])]
    rgb=T(w['rgb'])/255.;signs=[];source=[];checks={}
    for r,g in bank(n,src):
        h=digest(g);v=r['cam']
        assert len(g[0])==N+r['added']
        if v<0:
            assert h==b24(n,'24A1')[1]['states']['unchanged']
            start=[render(cam,*g) for cam in cameras];reference=h
        if r['availability']=='parent' or (r['op']=='move' and r['availability']=='replay') or (r['op']=='layer' and not r['added']):
            assert h==reference
        if r['frame']==3 and r['readout'] in ('play','first'):
            k=(v,r['op'])
            if k not in checks:checks[k]=h
            assert h==checks[k]
        signs.append(dict(**r,N=len(g[0]),state=h))
        for j,a in enumerate(IDS):
            p=start[j];cur=render(cameras[j],*g)
            ok=(p['depth']>.01)&(p['alpha']>=.5)
            new=(cur['depth']>.01)&(cur['alpha']>=.5)
            change=(cur['depth']-p['depth'])*1000.
            source.append(dict(**r,view=int(a),move20=int((ok&((change.abs()>20.)|~new)).sum()),
                early5=int((ok&(change< -5.)).sum()),changed_rgb=float((p['rgb']-cur['rgb']).abs().mean()),
                **stats(cur,rgb[j],z0[j])))
        if r['arm']==TESTS[-1]:
            table(d/'states.csv',signs);table(d/'source.csv',source)
            io.put(d/'progress.json',dict(scan=n,cam=v,count=len(signs),prior=prior))
            print('STATE',n,v,len(signs),round(time.monotonic()-t,2),flush=True)
    assert len(checks)==12 and len(signs)==1+24*len(TESTS) and len(source)==3*len(signs)
    io.put(d/'sealed.json',dict(scan=n,prior=prior,src=src,files={f:io.sha(d/f) for f in ('states.csv','source.csv')},
         arms=list(TESTS),code=io.sha(Path(__file__)),seconds=time.monotonic()-t))
    print('DONE',n,len(signs),len(source),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24D2');p.add_argument('--src',default='24D1')
    a=p.parse_args();prior=lock24(a.src)
    for n in a.scan:commit(n,a.out,a.src,prior)


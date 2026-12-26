"""Within-ray path diagnostics at fixed pre-fit extinction (Risk4 initial .24/.86).
All classifications are made after the prediction seals. No stage pseudo-truth is trained.
"""
from r48_depth import *
import r48_depth as D
from experiments import r39_field as W
SELF=Path(__file__).resolve()
PATH=['raw','center','motion','solve','fitted']
CMP=[*zip(PATH,PATH[1:]),('raw','fitted'),('center','fitted'),('solve','oldT'),('oldT','fitted')]
def optics(g):
    a=g['axis'].new_tensor([.24,.86])
    assert g['axis'].shape==(1016064,2)
    return dict(g,axis=a[None].expand_as(g['axis']).contiguous())
def fixed(w,z):
    H=W.build(w,k.T(z))
    return optics(dict(xyz=H[0],quat=H[1],scale=H[2],reference=W.reference_cam(w,H),axis=H[0].new_empty((1016064,2))))
def hitpath(n,v,y,lab,depths):
    m=groups(lab)
    a=torch.stack(list(m.values())).double()
    good=torch.stack([(depths[t]-y).abs()<=5 for t in PATH])
    first=torch.full_like(good[0],-1,dtype=torch.int16)
    last=first.clone()
    for j,b in enumerate(good):
        first[(first<0)&~b]=j
        changed=~b if j==0 else (good[j-1]&~b)
        last[changed]=j
    bad=~good[-1]
    assert (first<0).eq(good.all(0)).all() and (last[bad]>=0).all()
    fields={'end_wrong':bad,'always_correct':first<0,'never_correct':~good.any(0),'end_wrong20':(depths['fitted']-y).abs()>20}
    for j,t in enumerate(PATH):
        fields['first_'+t]=first==j
        fields['remain_'+t]=(first==j)&bad
        fields['last_'+t]=(last==j)&bad
        fields['last20_'+t]=(last==j)&fields['end_wrong20']
    count=(a@torch.stack(list(fields.values())).double().T).round().long().cpu().numpy()
    rows=[]
    for name,total,row in zip(m,a.sum(1).tolist(),count):
        out=dict(scan=n,camera=v,part=name,n=int(total),**dict(zip(fields,row.tolist())))
        assert out['always_correct']+sum(out['first_'+t] for t in PATH)==out['n']
        for col in ['last_','remain_']:assert sum(out[col+t] for t in PATH)==out['end_wrong']
        rows.append(out)
    return rows
def stage(n,pack,req):
    tic=time.monotonic();d=OUT/'stage'/f'scan{n}';a=OUT/'field'/f'scan{n}'
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req)
    _,w,sig=B.inputs(n);R.verify(a)
    bank,_=E.A.E.bank(n);f={t:M.fetched(pack[t][n][1],pack[t][n][0]['model']) for t in ['000','100','101','111']}
    assert all(torch.equal(f['111'].geo[t],f['101'].geo[t]) for t in ('xyz','quat','scale','reference'))
    pre=dict(raw=fixed(w,w['z']),center=optics(f['000'].geo),motion=optics(f['100'].geo),solve=optics(f['111'].geo))
    hashes={(r['tag'],r['camera']):r for r in table(a/'hash.csv')}
    color=k.T(w['rgb']).reshape(-1,3)/255.
    rows=[];pairs=[];path=[];maps=[]
    for v,kv,e,im,y,s in bank:
        valid=y>0;idx=valid.reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        with np.load(a/f'labels{v}.npz') as z:
            label=k.T(z['label'],torch.uint8)
            assert np.array_equal(z['valid'],np.packbits(valid.cpu().numpy()))
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        depth={}
        for t,g in pre.items():
            with M.strict():r=eng.render(Q.uniform(g,color),view)
            depth[t]=states(r,idx)
        for key,tag in [('fitted','111'),('oldT','101')]:
            r=render(f[tag],view)
            assert all(hashes[tag,str(v)][t]==V.msha(r[t]) for t in ('z','alpha','id'))
            depth[key]=states(r,idx)
        row,tr=reduce(n,v,truth,label,depth,'stage',list(depth),CMP)
        rows.extend(row);pairs.extend(tr)
        path.extend(hitpath(n,v,truth,label,depth))
        # Two bits per stage: correct, too near, too far, uncovered.
        code=torch.zeros_like(truth,dtype=torch.int16)
        for tag in list(PATH)+['oldT']:
            q=depth[tag]-truth
            flag=(q< -5).short()+2*(q>5).short()+(~q.isfinite()).short()
            code=code*4+flag
        with R.produce(d/f'path{v}.npz') as h:np.savez_compressed(h,path=code.cpu().numpy())
        maps.append(dict(scan=n,camera=v,truth=len(idx),id=V.msha(code)))
    for name,vals in [('depth',rows),('transition',pairs),('path',path),('map',maps)]:R.table(d/(name+'.csv'),vals)
    R.seal(d,req,B.allfiles(d),front=sig,seconds=time.monotonic()-tic)
    R.verify(d,req);print('STAGE',n,round(time.monotonic()-tic,1),sha(d/'verified.json'),flush=True)
@torch.no_grad()
def main(group):
    eng.setup();torch.set_num_threads(2)
    inputs,pack=data(group)
    for n in sets[group]:
        base=OUT/'field'/f'scan{n}/verified.json'
        while not base.is_file():
            if (J/'logs/48Df.rc').exists():raise RuntimeError('field pending')
            time.sleep(3)
        req=dict(scan=n,program=sha(SELF),readout=sha(D.HERE),labels=sha(base),locks=inputs,axis=[.24,.86],
                 stages=PATH+['oldT'],code='base 4 MSB to LSB, 0 correct 1 near 2 late 3 miss')
        stage(n,pack,req);gc.collect();torch.cuda.empty_cache()
    R.put(OUT/f'stage-{group}.json',{str(n):sha(OUT/f'stage/scan{n}/verified.json') for n in sets[group]})
    print('DONE',group,'stage',flush=True)
if __name__=='__main__':main(*sys.argv[1:])

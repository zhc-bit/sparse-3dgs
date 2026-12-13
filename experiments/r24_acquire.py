"""24B2. Run individual additional real frames only after all source-only decisions.
Matched mismatch uses exactly one image acquired from the other pose of each pair.
"""
from .r24_front import *
from .r23_pool import META
from .r23_pair import rows
def verify(src):
    sig=lock24(src)
    for n in NS:
        d,q,h=b24(n,src);assert h==sig[str(n)]
        assert q['code']==io.sha(Path(__file__).with_name('r24_response.py'))
        assert q['prior'][str(n)]==b24(n,'24A2')[2]
        choices=rows(d/'choices.csv')
        assert len([x for x in choices if x['method']=='risk20'])==4 and len(rows(d/'scores.csv'))==8
    return sig
def acquire(n,out,model,api,sigs):
    t=time.monotonic();d=outdir(n,out);orig=originals(n);files={};records=[]
    source,ref,sign=bundle23(n,'23A0')
    assert ref['cam']==HASHES[n][0]
    with np.load(valid24(n,'24A2','base.npz')) as b:zprev=b['z'].copy()
    for j,v in enumerate(TARGETS):
        k,e=calib(n,v);k=np.diag([1./SCALE,1./SCALE,1.])@k
        for case,physical in [('real',v),('mismatch',TARGETS[j^1])]:
            fn=f'{physical:06d}.png';assert ref['files'][fn]==META[str(n)][str(physical)][0]
            path=io.verified(scoped(source/fn),ref['files'][fn])
            a,r=infer(n,model,api,orig,(k,e,str(path)))
            a['physical']=np.array(physical);a['provided']=np.array(v)
            save(d,f'{case}{v}.npz',n,v,case,a,dict(**r,physical=physical,sha=ref['files'][fn]),zprev,records,files)
    assert len(records)==16
    for v in TARGETS:
        with np.load(d/f'real{v}.npz') as p,np.load(d/f'mismatch{TARGETS[TARGETS.index(v)^1]}.npz') as u:
            np.testing.assert_array_equal(p['rgb'],u['rgb'])
            assert p['physical']==u['physical'] and p['provided']!=u['provided']
    files['records.csv']=io.sha(d/'records.csv')
    io.put(d/'sealed.json',dict(scan=n,source=sign,prior=sigs,files=files,code=io.sha(Path(__file__)),
        estimator=io.sha(Path(__file__).with_name('r24_front.py')),upstream=base.UPSTREAM_SHA,
        model=base.FILES,seconds=time.monotonic()-t))
    print('DONE',n,len(records),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--out',default='24B2');p.add_argument('--src',default='24B1');a=p.parse_args()
    sigs=verify(a.src);print('LOCK',sigs,flush=True)
    model,api,_=setup();precision();torch.set_num_threads(2)
    for n in a.scan:acquire(n,a.out,model,api,sigs)

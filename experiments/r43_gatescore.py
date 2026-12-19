"""Isolated 43F post-seal evaluation with fixed, parent-assigned pixel strata.
Only the extra partitions of the pre-existing R43 meter change.
"""
import argparse
from unittest.mock import patch
import numpy as np
def labels(ids,flags):
    n=len(flags['G'])
    assert ids.ndim==1 and ids.size and ids.min()>=-1 and ids.max()<n
    z=ids>=0
    active={key:np.zeros(len(ids),dtype=bool) for key in 'GDRM'}
    for key,m in active.items():
        assert flags[key].shape==(n,) and flags[key].dtype==bool
        m[z]=flags[key][ids[z]]
        assert not (m&~active['G']).any()
    a=active['G'];sel=active['D']
    # Keep unassigned, other, G-only and D separate, including zero bins.
    i=z.astype('u1')+a.astype('u1')+sel.astype('u1')
    result={'gate':(i,('unassigned','ineligible','eligible_other','selected'))}
    for key in ('R','M'):
        x=active[key]
        t=np.where(a,2+sel.astype('u1')+2*x.astype('u1'),z.astype('u1')).astype('u1')
        result['gate_'+key]=(t,('unassigned','ineligible','neither','D_only','control_only','both'))
    return result
def get(book,n):
    from . import r43_record as rec,r43_submit as sub
    scene=book['scenes'][str(n)];c=scene['candidates']
    assert len(c)==8
    p=rec.path('43F-mask-'+book['request']['bank'],n,'K')
    proof=rec.verify(p);digest=rec.sha(p/'verified.json')
    assert proof['request']['inputs']['base_file']==scene['base']['field']
    with np.load(p/'flags.npz',allow_pickle=False) as fp:
        masks={k:np.unpackbits(fp[k],count=proof['counts']['total']).astype(bool) for k in 'GDRM'}
    for key,v in c.items():
        o=rec.read(sub.resolve(v['proof']),v['receipt'])
        assert o['request']['gate']==digest and o['diagnostics']['active']==int(masks[o['request']['stratum']].sum())
    return masks
def evaluate(tag,scans):
    from . import r43_score as score,r43_submit as sub,r43_record as rec,r43_points as sh
    data=sub.book_read(tag);assert data['request']['arm']=='K'
    score.precise();score.renderer.check_id()
    original=score.regions;meta=rec.metadata
    def metadata(*args):return meta(*args,__file__)
    for n in scans:
        masks=get(data,n)
        def attach(info,y,im,sets,ref,obs,zone):
            f,b=original(info,y,im,sets,ref,obs,zone)
            ids=score.arr(ref['id'])[score.arr(sets['fg'][0])].astype('i8')
            f.update(labels(ids,masks))
            return f,b
        with patch.object(score,'regions',attach),patch.object(rec,'metadata',metadata):
            score.score(n,data,None)
def test():
    flags={'G':[0,1,1,1,1],'D':[0,0,0,1,1],'R':[0,1,0,0,1],'M':[0,0,1,1,0]}
    ids=np.arange(-1,5)
    out=labels(ids,{k:np.array(t,bool) for k,t in flags.items()})
    assert out['gate'][0].tolist()==[0,1,2,2,3,3]
    assert out['gate_R'][0].tolist()==[0,1,4,2,3,5]
    assert out['gate_M'][0].tolist()==[0,1,2,4,5,3]
    print('LABELS43F OK',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag');p.add_argument('--test',action='store_true')
    p.add_argument('--scan',nargs='+',type=int,choices=(24,37,40,106))
    a=p.parse_args()
    if a.test:test()
    else:
        assert a.scan and a.tag and a.tag.isalnum()
        evaluate(a.tag,a.scan)

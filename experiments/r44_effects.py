"""Score-only transition counts. Numpy so every category can be independently tested.
Input depths are metres, truth is millimetres. Zero depth is no median return.
Record only the actually changed rays here, not an oracle on all feasible actions.
"""
import numpy as np

def transitions(label,y,z0,z,i0,i,uid,layer):
    a=np.asarray(label);y=np.asarray(y,dtype='f8')
    assert a.ndim==1 and len(y)>0 and a.min()>=0 and a.max()<6
    assert all(x.shape==y.shape for x in (a,z0,z,i0,i))
    assert np.isfinite(y).all() and y.min()>0
    assert all(np.isfinite(x).all() and (x>=0).all() for x in (z,z0))
    assert np.array_equal(i>=0,z>.01) and np.array_equal(i0>=0,z0>.01)
    assert len(uid)==len(layer) and i.max()<len(uid) and i.min()>=-1 and i0.min()>=-1
    p0=i0>=0;p=i>=0
    who=np.where(p,uid[i],-1)
    added=p&(layer[i]!=0)
    m=z.astype('f8')*1000.-y;m0=z0.astype('f8')*1000.-y
    b=np.where(p0,abs(m0),np.inf);x=np.where(p,abs(m),np.inf)
    harm=(b<=5)&(x>5);fix=(b>5)&(x<=5)
    touch=z!=z0;changed=who!=i0
    fields=dict(n=np.ones_like(p),changed=changed,zchanged=touch,new_layer=added,
              gained=~p0&p,lost=p0&~p,miss=~p,empty0=~p0,correct5=x<=5,correct5_old=b<=5,
              H5=harm,H20=(b<=20)&(x>20),repair5=fix,repair20=(b>20)&(x<=20),
              repair5_added=fix&added,repair5_old=fix&~added,repair5_void=fix&~p0,
              gain_bad=~p0&p&(x>5),lost_good=harm&~p,spoiled_by_added=harm&added,
              exposed_good=fix&~added&changed,rebalanced=fix&~changed,
              early20=p&(m< -20),late20=p&(m>20),early5=p&(m< -5),late5=p&(m>5))
    def group(x,integer):
        t=np.bincount(a,weights=np.asarray(x,dtype='f8'),minlength=6)
        return t.astype('i8') if integer else t
    counts={k:group(v,True) for k,v in fields.items()}
    for t in (5,200):
        for name,v in [('L',x),('old_L',b),('changed_old_L',np.where(touch,b,0.))]:
            counts[name+str(t)]=group(np.minimum(t,v),False)
    assert np.array_equal(counts['correct5']-counts['correct5_old'],counts['repair5']-counts['H5'])
    assert np.array_equal(counts['repair5_added']+counts['repair5_old'],counts['repair5'])
    assert np.array_equal(counts['miss']-counts['empty0'],counts['lost']-counts['gained'])
    assert np.all(counts['old_L200']-counts['L200']<=counts['changed_old_L200']+1.e-6)
    return [{k:v[j].item() for k,v in counts.items()} for j in range(6)]

def reduce(rows):
    assert rows
    totals={k:sum(q[k] for q in rows) for k in rows[0] if k not in ('zone','camera','scan','arm','omega')}
    n=totals['n']
    return dict(**{k:x/n if n else None for k,x in totals.items() if k!='n'},n=n,
               net5=(totals['repair5']-totals['H5'])/n if n else None,
               changed_fraction200=totals['changed_old_L200']/totals['old_L200'] if totals['old_L200'] else None)

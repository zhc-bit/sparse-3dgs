"""R54C. Decompose width-5 support and separate support size from source
location. Two filled arms share a complete unmodified width-7 core.
"""
import sys,torch
from pathlib import Path
from r54_aperture import aperture,refine,build,sha,A
P=sha(Path(__file__).resolve());TAGS=['Fine','Count','Small']
def compare(n,c,s,w):
    d,m=c;y,small=s;z,wide=w
    a=small&~m;pool=(small|wide)&~m
    take=torch.zeros_like(a);rng=torch.Generator(device=m.device).manual_seed(540207+n)
    for i in range(3):
        v=pool[i].flatten().nonzero().flatten()
        sample=v[torch.randperm(len(v),generator=rng,device=v.device)[:int(a[i].sum())]]
        take[i].view(-1)[sample]=True
    assert not (take&~pool).any() and torch.equal(take.sum((1,2)),a.sum((1,2)))
    p=torch.where(small,y,z)
    def union(g):
        v=m|g;t=torch.where(g,p,d)
        assert torch.equal(t[m],d[m]) and not (m&~v).any()
        return dict(cycle=torch.where(v,t,0.),cycle_valid=v)
    vals={'Fine':union(a),'Count':union(take),'Small':dict(cycle=y,cycle_valid=small)}
    return vals,dict(added=int(a.sum()),per_view=a.sum((1,2)).tolist(),overlap=int((a&take).sum()),
       pool=int(pool.sum()),seed=540207+n)
def make(n,trip,w,src,u,v,b):
    obs,diag=compare(n,*aperture(trip,w,u,b))
    print('FINE',n,diag,flush=True)
    values,history=refine(n,w,u,b,obs);history['sample']=diag
    return values,history
if __name__=='__main__':
    assert __debug__ and sys.argv[1:]==['build']
    build('R54C',P,TAGS,make,'Width 5 extension only vs same count of observed pool by source (preferring 5 where both) vs width 5 instead.','54limitC',2010000000)

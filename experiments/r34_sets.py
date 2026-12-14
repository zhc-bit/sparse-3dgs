"""Local conflict sets. A switch replaces old by new atomically, never both at once.
These finite tests have no dependency on the CUDA renderer or any benchmark.
"""
import math,itertools,random
def replay(stream,mask):
    T=1.;c=0.;z=0.
    for g,a,r,d in stream:
        if g and bool(mask&(1<<(abs(g)-1)))!=(g>0):continue
        if a<1/255:continue
        v=T*(1.-a)
        if v<1.e-4:break
        if T>.5:z=d
        c+=T*a*r
        T=v
    return z if 1.-T>=.5 else 0.,1.-T,c
def remove(fail,n):
    assert 0 not in fail
    blocked=0
    for u in range(1,1<<n):
        if u in fail and not u&blocked:blocked|=1<<(u.bit_length()-1)
    return blocked
def check_sets(trials=240,seed=34030):
    # Each move is a deletion and insertion. New events can be outside this ray.
    stream=[(-1,.16,.7,1),(-2,.16,.2,1),(0,.43,.4,1.2),(0,.81,.1,2)]
    assert [replay(stream,r)[0] for r in range(4)]==[1.2,1.2,1.2,2]
    # Both on gives original depth, but the 'insert in front' switch alone fails.
    other=[(1,.40,.3,.70),(-2,.26,.9,.8),(0,.60,.4,1.2)]
    assert [replay(other,r)[0] for r in range(4)]==[1.2,.8,1.2,1.2]
    rnd=random.Random(seed)
    values=dict(trials=trials,enumerated=0,checked=0,joint=0,cancel=0,safe=0)
    for ii in range(trials):
        n=rnd.randint(2,7)
        def point(g):
            return (g,rnd.uniform(.002,.86),rnd.random(),rnd.uniform(.3,1.9))
        global_veto=0;cases=[]
        for ray in range(3):
            s=[point(0) for i in range(rnd.randint(2,11))]
            s+=[point(i*j) for i in range(1,n+1) for j in [-1,1] if rnd.random()>.32]
            s.sort(key=lambda q:q[-1]+.05*rnd.random())
            db,ab,cb=replay(s,0);fail=set()
            for mask in range(1<<n):
                d,a,c=replay(s,mask)
                if abs(d-db)>.0025 or abs(c-cb)>.04 or abs(a-ab)>.10:fail.add(mask)
                values['enumerated']+=1
            assert 0 not in fail
            ok=sum(1<<i for i in range(n) if (1<<i) not in fail)
            if ok in fail:values['joint']+=1
            if fail and ((1<<n)-1) not in fail:values['cancel']+=1
            veto=remove(fail,n);global_veto|=veto;cases.append(fail)
            for u in range(1<<n):
                if not u&veto:assert u not in fail
                values['checked']+=1
        for u in range(1<<n):
            if not u&global_veto:
                assert not any(u in f for f in cases)
                values['safe']+=int(u!=0)
    assert values['joint'] and values['cancel'] and values['safe']
    return values
if __name__=='__main__':print(check_sets())

"""R35A. Independent scalar check of coupled old/new event replacement.
No Torch, data or external benchmarks. All opacities include their screen footprint.
An ID is an original physical sample. The low bit is its old/new state.
"""
import math,itertools,json,random
TOL=1e-4/(1.-.86)
def events(values,mode):
    for slot,op,cost in values:
        if slot%2==mode.get(slot//2,0) and op>=1./255:yield op,cost

def integrate(values,mode,stop):
    T=1.;loss=0.
    for a,c in events(values,mode):
        if stop and T*(1.-a)<1.e-4:break
        loss+=T*a*c;T*=1.-a
    return loss+T

def changes(values):
    # Adjacent and non-adjacent events are treated identically.
    t=1.;prefix=[];suffix=[0.]*len(values);pos={};m={}
    for j,(i,a,c) in enumerate(values):
        assert i not in pos and 0<=a<=.86 and 0<=c<=1.
        pos[i]=j;prefix.append(t)
        if i%2==0 and a>=1./255:t*=1.-a
    b=1.
    for j in reversed(range(len(values))):
        i,a,c=values[j];a=a if a>=1./255 else 0.
        suffix[j]=b;d=prefix[j]*a*(c-b)
        m[i]=d if i%2 else -d
        if i%2==0:b=a*c+(1.-a)*b
    r={}
    for k in set(i//2 for i in pos):
        q,w=2*k,2*k+1
        independent=m.get(q,0.)+m.get(w,0.);pair=independent
        if q in pos and w in pos:
            old=values[pos[q]][1];new=values[pos[w]][1]
            old=old if old>=1./255 else 0.
            new=new if new>=1./255 else 0.
            pair=(m[q]+m[w]/(1.-old) if pos[q]<pos[w] else m[w]+(1.-new)*m[q])
        r[k]=(pair,independent)
    return b,r

def cases(seed=35017):
    # Every support pattern and order of two hypotheses for each of two points.
    for count in range(5):
        for ids in itertools.permutations(range(4),count):
            for op in itertools.product([0.,1./255,.39,.86],repeat=count):
                yield list(zip(ids,op,[(.05,.27,.86,.02)[k] for k in ids]))
    rng=random.Random(seed)
    for count in [1,2,3,6,13,37,65]:
        for i in range(44):
            ids=list(range(2*count));rng.shuffle(ids)
            yield [(k,rng.uniform(.0001,.86),rng.random()) for k in ids if rng.random()>.2]
    yield [(j,.86,j%3*.5) for j in range(64)]
    yield [(0,.63,.42),(1,.63,.42)]
    yield [(0,.8,.2),(2,.75,.15),(3,.4,.35),(1,.8,.2)]
    yield [(0,.6,0.),(1,.82,1.),(2,.4,0.),(3,.61,1.)]

    # Added stress case. Both marginal switches reduce the loss but the batch is harmful.
    yield [(1,.4,.4),(3,.3,.1),(0,.6,.5),(2,.6,.4)]

def audit():
    rays=total=wrong=sign=flip=0;err=fail=bad=joint=0.;example=None
    unsafe=None;harm=0
    for v in cases():
        b,d=changes(v);t=integrate(v,{},False);baseline=integrate(v,{},True)
        rays+=1;err=max(err,abs(b-t));fail=max(fail,abs(t-baseline))
        for k,(pair,solo) in d.items():
            a=integrate(v,{k:1},False);y=integrate(v,{k:1},True)
            err=max(err,abs(pair-(a-t)));bad=max(bad,abs(solo-(a-t)))
            fail=max(fail,abs(a-y),abs(y-baseline-pair)/2)
            wrong+=int(abs(solo-pair)>1.e-7)
            sign+=int(solo*pair<0 and min(abs(solo),abs(pair))>1.e-7)
            flip+=int(k*2 in [x[0] for x in v] and k*2+1 in [x[0] for x in v])
            total+=1
        if len(d)>1:
            change=integrate(v,dict.fromkeys(d,1),False)-t
            error=abs(sum(x[0] for x in d.values())-change)
            if error>joint:
                joint=error
                if len(v)<=5:example=dict(events=v,separate=[x[0] for x in d.values()],actual=change)
            picked={j:1 for j,x in d.items() if x[0]<-1.e-7}
            dif=integrate(v,picked,False)-t
            if dif>1.e-7 and picked:
                harm+=1
                if unsafe is None or len(v)<len(unsafe['events']):
                    unsafe=dict(events=v,deltas={j:d[j][0] for j in picked},actual=dif)
    assert err<2.e-14 and fail<=TOL+2.e-14
    assert wrong and sign and joint>.01 and example and harm
    assert changes([(0,.63,.42),(1,.63,.42)])[1][0][0]==0.
    return dict(rays=rays,tests=total,both=flip,max_error=err,max_censor=fail,bound=TOL,
        independent_error=bad,independent_wrong=wrong,opposite=sign,nonadditive=joint,
        nonadditive_example=example,harmful_batch=harm,harmful_example=unsafe)
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,allow_nan=False))
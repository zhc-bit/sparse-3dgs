"""35C3. Exhaustive check of the optical budget for mutually exclusive variants."""
import json,itertools,random,math

def composite(events,code,beta=1.,stop=False):
    t,c,depth=1.,0.,-1
    for j,(key,k,a,w) in enumerate(events):
        if key>=0:
            if code[key]!=k:continue
            a*=beta
        if a<1./255:continue
        q=t*(1.-a)
        if stop and q<.0001:break
        c+=t*a*w
        if t>.5>=q:depth=j
        t=q
    return t,c,depth

def certificate(events,n,B=.01):
    v=[[[0.,0.] for _ in range(2)] for j in range(n)]
    u=1.;limit=None
    for key,k,a,w in events:
        if a<1./255:continue
        if key<0:
            t=u*(1.-a)
            if u>.5>=t:limit=math.log(2.*u)
            u=t
        else:v[key][k]=[-math.log1p(-a) if u>.5 else 0.,u*a]
    if limit is None:limit=math.log(2.*u)
    cap=[max(0.,limit-.0005),B-1.e-6]
    y=[sum(max(t[0][j],t[1][j]) for t in v) for j in (0,1)]
    joint=[sum(t[0][j]+t[1][j] for t in v) for j in (0,1)]
    bound=min([1.]+[a/b for a,b in zip(cap,y) if b>0.])
    return v,cap,y,joint,bound

def prove(seed=3503):
    rng=random.Random(seed);nr=0;count=0;zero=tight=slack=0;maxc=0.;gap=0.
    for n in (1,2,3,4):
        choices=list(itertools.product((-1,0,1),repeat=n))
        for i in range(250):
            e=[(-1,-1,rng.uniform(.003,.86),rng.random()) for _ in range(rng.randrange(0,18))]
            e+=[(j,k,rng.uniform(.002,.86),rng.random()) for j in range(n) for k in (0,1) if rng.random()<.85]
            rng.shuffle(e)
            v,cap,y,both,b=certificate(e,n);nr+=1;zero+=int(b==0)
            slack+=int(max(a-x for a,x in zip(both,y))>1.e-5)
            x=[0.,0.]
            base=composite(e,(-1,)*n,stop=True)
            for code in choices:
                count+=1
                for j in (0,1):
                    val=sum(v[l][k][j] for l,k in enumerate(code) if k>=0)
                    x[j]=max(x[j],val)
                out=composite(e,code,b,True)
                assert out[2]==base[2]
                cost=max(abs(out[1]-base[1]),abs(out[0]-base[0]))
                maxc=max(maxc,cost)
                assert cost<=.01+2.e-4/.14+1.e-12
            gap=max(gap,max(abs(a-d) for a,d in zip(x,y)))
            assert gap<=1.e-12 and all(a<=d+1.e-12 for a,d in zip(y,both))
            tight+=int(y[0]>cap[0] or y[1]>cap[1])
    return dict(rays=nr,choices=count,empty=zero,over=tight,strict=slack,err=gap,max_delta=maxc,seed=seed)

if __name__=='__main__':print(json.dumps(prove(),sort_keys=True))

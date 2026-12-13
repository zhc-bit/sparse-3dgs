"""26C1/C2. Source-only route scores before reading a real fourth image. Privileged measurements only."""
from .r24_actions import *
from .r26_field import smooth as ridge
from .r26_source import b26,verified26,out26,lock26
NAMES='direct recover reject eqrecover eqreject complement constant shuffle variance negative half'.split()
def bases(n):
    with np.load(verified26(n,'26A2','effects.npz')) as p:
        return T(p['X']),T(p['valid'],torch.bool),T(p['sd'])
def adjust(y,z,stats):
    X,valid,sd=stats
    raw=.5*plane(y.clamp(-12,12),z)
    predict=lambda x:torch.where(valid,ridge(raw,x,valid).clamp(-6.,6.),raw)
    u=predict(X);other=predict(X.roll((H//2,W//2),dims=(1,2)))
    residual=torch.where(valid,raw-u,raw).clamp(-6,6)
    null=predict(torch.ones_like(X[...,:1])*10)
    a=dict(direct=raw,recover=u,reject=residual,eqrecover=energy(u,raw),eqreject=energy(residual,raw),
         complement=torch.where(valid,(raw+u).clamp(-6,6),raw),constant=null,shuffle=other,
         variance=torch.where(valid,raw/(1+(sd/5)**2),raw),negative=-u,half=.5*raw)
    for b,t in [('recover','eqrecover'),('reject','eqreject')]:
        assert float((a[b].abs().mean()-a[t].abs().mean()).abs())<.0001
    assert list(a)==NAMES
    return a
def source26(n,out):
    d=out26(n,out);start=time.monotonic();w,z=scene(n);z0=z['unchanged'];st=bases(n)
    priors={k:b24(n,k)[2] for k in ['24A1','24A2','24B1']};priors['26A2']=b26(n,'26A2')[2]
    held=z['interior'];refs=proxies(w);G=build(w,z0);Q=build(w,held)
    ref=[view(G,r) for r in refs];truth=[view(Q,r) for r in refs]
    base=measure(ref,truth)
    scores=[];audit=[];files={}
    simple={int(r['cam']):r for r in rows(valid24(n,'24B1','scores.csv'))}
    for j,v in enumerate(TARGETS):
        null=depth(n,'unchanged'+str(v))
        actions={k:adjust(signal(depth(n,k+str(v)),null,z0),z0,st) for k in ('interior','appearance')}
        score=dict(scan=n,pair=j//2,cam=v,**{k:float(simple[v][k]) for k in ['risk20','coverage','parallax','previous']})
        cur={}
        for k in NAMES:
            vals={}
            for kind,t in actions.items():
                u=t[k];g=build(w,z0+.001*u)
                m=[view(g,r) for r in refs]
                gain=base-measure(m,truth) if kind=='interior' else -measure(m,ref)
                chk=(z0-held)*1000. if kind=='interior' else torch.zeros_like(z0)
                m0=(chk.abs()-(chk+u).abs()).mean()
                audit.append(dict(scan=n,cam=v,condition=kind,arm=k,action=checksum(u),state=digest(g),
                        move=float(u.abs().mean()),r20=float(gain[0]),r200=float(gain[1]),net5=float(gain[2]),source=float(m0)))
                vals[kind]=float(gain[0]);cur[kind+'_'+k]=u.cpu().numpy()
            score['net_'+k]=sum(vals.values());score['geom_'+k]=vals['interior']
        scores.append(score);f='response'+str(v)+'.npz';io.npz_atomic(d/f,**cur);files[f]=io.sha(d/f)
        table(d/'audit.csv',audit);table(d/'scores.csv',scores);io.put(d/'progress.json',dict(files=files,cam=v))
        print('ROUTE',n,v,len(audit),round(score['net_recover'],6),round(time.monotonic()-start,2),flush=True)
    take=rank(n,scores);table(d/'choices.csv',take)
    for fn in ['scores.csv','audit.csv','choices.csv']:files[fn]=io.sha(d/fn)
    io.put(d/'sealed.json',dict(scan=n,code=io.sha(Path(__file__)),files=files,inputs=priors,
          arms=NAMES,seconds=time.monotonic()-start))
    print('DONE',n,len(take),len(audit),flush=True)
def actual26(n,src,out,prior):
    start=time.monotonic();d=out26(n,out);w,z=scene(n);z0=z['unchanged'];st=bases(n)
    _,q,h=b26(n,src);assert prior[str(n)]==h and q['code']==io.sha(Path(__file__))
    assert q['inputs']['26A2']==b26(n,'26A2')[2]
    arms=[t+k for t in ('real_','wrong_') for k in NAMES];aux=[]
    def gen():
        yield -1,dict(std=z0)
        for v in TARGETS:
            bank={};null=depth(n,'unchanged'+str(v))
            for pref,cond in [('real_','real'),('wrong_','mismatch')]:
                obs=depth(n,cond+str(v),'24B2')
                y=signal(obs,null,z0)
                a=adjust(y,z0,st)
                if pref=='real_':
                    with np.load(valid24(n,'24B3','states'+str(v)+'.npz')) as prior24:
                        np.testing.assert_array_equal(prior24['direct'],(z0+.001*a['direct']).cpu().numpy())
                for k,u in a.items():
                    bank[pref+k]=z0+.001*u
                    aux.append(dict(scan=n,cam=v,arm=pref+k,cos=float(F.cosine_similarity(a['direct'].flatten(),u.flatten(),dim=0)),
                           motion=float(u.abs().mean()),sign=float((a['direct']*u>0.).float().mean())))
            yield v,bank
    sign,files=runstates(n,d,w,z0,gen(),set(),aux,prior)
    assert len(sign)==177
    io.put(d/'sealed.json',dict(scan=n,src=src,prior=prior,files=files,arms=arms,shared=['std'],extra=b24(n,'24B2')[2],
       anchor=b24(n,'24B3')[2],code=io.sha(Path(__file__)),seconds=time.monotonic()-start))
    print('DONE',n,len(sign),flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--scan',nargs='+',required=True,type=int,choices=NS)
    a.add_argument('--src',default='26C1');a.add_argument('--out',required=True);a.add_argument('--actual',action='store_true')
    u=a.parse_args();precision();torch.set_num_threads(2)
    if u.actual:prior=lock26(u.src)
    with torch.no_grad():
        for n in u.scan:
            if u.actual:actual26(n,u.src,u.out,prior)
            else:source26(n,u.out)

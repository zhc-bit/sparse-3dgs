"""23C4b. Additional real observations for mechanism calibration only.
Does not feed any new photo back to the three-view track. All cameras are independent.
"""
from .r23_correct import *
from .r23_pool import META
import csv
def verify_all(src):
    signatures={}
    for i in NS:
        a,l,h=bundle23(i,src)
        assert len(l['targets'])==8 and l['targets']==list(TARGETS)
        assert l['code']==io.sha(Path(__file__).with_name('r23_correct.py'))
        for f,x in l['files'].items():io.verified(a/f,x)
        with (a/'choices.csv').open() as fh:t=list(csv.DictReader(fh))
        assert len(t)==len(METHODS)*len(PAIRS)
        assert all({int(u['pair']) for u in t if u['method']==k}==set(range(len(PAIRS))) for k in METHODS)
        signatures[str(i)]=h
    return signatures
@torch.no_grad()
def run(n,out,src,signatures):
    t=time.monotonic();precision();torch.set_num_threads(2)
    d=output(n,out);f,l,h=bundle23(n,src)
    assert signatures[str(n)]==h
    w,Z,K,E,a,z0,G,s,q,idx=initial(n,l['source'])
    assert idx==l['base'] and digest(G)==l['states']['unchanged']
    # The additional pool is opened only after every paired choice has been verified.
    path,photo,sign=bundle23(n,'23A0');assert photo['cam']==HASHES[n][0]
    old,plan,sign0=bundle23(n,'23C1')
    early,act,sign1=bundle23(n,'23C2')
    assert sign0==l['prior'] and act['context']['choices'][str(n)]==sign0
    assert act['context']['initial']==digest(G)
    rows=[];obs=[];actions=[];extras=[];displacement=[]
    zc={'std':z0.cpu().numpy()}
    for j,v in enumerate(TARGETS):
        cam=calib(n,v);r=calibration(*cam,H,W)
        curr=render(r,*G)
        P,m,p=observer(w,K,E,z0,cam,curr)
        png=f'{v:06d}.png'
        assert photo['files'][png]==META[str(n)][str(v)][0]
        b=sampler(readgray(path/png,photo['files'][png]),xy(H,W)/SCALE).contiguous()
        null=gray(curr)
        ref=vol(a,null,z0,P);c=vol(a,b,z0,P)
        u=change(c,ref,z0,m);raw=change(c,ref,z0,m,False)
        assert change(ref,ref,z0,m).count_nonzero()==0
        sham=readfile(old,plan,v,'unchanged')
        input_u=readfile(early,act,v,'actual')
        assert torch.equal(input_u,reader(a,b,z0,P,m)[0])
        assert torch.equal(sham,reader(a,null,z0,P,m)[0])
        delta=(input_u-sham).clamp(-6.,6.)
        veto=torch.where(sham.abs()<=.5,input_u,0.)
        # Match total movement without exceeding 6mm on a ray, regardless of its sign.
        lo=0.;hi=64.;target=float(u.abs().mean())
        for _ in range(24):
            scale=(lo+hi)*.5
            if float((input_u.abs()*scale).clamp_max(6.).mean())<target:lo=scale
            else:hi=scale
        scaled=(input_u*hi).clamp(-6.,6.)
        cand=dict(cam=u,rev=-u,sham=sham,delta=delta,veto=veto,overlap=raw,matched=scaled)
        for key,x in cand.items():
            assert float(x.abs().max())<6.001
            displacement.append(dict(scan=n,cam=v,method=key,move=float(x.abs().mean()),
                target=target,active=int((x.abs()>.5).sum()),cos=float(F.cosine_similarity(x.flatten(),input_u.flatten(),dim=0)),
                scale=hi if key=='matched' else 1.,action=checksum(x)))
            zc[key+str(v)]=(z0+.001*x).cpu().numpy()
        assert len(zc)==1+7*(j+1)
        info=[dict(scan=n,cam=v,view=int(IDS[i]),accepted=int((u[i].abs()>.001).sum()),avg=float(u[i].abs().mean()),
                   null=int((sham[i].abs()>.001).sum()),original=int((input_u[i].abs()>.001).sum())) for i in range(3)]
        rows.extend(info)
        table(d/'movement.csv',displacement)
        mean=float(u.abs().mean())
        ok=(curr['alpha']>=.5)&(curr['depth']>.01)
        obs.append(dict(scan=n,cam=v,pair=j//2,mae=float((gray(curr)-b).abs()[ok].mean()),
            coverage=float(ok.float().mean()),accepted=sum(t1['accepted'] for t1 in info),motion=mean,image=checksum(b),action=checksum(u)))
        fn=f'actions{v}.npz'
        with np.load(io.verified(f/fn,l['files'][fn])) as moves:
            for k in WORLDS:
                x=T(moves[k]);s1=x.abs()>.5;s2=u.abs()>.5;over=s1&s2
                actions.append(dict(scan=n,cam=v,world=k,mean_abs=float(x.abs().mean()),actual=mean,
                    trial=int(s1.sum()),active=int(s2.sum()),both=int(over.sum()),same=int(((x*u>0)&over).sum()),
                    cos=float(F.cosine_similarity(x.flatten(),u.flatten(),dim=0)),delta=float((x-u).abs().mean())))
        io.npz_atomic(d/fn,actual=u.cpu().numpy(),**{k:t.cpu().numpy() for k,t in cand.items() if k!='cam'});extras.append(fn)
        for name,data in [('observed',obs),('reads',rows),('comparison',actions)]:table(d/(name+'.csv'),data)
        io.put(d/'replay.json',dict(cam=v,choices=signatures,code=io.sha(Path(__file__)),prior=idx,extra=sign))
        print('ACT',n,v,obs[-1]['accepted'],round(mean,6),round(time.monotonic()-t,2),flush=True)
    seal23(n,d,w,zc,dict(choices=signatures,prior=idx,extra=sign,code=io.sha(Path(__file__)),route=l['code'],
        old=sign0,original=sign1,initial=digest(G),seconds=time.monotonic()-t),extras+['movement.csv','observed.csv','reads.csv','comparison.csv','replay.json'])
    assert io.read(d/'sealed.json')['states']['full_std']['state']==l['states']['unchanged']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,required=True,choices=NS)
    p.add_argument('--src',default='23C4a');p.add_argument('--out',default='23C4b')
    a=p.parse_args();signatures=verify_all(a.src)
    print('FROZEN',signatures,flush=True)
    for n in a.scan:run(n,a.out,a.src,signatures)

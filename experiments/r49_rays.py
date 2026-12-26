"""Fixed held-out ray transitions. Reusable post-seal reader, never imported by builders."""
from pathlib import Path
import time,sys,gc
from unittest.mock import patch
import numpy as np,torch
import r48_depth as D,r48_reduce as U,r49_direct as X
from r48_depth import k,eng,E,V,M,R,read,sha,J,load,sets,folder,B
VERSION=sha(Path(__file__).resolve())
BASE_GROUPS=D.groups
def custom(q):
    base=BASE_GROUPS(q[:8])
    rep,texture,pquart,sigma=q[8:]
    for s,col in [('repeat',rep),('low_text',texture)]:
        base[s]=col==2;base['other_'+s]=col==1
    for s,col in [('jac',pquart),('sigma',sigma)]:
        for i in range(1,5):base[s+str(i)]=col==i
    base['stable_multi']=(q[1]==4)&(q[3]>=2)&(q[5]==1)&(q[6]!=3)
    return base
def features(n,group):
    w=load(folder(n)/'evidence.npz')
    rep=k.T(X.repetitive(w)).byte()
    a=k.T(w['rgb']).mean(-1)/255.
    pool=lambda x:torch.nn.functional.avg_pool2d(x[:,None],7,1,3)[:,0]
    flat=((pool(a*a)-pool(a).square()).clamp_min(0).sqrt()<=8/255).byte()
    mat=load(folder(n)/'pairs.npz')
    slope=[]
    for i in range(3):
        row=[]
        for j in range(3):
            if j==i:continue
            p,b=D.front.geometry32(k.T(w['K']),k.T(w['E']),i,j,k.T(w['z']))
            z=k.T(mat[f'e{i}{j}_t0'])
            row.append((p[...,:2]*b[2]-p[...,2:]*b[:2]).norm(dim=-1)/z.square().clamp_min(.0001))
        slope.append(torch.maximum(*row))
    def quart(x,m):
        assert torch.isfinite(x[m]).all()
        return torch.stack([(1+torch.bucketize(a.contiguous(),torch.quantile(a[b],a.new_tensor([.25,.5,.75])))).byte()*b.byte() for a,b in zip(x,m)])
    jac=quart(torch.stack(slope),torch.ones_like(rep).bool());sigma=torch.zeros_like(jac)
    if group=='dev':
        r=J/f'results/49Bfix/scan{n}/ranges';R.verify(r)
        g=load(r/'ranges.npz');sigma=quart(k.T(g['s']),k.T(g['valid']).bool())
    return torch.stack([rep+1,flat+1,jac,sigma]).view(4,-1)
def config(group):
    choice=read(J/'results/49A/decision.json')['strong']
    arms=read(J/'results/49A'/(group+'.json'))['run_arms']
    plans=[('49C',{a:a for a in arms}),('48B',{'111':'K5'})]
    pairs=[(a,'D7') for a in [*arms,'K5'] if a!='D7']
    if group=='dev':
        plans.append(('49H',{a:a for a in ('D8','perm','count','shrink')}))
        pairs+=[(a,'D8') for a in ('D7','K5','perm','count','shrink',choice)]
    return plans,pairs,'D7'
def extract(plans,group):
    pin={};data={};source={}
    for t,z in plans:
        h,p=E.records(J/'results'/t,group,tuple(z))
        pin[t]=h
        for key,label in z.items():
            assert label not in data
            data[label]=p[key];source[label]=(t,key)
    return pin,data,source
def scan(n,group,d,req,data,source,pairs,ref):
    if (d/'verified.json').exists():R.verify(d,req);return
    R.put(d/'request.json',req);start=time.monotonic()
    local=D.OUT/f'field/scan{n}';R.verify(local)
    x=features(n,group);bank,_=E.A.E.bank(n);assert len(bank)==25
    f={a:M.fetched(p[n][1],p[n][0]['model']) for a,p in data.items()}
    rows=[];tr=[];hs=[];photo=[]
    for v,kv,e,im,y,s in bank:
        idx=(y>0).reshape(-1).nonzero().flatten()
        truth=y.reshape(-1)[idx].double()
        view=eng.P.View('score',kv,e,1200,1600,'readout',-1)
        depths={}
        for a,obj in f.items():
            r=D.render(obj,view)
            if a==ref:
                ii=r['id'].reshape(-1)[idx].long()
                assert ii.max()<x.shape[-1] and ii.min()>=-1
                extra=x[:,ii.clamp_min(0)]*(ii>=0).byte()[None]
            depths[a]=D.states(r,idx)
            hs.append(dict(scan=n,camera=v,tag=a,**{t:V.msha(r[t]) for t in ('z','id','rgb','alpha')}))
            photo+=V.measure(n,a,v,0.,r['rgb'],r['z'],r['alpha'],im,y,s)
        fixed=load(local/f'labels{v}.npz')
        assert np.array_equal(np.unpackbits(fixed['valid'])[:1920000],k.arr(y>0).reshape(-1))
        lab=torch.cat([k.T(fixed['label'],torch.uint8),extra])
        with patch.object(D,'groups',custom):
            u,b=D.reduce(n,v,truth,lab,depths,'field',tuple(data),pairs)
        rows+=u;tr+=b
        if len(hs)%(5*len(f))==0:print('RAY',n,v,len(hs),round(time.monotonic()-start,1),flush=True)
    for name,a in [('depth',rows),('transition',tr),('photo',photo),('hash',hs)]:R.table(d/(name+'.csv'),a)
    R.seal(d,req,B.allfiles(d),seconds=time.monotonic()-start);R.verify(d)
def run(task,group,cfg):
    eng.setup();torch.set_num_threads(2)
    plans,pairs,ref=cfg
    pin,data,src=extract(plans,group);assert ref in data
    base=J/'reports'/(task+'-rays')/group
    summaries=[[],[],[]];sources={}
    for n in sets[group]:
        sub=base/f'scan{n}'
        req=dict(program=VERSION,source=pin,reference=ref,order=list(data),group=group,scan=n,pairs=list(map(list,pairs)),fixed=sha(D.OUT/f'field/scan{n}/verified.json'),reduce=U.PROGRAM)
        with torch.no_grad():scan(n,group,sub,req,data,src,pairs,ref)
        gc.collect();torch.cuda.empty_cache()
        sources[str(n)]=sha(sub/'verified.json')
        hashes={(r['tag'],r['camera']):r for r in D.table(sub/'hash.csv')}
        for tag,(t,a) in src.items():
            q=J/'results'/(t+'-score')/group/a/f'views/scan{n}'
            if not (q/'verified.json').exists():continue
            R.verify(q)
            for r in D.table(q/'hash.csv'):
                assert all(hashes[tag,r['camera']][i]==r[i] for i in ('z','id','alpha','rgb'))
        for x,y in zip(summaries,U.one(n,base,'field')):x.extend(y)
    for name,rows in zip(['depth','transition','photo'],summaries):
        keys=['kind','part','tag']+(['parent'] if name=='transition' else [])
        r=U.across(rows,keys)
        R.table(base/(name+'.csv'),rows);R.table(base/(name+'-mean.csv'),r)
        if name=='transition':
            for t in r:
                if t['part'] in ('whole','gt_multi','gt_single','stable_multi','jac1','edge','repeat','sigma4') and t['scenes']:
                    print('GAIN',t['parent'],t['tag'],t['part'],*[round(t[a],5) for a in ['fix','loss','net','damage20','damage_miss']],t['count_net'],flush=True)
    R.seal(base,dict(program=VERSION,scans=sources),sorted(base.glob('*.csv')));R.verify(base)
    print('LOCK',task,group,sha(base/'verified.json'),flush=True)
if __name__=='__main__':run('49C',sys.argv[1],config(sys.argv[1]))

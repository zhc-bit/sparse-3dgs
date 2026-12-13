"""23C3. Post-lock diagnostic of prospective direction vs execution with one extra real frame.
Scene, not direction, is the independent unit. Best/worst rows use held-out data explicitly.
"""
from .r23_route import *
import csv
def rows(f):
    with f.open() as fh:return list(csv.DictReader(fh))
def assess(n,out,source,actions,cn,rv):
    d=output(n,out)
    pc,c,hc=bundle23(n,source)
    pa,a,ha=bundle23(n,actions)
    pe,e,he=bundle23(n,actions+'Eval')
    assert a['context']['choices'][str(n)]==hc and e['source']==ha
    for path,seal,keys in [(pc,c,['scores','choices','trials']),(pa,a,['observed','comparison']),(pe,e,['pair','rgb'])]:
        for k in keys:io.verified(path/(k+'.csv'),seal['files'][k+'.csv'])
    ratings={int(x['cam']):x for x in rows(pc/'scores.csv')}
    choices={(int(x['pair']),x['method']):x for x in rows(pc/'choices.csv')}
    obs={int(x['cam']):x for x in rows(pa/'observed.csv')}
    self_cmp={int(x['cam']):x for x in rows(pa/'comparison.csv') if x['world']=='unchanged'}
    rgb=rows(pe/'rgb.csv');pair=rows(pe/'pair.csv')
    actual=[];result=[];aggregate=[]
    for part in ('all','object','hidden'):
        for kind in ('median','expected','mesh'):
            cases={x['arm']:x for x in pair if x['kind']==kind and x['part']==part}
            assert len(cases)>=17 and int(cases['std']['m'])>0
            base=float(cases['std']['L'])
            state={}
            for key,x in cases.items():
                use=[u for u in rgb if u['arm']==key];assert len(use)==4
                state[key]=dict(L=float(x['L']),gain=base-float(x['L']),rel=float(x['rel'])*100,
                    harm=float(x['H'])*100,net5=int(x['net5']),hurt5=int(x['hurt5']),save5=int(x['save5']),
                    miss=int(x['miss']),within=int(x['within']),psnr=float(np.mean([float(u['psnr_db']) for u in use])),
                    ssim=float(np.mean([float(u['ssim_rgb']) for u in use])))
            pickcam={v:state[cn+str(v)] for v in TARGETS};rev={v:state[rv+str(v)] for v in TARGETS}
            meta=dict(scan=n,kind=kind,part=part,baseline=base,N=int(cases['std']['m']))
            for j,(u,v) in enumerate(PAIRS):
                oracle=u if pickcam[u]['gain']>=pickcam[v]['gain'] else v
                mx=pickcam[oracle]['gain'];zero=max(mx,0.)
                for k in (u,v):
                    actual.append(dict(**meta,pair=j,cam=k,**{'pred_'+b:float(ratings[k][b]) for b in METHODS},
                        similarity=float(self_cmp[k]['cos']),move=float(obs[k]['motion']),accepted=int(obs[k]['accepted']),
                        real_mae=float(obs[k]['mae']),reverse_gain=rev[k]['gain'],**pickcam[k]))
                group={}
                for name in METHODS:
                    x=choices[j,name]
                    p=int(x['choice']);q=int(x['optional'])
                    assert {u,v}=={int(x['u']),int(x['v'])} and p in (u,v)
                    group[name]=(p,pickcam[p])
                    if name in METHODS[:5]:group[name+'_opt']=(q,state['std'] if q<0 else pickcam[q])
                group['no_obs']=(-1,state['std']);group['left']=(u,pickcam[u]);group['right']=(v,pickcam[v])
                group['oracle']=(oracle,pickcam[oracle])
                group['oracle_opt']=group['oracle'] if mx>0 else group['no_obs']
                group['random_mean']=(-2,{b:.5*(pickcam[u][b]+pickcam[v][b]) for b in pickcam[u]})
                group['random_rev']=(-2,{b:.5*(rev[u][b]+rev[v][b]) for b in rev[u]})
                for name,(p,g) in group.items():
                    rec=dict(**meta,pair=j,method=name,chosen=p,winner=oracle,executed=int(p!=-1),
                         winner_gain=mx,win=float(p==oracle) if p!=-2 else .5,
                         good=float(g['gain']>0) if p!=-2 else .5*sum((pickcam if name=='random_mean' else rev)[i]['gain']>0 for i in (u,v)),
                         regret=zero-g['gain'],missed=int(p==-1 and mx>0),lost=int(p!=-1 and g['gain']<0),
                         **g)
                    result.append(rec)
            for name in group:
                records=[x for x in result if x['part']==part and x['kind']==kind and x['method']==name]
                assert len(records)==4
                aggregate.append(dict(**meta,method=name,**{key:float(np.mean([x[key] for x in records])) for key in ['regret','winner_gain',*state['std']]},
                     worst=max(x['harm'] for x in records),
                     **{key:sum(x[key] for x in records) for key in ('executed','win','good','missed','lost')}))
    files={}
    for f,t in [('actual',actual),('decisions',result),('scene',aggregate)]:
        p=d/(f+'.csv');table(p,t);files[p.name]=io.sha(p)
    io.put(d/'sealed.json',dict(scan=n,prior={source:hc,actions:ha,actions+'Eval':he},code=io.sha(Path(__file__)),files=files))
    print('SCENE',n,[(r['method'],round(r['gain'],5),r['executed'],r['win']) for r in aggregate if r['part']=='all' and r['kind']=='median'
          and r['method'] in ('risk20','risk20_opt','random_mean','oracle','oracle_opt')],flush=True)
def run(out,src,act,cn,rv):
    for n in NS:assess(n,out,src,act,cn,rv)
    d=folder('R23')/out
    t=[r for n in NS for r in rows(d/f'scan{n}'/'scene.csv')]
    final=[]
    for part in ('all','object','hidden'):
        for kind in ('median','expected','mesh'):
            for name in sorted({x['method'] for x in t}):
                g=[u for u in t if u['part']==part and u['kind']==kind and u['method']==name];assert len(g)==len(NS)
                f=lambda k:[float(x[k]) for x in g]
                fields='L gain rel net5 hurt5 save5 miss psnr ssim harm regret'.split()
                row=dict(part=part,kind=kind,method=name,scenes=sum(a>0 for a in f('gain')),worst=max(f('worst')),
                   **{k:np.mean(f(k)) for k in fields},**{k:sum(f(k)) for k in ('executed','win','good','missed','lost')})
                final.append(row)
                if part=='all' and kind=='median':
                    print(name,*[round(row[k],5) for k in ['gain','regret','worst','net5','scenes','executed','win','good','missed']])
    table(d/'summary.csv',final)
    io.put(d/'verified.json',dict(scans={str(n):io.sha(d/f'scan{n}'/'sealed.json') for n in NS},summary=io.sha(d/'summary.csv')))
    print('DONE',len(final),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default='23C3');p.add_argument('--src',default='23C1')
    p.add_argument('--act',default='23C2');p.add_argument('--cn',default='cam');p.add_argument('--rv',default='rev')
    a=p.parse_args();run(a.out,a.src,a.act,a.cn,a.rv)

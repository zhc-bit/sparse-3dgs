"""Complete K5 ablation coverage without replacing prior cells or selecting a model.
The same R48 2^3 design and R49 center controls on the remaining seen DTU scans.
"""
import os,sys,gc,math,json
from pathlib import Path
from unittest.mock import patch
import r52_policy as Z,r52_scope as L
from r52_policy import J,R,V
ROOT=Z.B/'factor'
PLAN=Z.S/'K5-supplement.json'
PROGRAM=R.sha(Path(__file__).resolve())
TAGS=['000','100','001','010','011','101','110','111']
FIVE=Z.ALL[10:];DEV=Z.ALL[:4]
def contract():
    assert FIVE==(105,110,114,118,122) and DEV==(24,37,40,106)
    return dict(version=PROGRAM,scope=L.verify(),model=Z.LOCK,source=Z.Q['manifest'],
        task='Extend frozen same-version K5 controls across all 15 previously used DTU scans. No model selection, no extra generator, no test access. Existing R48 and R49 receipts are never modified.',
        plan=dict(extra_front=list(FIVE),MTS=TAGS,initialization={'six':['D0'],'five':['D7','D0','D3']},
            source_hash={f'{t}-{g}':R.sha(J/f'results/{t}/{g}-sealed.json') for t in ('48B','49C') for g in ('dev','six')},
            growth='Use all 15 for three K5 cold starts if storage fits. Additional nine run in reverse then forward registered order. The six remain separately visible.',
            comparison='CD decrease from disabling to enabling M,T,S using 011,101,110 vs 111; 000 vs 111. D0 vs D7 and D3 vs D7 read independently from 49C and its matching extensions. Do not use the 52 cold runs as a substitute for their 111 or D7.',
            diagnostic='R50P control rank and undeformed tangent audit from existing records only. No new Project variants, post-selection gates or tests chosen by scores.',
            scoring='Same R52 thresholds, guardrails and paired statistics. Reuse same code and verify prior results or label missing. All newly seen scores wait for the global prediction seal.'))
def verify():
    d=contract();assert R.read(PLAN)==d
    return R.sha(PLAN)
def inputs(n):
    assert n in Z.ALL
    if n in FIVE:return ROOT/f'inputs/scan{n}'
    return J/f'results/48-inputs/scan{n}'
def addfront():
    import r48_front as F
    F.init()
    with patch.object(F,'folder',inputs):
        api=net=model=None
        for n in FIVE:
            d=inputs(n)
            if not (d/'verified.json').exists() and api is None:
                model,api,_=F.k.setup();net=F.k.getnet()
            F.run(n,api,model,net)
            q=F.check(d);assert q['request']['source']==Z.Q['manifest'][str(n)]
            gc.collect()
        R.put(ROOT/'inputs/sealed.json',{str(n):R.sha(inputs(n)/'verified.json') for n in FIVE})
    print('FIVE_INPUTS',R.sha(ROOT/'inputs/sealed.json'),flush=True)
def addfactor():
    import r48_factor as B
    B.init()
    assert tuple(TAGS)==tuple(B.SCHEDULE)
    store=ROOT/'MTS'
    lock=ROOT/'inputs/sealed.json';pins=R.read(lock)
    meta=dict(program=B.PROGRAM,profile=B.D.identity(),scans=list(FIVE),cells=TAGS,pin=B.PIN,inputs=R.sha(lock),plan=verify())
    R.put(store/'rest.json',meta)
    with patch.object(B,'folder',inputs),patch.object(B,'BASE',store):
        for n in FIVE:
            R.match(inputs(n)/'verified.json',pins[str(n)])
            B.run(n);gc.collect()
    R.put(store/'rest-sealed.json',{str(n):R.sha(store/f'scan{n}/sealed.json') for n in FIVE})
    print('MTS_FIVE',R.sha(store/'rest-sealed.json'),flush=True)
def addinit(group):
    import torch
    import r49_init as I,r49_build as G
    I.init();I.k.precise();I.k.reset39()
    ns=Z.SIX if group=='six' else FIVE
    assert group in ('six','five')
    tags=R.read(PLAN)['plan']['initialization'][group]
    src=ROOT/'center';dest=ROOT/'source'
    req=dict(version=I.VERSION,builder=G.VERSION_B,plan=verify(),set=group,scans=list(ns),arms=tags,
        inputs={str(n):R.sha(inputs(n)/'verified.json') for n in ns},profile=I.D.identity(),front=I.PIN,steps=[180,49,48,24],seed=601)
    R.put(src/(group+'.json'),req)
    with patch.object(I,'ROOT',src),patch.object(I,'input_path',inputs),patch.object(G,'input_path',inputs):
        for n in ns:
            with torch.no_grad():I.predict(n,'52'+group,tags)
            gc.collect()
        p=src/(group+'-sealed.json')
        R.put(p,{str(n):R.sha(src/f'scan{n}/sealed.json') for n in ns})
        pins=R.read(p)
        R.put(dest/(group+'.json'),dict(req,centers=R.sha(p)))
        for n in ns:
            G.one(n,'52'+group,dest,src,pins[str(n)],tags);gc.collect()
    R.put(dest/(group+'-sealed.json'),{str(n):R.sha(dest/f'scan{n}/sealed.json') for n in ns})
    print('CENTER_ABLATION',group,tags,R.sha(dest/(group+'-sealed.json')),flush=True)
def ablation(n,tag):
    assert n in Z.ALL and tag in TAGS+['D0','D7','D3']
    group='dev' if n in DEV else 'six' if n in Z.SIX else 'rest'
    if tag in TAGS:
        folder=ROOT/'MTS' if n in FIVE else J/'results/48B'
    elif n in FIVE or n in Z.SIX and tag=='D0':
        folder=ROOT/'source';group='five' if n in FIVE else 'six'
    else:folder=J/'results/49C'
    lock=folder/(group+'-sealed.json')
    path=folder/f'scan{n}'
    seal=R.read(path/'sealed.json',R.read(lock)[str(n)])
    p=path/tag;v=R.read(p/'verified.json',seal['cells'][tag]);assert v['request']['scan']==n
    return p,v,R.sha(lock)
def freeze():
    rows={}
    for n in Z.ALL:
        x={}
        for tag in TAGS+['D0','D7','D3']:
            p,v,h=ablation(n,tag)
            for fn in ('surface.ply','field.json','median.npz','angles.bin','geometry.npz'):R.match(p/fn,v['files'][fn])
            x[tag]=dict(path=str(p.relative_to(J)),input=h,receipt=R.sha(p/'verified.json'),geometry=v['field']['geometry'],field=v['field']['sha'],mesh=v['mesh']['sha'])
        rows[str(n)]=x
    R.put(ROOT/'sealed.json',dict(plan=verify(),rows=rows))
    print('K5_FACTORS',len(rows),sum(map(len,rows.values())),R.sha(ROOT/'sealed.json'),flush=True)
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='plan':
        if not PLAN.is_file():R.put(PLAN,contract())
        print('EXTENSION',verify(),flush=True)
    else:
        verify()
        if mode=='front':addfront()
        elif mode=='MTS':addfactor()
        elif mode in ('six','five'):addinit(mode)
        elif mode=='seal':freeze()
        else:raise KeyError(mode)

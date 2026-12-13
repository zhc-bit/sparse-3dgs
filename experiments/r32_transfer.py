"""32D. Frozen six-scene transfer manifest, integrity and split checks.
Read only experimental predictions before sealing. The subsequent evaluation is a distinct job.
"""
from .r32_sources import *
STAGES='32DInput 32DPhoto 32DProbe 32DMaps 32DField 32DSolve 32DPair 32DValues 32DPolicy 32DPlan 32DAsk 32DAdd'.split()
PHOTO='raw dascale free mid edge'.split()
FIELD='raw global local smooth within cross direct permuted'.split()
SOLVE='raw free fixed measured space joint mid middle offset penalty size'.split()
SUBSET='cover_copy cover_inference cover_post benefit_copy benefit_inference benefit_post benefit_blocks fixed_copy fixed_post skip_post tie_benefit_copy tie_benefit_inference tie_benefit_post tie_cover_copy tie_cover_inference tie_cover_post'.split()

def seal32(stage='32DSeal'):
    m=home()/stage;m.mkdir(exist_ok=True)
    ref={k:freeze(k,TRANSFER) for k in STAGES}
    rows=[];proof={}
    for n in TRANSFER:
        head={k:receipt(n,k)[1] for k in STAGES}
        for s,r in head.items():
            code=r['code'];num=0;size=0
            for item,sig in r['files'].items():
                p=sealed(n,s,item);size+=p.stat().st_size;num+=1
                if item.endswith('/done.json'):
                    z=io.read(p)
                    for file,h in z['files'].items():
                        dest=io.verified(scoped(p.parent/file),h);size+=dest.stat().st_size;num+=1
            rows.append(dict(scan=n,stage=s,seal=ref[s][str(n)],code=code,files=num,bytes=size))
            print('VERIFY',n,s,num,size,flush=True)
        a=head['32DInput'];assert a['image_input']=='matcha_internal' and len(a['native_sha'])==3
        for s,arms in [('32DPhoto',PHOTO),('32DField',FIELD),('32DSolve',SOLVE)]:
            rec=head[s];assert rec['arms']==arms and set(rec['states'])==set(arms)
            assert rec['source']==ref['32DInput'][str(n)]
        q=head['32DSolve'];assert q['initial']=='cross' and q['steps']==180
        assert q['states']['raw']['digest']==head['32DField']['states']['cross']['digest']
        assert head['32DField']['states']['raw']['digest']==head['32DPhoto']['states']['raw']['digest']
        for arm in q['arms'][1:]:
            z=io.read(sealed(n,'32DSolve',arm+'/done.json'))['identity']
            assert z['prior']['config'][-1]=='all' and z['steps']==180
        add=head['32DAdd']
        assert add['start']=='middle' and add['inputs']=='32DSolve'
        assert add['states']['raw']['digest']==q['states']['middle']['digest']
        assert set(SUBSET)<=set(add['states'])
        for k,u in add['states'].items():
            if k=='raw':continue
            assert 0<=u['accepted']<=u['offered']<=u['cap']==3*504*672//20 and u['request']<=4
        for group in ('benefit','cover'):
            assert len({a['ids'] for k,a in add['states'].items() if k.startswith('tie_'+group+'_')})==1
        proof[str(n)]={'primary':q['states']['middle']['digest'],'secondary':q['states']['joint']['digest'],
             'no_call':add['states']['cover_copy']['digest'],'query':add['states']['benefit_post']['digest']}
        table(m/'inventory.csv',rows)
    record=dict(transfer=TRANSFER,stages=ref,proof=proof,photo=PHOTO,field=FIELD,solve=SOLVE,query=SUBSET,
      code=io.sha(Path(__file__)),table=io.sha(m/'inventory.csv'))
    dest=m/'frozen.json'
    if dest.exists():
        assert io.read(dest)['stages']==ref and io.read(dest)['table']==record['table']
    else:io.put(dest,record)
    print('FROZEN',io.sha(dest),len(rows),sum(x['files'] for x in rows),sum(x['bytes'] for x in rows),flush=True)

if __name__=='__main__':seal32()

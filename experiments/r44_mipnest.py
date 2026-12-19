"""Prepare the locked 3-of-5 bonsai comparison in a disjoint working tree.
The only dependencies shared by the fits are raw photos, calibration and upstream software.
Test RGB is copied to mip3 only after independent 3-view model locks are present.
"""
import argparse, re
from pathlib import Path
from . import r44_mipdata as data, r43_record as rec

ORIGINAL='9e087f0d93f0a955246800fea84f69c5c15faf3d33b20cc7b191474fc4fd2e02'
SCENE='bonsai'
KEEP=(0,2,4)
EXPECTED=[0,73,146,219,291,1,74,147,218,290,178,32,109,45,281]
def main(action):
    assert data.N==3 and __debug__
    five=rec.checked(rec.base(44)/'mip5')
    # A workflow barrier only. No five-view predictions or test scores enter the subset.
    assert rec.checked(five/'score'/SCENE/'full1/verified.json').is_file()
    orig=rec.read(five/'splits-v1.json',ORIGINAL)[SCENE]
    source=rec.checked(five/'data'/SCENE);dest=data.dest(SCENE)
    views=rec.read(source/'calib/split.json',orig['calibration'])
    assert views['scene']==SCENE and [v['idx'] for v in views['views']]==EXPECTED
    selected=[views['views'][i] for i in KEEP]
    tests=views['views'][5:]
    assert all(t['part']=='input' for t in selected)
    assert [t['part'] for t in tests]==['near']*5+['wide']*5
    assert len(set(q['name'] for q in selected+tests))==13
    info=dict(scene=SCENE,views=selected+tests,total=views['total'],source=ORIGINAL,
              calibration=orig['calibration'],positions=list(KEEP),protocol='fixed-nested-3-5-v1')
    calib=dest/'calib'
    key=data.base()/'splits-v1.json'
    if action=='train':
        rec.put(calib/'split.json',info)
        rec.seal(calib,info,[calib/'split.json'])
        rec.put(key,{SCENE:dict(name=SCENE,calibration=rec.sha(calib/'split.json'),seal=rec.sha(calib/'verified.json'))})
    pin=rec.sha(key);assert data.posed(SCENE,pin)==info
    if action=='test':
        for rel in ('M0/bonsai','K/bonsai/rgb1'):
            q=rec.verify(data.base()/rel)['request']
            assert q['scene']==SCENE and q.get('lock',q.get('pin'))==pin
            print('SEALED',rel,rec.sha(data.base()/rel/'verified.json'))
    seq=selected if action=='train' else tests
    indices=KEEP if action=='train' else range(10)
    old=source/action;raw=rec.read(old/'verified.json')
    assert raw['request']['lock']==ORIGINAL and raw['request']['part']==action
    assert [raw['request']['views'][i] for i in indices]==seq
    sizes=[raw['request']['sizes'][i] for i in indices]
    output=dest/action;written=[]
    for view in seq:
        name=view['name']
        assert re.fullmatch(r'[a-zA-Z0-9_-]+[.](jpg|jpeg|png)',name,re.I)
        f=old/name;target=output/name
        rec.match(f,raw['files'][name])
        with rec.produce(target) as out:out.write(f.read_bytes())
        rec.match(target,raw['files'][name]);written.append(target)
    req=dict(scene=SCENE,part=action,views=seq,sizes=sizes,lock=pin)
    rec.seal(output,req,written)
    rec.verify(output,req)
    assert {f.name for f in output.iterdir()}=={'verified.json',*[q['name'] for q in seq]}
    print('PAIR3',action,len(seq),sizes[0],[v['idx'] for v in seq],rec.sha(output/'verified.json'))
    print('PIN3',pin,flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('train','test'))
    main(parser.parse_args().action)

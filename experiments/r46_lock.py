"""Only a sealed six-scene, seven-arm collection may be scored."""
import argparse,os
from . import r46_field as B
from .r46_front import rec,meta,SIX,PIN,path
FIELD='9fcf37b7774680c39ab35c6a1914b90d3643c0fb'
def folder(tag):
    assert tag.isalnum()
    return rec.checked(rec.base(46)/'results/46B-lock'/tag)
def seal(tag):
    d=folder(tag);rows=[];scenes={}
    for n in SIX:
        f=path(n,'base1','46B-front');m=path(n,'base1','46B-motion')
        a=rec.verify(f);v=rec.verify(m);u=v['request']
        assert a['request']['scan']==n and a['request']['pin']==PIN and a['request']['commit']==B.FRONT
        assert u['front']==rec.sha(f/'verified.json') and u['commit']==B.FRONT
        motion=rec.sha(m/'verified.json');q={};signs={}
        for key,(arm,search,solve) in B.CONFIG.items():
            c=B.target(n,tag,key);state=rec.verify(c);r=state['request']
            assert r['commit']==FIELD and r['parent']==motion and r['scan']==n and r['arm']==key
            assert [r[x] for x in ('motion','rematch','solve','sh','colour','optical')]==[arm,search,solve,1,24,48]
            assert state['generated']==0 and (solve or not state['changed'])
            signs[key]=state['target']
            if not solve:assert signs[key]['z']==v['initial'][arm]['z']
            files=state['files'];fit=rec.read(c/'fit.json',files['fit.json'])
            assert fit['state']['count']==1016064 and files['field.npz']==fit['state']['sha'] and fit['mesh']['faces']>0
            q[key]=dict(receipt=rec.sha(c/'verified.json'),field=files['field.npz'],mesh=files['surface.ply'])
            rows.append(dict(scan=n,arm=key,front_s=a['seconds'],motion=arm,search=search,solve=solve,
                **{x:state[x] for x in ('anchors','changed','construction','field','export','seconds','peak')},
                **{x:fit['measurement'].get(x,0) for x in ('original','extra','joint','revised','disagree')},
                mesh_faces=fit['mesh']['faces'],**{'sha_'+x:y for x,y in q[key].items()}))
        assert signs['K00']['z']==signs['K01']['z']!=signs['K10']['z']
        for z in ['target','mask']:
            assert signs['K00'][z]==signs['K10'][z]
            assert signs['K01'][z]==signs['K01Solve'][z]
        scenes[str(n)]=dict(front=u['front'],motion=motion,arms=q)
        print('LOCK46',n,len(q),flush=True)
    assert len(rows)==42
    rec.table(d/'construction.csv',rows)
    rec.put(d/'predictions.json',dict(group=tag,**meta(__file__,B.__file__),scenes=scenes,pin=PIN,construction=rec.sha(d/'construction.csv')))
    print('SEALED46',tag,len(rows),rec.sha(d/'predictions.json'),flush=True)
def lookup(tag,h,n):
    assert n in SIX and len(h)==64
    d=folder(tag);q=rec.read(d/'predictions.json',h)
    assert q['group']==tag and set(q['scenes'])==set(map(str,SIX)) and q['pin']==PIN
    rec.match(d/'construction.csv',q['construction'])
    for s in q['scenes'].values():assert set(s['arms'])==set(B.CONFIG)
    return q['scenes'][str(n)]['arms']
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);a=p.parse_args();seal(a.tag)

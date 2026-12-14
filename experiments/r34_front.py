"""R34 front. Recompute geometry from exactly the images accepted by posed MAtCha or original assignment.
No evaluation labels or official 3D outputs are used. All numeric IDs denote physical source views.
"""
from .r34_photo import *
from .r32_front import apply,policies,base,setup
def build_input(n,tag,model,api,matched):
    trip,sz,sign=original34(n,matched);hs=trip[3];t=time.monotonic()
    if (scene(n,tag)/'sealed.json').exists():
        d,q,h=receipt(n,tag)
        assert q['matched']==matched and q['pixels']==hs and q['identity']==sign
        for a,h0 in q['files'].items():io.verified(d/a,h0)
        return
    d=out(n,tag);files={};rows=[];refs=io.sha(Path(__file__))
    for key,ids,res,native in policies(False,True):
        if key.endswith('_repeat') or key.endswith('_hi') and not key.startswith('full'):continue
        indices=[SOURCES.index(i) for i in ids]
        K,E,photos,st=trip
        v=K[indices],E[indices],[photos[i] for i in indices],st
        identity=dict(code=refs,pixels=hs,matched=matched,ids=list(ids),base=base.UPSTREAM_SHA,projection=sign)
        stamp=d/(key+'.json');fn=key+'.npz'
        if stamp.exists():
            note=io.read(stamp)
            observed=dict(note['identity'])
            assert observed.pop('code') in {refs,'e40321779a0d0d866fd14f4c2e03dd1cd0bf6042c39180e1293228ace9d74d41'}
            assert observed=={k:v for k,v in identity.items() if k!='code'} and note['row']['variant']==key
            io.verified(d/fn,note['file']);files[fn]=note['file'];row=note['row']
        else:
            a,timing=apply(model,api,v,res,native=native,source_hw=sz)
            order=np.argsort(ids);a['ids']=np.array(ids)
            for field in ('ids','K','E','rgb','z','conf','raw_e'):a[field]=a[field][order]
            a['matched']=np.asarray(matched)
            archive(d,files,key,**a);row=dict(scan=n,variant=key,**timing)
            io.put(stamp,dict(identity=identity,file=files[fn],row=row))
        files[stamp.name]=io.sha(stamp);rows.append(row);table(d/'runs.csv',rows)
        print('SENSOR',n,sz,key,round(row['fit'],6),round(row['median_z'],6),round(row['seconds'],4),flush=True)
    expected={'p'+str(v)+'_'+kind for v in SOURCES for kind in ('std','reverse')}
    expected.update({'full_std','full_reverse','full_hi','full_native'})
    assert {u['variant'] for u in rows}==expected and len(rows)==len(expected)==10
    finish(n,tag,d,files,__file__,matched=matched,pixels=hs,identity=sign,size=list(sz),
           upstream=base.UPSTREAM_SHA,weights=base.FILES,seconds=time.monotonic()-t,rows=len(rows))
    print('DONE',n,len(rows),round(time.monotonic()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=SPLIT,required=True)
    p.add_argument('--out',required=True);p.add_argument('--matched',action='store_true')
    a=p.parse_args();torch.set_num_threads(2);cv2.setNumThreads(1)
    assert a.matched==a.out.startswith('34E')
    model,api,_=setup()
    for n in a.scan:build_input(n,a.out,model,api,a.matched)
"""Read-only alignment to 8 legacy archives (four development scenes, two inputs)."""
from . import r43_record as rec,r43_collect as bundle,r43_decide as stats
def test(a):
    CD=[];PS=[];total=0;H=[]
    for n in rec.DEV:
        base=rec.base(42)/f'results/views42/scan{n}'/a
        index=rec.read(base/'verified.json')
        field=rec.parent(n,a)[1]['field']['sha']
        assert index['request']['model']==field and index['views']==25
        geom=bundle.geometry(n,'Parent',dict(mode='parent'),'unused',a)
        CD.append(geom['cd'])
        views={}
        for fn,h in index['files'].items():
            if fn.endswith('/verified.json'):
                r=rec.read(base/fn,h)
                assert set(r['sha'])=={'id','z','alpha','rgb'}
                assert r['request']==index['request'] and r['view'] not in views
                m={x['part']:x for x in r['metrics']}
                assert set(m)=={'fg','whole','common'}
                for label,z in m.items():
                    assert 0<z['n']<=z['pixels'] and z['windows']>0
                    assert z['hit']+z['miss']==z['n']
                views[r['view']]=m
        assert sorted(views)==list(bundle.SIDES)
        for row in index['summary']:
            q=row['part']
            for k in ('ssim','psnr','mse','L5','L200','miss_rate'):
                assert abs(stats.mean(x[q][k] for x in views.values())-row[k])<1.e-10
        PS.append(stats.mean(x['fg']['psnr'] for x in views.values()))
        H.append(stats.mean(x['fg']['L200'] for x in views.values()))
        total+=len(views)
        print('RAW43',a,n,len(views),*(round(x,8) for x in (CD[-1],PS[-1],H[-1])),flush=True)
    assert total==100
    print('ALIGN43',a,total,*(round(stats.mean(x),8) for x in (CD,PS,H)),flush=True)
if __name__=='__main__':
    for a in ('K','Native'):test(a)

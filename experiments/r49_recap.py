"""R49. Keep changes in support, projection, width and cost distinct from selection."""
import r48_stats as A
from r48_stats import J,R,table,avg,Path,np,sys
VERSION=R.sha(Path(__file__))
def main():
    rows=[];cost=[];pins={};checks=[]
    for group in ('dev','six','eth'):
        tasks=[('49A','49CETH' if group=='eth' else '49C')]
        if group=='dev':tasks.append(('49Bfix','49H'))
        for front,body in tasks:
            a=J/'results'/front;b=J/'results'/body
            seq=R.read(a/(group+'.json'))['seq']
            f=a/(group+'-sealed.json');g=b/(group+'-sealed.json')
            pins[group+front]=R.sha(f);pins[group+body]=R.sha(g)
            for n in seq:
                name=f'scan{n}' if isinstance(n,int) else n
                root=a/name;run=b/name
                u=R.read(root/'sealed.json',R.read(f)[str(n)])
                v=R.read(run/'sealed.json',R.read(g)[str(n)])
                assert set(u['cells'])==set(v['cells'])
                R.match(run/'time.csv',v['timing']);t={r['tag']:r for r in table(run/'time.csv')}
                for tag,h in u['cells'].items():
                    d=root/tag;q=R.read(d/'verified.json',h)
                    F=R.read(run/tag/'verified.json',v['cells'][tag])
                    assert q['hashes']==F['request']['w']
                    R.match(d/'reprojection.csv',q['files']['reprojection.csv'])
                    p=table(d/'reprojection.csv')
                    assert len(p)==6
                    proj=lambda k:avg(float(r[k]) for r in p if r[k]!='')
                    common=dict(group=group,scan=n,tag=tag)
                    r=dict(**common,ref=proj('before'),reproj=proj('after'),n=sum(int(k['accepted']) for k in p),
                         fallback=int(q.get('params',{}).get('fallback',0)),**{k:q['meta'].get(k) for k in ('rollback','change','empty','mean_change_mm','exclude_parent','eligible','block_max_error')})
                    rows.append(r)
                    if front=='49A':duration=q['with_bounds_s']
                    else:duration=R.read(root/'ranges/verified.json',u['ranges'])['joint_seconds']
                    item=dict(**common,initial=duration,scope='including all four weights and analytic validation' if front!='49A' else 'each center incl bounds',
                      seconds=float(t[tag]['total']),peak=int(t[tag]['peak']),measurement=float(t[tag]['measurement']),geometry=float(t[tag]['move']),
                      local=float(t[tag]['solver']),backend=float(t[tag]['backend']))
                    cost.append(item)
    for group in ('dev','six','eth'):
        for tag in dict.fromkeys(r['tag'] for r in rows if r['group']==group):
            get=lambda a:[r for r in a if r['group']==group and r['tag']==tag]
            r=get(rows);c=get(cost)
            rec=dict(group=group,tag=tag,count=len(r),n=sum(x['n'] for x in r),**{k:avg(x[k] for x in r) for k in ('ref','reproj')},
                   **{k:avg(x[k] for x in c) for k in ('initial','seconds','measurement','geometry','local','backend')},
                   peak=max(x['peak'] for x in c),fallback=sum(x['fallback'] for x in r))
            print('ARM',group,tag,*[round(rec[k],6) for k in ('ref','reproj','initial','seconds')],rec['fallback'],flush=True)
            if tag=='D8':
                print('MOVE',*[sum(u[k] for u in r) for k in ('change','rollback','empty','exclude_parent')],avg(u['mean_change_mm'] for u in r))
            checks.append(rec)
    q=J/'reports/49-direct/dev';R.verify(q);pins['direct']=R.sha(q/'verified.json')
    a=table(q/'intervals.csv');assert len(a)==12
    print('INTERVALS',*[sum(int(r[k]) for r in a) for k in ['total','observed','invalid','no_interval','degenerate','eval_anchor','useful']],avg(float(r['exact_hit']) for r in a))
    for z in table(q/'depth-mean.csv'):
        if z['tag'] in ('anchor','D7','D8') and z['part'] in ('repeated','unique','weak','strong') and z['stage'] in ('direct','center','fitted'):
            print('REGION',z['tag'],z['stage'],z['part'],*[round(float(z[k]),5) for k in ['avg','hit5','bad20']])
    d=J/'reports/49-audit'
    for n,r in [('projection',rows),('compute',cost),('means',checks)]:R.table(d/(n+'.csv'),r)
    R.seal(d,dict(program=VERSION,pins=pins),sorted(d.glob('*.csv')))
    R.verify(d);print('LOCK49',R.sha(d/'verified.json'))
if __name__=='__main__':main()

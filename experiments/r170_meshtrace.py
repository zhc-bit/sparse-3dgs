"""R170. Trace the DP-GS gap to published scene values with the very same native meshes under two scorers."""
import csv,os,math,sys
from pathlib import Path
from statistics import fmean,median
from experiments import r43_record as R
from experiments.r43_record import sha,match,read
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
P=sha(Path(__file__))
REP=J/'reports/replications/dtu3/170'
DP=J/'results/R170DP';E=J/'results/R170Eval';PC=J/'results/R170PC'
AUTH=REP/'author-paper/8fb3b47af801'
UNIFIED=REP/'c7ec1233c838/primary'
OUT=REP/'trace'/P[:12]
def table(f):
    with f.open() as t:return list(csv.DictReader(t))
def once():
    seal=read(DP/'sealed.json');a=R.verify(AUTH)['request'];b=R.verify(UNIFIED)['request']
    assert a['program']=='8fb3b47af80137d08bca11006270f51822a3775ab122d181778cf70814da9ad9'
    assert b['program']=='c7ec1233c83867fdfe54081b0ee300c4e1413ce595d6edc8b9f103b129b487ca'
    assert seal['plan']==a['plan']==b['author']
    assert sha(DP/'sealed.json')==b['author_seal']==read(E/'all.json')['gate']
    scans=sorted(map(int,seal['scans']));assert len(scans)==15
    rows=[];compare=[];by={}
    for t in ['AuthorG','CenterG','KCenterG']:
        by[t]={int(r['n']):r for r in table(UNIFIED/(t+'.csv'))}
        assert sorted(by[t])==scans
    for n in scans:
        i=str(n)
        src=AUTH/f'scan{n}';match(src/'verified.json',a['proof'][i])
        v=R.verify(src);r=v['request'];q=v['metrics']
        y=E/f'pred/scan{n}';match(y/'verified.json',read(E/'all.json')['rows'][i]['pred'])
        w=R.verify(y);u=w['cells']['DPGS']
        assert r['receipt']==seal['scans'][i]==w['request']['seal']
        assert r['mesh']==v['artifacts']['fuse_post.ply'][1] and r['invalid']==w['invalid']
        meta=read(DP/'plan.json',a['plan'])['rows'][i]
        stamp=read(R.ROOT/meta['receipt']/'sealed.json',r['receipt'])
        assert r['mesh']==stamp['post']['sha']
        same=u['intermediate']==v['artifacts']['culled_mesh.ply'][1]
        assert u['max_error_mm']<1.e-8
        yp=E/f'geo/DPGS/fixed23/scan{n}/K5'
        req=read(yp/'request.json',read(yp/'proof.json')['request'])
        assert req['mesh']==u['sha'] and req['truth']==r['truth'] and req['seed']==23
        g=read(yp/'verified.json')['row']
        unified=float(g['keep'])
        assert abs(unified-float(by['AuthorG'][n]['CD']))<1.e-8
        k=float(by['KCenterG'][n]['CD']);p=float(by['CenterG'][n]['CD'])
        obs=q['overall'];printed=r['published']
        rows.append(dict(n=n,bad=int(r['invalid']),count=int(r['count']),same=int(same),printed=printed,observed=obs,
          gap=obs-printed,unified=unified,scorer_diff=unified-obs,pile=p,k=k,pc_dp=p-unified,pc_k=p-k))
        compare.append(dict(n=n,author_mesh=r['mesh'],eval_author=v['artifacts']['culled_mesh.ply'][1],eval_project=u['intermediate'],
          mm_identical=int(same),metres=u['sha'],max_error_mm=u['max_error_mm'],post=r['receipt'],author=sha(src/'verified.json'),project=sha(y/'verified.json')))
        print('EQUAL170',n,int(same),'%.9f'%(unified-obs),flush=True)
    reports=[]
    for name,sub in [('all',rows),('valid',[r for r in rows if not r['bad']]),('invalid',[r for r in rows if r['bad']]),('six',[r for r in rows if r['n'] in (55,63,65,69,83,97)])]:
        if not sub:continue
        d=[r['scorer_diff'] for r in sub]
        m=dict(group=name,n=len(sub),same=sum(x['same'] for x in sub),
            **{k:fmean(r[k] for r in sub) for k in ['printed','observed','gap','unified','scorer_diff','pile','k','pc_dp','pc_k']},
            mean_abs=fmean(map(abs,d)),max_abs=max(map(abs,d)),med_gap=median(r['gap'] for r in sub),
            sum_gap=sum(r['gap'] for r in sub),pair_abs=fmean(abs(r['gap']) for r in sub))
        reports.append(m);print('TRACE170',name,*[round(v,7) for v in list(m.values())[1:]],flush=True)
    files=[]
    for label,t in [('evidence',compare),('scores',rows),('trace',reports)]:
        y=OUT/(label+'.csv');R.table(y,t);files.append(y)
    req=dict(program=P,author=sha(AUTH/'verified.json'),unified=sha(UNIFIED/'verified.json'),sealed=sha(DP/'sealed.json'))
    R.seal(OUT,req,files);R.verify(OUT,req)
    print('TRACE_VERIFIED',sha(OUT/'verified.json'),flush=True)
if __name__=='__main__':once()

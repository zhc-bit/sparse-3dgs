"""43E. No evaluation data feed back into training. Four-scene paired audit."""
import argparse
from . import r43_record as rec,r43_submit as sub,r43_decide as st,r43_collect as coll

def select(M,keys,scenes):
    eligible=[x for x in (st.quality(M,k,scenes) for k in keys) if x['ok']]
    assert eligible
    return min(eligible,key=lambda r:(-r['delta'],r['arm']!='Parent',st.cost(M,r['arm'],scenes)))['arm']

def decide(rows):
    M=st.index(rows)
    fixed=['SH1-24','SH3-24']
    assert all(k in M for k in ('Parent',*fixed))
    names=[k for k in M if k.startswith(('Band','Axis'))]
    assert len(names)==8
    keys=['Parent',*names]
    aux=st.analyze(rows)
    paired=aux['paired']
    cv=[];folds=[]
    for n in st.DEV:
        tr=[i for i in st.DEV if i!=n]
        key=select(M,keys,tr)
        cv.append(dict(M[key][n],arm='LeaveOneOut'))
        folds.append(dict(scan=n,train=tr,choice=key,reason=st.quality(M,key,tr),
                          delta=M[key][n]['psnr']-M['Parent'][n]['psnr']))
    all_key=select(M,keys,st.DEV)
    full=st.quality(M,all_key,st.DEV)
    B={**M,**st.index(cv)}
    nested=st.quality(B,'LeaveOneOut',st.DEV)
    paired+=st.compare(B,'LeaveOneOut','Parent',st.COLOR+st.GEOM,'cross_validation')
    for k in names:
        m=k.split('-')[0];L=m[-1];r='SH'+L+'-24'
        paired+=st.compare(M,k,r,st.COLOR+st.SPEED,'same_order')
        if 'Eq' in m:
            paired+=st.compare(M,k,k.replace('Eq',''),st.COLOR+st.SPEED,'budget_scaling')
        if 'Axis' in m:
            paired+=st.compare(M,k,k.replace('Axis','Band'),st.COLOR+st.SPEED,'anisotropy')
        for n in st.DEV:
            b=M[k][n]
            assert b['params']==M[r][n]['params'] and b['budget']==24==b['selected']
            assert b['static'] and b['H5']==b['H20']==0
            if 'Eq' in m:
                assert b['detail_relative_df']<1e-5
                ratio=b['detail_sum_angular']/M[r][n]['detail_sum_angular']
                assert abs(ratio-1.)<1e-5
    aux['selection']=dict(fixed=full,cv=nested,folds=folds,
        checks=[st.quality(M,k,st.DEV) for k in M],promote=all_key if full['passed'] and nested['passed'] else 'Parent')
    return aux

def run(tag,bank):
    assert tag.isalnum() and bank.isalnum()
    names=['anchor',bank,'main']
    books=[sub.book_read(k) for k in names]
    d=rec.base()/'reports'/tag
    req=dict(name=tag,locks={n:b['stamp'] for n,b in zip(names,books)},
        **rec.metadata(__file__,sub.__file__,coll.__file__,st.__file__))
    if (d/'verified.json').exists():
        rec.verify(d,req);print('REUSE43E',tag);return
    rec.put(d/'request.json',req)
    q=coll.aggregate(books)
    names={'Parent','SH1-24','SH3-24',*books[1]['scenes']['24']['candidates']}
    assert len(names)==11
    for field in q:
        q[field]=[x for x in q[field] if x.get('arm',x.get('key')) in names]
    assert len(q['scene'])==len(q['ledger'])==44 and len(q['frames'])==1100
    q['reduced']=coll.reduced(q['bins'])
    results=decide(q['scene'])
    decision=results.pop('selection')
    q.update(results);rec.put(d/'choice.json',decision)
    files=[d/'request.json',d/'choice.json']
    for key,rows in q.items():
        if not rows:continue
        path=d/(key+'.csv');rec.table(path,rows);files.append(path)
    rec.seal(d,req,files,rows={k:len(v) for k,v in q.items()})
    rec.verify(d,req)
    for x in q['mean']:
        print('GROUP43E',x['arm'],x['psnr'],x['whole'],x['ssim'],x['wins'],x['fit'],flush=True)
    print('PICK43E',decision['promote'],decision['fixed']['arm'],decision['cv']['delta'],
        decision['fixed']['delta'],len(q['paired']),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True);p.add_argument('--bank',required=True)
    args=p.parse_args();run(args.tag,args.bank)

"""43F. No evaluation data feed back into training. Four-scene paired audit."""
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
    names=[k for k in M if k.startswith('D')]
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
        paired+=st.compare(M,k,'SH3-24',st.COLOR+st.SPEED,'vs_full_SH3')
        if k!='D3-24':paired+=st.compare(M,'D3-24',k,st.COLOR+st.SPEED,'same_gate_or_match')
        for n in st.DEV:
            b=M[k][n]
            assert b['budget']==24==b['selected'] and b['static'] and b['H5']==b['H20']==0
            assert b['detail_active']==b['detail_gate_G' if k=='DGeo3-24' else 'detail_gate_D']
            assert b['detail_outside_error']<=1.e-5
            assert b['detail_gate_D']<=b['detail_gate_G']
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
        rec.verify(d,req);print('REUSE43F',tag);return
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
        print('GROUP43F',x['arm'],x['psnr'],x['whole'],x['ssim'],x['wins'],x['fit'],flush=True)
    print('PICK43F',decision['promote'],decision['fixed']['arm'],decision['cv']['delta'],
        decision['fixed']['delta'],len(q['paired']),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True);p.add_argument('--bank',required=True)
    args=p.parse_args();run(args.tag,args.bank)

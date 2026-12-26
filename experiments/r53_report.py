"""Paired, equal-scene results. Read only sealed predictions and existing scores."""
from pathlib import Path
import sys
import r52_ms_stats as S
from r52_ms_stats import A,DEV,R,sha,read,J,summaries,compact,T,record
V=sha(Path(__file__).resolve())
def run(st):
    assert st.isalnum() and __debug__
    base,pin=S.qcheck('MSA')
    data,h=S.qcheck(st);new=read(J/'results'/st/'dev.json')['tags']
    end=['C','U70']+new
    assert set(data)=={(n,t) for n in DEV for t in new} and len(set(end))==len(end)
    raw={**base,**data};keys=list(raw[DEV[0],'C'])
    scores=[dict(scan=n,tag=t,**raw[n,t]) for n in DEV for t in end]
    summary=summaries(scores,['tag'],keys)
    delta=read(J/'reports/48A-repeat.json')['delta'];assert delta==.005
    pairs=[(x,y) for x in new for y in ['U70','C']]+[(new[0],x) for x in new[1:]]
    main=[];detail=[]
    for x,y in pairs:
        out={};val=lambda t,k:[raw[n,t][k] for n in DEV]
        for k in keys:
            high=(k in ('F1','F5') or k.endswith(('_hit5','_psnr','_ssim')))
            b=T.dist(DEV,val(x,k),val(y,k),1 if high else -1)
            detail.append(dict(x=x,y=y,key=k,**b));out[k]=b
        u=out['keep'];diff=lambda k:out[k]['diff']
        pct=lambda k:100.*diff(k)/out[k]['mean_y']
        a=dict(x=x,y=y,gain=-u['diff'],wins=u['wins'],losses=u['losses'],median=-u['median'],worst=u['worst_loss'],
            worst_scene=u['worst_scene'],jack_min=-u['jack_high'],jack_max=-u['jack_low'],ci_min=-u['hi95'],ci_max=-u['lo95'],p=u['p_exact'],
            d2s=diff('d2s_keep'),s2d=diff('s2d_keep'),dF1=diff('F1'),dF5=diff('F5'),dCap=diff('cap20'),dRaw=diff('mean'),
            psnr=diff('whole_psnr'),fgpsnr=diff('fg_psnr'),L200_pct=pct('whole_L200'),fgL200_pct=pct('fg_L200'),
            hit_pp=100*diff('whole_hit5'),fg_hit_pp=100*diff('fg_hit5'),miss_pp=100*diff('whole_miss_rate'))
        a.update({'gain'+str(n):raw[n,y]['keep']-raw[n,x]['keep'] for n in DEV})
        a['primary']=a['gain']>=delta and a['wins']>=3 and a['jack_min']>0 and a['worst']<=.02
        a['protection']=a['s2d']<=.005 and a['dF1']>=-.2 and a['L200_pct']<=1 and min(a['psnr'],a['fgpsnr'])>=-.05
        a['numeric']=a['primary'] and a['protection']
        print('MSA_PAIR',x,y,*[round(a[k],6) for k in ('gain','wins','dF1','s2d','L200_pct','hit_pp','psnr','fgpsnr')],int(a['numeric']),flush=True)
        main.append(a)
    for r in summary:
        print('MSA_AVG',r['tag'],*[round(r[k],6) for k in ('keep','d2s_keep','s2d_keep','F1','F5','cap20','mean','whole_L200','whole_hit5','fg_psnr')],flush=True)
    dst=J/'reports'/st/('effects-'+V[:12]);small=dst/'short'
    for key,cols,rows in [
      ('geo','scan tag keep d2s_keep s2d_keep F1 F5 cap20 mean',[r for r in scores if r['tag'] in new]),
      ('rgb','scan tag whole_psnr fg_psnr whole_L200 whole_hit5 whole_miss_rate fg_L200 fg_hit5',[r for r in scores if r['tag'] in new]),
      ('avg','tag keep d2s_keep s2d_keep F1 whole_L200 whole_psnr fg_psnr',summary),
      ('effects','x y gain wins jack_min worst dF1 s2d L200_pct psnr fgpsnr hit_pp',main),
      ('pair','x y gain24 gain37 gain40 gain106 median p ci_min ci_max',main)]:
        compact(small,key,cols.split(),rows,7)
    record(dst,dict(program=V,base=pin,source=h,seal=sha(J/'results'/st/'dev-sealed.json'),stats=S.PROG),
       dict(scores=scores,summary=summary,effects=main,paired=detail))
if __name__=='__main__':
    for st in sys.argv[1:]:run(st)

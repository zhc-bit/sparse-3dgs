"""Scoring-only inspection of holes, closures and cross-source complementarity.
GT is used only to assign audit strata. No refit / adjusted depths are written.
"""
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter
from .r7_score import rays,summarise,measures,table,pfm_source
from .r7_mesh import NS,IDS,folder,reproject
from .r9_direct import readmap
from . import real_anchor_surface as io

def profile(n):
    root=folder('R9');key=f'scan{n}';r,y,w,mask,held=rays(n)
    src={};z={}
    for stage in ['9A','9B1']:
        d=root/stage/key/'eval'
        reg=io.read(d/'complete.json')
        assert io.sha(root/('6F'+stage)/'frozen.json')==reg['bank']
        with np.load(io.verified(d/'all.npz',reg['arrays'])) as h:
            np.testing.assert_array_equal(y,h['gt'])
            for name in h.files:
                if name in ('gt','weak','valid'):continue
                if name in z:np.testing.assert_array_equal(z[name],h[name])
                z[name]=h[name]
        src[stage]=reg['bank']
    d=root/'9A'/key/'opportunity'
    if (d/'checked.json').is_file():raise FileExistsError(d)
    d.mkdir(exist_ok=True)
    xyz=r[:,:3]+r[:,3:]*y[:,None]*.001
    k={name:np.zeros(len(y),np.int8) for name in ('fov','label','visible','hidden','D5','D20','G5','P5','Djump','Dinterior','rim')}
    checks={}
    for cid in IDS:
        a=readmap(n,cid);uv,t,ok=reproject(a,xyz)
        j,i=uv.T
        truth,h=pfm_source(folder('R1'),folder('R2')/'data/frozen-surface-truth',n,cid)
        checks[cid]=h
        g=truth[i//2,j//2]*.001;here=ok&np.isfinite(g)&(g>0)
        k['fov']+=ok;k['label']+=here;k['visible']+=here&(np.abs(t-g)<=.005);k['hidden']+=here&(t-g>.005)
        k['rim']+=ok&((j<2)|(j>509)|(i<2)|(i>509))
        for key0,tag in [('direct','D5'),('g','G5'),('pure','P5')]:
            e=a[key0][i,j]
            k[tag]+=ok&(e>0)&(np.abs(e-t)<=.005)
        e=a['direct'][i,j]
        jump=(maximum_filter(a['direct'],3)-minimum_filter(a['direct'],3)>.006)[i,j]
        good=ok&(e>0)&(np.abs(e-t)<=.020)
        k['D20']+=good;k['Djump']+=good&jump;k['Dinterior']+=good&~jump
    E={a:measures(y,t) for a,t in z.items()};L={a:np.minimum(v,200.) for a,v in E.items()}
    old=E['direct'];miss=~np.isfinite(old)
    near=z['direct']<y-20;far=z['direct']>y+20
    groups={'all':np.ones(len(y),bool),'miss':miss,'near':near,'far':far,'ok':old<=20,'weak':w,
      'miss_out':miss&(k['fov']==0),'miss_noref':miss&(k['fov']>0)&(k['label']==0),
      'miss_hidden3':miss&(k['hidden']==3),'miss_hidden_all_in':miss&(k['hidden']>0)&(k['hidden']==k['fov']),
      'miss_seen':miss&(k['visible']>0),'miss_G5':miss&(k['G5']>0),'miss_P5':miss&(k['P5']>0),
      'miss_D5':miss&(k['D5']>0),'miss_D20':miss&(k['D20']>0),'miss_Dinterior':miss&(k['Dinterior']>0),
      'miss_Dedge_only':miss&(k['Djump']>0)&(k['Dinterior']==0),'miss_rim':miss&(k['rim']>0),
      'miss_no_D20':miss&(k['D20']==0),'miss_ov20':miss&(E['ov_union']<=20),
      'miss_badparent':miss&(E['ov_union']>20),'damaged':(E['ov_union']<=20)&(old>20)}
    for field in ('visible','fov','label','hidden','D20'):
        for i in range(4):groups['miss_'+field+str(i)]=miss&(k[field]==i)
    variants=['bridge20','bridge_all','nearest','close','overlayG','ov_union']
    def best(names):
        return L['direct']-np.minimum.reduce([L[a] for a in ['direct']+names])
    bounds={'D_only':best(['native504','nearest','mid','high','first','middle','scale3','median5']),
        'same_geometry':best(['nearest','native504','bridge20','bridge_all']),
        'parent':best(['ov_union']),'all':best([a for a in L if a not in ('A0','clean','connected')])}
    out=[]
    for name,m in groups.items():
        def avg(a):return float(a[m].sum()/len(y))
        row=dict(scan=n,part=name,n=int(m.sum()),total=len(y),L=avg(L['direct']))
        row.update({'best_'+tag:avg(b) for tag,b in bounds.items()})
        for v in variants:
            row[v]=avg(L['direct']-L[v])
            row['good_'+v]=int(np.sum(m&(E[v]<=20)))
        out.append(row)
    table(d/'rows.csv',out)
    io.npz_atomic(d/'profile.npz',**k,miss=miss,near=near,far=far,parent=E['ov_union'],direct=old)
    io.put(d/'checked.json',dict(code=io.sha(Path(__file__)),heldout=held,input_truth=checks,sources=src,
       table=io.sha(d/'rows.csv'),arrays=io.sha(d/'profile.npz')))
    return out
def main():
    root=folder('R9')/'9A';rows=[]
    for n in NS:
        d=root/f'scan{n}'/'opportunity'
        if not (d/'checked.json').exists():rows.extend(profile(n))
        else:
            j=io.read(d/'checked.json');assert j['code']==io.sha(Path(__file__))
            for s in csv.DictReader(io.verified(d/'rows.csv',j['table']).open()):
                rows.append({k:v if k=='part' else float(v) for k,v in s.items()})
    table(root/'opportunity.csv',rows)
    for t in summarise(root/'limits.csv',['part'],rows,list(rows[0])[2:]):
        if t['part'] in ('all','miss','miss_out','miss_hidden3','miss_hidden_all_in','miss_seen','miss_D20','miss_Dinterior',
             'miss_Dedge_only','miss_no_D20','miss_ov20','miss_G5','miss_noref','near','far','ok','damaged'):
            print(t['part'],*[round(t[k],4) for k in ('n','L','best_D_only','best_same_geometry','best_parent','best_all','bridge20','bridge_all','overlayG')])
    io.put(root/'opportunity.json',dict(rows=io.sha(root/'opportunity.csv'),mean=io.sha(root/'limits.csv'),code=io.sha(Path(__file__))))
if __name__=='__main__':main()


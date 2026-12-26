"""Short SHA-checked projections for the offline review copy. Full precision stays in the verified reports."""
from r52_seal import *
import csv
from statistics import mean
EXPORT=PAPER/'portable'
def letter(s):return str(s)
def pack(key,header,rows):
    assert len(rows)>0 and len(header)==len(rows[0])
    body=['%s'%(','.join(header))]+[','.join(str(v) for v in r) for r in rows]
    assert all(len(line)<=96 for line in body),(key,max(len(line) for line in body))
    p=EXPORT/(key+'.csv')
    with R.produce(p,'w') as f:f.write('\n'.join(body)+'\n')
    print('PORT52',key,len(rows),sha(p),flush=True)
    return p
def asc(rec,cols,scale=6):
    return [format(rec[c],'.%df'%scale) if rec.get(c)!=None else '' for c in cols]
def dtu():
    d=PAPER/'analysis/dtu';R.verify(d)
    results=read(d/'values.json')
    pairs=results['contrasts'];dt={(r['tag'],r['scan']):r for r in results['scene']}
    s='keep d2s_keep s2d_keep F1 F5 cap20'.split()
    q='whole_psnr fg_psnr whole_ssim fg_ssim fg_L200 fg_miss_rate'.split()
    for name,tags in [('K5',['K5']),('center',['K5Center']),('checked',[PAST,'DPGS','MAtCha','MAtChaDA3','DPgrid','K5sil','DPsil','M0grid','M1grid'])]:
        for ext,cols in [('G',s),('V',q)]:
            values=[[t,n]+asc(dt[t,n],cols) for t in tags for n in ALL if (t,n) in dt and cols[0] in dt[t,n]]
            pack(name+ext,['tag','n']+cols,values)
    for label,columns in [('MTS',F.TAGS),('initial',['D7','D3','D0','K5-r2','K5-r3'])]:
        pack(label,['n']+columns,[[n]+[format(dt[t,n]['keep'],'.7f') for t in columns] for n in ALL])
    pack('ablation',['n','T','S','M','all','D3_D7','D0_D7'],[[r['scan']]+asc(r,['T','S','M','all','D3_D7','D0_D7'],7) for r in results['margin']])
    pack('repeats',['n','cd1','cd2','cd3','range','F1','wholePSNR','fgPSNR'],[[r['scan']]+asc(r,['cd1','cd2','cd3','keep','F1','whole_psnr','fg_psnr']) for r in results['spread']])
    for subset,cols in [('G',s),('V',q)]:
        pack('AVG'+subset,['t']+cols,[[t['tag']]+asc(t,cols) for t in results['summary'] if t['group']=='all15' and cols[0] in t])
    chosen=[r for r in pairs if r['metric']=='keep' and r['group'] in ('all15','checks2','historical6')]
    for i in range(0,len(chosen),15):
        rows=chosen[i:i+15]
        pack('CD'+str(i),['x','y','n','win','diff','low95','hi95','low90','hi90','p'],[[x['x'],x['y'],x['n'],x['wins']]+asc(x,['diff','lo95','hi95','lo90','hi90','p_exact']) for x in rows])
def eth():
    d=PAPER/'analysis/eth';R.verify(d);z=read(d/'values.json')
    for part in ('near','all','source','far'):
        g='hit2 hit5 hit10 valid cap20 psnr ssim'.split()
        data=[r for r in z['scene'] if r['part']==part]
        pack('ext-'+part,['scene','arm','N','black']+g,[[r['scene'],r['arm'],r['views'],r['black']]+asc(r,g,5) for r in data])
    cols='hit2 hit5 hit10 valid cap20 conditional_cm'.split()
    pack('ex-mean',['group','arm','part']+cols,[[r['group'],r['arm'],r['part']]+asc(r,cols) for r in z['summary'] if r['part'] in ('near','all')])
def timecard():
    d=PAPER/'analysis/timing';R.verify(d);a=read(d/'values.json')
    f={(r['tag'],r['scan']):r for r in a['fps']}
    pack('speed',['n','K5','center','resident_s','warm_field_s'],[[n]+[format(f[t,n]['fps'],'.6f') for t in ('K5','K5Center')]+next((asc(r,['mean_s','field_s']) for r in a['resident'] if r['scan']==n),['','']) for n in ALL])
    pack('timing2',['n','tag','wall','native','field','peakMiB','fps','points'],[[r['scan'],r['tag']]+asc(r,['seconds','native','field'])+[r['peak_mib'],format(f[r['tag'],r['scan']]['fps'],'.4f'),r['count']] for r in a['first'] if r['scan'] in L.COMPARE])
    pack('center-time',['n','wall','field','peakMiB','bytes'],[[r['scan']]+asc(r,['seconds','field'])+[r['peak_mib'],r['bytes']] for r in a['first'] if r['tag']=='K5Center'])
def evidence():
    d=PAPER/'funnel';table=[]
    for s in Z.NAMES:
        root=d/s;R.verify(root);q=read(root/'summary.json')
        table+=q
    for ext,cols in [('first',['inside','interior','ncc','unique','gap','split','held','reverse','cycle','fused']),('last',['original','extra','conflict','sens_ncc','sep','abs_gap','z_med'])]:
        def make(r,k):return r[k] if isinstance(r[k],int) else format(r[k],'.6f') if r[k]!=None else ''
        pack('funnel-'+ext,['scene','tag']+cols,[[r['scene'],r['arm']]+[make(r,k) for k in cols] for r in table])
def temp():
    gate()
    rows=[]
    for n in ALL:
        p=O/f'geometry/K5/summary/scan{n}'
        if not (p/'verified.json').is_file():continue
        assert R.verify(p)['request']['gate']==gate()[1]
        x=read(p/'row.json');rows.append([n]+asc(x,'keep d2s_keep s2d_keep F1 F5 cap20'.split()))
    for r in rows:print(*r)
if __name__=='__main__':
    gate()
    for arg in sys.argv[1:]:{'dtu':dtu,'eth':eth,'time':timecard,'inputs':evidence,'peek':temp}[arg]()

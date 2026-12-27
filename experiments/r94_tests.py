"""Sealed sign tests for camera support (R93) and center crossing (R94)."""
from pathlib import Path
from r52_ms_rays import S,B,R,sha,read,J
import sys,math
P=sha(Path(__file__).resolve())
def main(r):
    p={'93':'894321c7c5e805fda7126e8e56ed26b9c74bcd2716f389719bdbe60c1921f723','94':'4adcc16eb5854584a61965a31d2cb4840af85a0c19dff98fc58f455537d1ef96'}[r]
    parent=J/'reports'/(r+'Swap')/p[:12]
    v=R.verify(parent/'summary')
    assert v['request']['program']==p
    a=S.A.table(parent/'summary/detail.csv')
    out=[];summary=[]
    for tag in ['PointMean','Loose','Conditional','NativeOnly','Sensor']:
        now=[]
        for n in S.DEV:
            s=parent/tag/f'scan{n}';q=R.verify(s)
            assert sha(s/'verified.json')==v['request']['endpoints'][tag+str(n)]
            d=[x for x in a if int(x['scan'])==n and x['tag']==tag and x['basis']=='cell' and x['factor'].endswith('Down')]
            assert len(d)==3 and d[-1]['factor'] in ('FrontDown','AcrossDown')
            mass=[float(x['l1']) for x in S.A.table(s/'split.csv') if int(x['endpoint'])==1 and int(x['key'])%2]
            assert len(mass)==3 and min(mass)>0
            ph=lambda i,key:float(d[i][key])
            rate=lambda key:1000.*(ph(2,key)/mass[2]-(ph(0,key)+ph(1,key))/(mass[0]+mass[1]))
            if r=='93':
                x=ph(2,'h1');y=ph(0,'L200');z=ph(0,'fg')
                m=x>0;g=y<0 or z<0
            else:
                x=rate('miss');y=rate('h1');z=rate('L200')
                m=x<0;g=y<0
            row=dict(tag=tag,scan=n,x=x,y=y,z=z,dose=mass[2]/sum(mass),first=int(m),second=int(g),both=int(m and g))
            out.append(row);now.append(row)
        cnt={k:sum(q[k] for q in now) for k in ('first','second','both')}
        passed=(min(cnt['first'],cnt['second']) if r=='93' else cnt['both'])>=3
        summary.append(dict(tag=tag,**{k:sum(q[k] for q in now)/4. for k in ['x','y','z','dose']},**cnt,passed=int(passed)))
    dest=parent/('sign-'+P[:12])
    data=dict(summary=summary,detail=out)
    for k,v in data.items():S.compact(dest/'short',k,list(v[0]),v,8)
    S.record(dest,dict(parent=sha(parent/'summary/verified.json'),program=P,rule=r),data)
    print('CHECK',r,summary[0]['passed']==1 and sum(q['passed'] for q in summary)>=3,flush=True)
if __name__=='__main__':main(sys.argv[1])

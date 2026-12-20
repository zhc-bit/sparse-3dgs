"""F6: independent physical area and held-view loss verification, no method selection."""
from pathlib import Path
import hashlib,json,csv,io,statistics as st
from .r44_fprotected import R,D,rec
from .r44_f6bridge import names
import sys
assert __debug__
arm0=sys.argv[2];FIELD,READ,AREA=names(arm0)
base=rec.base(44)/'results'
root=rec.checked(base/'44F-protected-summary'/FIELD)
root.mkdir(parents=True,exist_ok=True)
def load(p,sha=None):
 a=p.read_bytes()
 if sha:assert hashlib.sha256(a).hexdigest()==sha,p
 if p.suffix=='.json':return json.loads(a)
 return list(csv.DictReader(a.decode().splitlines()))
def save(name,rows):
 q=root/(name+'.csv')
 s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
 b=s.getvalue().encode()
 if not q.exists():
  with q.open('xb') as f:f.write(b)
 assert q.read_bytes()==b
d=base/'44F-protected-lock'/FIELD
lock=sys.argv[1];assert len(lock)==64
meta=load(d/'sealed.json',lock)
all0=load(d/'all.csv',meta['summary']);assert len(all0)==8
pins={};cams=[];receipts={}
by=[];areas=[]
for n in [24,37,40,106]:
 place=lambda q:base/('44D-'+q)/('scan'+str(n))
 p=base/'44F-protected-read'/('scan'+str(n))/READ;q=place('append-physical')/AREA
 b=rec.verify(q);pins[str(n)]=b['request']['native'];a=load(p/'verified.json',pins[str(n)])
 rec.verify(p);receipts[str(n)]=rec.sha(q/'verified.json')
 assert a['request']['regions']==b['request']['regions']==D.PIN
 assert len(load(p/'proofs.json',a['files']['proofs.json']))==42
 assert a['request']['seal']==lock and b['request']['native']==pins[str(n)]
 assert a['request']['scan']==b['request']['scan']==n
 get=lambda d,c,x:load(d/(x+'.csv'),c['files'][x+'.csv'])
 m=get(p,a,'metrics');s=get(p,a,'summary')
 native=get(q,b,'native');tasks=get(q,b,'tasks');summary=get(q,b,'summary')
 assert (len(m),len(s),len(native),len(tasks),len(summary))==(126,42,42,288,12)
 for h in summary:
  g=[u for u in tasks if u['rule']==h['rule'] and u['arm']==h['arm']]
  assert len(g)==24
  for key in ('fixTask','exactTask','strongTask','riskInside','riskEligible','eligibleTask'):
   assert abs(sum(float(u[key]) for u in g)-float(h[key]))<1.e-6
  assert abs(sum(float(u['net']) for u in g)-float(h['netTasks']))<1.e-6
  assert sum(float(u['net'])>0 for u in g)==int(h['positive'])
  assert sum(float(u['net'])>0 and float(u['strongTask'])>0 for u in g)==int(h['robust'])
  assert abs(float(h['fix'])-float(h['risk'])-float(h['net']))<1.e-6
  areas.append(h)
 for arm in ('Low','Mid'):
  z=base/'44F-protected'/('scan'+str(n))/FIELD/arm
  r=load(z/'verified.json',meta['files'][str(n)+'-'+arm])
  row,=get(z,r,'summary')
  rec.verify(z)
  assert r['request']['regions']==D.PIN and int(row['combined'])<=25401
  rel=get(z,r,'reload');assert len(rel)==108 and all(h['passed']=='True' and int(h['id_or_z'])==0 for h in rel)
  assert all(w['out']==w['deletion'] for w in rel[:12])
  oldroot=base/'44D-combined-lock/anchored1'
  oldmeta=load(oldroot/'sealed.json','d4504344dbf39405ce2574efd36ced42545fc1920314c0d6fb334f5e4376ce78')
  old=load(place('combined')/'anchored1'/arm/'verified.json',oldmeta['files'][str(n)+'-'+arm])
  assert all(old['request'][k]==r['request'][k] for k in ('parent','base','old','limit','net_limit'))
  assert row in all0 and int(row['combined'])==int(row['old'])+int(row['retained'])
  sub=lambda u:[x for x in u if x['arm']==arm]
  cases=[x for x in sub(m) if x['part']=='fg'];aux=sub(native)
  assert len(cases)==len(aux)==21
  assert sorted(u['camera'] for u in cases)==sorted(u['view'] for u in aux)
  for h in sub(s):assert h['passed']=='True' and int(h['id_or_z'])==0
  for v in cases:
   assert v['base_n']==v['trial_n']==v['K_n']
   h,=[x for x in aux if x['view']==v['camera']]
   assert h['n']==v['trial_n'] and int(h['changes'])==int(v['base_miss'])-int(v['trial_miss'])
   assert abs(float(h['save'])/int(h['n'])-float(h['improved']))<1.e-5
   cams.append(h)
   assert abs(float(h['improved'])-(float(v['base_L200'])-float(v['trial_L200'])))<2.e-6
  a1,=[h for h in sub(summary) if h['rule']=='disc']
  item=dict(scan=n,arm=arm,selected=int(arm==('Low' if n==37 else 'Mid')),retained=row['retained'],
      tasks=a1['positive'],robust=a1['robust'],net=a1['net'],correct=a1['fix'],risk=a1['risk'],
      withinTask=a1['netTasks'],gain=st.mean(float(h['improved']) for h in aux),
      psnr=st.mean(float(h['trial_psnr'])-float(h['base_psnr']) for h in cases),
      wrong=sum(int(h['wrong']) for h in aux),true=sum(int(h['correct']) for h in aux))
  item.update(exact=a1['exact'],strong=a1['strong'],virtual=int(row['rays']),direct=int(row['median']),over20=sum(int(h['beyond20']) for h in aux))
  if item['selected']:print('EVIDENCE',n,item['direct'],item['over20'],*[round(float(item[k]),4) for k in ['correct','risk','strong','withinTask']])
  by.append(item)
  if item['selected']:print(n,arm,item['retained'],item['tasks'],item['robust'],round(float(item['net']),6),round(item['gain'],8),item['wrong'],item['true'])
for rule in ('Low','Mid','Leave'):
 sub=[x for x in by if (x['arm']==rule if rule!='Leave' else x['selected'])]
 assert len(sub)==4
 print(rule,*[round(st.mean(float(x[k]) for x in sub),8) for k in ('net','gain','psnr')],sum(int(x['tasks'])>=2 and float(x['net'])>0 for x in sub))
save('F6-scenes',by);save('F6-area',areas);save('F6-native',cams)
req=dict(parent=lock,balls=D.PIN,read=pins,physical=receipts,**R.meta(__file__))
if not (root/'verified.json').exists():rec.seal(root,req,[root/f'F6-{key}.csv' for key in ('scenes','area','native')])
rec.verify(root,req)
print('CHECK_F6',rec.sha(root/'verified.json'))

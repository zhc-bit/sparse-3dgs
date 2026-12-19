"""E1: independent physical area and held-view loss verification, no method selection."""
from pathlib import Path
import hashlib,json,csv,io,statistics as st
from .r44_contest import rec,R
assert __debug__
base=rec.base(44)/'results'
root=rec.checked(base/'44E-contest-summary'/'duel1')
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
d=base/'44E-contest-lock/contest1'
import sys
lock='06a0f1c692aa719d3b5d8db99a6f0e4f6672e6b8b6d3e749bdb2150e65d8bf9b'
meta=load(d/'sealed.json',lock)
all0=load(d/'all.csv',meta['summary']);assert len(all0)==8
pins={};cams=[]
by=[];areas=[]
for n in [24,37,40,106]:
 place=lambda q:base/('44E-'+q)/('scan'+str(n))
 p=place('contest-read')/'contestRead1';q=place('contest-physical')/'contestArea1'
 b=load(q/'verified.json');pins[str(n)]=b['request']['native'];a=load(p/'verified.json',pins[str(n)])
 rec.verify(p);rec.verify(q)
 assert a['request']['commit']==b['request']['commit']=='88ff26b048c239b9250fa3e1dc9a3b6c1b745939'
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
  z=place('contest')/'contest1'/arm
  r=load(z/'verified.json',meta['files'][str(n)+'-'+arm])
  row,=get(z,r,'summary')
  assert r['request']['commit']=='1c7181ecae3a76ae379c9bd9ea072b602786fdf4'
  pp=base/'44D-combined'/('scan'+str(n))/'anchored1'/arm
  manifest=load(base/'44D-combined-lock/anchored1/sealed.json','d4504344dbf39405ce2574efd36ced42545fc1920314c0d6fb334f5e4376ce78')
  old=load(pp/'verified.json',manifest['files'][str(n)+'-'+arm])
  rec.verify(z)
  for key in ['base','old','donor','parent','limit','donor_lock']:assert r['request'][key]==old['request'][key],key
  for key in ['original','old','proposed','capacity']:assert r['summary'][key]==old['summary'][key]
  rel=get(z,r,'reload');assert len(rel)==108
  for i,u in enumerate(rel):
   assert float(u['rgb'])<=.01 and float(u['alpha'])<=.01 and int(u['id_or_z'])==0 and u['passed']=='True'
   if i<12:assert u['role']=='source' and u['out']==u['deletion']
   if i<12 or i>=84:assert int(u['potential'])==int(u['contested'])==0
   assert int(u['gained'])+int(u['contested'])==int(u['changes'])
   assert int(u['direct'])<=int(u['contested'])<=int(u['potential'])
  for f in ('potential','gained','contested','changes','direct'):assert sum(int(x[f]) for x in rel[12:84])==int(row[f])
  assert row in all0 and int(row['combined'])==int(row['old'])+int(row['retained'])
  sub=lambda u:[x for x in u if x['arm']==arm]
  cases=[x for x in sub(m) if x['part']=='fg'];aux=sub(native)
  assert len(cases)==len(aux)==21
  assert sorted(u['camera'] for u in cases)==sorted(u['view'] for u in aux)
  for h in sub(s):assert h['passed']=='True' and int(h['id_or_z'])==0
  for v in cases:
   assert v['base_n']==v['trial_n']==v['K_n']
   h,=[x for x in aux if x['view']==v['camera']]
   assert h['n']==v['trial_n'] and int(h['changes'])==int(h['contested'])+int(h['gained'])
   assert int(v['base_miss'])-int(v['trial_miss'])==int(h['gained'])
   assert int(h['lost'])<=int(h['correctOld'])<=int(h['contested'])
   assert abs(float(h['save'])/int(h['n'])-float(h['improved']))<1.e-5
   cams.append(h)
   assert abs(float(h['improved'])-(float(v['base_L200'])-float(v['trial_L200'])))<2.e-6
  a1,=[h for h in sub(summary) if h['rule']=='disc']
  item=dict(scan=n,arm=arm,selected=int(arm==('Low' if n==37 else 'Mid')),retained=row['retained'],
      tasks=a1['positive'],robust=a1['robust'],net=a1['net'],correct=a1['fix'],risk=a1['risk'],
      withinTask=a1['netTasks'],gain=st.mean(float(h['improved']) for h in aux),
      psnr=st.mean(float(h['trial_psnr'])-float(h['base_psnr']) for h in cases),
      wrong=sum(int(h['wrong']) for h in aux),true=sum(int(h['correct']) for h in aux))
  item.update({k:sum(int(x[k]) for x in aux) for k in ('contested','direct','gained','repaired','correctOld','fixedOld','lost','lost20','deepLost')})
  item.update(virtual_contest=row['contested'],virtual_possible=row['potential'],viaContest=a1['fromContest'],lostArea=a1['lost'])
  if item['selected']:print('CONTEST',n,arm,*[item[k] for k in ('virtual_possible','virtual_contest','contested','fixedOld','lost','lost20','viaContest')])
  by.append(item)
  if item['selected']:print(n,arm,item['retained'],item['tasks'],item['robust'],round(float(item['net']),6),round(item['gain'],8),item['wrong'],item['true'])
for rule in ('Low','Mid','Leave'):
 sub=[x for x in by if (x['arm']==rule if rule!='Leave' else x['selected'])]
 assert len(sub)==4
 print(rule,*[round(st.mean(float(x[k]) for x in sub),8) for k in ('net','gain','psnr')],sum(int(x['tasks'])>=2 and float(x['net'])>0 for x in sub))
save('R44-E1-held',by);save('R44-E1-area',areas)

save('R44-E1-cameras',cams)
paths=[root/f'R44-E1-{k}.csv' for k in ('held','area','cameras')]
req=dict(parent=lock,read=pins,**R.meta(__file__))
if not (root/'verified.json').exists():rec.seal(root,req,paths)
rec.verify(root,req)
print('CONTEST_CHECK',rec.sha(root/'verified.json'))

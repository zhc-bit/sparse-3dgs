from pathlib import Path
import json,hashlib,csv,math
from . import r43_record as rec
from statistics import mean
from itertools import combinations
import sys
out=rec.base(44)/"results/44G30-warp/warp3"
HERE=rec.base(44)/"results/44G31-allocate/replay1"
keys=["bonsai5","garden5","bonsai3","garden3"]
pin="4a2506f6a691ccc54b2987c39a4f0513a6d2486d66e823f8b65f4274e7ad63e5"
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
read=lambda f:json.loads(f.read_bytes())
def proof(d,sig=None):
 p=d/"verified.json";q=read(p)
 assert sig is None or sha(p)==sig
 assert q["request"]==read(d/"request.json") and all(sha(d/f)==h for f,h in q["files"].items())
 return q["request"]
lock=proof(out/"lock",pin)
assert set(lock["pins"])==set(keys)
def data(k):
 p=out/"pred"/k
 q=proof(p,lock["pins"][k]);assert q==lock["config"][k] and q["code"]["r44_plainwarp.py"]=="074f1681e4d604a99d2122f01a7ef35b6dee64ba9e1bb768e674e8948a0dd377"
 assert q["f7"]=="f5697ca175394f679cf7ba22c8afbc4ed6264023c525c7075beeff995a211cb6"
 s=out/"score"/k;v=proof(s)
 assert v["lock"]==pin and v["prediction"]==lock["pins"][k] and v==dict(**q,lock=pin,prediction=v["prediction"],truth=v["truth"])
 with (p/"predictions.csv").open() as f:pred=list(csv.DictReader(f))
 with (s/"results.csv").open() as f:rows=list(csv.DictReader(f))
 assert len(rows)==len(pred)==72
 for j,(u,y) in enumerate(zip(rows,pred)):
  assert all(u[a]==b for a,b in y.items()) and u["group"]==k and u["method"]==q["modes"][j%12]
  assert u["camera"]==str(q["targets"][j//12])
  assert abs(float(u["mapSSE"])+float(u["outSSE"])-float(u["zero"]))<1.e-6
  assert u["keep"]==rows[j//12*12]["keep"]
  if j%12:assert u["edge"]==rows[j//12*12+1]["edge"]
 return rows
RULES=("Wide","Size","Miss","Cost")
BASES=("Select","Jack","First")
def choices(k):
 p=out/"pred"/k
 sig=lock["pins"][k];v=proof(p,sig)
 assert v==lock["config"][k] and len(v["targets"])==6
 with (p/"predictions.csv").open() as f:pred=[r for r in csv.DictReader(f) if r["method"]=="Select"]
 assert len(pred)==6 and [int(r["camera"]) for r in pred]==v["targets"]
 values=[]
 for r in pred:
  count=int(r["pixels"])
  values.append(dict(key=k,camera=int(r["camera"]),Wide=int(r["part"]=="wide"),Size=count,Miss=count-int(r["mapped"]),
    Cost=count*min(float(r[f"cost{i}"]) for i in range(5))))
 masks={x:sorted(range(6),key=lambda i:(-values[i][x],values[i]["camera"]))[:3] for x in RULES}
 assert sorted(masks["Wide"])==[3,4,5]
 return {"positions":masks,"evidence":values,"pin":sig}
def plan():
 q=dict(pin=pin,code=sha(Path(__file__)),rules=list(RULES),armed={k:choices(k) for k in keys})
 d=HERE/"lock";rec.put(d/"request.json",q);rec.seal(d,q,[d/"request.json"]);rec.verify(d,q)
 print("F9_LOCK",sha(d/"verified.json"),flush=True)
def replay(h):
 sel=proof(HERE/"lock",h)
 assert sel==dict(pin=pin,code=sha(Path(__file__)),rules=list(RULES),armed={k:choices(k) for k in keys})
 d=HERE/"score"
 req=dict(lock=h,source={k:sha(out/"score"/k/"verified.json") for k in keys})
 rec.put(d/"request.json",req);files=[d/"request.json"]
 entries=[];pool=[];records=[]
 for k in keys:
  table=data(k);masks=sel["armed"][k]["positions"];location=sel["armed"][k]["evidence"]
  with (out/"pred"/k/"clips.csv").open() as stream:clips=list(csv.DictReader(stream))
  assert len(clips)==12
  views=[];times=[]
  for i,evidence in enumerate(location):
   cam=evidence["camera"]
   c=[x for x in clips if int(x["camera"])==cam]
   assert [int(x["seed"]) for x in c]==lock["config"][k]["seed"]
   times.append([float(x["seconds"]) for x in c]);assert min(times[-1])>0.
   views.append({x["method"]:float(x["psnr"]) for x in table if int(x["camera"])==cam})
   assert len(views[-1])==12
  for name in BASES:
   base=[v[name] for v in views];full=[v["Smooth"] for v in views]
   first=[v["SmoothS1"] for v in views];second=[v["SmoothS2"] for v in views]
   one=[(a+b)/2 for a,b in zip(first,second)]
   ct1=[x[0] for x in times];ct2=[x[1] for x in times]
   cost=[a+b for a,b in times];avg=[x/2 for x in cost];idx=range(6)
   def emit(label,selected,x,secs,num):
    keep=set(selected)
    for j in idx:
     row=dict(key=k,base=name,camera=location[j]["camera"],mode=label,n=num if j in keep else 0,
        sec=secs[j] if j in keep else 0.,fallback=base[j],full=full[j],value=x[j] if j in keep else base[j])
     entries.append(row)
   emit("None",[],base,[0.]*6,0);emit("Full",idx,full,cost,2)
   emit("AllOnce",idx,one,avg,1);emit("Seed1",idx,first,ct1,1);emit("Seed2",idx,second,ct2,1)
   for mode,x,spent,num in (("Pair",full,cost,2),("Once",one,avg,1)):
    for label,sub in masks.items():emit(mode+label,sub,x,spent,num)
    comb=list(combinations(idx,3));assert len(comb)==20
    gains=[]
    for sub in comb:
     gain=sum(x[j]-base[j] for j in sub)/6.;gains.append(gain)
     pool.append(dict(key=k,base=name,mode=mode,sub="_".join(str(location[j]["camera"]) for j in sub),
          dPSNR=gain,seconds=sum(spent[j] for j in sub)))
    assert abs(mean(gains)-(mean(x)-mean(base))*.5)<1.e-10
    oracle=sorted(idx,key=lambda i:(base[i]-x[i],location[i]["camera"]))[:3]
    assert abs(max(gains)-sum(x[j]-base[j] for j in oracle)/6.)<1.e-10
    emit(mode+"Oracle",oracle,x,spent,num)
    emit(mode+"Random",idx,[(x[j]+base[j])*.5 for j in idx],[v*.5 for v in spent],num*.5)
   for label in dict.fromkeys(i["mode"] for i in entries if i["key"]==k and i["base"]==name):
    cells=[i for i in entries if i["key"]==k and i["base"]==name and i["mode"]==label]
    assert len(cells)==6
    a=mean(i["value"] for i in cells)
    records.append(dict(key=k,base=name,mode=label,segments=sum(i["n"] for i in cells),seconds=sum(i["sec"] for i in cells),
      mean=a,gain=a-mean(base),difference=a-mean(full),min_delta=min(i["value"]-i["full"] for i in cells)))
 assert len(records)==204 and len(entries)==1224 and len(pool)==480
 for name,rows in [("policies",records),("cameras",entries),("subsets",pool)]:
  p=d/(name+".csv");rec.table(p,rows);files.append(p)
 rec.seal(d,req,files);rec.verify(d,req)
 print("F9_VALID",len(entries),len(pool),len(records),sha(d/"verified.json"),flush=True)
if __name__=="__main__":
 assert __debug__
 if sys.argv[1]=="lock":plan()
 else:
  assert sys.argv[1]=="read";replay(sys.argv[2])

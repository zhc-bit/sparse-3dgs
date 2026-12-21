"""46V1. Transfer official ETH3D academic training archives as byte ranges. No extraction before independent validation."""
import os,sys,time,hashlib,json,concurrent.futures as pool,subprocess
from pathlib import Path
from . import r43_record as rec
ROOT=rec.checked(rec.base(46)/"eth3d-pilot")
SIZES={"courtyard":{"jpg":425492376,"depth":428289105,"scan_eval":182151847,"undistorted":500990569},"delivery_area":{"jpg":372958192,"depth":388144128,"scan_eval":122553428,"undistorted":478076254},"electro":{"jpg":422635933,"depth":655596830,"scan_eval":250703286,"undistorted":514345623},"facade":{"jpg":1161258255,"depth":804421080,"scan_eval":176517224,"undistorted":1252088400},"kicker":{"jpg":408604363,"depth":415014798,"scan_eval":187677934,"undistorted":433074686},"meadow":{"jpg":240843557,"depth":146736485,"scan_eval":71229647,"undistorted":242353708},"office":{"jpg":231734054,"depth":441352937,"scan_eval":153021449,"undistorted":288765137},"pipes":{"jpg":109668393,"depth":127725253,"scan_eval":53851871,"undistorted":145321540},"playground":{"jpg":516165725,"depth":283987129,"scan_eval":91373482,"undistorted":573758167},"relief":{"jpg":287532557,"depth":686900728,"scan_eval":166131731,"undistorted":360586534},"relief_2":{"jpg":286463962,"depth":646673138,"scan_eval":163347709,"undistorted":358562735},"terrace":{"jpg":233760734,"depth":376720366,"scan_eval":151186849,"undistorted":277898146},"terrains":{"jpg":357963793,"depth":529179696,"scan_eval":150051099,"undistorted":461761123}}
CHUNK=2<<20
D=lambda x:hashlib.sha256(x).hexdigest()
def loc(scene,kind):
    assert scene in SIZES and kind in SIZES[scene]
    directory=rec.checked(ROOT/"data"/scene)
    return rec.checked(directory/(scene+"_dslr_"+kind+".7z"))
def fetch(pair):
    scene,kind=pair
    size=SIZES[scene][kind];f=loc(scene,kind)
    f.parent.mkdir(parents=True,exist_ok=True)
    u="https://www.eth3d.net/data/"+f.name
    start=time.monotonic();blocks=list(range(0,size,CHUNK))
    tmp=rec.checked(f.with_suffix(".7z.ranges"))
    sig=f.with_suffix(".7z.receipt.json")
    if sig.exists():
        h=rec.read(sig);assert h["bytes"]==size and h["url"]==u and h["hash"]==rec.sha(f)
        return h
    tmp.mkdir(exist_ok=True)
    def get(i):
        end=min(i+CHUNK,size)-1;sz=end-i+1
        dst=rec.checked(tmp/str(i))
        if dst.exists():
            assert dst.stat().st_size==sz
            return rec.sha(dst)
        for rep in range(5):
            r=subprocess.run(["curl","-q","--connect-timeout","14","--max-time","150","--proto","=https","--silent","--show-error","--fail","--range",f"{i}-{end}","--max-filesize",str(sz),"-i",u],capture_output=True)
            if r.returncode==0 and len(r.stdout)>sz:
                body=r.stdout[-sz:];head=r.stdout[:-sz].decode("latin1").lower().replace("\r","")
                if (" 206" in head and f"content-range: bytes {i}-{end}/{size}\n" in head and head.endswith("\n\n")):
                    if i==0:assert body[:6]==bytes.fromhex("377abcaf271c")
                    with rec.produce(dst) as g:g.write(body)
                    assert D(body)==rec.sha(dst)
                    return D(body)
            print("RETRY",scene,kind,i,r.returncode,len(r.stdout),rep,flush=True);time.sleep(2*(rep+1))
        raise IOError((scene,kind,i))
    print("ETH_FETCH",scene,kind,size,len(blocks),flush=True)
    with pool.ThreadPoolExecutor(max_workers=4) as p:
        seals=[]
        for j,k in enumerate(p.map(get,blocks)):
            seals.append(k)
            if j%5==0:print("ETH_RANGE",kind,j+1,len(blocks),round(time.monotonic()-start,2),flush=True)
    h=hashlib.sha256()
    if not f.exists():
        with rec.produce(f) as o:
            for ix,pin in zip(blocks,seals):
                raw=rec.checked(tmp/str(ix)).read_bytes();assert D(raw)==pin
                h.update(raw);o.write(raw)
    else:
        for ix,pin in zip(blocks,seals):
            raw=rec.checked(tmp/str(ix)).read_bytes();assert D(raw)==pin;h.update(raw)
    assert rec.sha(f)==h.hexdigest() and f.stat().st_size==size
    info=dict(scene=scene,kind=kind,url=u,bytes=size,hash=h.hexdigest(),chunks=seals,code=rec.sha(Path(__file__)),
        license="https://www.eth3d.net/",seconds=time.monotonic()-start)
    rec.put(sig,info)
    with f.open("rb") as fp:
        for ix,pin in zip(blocks,seals):
            p=rec.checked(tmp/str(ix))
            assert p.stat().st_nlink==1 and D(fp.read(CHUNK))==pin==rec.sha(p)
            p.unlink()
        assert not fp.read(1)
    tmp.rmdir()
    print("ETH_RECEIPT",scene,kind,size,info["hash"],round(info["seconds"],3),flush=True)
    return info
if __name__=="__main__":
    assert __debug__ and len(sys.argv)==3
    jobs=[(s,k) for s in sys.argv[1].split(",") for k in sys.argv[2].split(",")]
    assert len(jobs)==len(set(jobs)) and all(k in SIZES[s] for s,k in jobs)
    for job in jobs:fetch(job)

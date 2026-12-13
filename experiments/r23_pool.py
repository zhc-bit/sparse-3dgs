"""23A0: fixed real-query calibration bank. No image decoding or scoring."""
import os,time,argparse,math,subprocess,concurrent.futures
from pathlib import Path
from .dtu import HASHES,REVISION
from .r7_mesh import io,folder,scoped,NS,IDS
from .r6_weak_fast import table
from e1.prepare import _calibration
import numpy as np
META={"24":{"9":["2619abc51abd41ac0288ef1f0e7fb5939eb6ef36f1aa29322dfcaa96a7b69edb",2216255],"10":["639b4c8fb19686c13c0b85b7a176ea8c3b39a9202b8657f1e8c8c341f97504f1",2055930],"13":["d5ebc0fab6592506c79d1e2fb18734533e4a7e989e8395a78d8b0eda103a2027",2339751],"14":["71974bc8a33ef52ffd013a652d2933db4e20abbb1fdf5f2823a0a3632a0603e7",2598380],"22":["1164f2428f75c9b2f7a7fdd1bc98cb5c6e453b107487a05cd7c9e2f6196f83ca",2678630],"25":["a79a179d3a8967f7e5ab16f15c174530b68c62dd06b995dae0b2777012be8f1d",2650846],"28":["e1a15de15dda31c8e33cb03cb4602ac67fb5e9d66df5d748791cb23abcd24fd0",2274514],"31":["8926a57fbc0d53b1849319e4e129017ad4e19d41527582d5be1677d6a17483c1",2719123],"32":["194470bee12b4a61e1dab076ace5271edec051f8837503fc6db4a673ce9f1c2d",2927895],"45":["cc2afb1c6bb19d4c74ae30da9774afa1466d017e863dc5908a0877830a35ce61",2738745],"46":["4ec826251786a42fe0471e8077b22953062a83a06a2b3c7026437f1ab6a2149c",2622118]},"37":{"9":["df85f021a5669bd376bcf42ad9df03499ee0f3d0ba1a5a2b74149ecd4c97a85f",2281243],"10":["1580a1ff8b099b9c12a980cd4f3c28a5d34586083c50d970b8a045125f8bc10a",2328664],"13":["bd6d6b31f85231854da82c6c3e2783ddddaef912cc075e8e3e68be0d409e3b7b",2027434],"14":["d6a24c51689b76df797e28dda2c779339bd020852ac3ba0bf050fa2a6608b102",2008672],"22":["b235a09362a2f5a50f5f419988e1a4504a5ae54bb301c3cbbd157dc64e6628c6",2020331],"25":["a26b098eeba782883baa1428ce39a6ef6d6c21ba8d663d1454b73b42cfa8e04a",2051141],"28":["43b8a01fcb1dce5dd9e07e208683588f4e80595a1544ed1da5829881630793e1",2192194],"31":["5b882a116833fc48cd1a187f1bf86e35ee6e3c32dd6187a2c38991cd12a62db6",2156413],"32":["e489bf535fa6dc654c5c0dac7595322f18aa08716fbaf4352101fee0d0d823bd",2107809],"45":["235cacc93302b8f46264a8064c282cab7046498dc45b9d3aad475174ccaf17cc",2282142],"46":["1eb616acf2d00387c4d084c95308844c96cbf8c655156963dfb78b5f0f635d14",2368165]},"40":{"9":["169768465f49c87cc08d4831fee32ff032055f104bb6eab27dc39397dfdb2b48",2201646],"10":["3dd70581ab76f0a3c8b5d8fa7bc37d3249afbb4ea585d942dd214c20eb9daed4",2233187],"13":["62fe1389e5bdf95e2c9d0e7695eb4c8d690b83b1c16c8819c920a97f1deadb11",2346198],"14":["f2e6c527b6009abc0d707f3444d07e08524ba8d23e9ce0be323b030f5a7b51f5",2294274],"22":["187a757ae431742390f54e39b99ac78060ec67a5b0ccc7d4e36f3bf0b2e55ae9",2552532],"25":["26809ec775e93e3268d7b210fe63d921adbbc36f9d77f8c39604b6b6e03f82a0",2493814],"28":["b039ec08024308957c88c766ed92db8dead262776a9f9ce7ea12e74f9bfebc95",2444412],"31":["5a994af1bbacd30f9872cd1cd3bc8ff44a8e187aa288e032c2d0daf9e6740b4f",2689829],"32":["5089a72df32cd77f5d1589f1ba5e37bf6a6966b47273c159d480f5cce3fde1ac",2601277],"45":["c4ab60aba18174e9e71623e6b341cd47955549dc2cc03f3a1bf2413fe254a812",2841875],"46":["a6c8c9ecccb3b10a1745a3f872195f01076c2823232c34b0d57af48eba7a81d2",2876881]},"106":{"9":["445dd27b9f0f632b7fb224122ca3366e96f707a79cb7eed2991c346d13709909",2678189],"10":["7c0a0d5ee1b7175ccf4c33f228d68be99d65536e5bd66d3ba30079f37e1bc1f7",2702396],"13":["d811ad24ce724b2ee28f1f4f161eaf0c9bfaf272108db7457d7c1b520f76ef9a",2656352],"14":["aa0bd75b17aa13688dc2889d60d194ae01107b20bada172db32276dba9131b4c",2656105],"22":["1f39352320b4bae238f3fa5dadfe441031c4a9de8771bfb3db48d9533cdf4a70",2626353],"25":["82546783ce8173157598d9b9cac98a28a57174e08667797b65d1c2d40faac847",2551052],"28":["cf089aba702c283876d536debfab9acc1f5f3dedc3e337014e77e01485e40fb9",2486357],"31":["af018218bc0af1d6ba71d9a35ee1dc6f338841a4ec4b78d86be62a7c2a6c2dc0",2465827],"32":["f7a693f9d80359986219f34ec6221c39459787b8b82c1fd2dd70b738cca46a22",2479088],"45":["3cc70cb93a30307c70fd09476fbb794869ec6c49ffe0deda6bb79261a901a89f",2420679],"46":["7953e74ca7371397a6c37680b833bf693c31b532d8f4f186ecceb52992058a3a",2405186]}}
PAIRS=((13,31),(14,32),(9,45),(10,46))
TARGETS=tuple(t for pair in PAIRS for t in pair)
assert set(TARGETS).isdisjoint(set(IDS)|{23,24,26,27})
assert REVISION=='70ec15cd824556d17493e1c18e7e6c8b79f3ad94'
def calib(n,j):
    with np.load(io.verified(scoped(folder('R1')/f'data/scan{n}/cameras.npz'),HASHES[n][0])) as a:
        k,e,_,_=_calibration(dict(camera_id=int(j),size=[1600,1200]),a)
    e[:3,3]*=.001
    return np.diag([.42,.42,1.])@k,e
def geometry(n):
    e={j:calib(n,j)[1] for j in (*IDS,*TARGETS)};R=e[25][:3,:3]
    c={j:-p[:3,3]@p[:3,:3] for j,p in e.items()}
    report=[]
    for k,pair in enumerate(PAIRS):
        L=[1000*np.linalg.norm(c[j]-c[25]) for j in pair];ratio=max(L)/min(L)
        assert ratio<1.05
        for j,d in zip(pair,L):
            x,y,z=1000*R@(c[j]-c[25])
            theta=math.degrees(math.acos(np.clip((np.trace(R@e[j][:3,:3].T)-1.)/2,-1,1)))
            report.append(dict(scan=n,group=k,camera=j,ratio=ratio,base_mm=d,rx=x,ry=y,rz=z,
                nearest_mm=min(1000*np.linalg.norm(c[j]-c[t]) for t in IDS),turn_deg=theta))
    return report
def download(n,v,d,mirror):
    digest,size=META[str(n)][str(v)];assert v in TARGETS
    path=d/f'{v:06d}.png'
    if path.exists():
        io.verified(path,digest);assert path.stat().st_size==size
        return dict(sha=digest,bytes=size,method='previous')
    url=f'https://{mirror}/datasets/turandai/gaussian-surfels-dtu/resolve/{REVISION}/scan{n}/image/{path.name}'
    tmp=path.with_name(path.name+'.part')
    with (d/f'fetch{v}.log').open('ab') as h:
        res=subprocess.run(['curl','-q','-fsSL','--retry','2','--connect-timeout','8','--max-time','52',
            '--write-out','%%{http_code} %%{size_download} %%{time_total}\n'.replace('%%','%'),url,'-o',str(tmp)],stdout=h,stderr=h)
    if res.returncode:return dict(error='curl',rc=res.returncode)
    if tmp.stat().st_size!=size or io.sha(tmp)!=digest:return dict(error='checksum',bytes=tmp.stat().st_size)
    os.replace(tmp,path)
    return dict(sha=digest,bytes=size,method=mirror)
def run(n,out,mirror):
    d=folder('R23')/out/f'scan{n}';d.mkdir(parents=True,exist_ok=True)
    if (d/'sealed.json').exists():
        for f,h in io.read(d/'sealed.json')['files'].items():io.verified(d/f,h)
        return True
    assert [META[str(n)][str(i)][0] for i in IDS]==list(HASHES[n][1:])
    loc=geometry(n);table(d/'calibration.csv',loc)
    print('CAMERA',n,[(r['camera'],round(r['base_mm'],2),round(r['turn_deg'],2)) for r in loc],flush=True)
    result={}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        jobs={ex.submit(download,n,j,d,mirror):j for j in TARGETS}
        for f in concurrent.futures.as_completed(jobs):
            v=jobs[f];a=result[str(v)]=f.result()
            print('FETCH',n,v,a.get('bytes'),a.get('error','OK'),flush=True)
            io.put(d/'progress.json',result)
    if any('error' in r for r in result.values()):return False
    files={f'{j:06d}.png':result[str(j)]['sha'] for j in TARGETS};files['calibration.csv']=io.sha(d/'calibration.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,cam=HASHES[n][0],revision=REVISION,code=io.sha(Path(__file__)),source=result))
    print('SEALED',n,len(TARGETS),flush=True);return True
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',default='23A0');a.add_argument('--mirror',choices=['hf-mirror.com','huggingface.co'],default='hf-mirror.com')
    a.add_argument('--scan',type=int,nargs='+',choices=NS,default=NS);b=a.parse_args()
    assert b.out.isalnum()
    if not all([run(n,b.out,b.mirror) for n in b.scan]):raise SystemExit(2)

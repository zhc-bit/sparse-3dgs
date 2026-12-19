"""Paired Mip-NeRF 360 demonstration. Download only signed-range members from
the official dataset. Make the pose-only split before fetching any image. No
sparse observations, feature tracks or SfM point cloud enter either estimator.
"""
import argparse,struct,io,os,subprocess,zipfile,re,sys,time,hashlib,math,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import threading
slot=threading.BoundedSemaphore(10)
blocks=ThreadPoolExecutor(max_workers=10)
from scipy.spatial.transform import Rotation
from . import r43_record as rec
N=int(os.environ.get("R44_MIP_INPUTS","5"))
assert N in (3,5)
EXTRA=('flowers','treehill')
INDOOR=('bonsai','counter','kitchen','room')
SCENES=('bicycle','bonsai','counter','flowers','garden','kitchen','room','stump','treehill')
FILES=(('360_v2.zip',12535427936,'cef2ef3aeaf0c062dbe65130bc249870'),
       ('360_extra_scenes.zip',4488140217,'44f434fc32391c2d0be9bcd15f22bd6a'))
URL='https://storage.googleapis.com/gresearch/refraw360/'
def base():
    return rec.checked(rec.base(44)/('mip'+str(N)))
def dest(n):
    assert n in SCENES
    return rec.checked(base()/'data'/n)
class Cloud(io.RawIOBase):
    def __init__(self,index):
        self.name,self.size,self.etag=FILES[index];self.at=0
        self.lo=self.hi=0;self.buffer=b'';self.index=index;self.total=0
    def seekable(self):return True
    def readable(self):return True
    def seek(self,n,t=0):
        self.at=(0,self.at,self.size)[t]+n
        if self.at<0:raise ValueError(self.at)
        return self.at
    def tell(self):return self.at
    def part(self,lo,hi):
        import tempfile
        root=rec.checked(base()/'ranges'/self.etag)
        path=rec.checked(root/f'{lo}-{hi}.bin')
        if path.exists():
            v=path.read_bytes();assert len(v)==hi-lo
            return v
        start=lo;data=bytearray()
        with slot:
            for i in range(9):
                cmd=['curl','-q','--fail','--silent','--show-error','--location','--connect-timeout','12',
                     '--max-time','85','--max-filesize',str(hi-start),'-H','If-Match: "'+self.etag+'"',
                     '--range',f'{start}-{hi-1}',URL+self.name]
                p=subprocess.run(cmd,cwd=base(),stdout=subprocess.PIPE,stderr=subprocess.PIPE)
                if p.returncode in (0,18,28,56) and 0<len(p.stdout)<=hi-start:
                    data.extend(p.stdout);start+=len(p.stdout)
                    if start==hi:break
                print('RANGE_RETRY',self.name,lo,hi,i,p.returncode,start-lo,p.stderr[-115:],flush=True)
                time.sleep(min(8,2**i))
            else:raise IOError((lo,hi,self.name))
        assert len(data)==hi-lo
        with rec.produce(path) as f:f.write(data)
        return bytes(data)
    def block(self,lo,hi):
        assert 0<=lo<hi<=self.size and hi-lo<=240*1024**2
        step=1024**2
        ft=[blocks.submit(self.part,a,min(a+step,hi)) for a in range(lo,hi,step)]
        self.buffer=b''.join([f.result() for f in ft])
        self.lo,self.hi=lo,hi;self.total+=hi-lo
        if hi-lo>2**21:print('MEMBER5',self.name,lo,hi-lo,flush=True)
    def read(self,n=-1):
        lo=self.at
        if lo>=self.size:return b''
        hi=self.size if n is None or n<0 else min(lo+n,self.size)
        if hi<=lo:return b''
        if not (lo>=self.lo and hi<=self.hi):
            if lo>=self.size-2**21:self.block(self.size-2**21,self.size)
            else:self.block(lo,min(self.size,max(hi,lo+2**16)))
        self.at=hi
        return self.buffer[lo-self.lo:hi-self.lo]

def member(z,entry,out):
    if out.is_file():
        rec.checked(out)
        assert out.stat().st_size==entry.file_size
        import zlib
        assert zlib.crc32(out.read_bytes())==entry.CRC
        return
    rd=z.fp
    rd.block(entry.header_offset,min(rd.size,entry.header_offset+entry.compress_size+8192))
    b=z.read(entry)
    assert 0<len(b)==entry.file_size<300*1024**2
    with rec.produce(out) as fp:fp.write(b)

def colmap(d,*,training_only=False):
    a=io.BytesIO((d/'cameras.bin').read_bytes());b=io.BytesIO((d/'images.bin').read_bytes())
    def read(r,fmt):
        q=struct.Struct('<'+fmt);return q.unpack(r.read(q.size))
    bank={};entries={}
    for _ in range(read(a,'Q')[0]):
        cid,model,w,h=read(a,'iiQQ')
        assert model in (0,1),model
        if model==1:fx,fy,x,y=read(a,'4d')
        else:fx,x,y=read(a,'3d');fy=fx
        bank[cid]=(model,int(w),int(h),[[fx,0.,x],[0.,fy,y],[0.,0.,1.]])
    assert a.read()==b''
    num=read(b,'Q')[0];assert (num==N if training_only else 15<=num<=2000)
    for _ in range(num):
        rid,*pose,cid=read(b,'i7di');name=b''
        for k in range(384):
            c=b.read(1)
            if c==b'\x00':break
            name+=c
        key=name.decode();assert re.fullmatch('[A-Za-z0-9_-]+[.](jpg|jpeg|png)',key,re.I),key
        assert key not in entries
        npts=read(b,'Q')[0];b.seek(npts*24,1)
        assert (npts==0 if training_only else 0<=npts<=2000000)
        E=np.eye(4);w,x,y,z=pose[:4]
        E[:3,:3]=Rotation.from_quat([x,y,z,w]).as_matrix();E[:3,3]=pose[4:]
        model,W,H,K=bank[cid]
        entries[key]=dict(name=key,rid=rid,camera=cid,model=model,width=W,height=H,K=K,E=E.tolist())
    assert b.tell()==len(b.getbuffer())
    return [entries[k] for k in sorted(entries)]
def split(entries):
    n=len(entries);e=np.array([a['E'] for a in entries])
    C=-np.einsum('bi,bij->bj',e[:,:3,3],e[:,:3,:3]);F=e[:,2,:3]
    L=np.linalg.norm(C[:,None]-C[None],axis=-1)
    scale=float(np.median(L[np.triu_indices(n,1)]));assert scale>1.e-6
    metric=np.sqrt((L/scale)**2+np.linalg.norm(F[:,None]-F[None],axis=-1)**2)
    train=[min(j*(n//4),n-1) for j in range(5)]
    chosen=train.copy()
    for j in train:
        d=metric[j].copy();d[chosen]=np.inf
        chosen.append(int(d.argmin()))
    for _ in train:
        d=metric[:,chosen].min(1);d[chosen]=-np.inf
        chosen.append(int(d.argmax()))
    assert len(set(chosen))==len(chosen)==15
    rows=[]
    for j,i in enumerate(chosen):
        rows.append(dict(entries[i],idx=i,part=('input' if j<5 else 'near' if j<10 else 'wide'),
                   distance=float(metric[i,train].min())))
    return rows,scale
def select(z,scene,part):
    m=dest(scene);s=m/'calib'
    match=[x.filename for x in z.infolist() if x.filename.endswith(scene+'/sparse/0/cameras.bin') and x.filename.split('/')[-4]==scene]
    assert len(match)==1,(scene,match[:3],z.namelist()[:4])
    prefix=match[0][:-len('sparse/0/cameras.bin')]
    assert prefix.endswith(scene+'/')
    for key in ('cameras.bin','images.bin'):
        member(z,z.getinfo(prefix+'sparse/0/'+key),s/key)
    entries=colmap(s)
    full={k.split('/')[-1] for k in z.namelist() if k.startswith(prefix+'images/') and k.lower().endswith(('.jpg','.png','.jpeg'))}
    assert full=={r['name'] for r in entries},(len(full),len(entries),sorted(full-{r['name'] for r in entries})[:8])
    a,scale=split(entries)
    for r in a:
        group='images' if r['part']=='input' else 'images_2' if scene in INDOOR else 'images_4'
        key=prefix+group+'/'+r['name'];actual=[x for x in z.namelist() if x.lower()==key.lower()]
        if not actual:actual=[x for x in z.namelist() if x.rsplit('.',1)[0].lower()==key.rsplit('.',1)[0].lower()]
        assert len(actual)==1,(key,actual[:2])
        entry=z.getinfo(actual[0]);assert entry.filename.startswith(prefix+group+'/')
        r.update(member=entry.filename,crc=entry.CRC,nbytes=entry.file_size)
    req=dict(scene=scene,part=part,etag=FILES[part][2],total=len(entries),span=scale,views=a,
             code=rec.sha(Path(__file__).resolve()))
    if not (s/'split.json').exists():rec.put(s/'split.json',req)
    old=rec.read(s/'split.json')
    if old['code']=='3ab21062b244e04726c6addd660a735abffe027cd902edef552e8381f5c2a6e1':req['code']=old['code']
    assert old==req
    if not (s/'verified.json').exists():rec.seal(s,req,[s/f for f in ('split.json','images.bin','cameras.bin')])
    rec.verify(s,req)
    print('SELECT5',scene,len(entries),a[0]['width'],a[0]['height'],[r['idx'] for r in a],sum(r['nbytes'] for r in a),flush=True)
    return dict(name=scene,seal=rec.sha(s/'verified.json'),calibration=rec.sha(s/'split.json'))
def poses():
    book={}
    for j in [0,1]:
        x=Cloud(j)
        with zipfile.ZipFile(x) as z:
            print('INDEX5',j,len(z.namelist()),z.namelist()[:3],flush=True)
            for scene in SCENES:
                if (scene in EXTRA)!=(j==1):continue
                book[scene]=select(z,scene,j)
    p=base()/'splits-v1.json'
    if not p.exists():rec.put(p,book)
    assert rec.read(p)==book and set(book)==set(SCENES)
    print('SPLIT5',rec.sha(p),flush=True)
def posed(scene,pin):
    d=dest(scene)/'calib';registry=rec.read(base()/'splits-v1.json',pin)
    if N==5:assert sorted(registry)==list(SCENES)
    else:assert scene=='bonsai' and sorted(registry)==['bonsai']
    conf=registry[scene]
    rec.match(d/'verified.json',conf['seal']);rec.match(d/'split.json',conf['calibration'])
    return rec.verify(d)['request']
def images(scene,pin,part):
    info=posed(scene,pin);idx=info['part'];d=dest(scene)/part
    x=Cloud(idx);out=[]
    views=[r for r in info['views'] if (r['part']=='input')==(part=='train')]
    assert len(views)==(5 if part=='train' else 10)
    t=time.monotonic()
    with zipfile.ZipFile(x) as z:
        for r in views:
            f=d/r['name'];entry=z.getinfo(r['member'])
            assert (entry.CRC,entry.file_size)==(r['crc'],r['nbytes'])
            member(z,entry,f);out.append(f)
    import cv2
    sizes=[]
    for r,p in zip(views,out):
        a=cv2.imread(str(p),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
        assert a.ndim==3 and a.shape[2]==3 and a.dtype==np.uint8
        if part=='train':assert (r['height'],r['width'])==a.shape[:2],(r['name'],a.shape,r['height'],r['width'])
        sizes.append(list(a.shape[:2]))
    assert len(set(map(tuple,sizes)))==1
    req=dict(scene=scene,part=part,views=views,sizes=sizes,lock=pin)
    if not (d/'verified.json').exists():rec.seal(d,req,out)
    rec.verify(d,req)
    print('PHOTOS5',scene,part,len(out),sizes[0],x.total,round(time.monotonic()-t,2),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['poses','train','test'])
    p.add_argument('--pin');p.add_argument('--scenes',choices=SCENES,nargs='+',default=SCENES)
    a=p.parse_args()
    assert N==5 and base().is_dir()
    if a.action=='poses':poses()
    else:
        assert a.pin and len(set(a.scenes))==len(a.scenes)
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(images,s,a.pin,a.action) for s in a.scenes]
            for v in futures:v.result()

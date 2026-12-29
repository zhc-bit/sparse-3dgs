"""R178 evaluation-only visibility from the original DTU source axial depth maps.

Data are opened only after the readout driver validates frozen candidate and
reference receipts. Neither model receives the depth bank or the target view.
"""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

HERE = Path(__file__).absolute()
PIN = '3a251a3e72d88b2d477e247749856e9c0b458ebf07c6b928e4c13be77abffce0'
HELD = 'b9971bd4b0247f89cbbea84a9c4a5a49fdeb20f7f3788a6e54165c55974dee7c'
VIEWS = 'b126903bf5f826d0bb873d3ca97cfb57aa3f283af45ae617cf400f28d7f08760'
SOURCES = (22,25,28,4,38,0,8,44,18,40)
FRUSTUM = ('frustum3','frustum_extra7','frustum_none10')
VISIBLE = ('visible3','visible_extra7','unsupported10','visibility_unknown')
COUNT = ('outside','consistent','occluded','unknown')
HW = (1200,1600)


def need(ok,why):
    if not ok:
        raise ValueError(str(why))


def protocol():
    return dict(schema='r178.visible.1',manifest=PIN,sources=list(SOURCES),
        use='post-freeze evaluation only',depth='raw Pf 1600x1200, camera Z in mm, valid > 0',
        footprint='positive Z, [-0.5,width-0.5) x [-0.5,height-0.5), centre floor(uv+0.5)',
        window='3x3 in bounds, all nine positive, max-min <= 1 mm',
        consistent='all nine absolute Z errors <= 1 mm',
        occluded='query Z >= farthest of nine + 5 mm',
        unknown='missing or discontinuous window, front gap or ambiguous separation',
        groups=dict(visible3='one or more original supports',
            visible_extra7='all three outside/occluded AND one or more additional supports',
            unsupported10='all ten outside/occluded',
            visibility_unknown='all other positive target depths'),
        frusta=list(FRUSTUM),counts=list(COUNT),invalid='excluded, no ground truth for that ray')


def window(depth):
    """Conservative min/max in millimetres. No border extrapolation or filling."""
    need(depth.ndim==2 and depth.dtype==np.float32 and np.isfinite(depth).all(),'invalid source Z')
    kernel=np.ones((3,3),np.uint8)
    low=cv2.erode(depth,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    high=cv2.dilate(depth,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    low[(low<=0) | ((high-low)>1.)]=0.
    return low,high


def decode(data,rec):
    need(len(data)==rec['size']==7680016 and hashlib.sha256(data).hexdigest()==rec['sha256']
         and data[:16]==b'Pf\n1600 1200\n-1\n','source PFM')
    z=np.frombuffer(data,dtype='<f4',offset=16).reshape(HW)[::-1]
    need(int((z>0).sum())==rec['positive']>0,'source support')
    return window(np.ascontiguousarray(z))


def project(p,limits,hw):
    """0 outside, 1 consistent, 2 behind, 3 unresolved. Homogeneous p uses metres."""
    h,w=hw
    u,v,d=p.T
    inside=(d>0) & (u>=-.5*d) & (u<(w-.5)*d) & (v>=-.5*d) & (v<(h-.5)*d)
    out=np.zeros(len(p),np.uint8)
    ii=np.flatnonzero(inside)
    out[ii]=3
    x=np.floor(u[ii]/d[ii]+.5).astype(np.int32)
    y=np.floor(v[ii]/d[ii]+.5).astype(np.int32)
    ok=(x>0)&(x<w-1)&(y>0)&(y<h-1)
    ii=ii[ok]
    x,y=x[ok],y[ok]
    low,high=limits
    lo=low[y,x].astype(np.float64)
    hi=high[y,x].astype(np.float64)
    valid=lo>0.
    z=d[ii]*1000.
    out[ii[valid & (z>=hi-1.) & (z<=lo+1.)]]=1
    out[ii[valid & (z>=hi+5.)]]=2
    return out


def masks(view,cams,windows):
    """One backprojection for both partitions. Only the target GT defines the denominator."""
    h,w=view.valid.shape
    need(len(windows)==len(cams)==10 and
         all(a.shape==b.shape==(h,w) for a,b in windows) and
         view.depth_mm.shape==(h,w) and view.depth_mm.dtype==np.float32 and
         np.isfinite(view.depth_mm).all() and np.array_equal(view.valid,view.depth_mm>0),
         'aligned depth planes')
    frustum=np.full((h,w),255,np.uint8)
    visible=frustum.copy()
    inverse=np.linalg.inv(view.K).T
    R,t=view.E[:3,:3],view.E[:3,3]
    counts=np.zeros((10,4),np.int64)
    for start in range(0,h,64):
        y,x=np.nonzero(view.valid[start:start+64])
        if not len(x):
            continue
        y+=start
        z=view.depth_mm[y,x].astype(np.float64)*.001
        rays=np.column_stack((x,y,np.ones(len(x)))) @ inverse
        world=(rays*z[:,None]-t) @ R
        state=np.empty((10,len(x)),np.uint8)
        for i,((k,e),limits) in enumerate(zip(cams,windows)):
            p=(world@e[:3,:3].T+e[:3,3])@k.T
            state[i]=project(p,limits,(h,w))
            counts[i]+=np.bincount(state[i],minlength=4)
        trio=state[:3]
        rest=state[3:]
        frustum[y,x]=np.where(trio.any(0),0,np.where(rest.any(0),1,2))
        has3=(trio==1).any(0)
        extra=(rest==1).any(0) & ~(trio==3).any(0) & ~has3
        none=~((state==1)|(state==3)).any(0)
        visible[y,x]=np.where(has3,0,np.where(extra,1,np.where(none,2,3)))
    result={}
    for labels,names in ((frustum,FRUSTUM),(visible,VISIBLE)):
        need(np.array_equal(labels<len(names),view.valid),'partition drift')
        result.update({key:labels==i for i,key in enumerate(names)})
    need(np.all(counts.sum(axis=1)==int(view.valid.sum())) and
         not (result['visible3']&~result['frustum3']).any() and
         not (result['frustum_none10']&~result['unsupported10']).any(),'support conservation')
    audit={str(v):dict(zip(COUNT,row.tolist())) for v,row in zip(SOURCES,counts)}
    return result,audit


def metadata(H,bank,n,manifest):
    m=manifest
    need(m['protocol']=='r178.source-depth.1' and m['metadata']['held']==H.MANIFEST==HELD and
         m['metadata']['views']==VIEWS and tuple(m['views'])==H.SOURCES==SOURCES and
         tuple(m['excluded_test'])==H.TEST and not set(H.TEST)&set(SOURCES) and
         tuple(m['scans'])==H.SCANS and n in H.SCANS and
         m['cameras']==bank.db['cameras'] and len(m['files'])==150,'source protocol')
    group=m['by_scan'][str(n)]
    need(group['camera_sha256']==m['cameras'][str(n)] and group['count']==10 and
         group['members']==[f'scan{n}/depth/depth_map_{v:04d}.pfm' for v in SOURCES],'source identifiers')
    return group


class Evaluation:
    """Bind the immutable archives after model verification. Decode lazily during scoring."""
    def __init__(self,H,bank,n):
        v,j,_=H.roots()
        need(H.safe(HERE,j).is_file() and bank.j==j,'module scope')
        self.H,self.n=H,n
        self.man=H.safe(v/'source178.json',v)
        self.m=json.loads(H.bytes_checked(self.man,PIN))
        self.group=metadata(H,bank,n,self.m)
        self.archives={}
        self.stamps={}
        for i,pack in enumerate(self.m['packages'],1):
            name=pack['file']
            need(name==f'source178-{i:02d}.zip' and pack['scans']==list(
                 H.SCANS[:8] if i==1 else H.SCANS[8:]) and pack['count']==10*len(pack['scans']),'split')
            path=H.safe(v/name,v)
            stamp=H.stamp(path)
            need(stamp[2]==pack['bytes'],'archive length')
            H._check_zip_hash(path,stamp,pack['sha256'])
            with zipfile.ZipFile(path) as z:
                keys=[k for scan in pack['scans'] for k in self.m['by_scan'][str(scan)]['members']]
                need(z.namelist()==keys and len(set(keys))==pack['count'] and not z.comment,'archive names')
                for entry in z.infolist():
                    rec=self.m['files'][entry.filename]
                    need(entry.file_size==rec['size']==7680016 and entry.compress_size==rec['packed']
                         and entry.header_offset==rec['header_offset'] and entry.compress_type==8
                         and entry.CRC==int(rec['crc32'],16) and entry.flag_bits==0
                         and entry.external_attr>>16==0o100644,'source ZIP directory')
            need(H.stamp(path)==stamp,'archive changed')
            self.archives[name]=path
            self.stamps[path]=stamp
        need(len(self.archives)==2,'missing split')
        self.path=self.archives[self.group['package']]
        buf=H._camera_file(j,n,bank.db)
        self.cams=[]
        with np.load(io.BytesIO(buf),allow_pickle=False) as matrices:
            for key,c in zip(self.group['members'],SOURCES):
                rec=self.m['files'][key]
                mat=np.ascontiguousarray(matrices[f'world_mat_{c}'])
                need((rec['scan'],rec['camera'])==(n,c) and
                     hashlib.sha256(mat).hexdigest()==rec['world_mat_sha256'],'source transform')
                self.cams.append(H._calibration(buf,c)[:2])
        self.windows=None
        self.audit=None

    def check(self):
        need(self.H.sha(self.man.read_bytes())==PIN and
             all(self.H.stamp(p)==s for p,s in self.stamps.items()),'changed source-depth archive')

    def regions(self,view,cams):
        need(len(cams)==10 and all(np.array_equal(a,c) and np.array_equal(b,d)
             for (a,b),(c,d) in zip(cams,self.cams)),'source projection drift')
        self.check()
        if self.windows is None:
            with zipfile.ZipFile(self.path) as z:
                self.windows=[decode(z.read(k),self.m['files'][k]) for k in self.group['members']]
            self.check()
        result,self.audit=masks(view,cams,self.windows)
        return result

    def identity(self):
        return dict(protocol=protocol(),camera=self.group['camera_sha256'],package=self.path.name,
                    archives={p['file']:p['sha256'] for p in self.m['packages']},
                    members={k:self.m['files'][k]['sha256'] for k in self.group['members']})

"""Scan 69 shading ablation on a sealed mesh. Shared z/owner, CPU only.
No geometry edit. Use EDGE, HOUSE, CLEAN from the verified video environment.
"""
import argparse
import ctypes, subprocess, time
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from types import ModuleType,SimpleNamespace as NS

for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import cv2 as cv
import numpy as np

HERE=Path(__file__).absolute()
HOUSE='2ec4deb0494b3de721632e66fa2ec6dceba9540f76d4bc51c4d87e6972f471f5'
CLEAN='8f6101fce0699a31df2e2b7359d270cf498f73eb8cf8834139658401d027ee54'
EDGE='8b53ce5f93231ca3a84178eef403d9271ff1e37e88190d96118185d6c676d7d1'
VIDEO='a0deab003c162aaba07dcd2f18e077c0071d4dee75bf46e82a0290f113d2e7de'
VIEWS=(22,25,28)
CLIP='scan69-p1-v100widecleana'
cv.setNumThreads(1)

def need(q,msg):
    if not q:
        raise ValueError(msg)


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):
            h.update(b)
    return h.hexdigest()


def sig(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()


def safe(root,p):
    need(p.is_absolute() and root in p.parents and p.resolve()==p and '..' not in p.parts,p)
    return p


def module(j,key,pin):
    p=safe(j,Path(os.environ.get(key,HERE.with_name('r173_'+key.lower()+'.py'))))
    raw=p.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==pin,key+' identity')
    mod=ModuleType(key.lower())
    mod.__file__=str(p)
    exec(compile(raw,str(p),'exec'),vars(mod))
    return mod


def load_scene(j):
    need(__debug__ and j.parent==Path(os.environ['V']) and j.parent.name=='VRLab'
         and j.resolve()==j and j.is_absolute() and j in HERE.parents and
         j.parts[1:3]==('XYAIFS00','HOME') and sha(HERE)==os.environ['SNOW_SHA'],'deployment')
    edge=module(j,'EDGE',EDGE)
    root=j/'out/video-v100'/CLIP
    pins={}
    def get(file):
        p=safe(j,file)
        k=p.relative_to(j).as_posix()
        h=sha(p)
        need(pins.setdefault(k,h)==h,('input changed',k))
        return p
    def digest(p):
        return pins[get(p).relative_to(j).as_posix()]
    def read(p):
        return json.loads(get(p).read_bytes())
    def clip(name):
        return read(root/name)
    def check(name):
        return digest(root/name)
    manifest=clip('deliver/manifest.json')
    decoded=clip('deliver/verified.json')
    v100=clip('manifest/v100.json')
    inv=clip('manifest/inventory.json')
    build=clip('manifest/build.json')
    curve=clip('cameras/local.json')
    preview=clip('review/preview.json')
    frames=curve['frames']
    poses=sig(frames)
    need(clip('deliver/v100.json')==dict(runtime=check('manifest/v100.json'),
         manifest=check('deliver/manifest.json'),build=check('manifest/build.json')) and
         manifest['decoder_check']==check('deliver/verified.json') and manifest['outputs']==decoded['videos']
         and manifest['scan']==inv['scan']==v100['scan']==69 and manifest['sources']==list(VIEWS)
         and v100['trial']=='p1' and v100['clip']=='v100widecleana' and inv['render']==VIDEO
         and build['capability']==[7,0] and curve['script']==HOUSE and
         manifest['curve_sha256']==check('cameras/local.json') and len(frames)==240 and
         poses==manifest['pose_list']==decoded['cameras'] and sig(curve)==preview['curve']
         and check('review/preview.json')==manifest['preview_sha256'] and
         preview['token']==sig(dict(info=inv,build=build)) and
         decoded['token']==sig(dict(inputs=preview['token'],selected=manifest['decision'],cameras=poses)), 'clip')
    d=safe(j,Path(inv['field']))
    need(d.parent.parent.name=='p1' and d.parent.parent.parent.name=='scan69','scene')
    proof=read(d/'verified.json')
    files=proof['files']
    req=proof['request']
    done=read(d.parent/'complete.json')
    need(req['scan']==69 and req['tag']=='Pile' and req['shape']==[3,504,672] and
         inv['field']==manifest['field']==done['field']==str(d) and inv['files']==files and
         digest(d/'verified.json')==inv['verified']==done['proof']==manifest['verified_sha256'] and
         files['field.json']==manifest['field_sha256']==digest(d/'field.json') and
         files['surface.ply']==manifest['mesh_sha256']==done['mesh']==digest(d/'surface.ply') and
         files['median.npz']==manifest['median_sha256']==digest(d/'median.npz'),'model')
    with np.load(d/'median.npz',allow_pickle=False) as data:
        z,K,E=(data[k] for k in ('z','K','E'))
    need(z.shape==(3,504,672) and np.isfinite(z).all(),'median')
    src=safe(j,Path(inv['inputs']))
    obs=read(src/'scan69.json')
    need(req['aperture']['manifest']==digest(src/'scan69.json') and
         digest(src/'scan69.checks.json')==inv['checks'] and len(obs['photos'])==3, 'input')
    projection=clip('review/projection.json')
    need(sig(projection)==preview['calibration'],'projection')
    fg=build['foreground']
    cfg=fg['vertices']['config']
    need(cfg==v100['runtime']['display_cleanup'] and cfg['script']==CLEAN and cfg['house']==HOUSE
         and fg['recipe']['program']==HOUSE and fg['recipe']['alpha_threshold']==128, 'cleanup')
    H,C=module(j,'HOUSE',HOUSE),module(j,'CLEAN',CLEAN)
    tol=fg['recipe']['tolerance_px']
    need(0<=tol<=12,'silhouette tolerance')
    bank,labels,images={},{},{}
    for i,v in enumerate(VIEWS):
        row=obs['photos'][i]
        k,e=np.array(row['K']),np.array(row['w2c'])
        need(row['K']==projection[str(v)]['K'] and row['w2c']==projection[str(v)]['E'] and
             np.allclose(K[i],np.array([[.42,0,-.29],[0,.42,-.29],[0,0,1.]])@k,atol=.0006,rtol=0) and
             np.allclose(E[i],e,atol=1e-6,rtol=0),'camera alignment')
        bank[v]=(k,e)
        p=j/f'data/small_overlap/scan69/images/{v:04d}.png'
        need(digest(p)==fg["sources"][str(v)]["sha256"],'source RGBA')
        raw=cv.imdecode(np.frombuffer(p.read_bytes(),np.uint8),-1)
        need(raw.shape==(1162,1554,4),'source size')
        strict=cv.resize(raw[:,:,3],(1600,1200),interpolation=cv.INTER_LINEAR)>=128
        pad=cv.dilate(strict.astype('u1'),np.ones((2*tol+1,2*tol+1),'u1')).astype(bool)
        need(fg['sources'][str(v)]==dict(sha256=digest(p),support=H.digest(strict),count=int(strict.sum())),
             'alpha identity')
        images[v]=cv.resize(raw[:,:,:3],(1600,1200))[:,:,::-1]
        labels[v]=(strict,pad)
    data=NS(z=z,K=K,E=E,bank=bank,labels=labels,H=H,C=C,cfg=cfg,fg=fg,ply=d/'surface.ply')
    blocks,x,f,stages,meta=edge.reproduce(data)
    f=np.ascontiguousarray(f,dtype='i4')
    keep=stages[-1]
    source=np.concatenate([np.full(len(b.f),i,'u1') for i,b in enumerate(blocks)])
    # Only vertices on the SAME source grid share a normal. Do not weld the
    # three layers. Ignore degenerate contributions. No position filtering.
    tri=f[keep]
    a,b,c=x[tri].transpose(1,0,2)
    n=np.cross(b-a,c-a)
    normal=np.zeros_like(x)
    for t in range(3):
        for k in range(3):
            normal[:,k]+=np.bincount(tri[:,t],weights=n[:,k],minlength=len(x))
    normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-16)
    renderer=compile_cpu(j)
    return NS(root=root,frames=frames,pins=pins,x=x.astype('f4'),f=f,source=source,
              stage=stages[1].astype('u1')+keep.astype('u1'),normal=normal.astype('f4'),engine=renderer)

CPP=r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
struct V {float x,y,z;};
inline V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
inline V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
inline V operator*(V a,float b){return {a.x*b,a.y*b,a.z*b};}
inline float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
inline V unit(V a){return a*(1.f/max(1.e-12f,sqrtf(dot(a,a))));}
inline V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
inline float shade(V n,V a){
    if(dot(a,n)>0)n=n*(-1.f);
    const V key=unit({-.46f,-.61f,-.79f}),fill=unit({.85f,.35f,-.45f});
    return 235.f*min(1.f,.18f+.63f*max(0.f,dot(n,key))+.12f*max(0.f,dot(n,fill))+.07f*(1+n.z)*(1+n.z));
}
extern "C" void draw(int count,V *p,V *local,V *normal,int *faces,uint8_t *source,uint8_t *stage,
                     uint8_t *dst,float *zc,int *own,float *layers,uint8_t *mask){
    constexpr int W=4800,H=3600,S=1600*1200;
    vector<float> z(W*H,INFINITY),flat(W*H,250),phong(W*H,250);
    for(int t=0;t<count;++t){
        const int i0=faces[3*t],i1=faces[3*t+1],i2=faces[3*t+2];
        V a=p[i0],b=p[i1],c=p[i2];
        if(min({a.z,b.z,c.z})<=.01f)continue;
        int x0=max(0,int(ceilf(min({a.x,b.x,c.x})))),x1=min(W-1,int(floorf(max({a.x,b.x,c.x}))));
        int y0=max(0,int(ceilf(min({a.y,b.y,c.y})))),y1=min(H-1,int(floorf(max({a.y,b.y,c.y}))));
        if(x1<x0||y1<y0)continue;
        V u=b-a,v=c-a;
        float det=u.x*v.y-v.x*u.y;
        if(fabsf(det)<1.e-10f)continue;
        V fn=unit(cross(local[i1]-local[i0],local[i2]-local[i0]));
        float base=shade(fn,local[i0]);
        for(int y=y0;y<=y1;++y)for(int x=x0;x<=x1;++x){
            float X=x-a.x,Y=y-a.y;
            float l=(X*v.y-Y*v.x)/det,m=(u.x*Y-u.y*X)/det,d=1-l-m;
            if(l< -1.e-6f||m< -1.e-6f||d< -1.e-6f)continue;
            d/=a.z;l/=b.z;m/=c.z;
            float depth=1.f/(d+l+m);
            int k=y*W+x,j=(y/3)*1600+x/3;
            bool center=(x%3==1 && y%3==1);
            if(center)mask[j]=max(mask[j],uint8_t(1+stage[t]));
            if(stage[t]!=2)continue;
            if(center){
                float &sz=layers[source[t]*S+j];sz=min(sz,depth);
            }
            if(depth>=z[k])continue;
            z[k]=depth;
            if(center){zc[j]=depth;own[j]=t;}
            flat[k]=base;
            V n=normal[i0]*d+normal[i1]*l+normal[i2]*m;
            phong[k]=shade(dot(n,n)<1.e-12f?fn:unit(n),local[i0]);
        }
    }
    for(int j=0;j<S;++j){
        float a=0,b=0,c=0;
        int o=(j/1600)*3*W+(j%1600)*3;
        for(int y=0;y<3;++y)for(int x=0;x<3;++x){
            int k=o+y*W+x;
            a+=flat[k]; b+=phong[k];
            // Constant neutral fill, fixed for all frames. Retain cast-free shading.
            c+=isfinite(z[k])?(.70f*phong[k]+.30f*163.f):250.f;
        }
        auto pack=[](float f){int v=int(nearbyintf(f/9.f));return uint8_t(v==250?255:v);};
        dst[j]=pack(a);dst[j+S]=pack(b);dst[j+2*S]=pack(c);
    }
}
"""

def compile_cpu(j):
    tmp=safe(j,j/'tmp')
    with tempfile.TemporaryDirectory(dir=tmp,prefix='snow69-') as work:
        lib=Path(work)/'draw.so'
        env=dict(os.environ,TMPDIR=work,TEMP=work,TMP=work)
        subprocess.run(['g++','-std=c++17','-shared','-O3','-fPIC','-ffp-contract=off','-x','c++','-','-o',str(lib)],
                       input=CPP.encode(),cwd=work,env=env,check=True)
        func=ctypes.CDLL(str(lib)).draw
        func.argtypes=[ctypes.c_int]+[ctypes.c_void_p]*11
        func.restype=None
        return func

def render(scene,idx):
    cam=scene.frames[idx]
    need(cam['frame']==idx and cam['size']==[1600,1200],'frame')
    K,E=[np.asarray(cam[k],'f4') for k in ('K','E')]
    local=scene.x@E[:3,:3].T+E[:3,3]
    normals=scene.normal@E[:3,:3].T
    p=local@K.T
    p[:,:2]=3*(p[:,:2]/np.maximum(p[:,2:],.001)+.5)-.5
    need(np.isfinite(p).all() and np.abs(p).max()<1e8,'projection')
    size=(1200,1600)
    result=np.zeros((3,*size),'u1')
    z=np.full(size,np.inf,'f4')
    own=np.full(size,-1,'i4')
    layers=np.full((3,*size),np.inf,'f4')
    mask=np.zeros(size,'u1')
    arrays=[p,local,normals,scene.f,scene.source,scene.stage,result,z,own,layers,mask]
    need(all(x.flags.c_contiguous for x in arrays),'layout')
    scene.engine(len(scene.f),*[x.ctypes.data for x in arrays])
    ok=own>=0
    need(np.array_equal(z,np.min(layers,0)) and np.array_equal(ok,mask==3)
         and ok.any() and (z>0).all(),'shared owner/z')
    stats=dict(frame=idx,camera=sig(cam),owner=hashlib.sha256(own).hexdigest(),z=hashlib.sha256(z).hexdigest(),
               stages=[int((mask>=i).sum()) for i in (1,2,3)])
    return dict(flat=result[0],phong=result[1],soft=result[2],stats=stats,mask=mask,owner=own,z=z,layers=layers)

def study(scene,idx,out):
    start=time.time()
    r=render(scene,idx)
    st=r['stats']
    ref=scene.root/'review'/f'mesh_{idx:03d}.png'
    old=cv.imread(str(ref),0)
    st['reference']=sha(ref)
    st['mae']=float(cv.absdiff(r['flat'],old).mean())
    need(st['mae']<.04,('flat drift',st['mae']))
    z,own,lay=r['z'],r['owner'],r['layers']
    src=scene.source[own]
    # Include only centres that have a complete 3x3 neighbourhood with
    # a depth range <=2 mm, then compare identical horizontal image pairs.
    q=z.copy()
    q[~np.isfinite(z)]=99
    ker=np.ones((3,3),'u1')
    valid=(cv.dilate(q,ker)-cv.erode(q,ker)<=.002)&(own>=0)
    s2=np.partition(lay,1,axis=0)[1]
    gap=(s2[valid]-z[valid])*1000
    st.update(interior=len(gap),other_02=int((gap<=.2).sum()),other_02_2=int(((gap>.2)&(gap<=2)).sum()))
    pair=valid[:,1:]&valid[:,:-1]
    switch=src[:,1:]!=src[:,:-1]
    st['contrast']={}
    modes=['flat','phong','soft']
    for tag,use in [('all',pair),('same',pair&~switch),('switch',pair&switch)]:
        row={'n':int(use.sum())}
        for mode in modes:
            dif=cv.absdiff(r[mode][:,1:],r[mode][:,:-1])[use]
            row[mode]=[float(dif.mean()),float(np.percentile(dif,95))]
        st['contrast'][tag]=row
    st['seconds']=time.time()-start
    print('SNOW',json.dumps(st),flush=True)
    panels=[]
    for key,title in zip(modes,['A   Face normals','B   Vertex normals','C   Vertex normals + fill']):
        view=r[key]
        panel=cv.resize(view,(800,600),interpolation=cv.INTER_AREA)
        strip=np.full((58,800),255,'u1')
        cv.putText(strip,title,(44,38),cv.FONT_HERSHEY_SIMPLEX,.94,28,2,cv.LINE_AA)
        panels.append(np.vstack([strip,panel,view[285:1085,400:1200]]))
    file=out/f'compare{idx}.png'
    need(cv.imwrite(str(file),np.hstack(panels)),'png')
    st['panel']=sha(file)
    return st


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--tag',required=True)
    a=parser.parse_args()
    j=Path(os.environ['J'])
    need(re.fullmatch(r'[a-z0-9-]+',a.tag),'tag')
    sc=load_scene(j)
    out=safe(j,j/'out'/('snow69-'+a.tag))
    out.mkdir()
    print('START',out,len(sc.x),len(sc.f),int((sc.stage==2).sum()),flush=True)
    rows=[study(sc,i,out) for i in (0,60,180)]
    result=dict(script=sha(HERE),inputs=sc.pins,frames=rows,
        scope='Only normals and lighting vary on identical visible samples. No geometry edit or CD claims.',
        measure='absolute horizontal gray difference in digital numbers, mean and 95th percentile')
    dst=out/'summary.json'
    dst.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('CHECKED69',sha(dst),flush=True)


if __name__=='__main__':
    main()

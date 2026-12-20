"""45B3f. Identify independently repairable same-task frame pairs without any side RGB or video."""
from . import r45_trackref as V
from .r45_trackref import B,cv2,np,sha,Path,argparse,time,json,hashlib
from itertools import product
PATH=B.ROOT/"local"
PIN="0072a5a4cfe7370b6cef1f6f4fba5a121481c5a0c4ed2bba8a0b0aa39465a728"
def root(t,n):
    assert n in B.SCANS and t.isalnum()
    d=PATH/t/f"scan{n}";assert d.resolve()==d
    return d
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def routes(n):
    p=B.ROOT/"routes";x=B.read(p/"verified.json",PIN)
    f=p/f"scan{n}.npz";assert sha(f)==x["files"][f.name]
    with np.load(f) as a:return a["behind"][:,0],a["ct"]
def crop(uv):
    x,y=np.rint(uv).astype(int)
    return int(np.clip(x-256,128,896-512)),int(np.clip(y-256,0,576-512))
def select(a,behind,ct):
    assert np.array_equal(ct,a["ct"])
    op=a["exposed"][:,:24]&behind[None]&~a["exposed"][0,:24][None]
    cc=a["exposed"][:,24:]&~a["exposed"][0,24:][None]
    vv=a["visible"];target=a["points"][:,0];E=a["E"]
    masks={};opts=[[] for j in range(24)];entries=[]
    yy,xx=np.ogrid[:512,:512]
    for i in range(1,16):
        area=cv2.distanceTransform((~vv[i]).astype("u1"),cv2.DIST_L2,5)
        for j in np.flatnonzero(op[i]):
            u,v=np.rint(a["uv"][i,j]).astype(int)
            x,y=crop((u,v));r,s=u-x,v-y
            if min(r,s,511-r,511-s)<32 or area[v,u]<4.:continue
            support=vv[i,y:y+512,x:x+512]
            m=(area[y:y+512,x:x+512]>=4.)&((xx-r)**2+(yy-s)**2<=96**2)
            if m.sum()<256 or support.sum()<512**2//4 or not m[::8,::8].any():continue
            assert m[s,r] and not (m&support).any()
            masks[i,j]=(m,x,y,support);opts[j].append(i)
    for j,L in enumerate(opts):
        for i,k in product([i for i in L if i<10],[i for i in L if i>=10]):
            z=cc[i]&cc[k];ctboth=int(z[::2].any() and z[1::2].any())
            r=target[j]-np.stack([V.invert(E[q]) for q in (i,k)])
            r/=np.linalg.norm(r,axis=1,keepdims=True)
            angle=float(np.degrees(np.arccos(np.clip(r[0]@r[1],-1,1))))
            size=min(int(masks[q,j][0].sum()) for q in (i,k))
            entries.append((ctboth,angle,size,-j,-i,-k))
    if not entries:return None,[],[]
    entries.sort(reverse=True)
    records=[dict(ct=int(d),angle=float(ang),size=int(sz),task=int(-q),fit=int(1-p),hold=int(1-b)) for d,ang,sz,q,p,b in entries]
    b=records[0];j=b["task"]
    return b,[(i,*masks[i,j]) for i in (b["fit"]-1,b["hold"]-1)],records
def pack(n,t):
    d=root(t,n);d.mkdir(parents=True,exist_ok=False)
    before,ct=routes(n);p=V.chart(n)
    req=dict(scan=n,tag=t,route=PIN,guide=B.LOCK,front=V.FRONT,
                 code={Path(f).name:sha(Path(f).resolve()) for f in (__file__,B.__file__,V.__file__)})
    B.write(d/"request.json",req);files=[d/"request.json"];entries=[];chosen=[];decisions=[]
    for arm in B.ARMS[:2]:
        a=V.get(n,arm)
        top,pairs,records=select(a,before,ct)
        decisions.append(dict(arm=arm,candidates=len(records),chosen=top))
        print("CROP",n,arm,len(records),top,flush=True)
        if top is None:continue
        for r in records:entries.append(dict(arm=arm,**r))
        im=V.nocut(p,a)
        for i,m,x,y,support in pairs:
            rgb=im[i,y:y+512,x:x+512]
            assert not rgb[m].any()
            c=rgb.astype("f4")/255.;c[m]=.5
            # Unknown outside the mask remains zero. Only the designated repair is an output.
            index=len(chosen);K=a["K"].copy();K[:2,2]-=[x,y];E=a["E"][i]
            target=a["points"][top["task"],0]
            uv,_=V.proj(target[None],K,E[:3,:3],E[:3,3])
            assert abs(uv[0]+[x,y]-a["uv"][i,top["task"]]).max()<.0005
            meta=dict(index=index,arm=arm,frame=i+1,x=x,y=y,task=top["task"],ct=top["ct"],angle=top["angle"],
                 N=int(m.sum()),known=int(support.sum()),context=digest(c),mask=digest(m),source=a["meta"]["guide"])
            f=d/f"input{index}.npz"
            with f.open("xb") as out:np.savez_compressed(out,context=c,mask=m,K=K,E=E,known=support,raw=rgb,point=target,px=uv[0])
            chosen.append(meta);files.append(f)
    f=d/"choice.json";B.write(f,dict(arms=decisions,frames=chosen));files.append(f)
    if entries:
        f=d/"candidates.csv";V.table(f,entries);files.append(f)
    B.write(d/"verified.json",dict(request=req,files={f.name:sha(f) for f in files}))
    print("LOCAL_PIN",n,len(chosen),sha(d/"verified.json"),flush=True)
def read(n,t,h):
    d=root(t,n);z=B.read(d/"verified.json",h)
    assert z["request"]["guide"]==B.LOCK and z["request"]["code"][Path(__file__).name]==sha(Path(__file__).resolve())
    for f,v in z["files"].items():assert sha(d/f)==v
    rows=json.loads((d/"choice.json").read_bytes())["frames"]
    assert len(rows)<=4 and len(rows)%2==0
    return d,rows
if __name__=="__main__":
    assert __debug__;cv2.setNumThreads(1)
    for n in B.SCANS:pack(n,"stage1")

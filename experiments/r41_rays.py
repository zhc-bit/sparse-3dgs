"""Evaluation only: identify which surfaces account for the positive and negative sides
of K's per-ray loss. Replay archived PLY and NPZ via the original renderers. Keep the
actual renderer outputs separate from the qualitative, downsampled panels.
"""
import os,sys,subprocess,csv
from .r41_state import *
from .r34_fov import (target,ready,bank34,msha,scaled,identification,official_model,
                      photometric,receipt as preceding,source,load,PIN)
from .r34_zone import attribution,ZONE,depths
from .r34_photo import sealed as archived
from .r39_eval import model39
LABELS=['native','shared','K','N']
BINS=['common_miss','K_only_miss','other_only_miss','both_near','K_only_far','other_only_far','both_far']
def old(n,k):
    b=suffix41(n)
    if k in ['K','N']:
        tag='39'+k+'E'+b;d,q,h=receipt39(n,tag);arm=branch41(k)
    else:
        tag='34X'+b;d,q,h=preceding(n,tag);arm=k
    def fetch(f):
        with io.verified(d/f,q['files'][f]).open() as a:
            return [x for x in csv.DictReader(a) if x['arm']==arm]
    a={int(x['view']):x for x in fetch('view_hashes.csv')}
    b0={int(x['camera']):x for x in fetch('views.csv') if x['part']=='fg'}
    assert len(a)==len(b0)==25
    return a,b0,q,h
def tile(x,caption):
    im=cv2.resize(x,(448,336),interpolation=cv2.INTER_AREA)
    v=np.zeros((373,448,3),np.uint8);v[:]=[25,30,40];v[37:]=im
    cv2.putText(v,caption,(11,25),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,246,247),1,cv2.LINE_AA)
    return v
def display(d,n,v,truth,mask,y,zone,images):
    byte=lambda x:(x.clamp(0,1)*255.).round().to(torch.uint8).cpu().numpy()
    tops=[tile(byte(truth),f'DTU {n}   |   camera {v}   |   captured')]
    z=torch.zeros_like(truth);palette=T([[.26,.24,.32],[.57,.58,.61],[.85,.23,.22],[.89,.59,.13],[.25,.61,.85],[.18,.68,.47],[.10,.11,.14]])
    z[mask]=palette[zone]
    bottom=[tile(byte(z),'Reference visibility in input photos')]
    for k,img,hit,err,rec in images:
        a=torch.zeros_like(truth)
        color=T([[.14,.64,.55],[.95,.75,.31],[.90,.36,.22],[.65,.28,.75],[.09,.10,.14]])
        j=(err>5).long()+(err>20).long()
        j[~hit]=3;j[y[mask]<=0]=4;a[mask]=color[j]
        tops.append(tile(byte(img),k+'   %.2f dB'%float(rec['psnr'])))
        bottom.append(tile(byte(a),'L5 %.3f    L200 %.3f mm'%(float(rec['L5']),float(rec['L200']))))
    line=np.zeros((79,2240,3),np.uint8);line[:]=[25,30,40]
    for i,t in enumerate(['Visibility   green: >=2 views    blue: 1 view    yellow: cropped    red: occluded in all 3    gray: uncertain    dark: absent / invalid',
                           'Absolute z error    teal: <=5 mm    yellow: (5,20] mm    red: >20 mm    purple: miss    dark: invalid    |    Scores measured at 1600 x 1200 before display.']):
        cv2.putText(line,t,(12,27+34*i),cv2.FONT_HERSHEY_SIMPLEX,.68,(240,240,240),1,cv2.LINE_AA)
    panel=np.vstack([np.hstack(tops),np.hstack(bottom),line])
    f=d/('view%02d.png'%v);assert cv2.imwrite(str(f),panel[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,3])
    check=cv2.imread(str(f));assert np.array_equal(check[:,:,::-1],panel)
    return f
@torch.no_grad()
def stage(n,ns,out):
    precise();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
    root=target(ns);assert ready(ns)==io.read(root/'eligibility.json')
    prior={k:old(n,k) for k in LABELS}
    lock={k:q[3] for k,q in prior.items()}
    home=scoped(folder('R41')/'diagnosis'/out/f'scan{n}')
    home.mkdir(parents=True,exist_ok=True);stamp=home/'verified.json'
    if stamp.exists():
        q=io.read(stamp);assert q['lock']==lock and q['code']==io.sha(Path(__file__))
        for f,h in q['files'].items():io.verified(home/f,h)
        return
    repo=scoped(folder('R2')/'src/MAtCha-official')
    assert subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()==PIN
    sys.path.insert(0,str(repo/'2d-gaussian-splatting'))
    from gaussian_renderer import GaussianModel
    with np.load(archived(n,source(n,'34E')[0],'full_std.npz'),allow_pickle=False) as f:
        w={k:f[k] for k in ('K','E')}
    bank,proof,_,hh=bank34(n,ns,root)
    frozen={}
    for k,(_,__,q,___) in prior.items():
        assert q['proof']==proof
        if k in ('K','N'):
            frozen[k]=(scaled,model39(n,root39(n,k),branch41(k)))
        else:
            tag,key,_=q['arms'][k]
            info=identification(n,tag)[1];assert info==preceding(n,tag)[1]['models']
            frozen[k]=(photometric,official_model(info,key,GaussianModel))
    ids=sorted(x[0] for x in bank);chosen=[ids[0],ids[len(ids)//2],ids[-1]]
    rows=[];audit=[];files={};refs={};assert len(ids)==25
    for v,k,e,im,y,sets in bank:
        fg=sets['fg'][0]
        aux=attribution(w,n,k,e,y,dict(sets,core=(torch.zeros_like(fg),None)))
        if refs:assert refs==aux['hashes']
        refs=aux['hashes'];zone=aux['index']//2;valid=aux['z']>0
        assert torch.equal(zone==6,~valid)
        count=int(valid.sum());outputs=[];used={}
        for name,(fn,model) in frozen.items():
            z,rgb,_,alpha,dt=fn(k,e,1200,1600,model,1)
            hashes=prior[name][0][v];metrics=prior[name][1][v]
            assert all(msha(a)==hashes[j] for j,a in [('median',z),('alpha',alpha),('rgb',rgb)]),(name,n,v)
            zv=z.squeeze()[fg];hit=zv>.01
            err=(depths(zv)-aux['z']).abs();L=err[valid].clamp_max(200.)
            assert count==int(metrics['n']) and int((valid&~hit).sum())==int(metrics['miss'])
            assert abs(float(L.mean())-float(metrics['L200']))<1.e-7
            assert abs(float(L.clamp_max(5).mean())-float(metrics['L5']))<1.e-7
            assert torch.all(L[~hit[valid]]==200.)
            used[name]=(hit[valid],L)
            audit.append(dict(scan=n,camera=v,method=name,rgb=hashes['rgb'],depth=hashes['median'],alpha=hashes['alpha'],
                             n=count,loss=float(L.mean()),miss=int(metrics['miss'])))
            if v in chosen:outputs.append((name,rgb,hit,err,metrics))
        if v in chosen:
            f=display(home,n,v,im,fg,y,zone,outputs);files[f.name]=io.sha(f)
        h,L=used['K'];z0=zone[valid]
        for key in ('native','shared','N'):
            u,M=used[key]
            # For hits, "far" always means >20 mm, independent of the truncation.
            category=torch.where(h&u,3+(L>20).long()+2*(M>20).long(),(~h&u).long()+2*(h&~u).long())
            idx=(7*z0+category).long()
            fields=[torch.ones_like(L),L,M,L.clamp_max(5),M.clamp_max(5),(L<=5).double(),(M<=5).double()]
            block=torch.stack([torch.bincount(idx,weights=t,minlength=42) for t in fields]).cpu().numpy()
            assert block.shape==(7,42) and block[0].sum()==count
            assert abs((block[1]-block[2]).sum()/count-float((L-M).mean()))<1.e-8
            for j,a in enumerate(block.T):
                rows.append(dict(scan=n,camera=v,other=key,zone=ZONE[j//7],kind=BINS[j%7],denom=count,
                   n=int(a[0]),K200=a[1],B200=a[2],K5=a[3],B5=a[4],goodK=int(a[5]),goodB=int(a[6])))
        if len(audit)%20==0:
            table(home/'rays.csv',rows);table(home/'audit.csv',audit)
            print('REPLAY',n,len(audit),round(time.monotonic()-start,2),flush=True)
    assert len(audit)==100 and len(rows)==3150 and len(files)==3
    for f in ('audit.csv','rays.csv'):files[f]=io.sha(home/f)
    io.put(stamp,dict(scan=n,lock=lock,code=io.sha(Path(__file__)),files=files,refs=refs,selected=chosen,
        manifest=hh,peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start))
    print('CONFIRMED',n,chosen,len(audit),len(rows),flush=True)
if __name__=='__main__':
    a,ns=args41();assert a.out.replace('_','').isalnum()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    for n in a.scan:stage(n,ns,a.out)

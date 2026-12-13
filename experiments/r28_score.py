"""28C1-C4. Post-seal evaluation. Never import this file from a proposal.
All no-evidence cases carry zero gain, and all test pixels stay in the denominator.
"""
from .r28_vote import *
from .r10_strata import reference
from scipy.ndimage import maximum_filter,minimum_filter

def truth28(n):
    y=np.floor((np.arange(256)+.5)*1200/256.).astype(int)
    a=[];m=[];sig={}
    for cam in IDS:
        g,h=reference(n,cam);sig[str(cam)]=h
        v=np.where(np.isfinite(g)&(g>0),g,0.)
        u=maximum_filter(v,size=3);l=minimum_filter(v,size=3)
        a.append(v[np.ix_(y,y+200)]);m.append(((u-l<=5.)&(l>0))[np.ix_(y,y+200)])
    return T(np.stack(a)),T(np.stack(m),torch.bool),sig

def score28(z,y,inner,delta,levels):
    # Each matrix has a method, source and pixel dimension. All units are millimetres.
    eps=y-z;d0=eps.abs();diff=(eps-delta).abs()
    cap=lambda a:a.abs().clamp_max(200.)
    loss=cap(eps)
    s=torch.stack([(levels>=k) for k in [1,2,3]])
    parts=torch.stack([y>0.,inner])
    assert (~(inner&(y<=0))).all()
    # Flatten only the two pixel axes. Batched GEMM sums all six policies on matching supports.
    data=dict(n=torch.ones_like(y),changed=delta.abs()>.01,
           action=delta.abs(),saturated=delta.abs()>=29.875,
           movable=(d0>=1)&(delta.abs()>=.125),correct=(d0>=1)&(delta*eps>0),
           win=diff<d0-.001,lose=diff>d0+.001,
           net5=(diff<=5.).int()-(d0<=5.).int(),hurt=(d0<=20.)&(diff>20.),rescued=(d0>20.)&(diff<=20.),
           before=loss,gain=loss-cap(eps-delta),half=loss-cap(eps-.5*delta),small=loss-cap(eps-delta.clamp(-3.,3.)),
           reverse=loss-cap(eps+delta),unit=loss-cap(eps-delta.sign()),
           fraction=loss-cap(eps-.25*delta),potential=torch.minimum(d0,delta.abs()))
    W=(parts[:,None,None]&s[None]).flatten(-2).permute(2,3,0,1,4).reshape(len(delta),3,6,-1).float()
    L=torch.stack([v.expand_as(delta).float() for v in data.values()],2).flatten(-2)
    a=(W@L.transpose(-1,-2)).double().cpu().numpy()
    cnt=parts.flatten(-2).sum(-1).cpu().numpy()
    return list(data),a,cnt
def unit28c():
    v=T([[[100.,200.],[95.,143.]]]).expand(3,2,2)
    d=(v-100.)[None].clamp(-30,30)
    keys,r,den=score28(torch.full_like(v,100.),v,v>0,d,torch.full_like(d,3))
    g=dict(zip(keys,r[0,0,0]))
    assert abs(g['gain']-65.)<.0001 and g['win']==3 and g['correct']==3 and g['reverse']==-65 and g['n']==4 and den[0,0]==4

def run28c(n,out,src,hashes):
    precision();torch.set_num_threads(2);cv2.setNumThreads(1);t=time.monotonic();unit28c()
    d=out28(n,out);sc=geom28(n);y,inner,truth=truth28(n)
    z=sc['Z']*1000.;base=(z-y).abs().clamp_max(200)
    u=b28(n,src)[1];assert u['base']==sc['base'] and u['methods']==MODES28
    table(d/'parent.csv',[dict(scan=n,cam=v,part=k,pixels=int(mask[i].sum()),loss=float(base[i][mask[i]].mean()),
            fine=int((base[i][mask[i]]<=5).sum()),bad=int((base[i][mask[i]]>20).sum())) for k,mask in [('all',y>0),('inner',inner)] for i,v in enumerate(IDS)])
    A=[];files={}
    for i,x in enumerate(u['records']):
        assert int(x['idx'])==i
        delta,lev,w=maps28(n,src,i);keys,r,den=score28(z,y,inner,delta,lev)
        rec={k:x[k] for k in ['scan','idx','entry','seed','mode','frame','view']}
        for j,name in enumerate(MODES28):
            for b,cam in enumerate(IDS):
                for l,row in enumerate(r[j,b]):
                    A.append(dict(**rec,cam=int(cam),method=name,part=['all','inner'][l//3],level=['raw','admit','sound'][l%3],
                       denominator=int(den[l//3,b]),**{k:round(float(v),5) for k,v in zip(keys,row)}))
        if (i+1)%16==0 or i+1==len(u['records']):
            f=f'eval{i//16:02d}.csv';table(d/f,A);files[f]=io.sha(d/f);A=[]
            io.put(d/'progress.json',dict(scan=n,last=i,files=files,seconds=time.monotonic()-t))
            print('SCORED',n,i+1,round(time.monotonic()-t,1),flush=True)
    files['parent.csv']=io.sha(d/'parent.csv')
    io.put(d/'sealed.json',dict(scan=n,files=files,stage=src,parent=hashes,truth=truth,
                       code=io.sha(Path(__file__)),n=len(u['records'])*len(MODES28)*18,seconds=time.monotonic()-t))
    print('DONE',n,len(files),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',nargs='+',type=int,choices=NS,required=True);p.add_argument('--out',required=True)
    p.add_argument('--src',required=True);a=p.parse_args();hashes=lock28(a.src)
    for n in a.scan:run28c(n,a.out,a.src,hashes)

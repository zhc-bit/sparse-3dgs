"""32G3: post-lock audit of real-source exposure. Labels never leave the audit."""
from .r32_maudit import *
from .r32_select import active32
import torch.nn.functional as F
import csv
@torch.no_grad()
def run(n,stage,src,audit,lock):
    precise();t=time.monotonic();d=out(n,stage)
    for st in lock:assert receipt(n,st)[2]==lock[st][str(n)]
    q=receipt(n,src)[1];w=get(n,q['inputs'],'full_std')
    gt,_,hs=reference32(n,w)
    f=get(n,q['correspondence'],'anchors')
    m=T(w['z'])*(.001*T(f['delta'])).exp()*1000.
    on=T(f['keep'],torch.bool);valid=(gt>0)&on
    double=T(f['paired'],torch.bool)
    assert (S:=int(valid.sum()))>0
    cams=[calibration(k,e,*gt.shape[-2:]) for k,e in zip(w['K'],w['E'])]
    keys=['raw','middle','once','active','contributors','shuffled','all']
    view={}
    for k in keys:
        w0,b,G=payload(n,src,k);view[k]=active32(w0,None,G,cams)
    B,C=view['raw'],view['middle']
    old=abs(B-m);new=abs(C-m)
    ini=on&(new>2.5)&(new>old+.25)
    touched=get(n,src,'active_scope')
    assert (ini==T(touched['initial'],torch.bool)).all()
    trigger=T(touched['receiver'],torch.bool)
    assert not (ini&~trigger).any()
    diff=abs(m-gt)
    # Three-by-three depth discontinuities, computed only after prediction freeze.
    lo=-F.max_pool2d(-gt[:,None],3,1,1)[:,0]
    hi=F.max_pool2d(gt[:,None],3,1,1)[:,0]
    rim=(lo<=0)|((hi-lo)>10.)
    good=diff<=2.5;trusted=old<=2.5
    groups=dict(all=valid,touched=valid&trigger,not_touched=valid&~trigger,
        clean=valid&trusted,suspect=valid&~trusted,accurate=valid&good,inaccurate=valid&~good,
        very_off=valid&(diff>5),front=valid&(C<gt),behind=valid&(C>gt),
        prior_front=valid&(m<gt-2.5),prior_back=valid&(m>gt+2.5),pair=valid&double,single=valid&~double,
        rim=valid&rim,interior=valid&~rim,same_depth=valid&(abs(C-m)<=2.5),initial=valid&ini,
        silent_new=valid&~trigger&(new<=2.5),silent_stable=valid&~trigger&(new>2.5),
        far_natural=valid&~trigger&(m>gt+2.5),occluding=valid&~trigger&(m<gt-2.5))
    for j in range(3):groups['camera'+str(SOURCES[j])]=valid & (torch.arange(3,device=gt.device)[:,None,None]==j)
    for name,sel in [('trusted',trusted),('untrusted',~trusted)]:
        for code,mask in [('right',good),('wrong',~good)]:
            u=valid&sel&mask
            for active,mark in [('direct',trigger),('other',~trigger)]:groups[name+'_'+code+'_'+active]=u&mark
    data={(r['arm'],r['part']):r for r in csv.DictReader(sealed(n,audit,'support.csv').open()) if r['kind']=='visible'}
    rows=[]
    for k in keys[1:]:
        z=view[k];a=abs(B-gt);v=abs(C-gt);r=abs(z-gt)
        for cutoff in (1,2,3,5,7,10,20):
            was=a<=cutoff;base=v<=cutoff;current=r<=cutoff
            loss=was&~current;save=~was&current
            flags=[loss,save,was&~base&current,was&base&~current,~was&base&~current,~was&~base&current,
                   loss&(z>gt),loss&(z<gt),loss&(r>20),loss&(diff>cutoff),loss&(r<cutoff+1.),
                   (base!=current),loss&trigger,loss&~trigger&~good]
            for part,u in groups.items():
                if cutoff!=5 and part!='all':continue
                ids=u.flatten().nonzero().flatten()
                A=[int(x.flatten()[ids].sum()) for x in flags]
                row=dict(scan=n,arm=k,cutoff=cutoff,part=part,N=len(ids),cost=A[0],save=A[1],net=A[1]-A[0],
                    avert=A[2],create=A[3],miss_save=A[4],more_save=A[5],back=A[6],front=A[7],severe=A[8],
                    bad_match=A[9],just_past=A[10],switched=A[11],triggered=A[12],wrong_silent=A[13],
                    actual20=float((a.clamp_max(20)-r.clamp_max(20))[u].sum()),
                    vs_mid20=float((v.clamp_max(20)-r.clamp_max(20))[u].sum()))
                assert row['front']+row['back']==row['cost']
                assert row['avert']+row['create']+row['miss_save']+row['more_save']==row['switched']
                if cutoff==5 and part=='all':
                    expected=data[k,'on']
                    assert int(expected['m'])==S and int(expected['cost'])==row['cost'] and int(expected['save'])==row['save']
                    print('CHECK',n,k,row,flush=True)
                rows.append(row)
    table(d/'cause.csv',rows)
    finish(n,stage,d,{},__file__,inputs=src,lock=lock,truth=hs,seconds=time.monotonic()-t)
    print('DONE',n,len(rows),round(time.monotonic()-t,2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True);p.add_argument('--src',required=True)
    p.add_argument('--audit',required=True)
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    locks={k:freeze(k,ns) for k in (a.src,a.audit)}
    for n in a.scan:run(n,a.out,a.src,a.audit,locks)

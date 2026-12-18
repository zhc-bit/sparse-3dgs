"""R44A, analytic splat division with two explicit negative controls.

Only local optical identities are tested. No scan, field, camera or image is
read. Pixel experiments below are an orthographic kernel surrogate. They do
not certify any of the scene-level safety rules.
"""
import argparse,math,os,itertools,csv,json,hashlib
from pathlib import Path
import numpy as np
MODES=('Half','Coincident','Ratio60','Area','Moments')
TRANSFERRED=('LAS','LASArea')
A=(.05,.15,.27,.40,.49,.5,.51,.6,.72,.8,.86)
R=(0.,.2,.5,.7)
def area_root(a,c,d,e):
    # cd(2b - e*b*b/2) = a. Rationalize the smaller root for nearly zero a.
    v=a/(c*d)
    assert 4.-2.*e*v>0
    return 2*v/(2+math.sqrt(4.-2*e*v))
def joint(a,r):
    def at(q):
        c=math.sqrt((1-(1+q)*r*r)/(1+q*.5))
        d=1/math.sqrt(1+q*.5)
        e=math.exp(-(r/c)**2)
        b=area_root(a,c,d,e)
        return q-b*e/(4-b*e),(b,c,d)
    lo,hi=0.,.30
    assert at(lo)[0]<=0<=at(hi)[0]
    for _ in range(68):
        q=(lo+hi)*.5
        if at(q)[0]<0:lo=q
        else:hi=q
    error,value=at((lo+hi)*.5);assert abs(error)<2.e-14
    return value
def choose(a,r,mode):
    assert 0<=r<=.70 and 0<a<=.86 and mode in MODES
    c,d=math.sqrt(1-r*r),1.
    if mode=='Half':b=a/2
    elif mode=='Coincident':b=1-math.sqrt(1-a)
    elif mode=='Ratio60':b=.6*a
    elif mode=='Area':b=area_root(a,c,d,math.exp(-(r/c)**2))
    else:b,c,d=joint(a,r)
    assert 0<b<=.86 and c>0 and d>0
    return b,c,d
def construct(a,r,mode):
    # Tangent adaptation of long-axis split (Deng et al., arXiv:2508.12313,
    # equation 9 and following text). Normal thickness is absent in a surfel.
    if mode in TRANSFERRED:
        assert r==.45
        c,d=1-r,math.sqrt(1-r*r)
        b=.60*a if mode=='LAS' else area_root(a,c,d,math.exp(-(r/c)**2))
        return min(.86,b),c,d,int(b>.86)
    return (*choose(a,r,mode),0)
def optical(r,b,c,d):
    e=math.exp(-(r/c)**2);q=b*e/(4-b*e)
    mass=c*d*(2*b-b*b*.5*e)
    v=(1+q)*r*r+(1+q*.5)*c*c
    w=(1+q*.5)*d*d
    center=1-(1-b*math.exp(-.5*(r/c)**2))**2
    return mass,v,w,center
def gaussian(x,y,r,c,d,b):
    return b*np.exp(-.5*(((x-r)/c)**2+(y/d)**2))
def integral(r,b,c,d):
    # Direct numerical integration on a uniform 2D grid, independent of optical().
    x,y=np.ogrid[-10:10:401j,-10:10:401j]
    left=gaussian(x,y,-r,c,d,b);right=gaussian(x,y,r,c,d,b)
    out=left+(1-left)*right
    assert out.max()<1 and out.min()>=0
    z=out.sum()
    return (z*.05**2/(2*math.pi),(x*x*out).sum()/z,(y*y*out).sum()/z,out[200,200])
def continuous():
    rows=[]
    for mode,a,r in itertools.chain(itertools.product(MODES,A,R),itertools.product(TRANSFERRED,A,(.45,))):
        b,c,d,clipped=construct(a,r,mode)
        t=optical(r,b,c,d);k=integral(r,b,c,d)
        gap=float(np.max(np.abs(np.subtract(t,k))))
        assert gap<2.e-12,(a,mode,r,gap)
        mass,u,v,p=t
        if mode in ('Area','Moments','LASArea') and not clipped:assert abs(mass/a-1)<1.e-12
        if clipped:assert b==.86 and mass<a
        if mode=='Moments':assert max(abs(u-1),abs(v-1))<1.e-12
        elif mode in TRANSFERRED:assert abs(c+r-1)<1.e-12 and abs(d*d+r*r-1)<1.e-12
        else:assert abs(c*c+r*r-1)<1.e-12 and d==1.
        if r==0 and mode=='Coincident':assert abs(p-a)<1.e-14
        rows.append(dict(mode=mode,a=a,r=r,b=b,c=c,d=d,clipped=clipped,mass_ratio=mass/a,major=u,minor=v,center=p,
           center_delta=p-a,center_change=int((p>=.5)!=(a>=.5)),residual=gap))
    return rows
def sampled():
    # Four fixed subpixel phases. Cropped supports are negligible here (grid
    # extends over six standard deviations), and all arms use identical rays.
    x,y=np.ogrid[-24:25,-24:25]
    rows=[]
    for a,scale,cos,ox,oy in itertools.product(A,(.75,2.,4.),(1.,.55,.2),(0.,.5),(0.,.5)):
        u=scale*cos;v=scale/1.6
        def eval1(shift,c,d,b):
            X=x+ox-shift*u;Y=y+oy
            proj=((X/(u*c))**2+(Y/(v*d))**2)
            low=2*(X*X+Y*Y)
            value=b*np.exp(-.5*np.minimum(proj,low))
            return np.where(value>=1./255.,value,0.)
        parent=eval1(0,1,1,a)
        for mode in MODES+TRANSFERRED:
            offset=.45 if mode in TRANSFERRED else .5
            b,c,d,clipped=construct(a,offset,mode)
            l=eval1(-offset,c,d,b);r=eval1(offset,c,d,b)
            child=l+(1-l)*r
            for front in (0.,.20,.47,.65):
                # "lost" means the source ray no longer selects this parent.
                # If a deeper layer exists, it can become a wrong first hit.
                old=(front+(1-front)*parent>=.5)&(front<.5)
                new=(front+(1-front)*child>=.5)&(front<.5)
                support=(parent>0)|(child>0)
                loss=int((old&~new).sum());extra=int((new&~old).sum())
                assert int(old.sum())-loss+extra==int(new.sum())
                if front>=.5:assert loss==extra==0
                rows.append(dict(mode=mode,clipped=clipped,a=a,scale=scale,cos=cos,ox=ox,oy=oy,front=front,
                    n=int(support.sum()),old=int(old.sum()),new=int(new.sum()),lost=loss,extra=extra,
                    mass_ratio=float(child.sum()/parent.sum()),alpha_max=float((1-front)*abs(child-parent).max()),
                    frame=int(loss+extra>0)))
    return rows
def directional():
    # A deployed K surfel stores two opacity endpoints, not a separate shape
    # per viewpoint. Fix the shape at the central view, then interpolate b.
    rows=[]
    for mode,(lo,hi) in itertools.product(MODES,[(.05,.86),(.25,.75),(.4,.6),(.5,.5),(.6,.86)]):
        r=.5
        bc,c,d=choose((lo+hi)*.5,r,mode)
        if mode=='Moments':
            e=math.exp(-(r/c)**2)
            left,right=[area_root(v,c,d,e) for v in (lo,hi)]
        else:left,right=[choose(v,r,mode)[0] for v in (lo,hi)]
        for t in np.linspace(0,1,21):
            a=lo*(1-t)+hi*t;b=left*(1-t)+right*t
            mass,u,v,p=optical(r,b,c,d)
            if mode in ('Area','Moments'):
                expected=.5*c*d*math.exp(-(r/c)**2)*t*(1-t)*(right-left)**2
                assert abs(mass-a-expected)<1.e-12
            rows.append(dict(mode=mode,lo=lo,hi=hi,t=t,mass_ratio=mass/a,delta=mass-a,major=u,minor=v,center_delta=p-a))
    return rows

def summary(rows,pix,ang):
    desc=[]
    for mode in MODES+TRANSFERRED:
        analytic=[q for q in rows if q['mode']==mode and q['r']==(.45 if mode in TRANSFERRED else .5)]
        sample=[q for q in pix if q['mode']==mode and q['front']<.5]
        changes=[q for q in ang if q['mode']==mode]
        assert len(analytic)==len(A) and len(sample)==len(A)*108
        def maxval(key,baseline=0,source=analytic):return max(abs(q[key]-baseline) for q in source)
        def count(key):return sum(q[key] for q in sample)
        d=dict(mode=mode,n=len(analytic),max_integral_abs_pct=100*maxval('mass_ratio',1),
            max_x_variance_pct=100*maxval('major',1),max_y_variance_pct=100*maxval('minor',1),
            center_gap=maxval('center_delta'),center_change=sum(q['center_change'] for q in analytic),
            clips=sum(q['clipped'] for q in analytic),cases=len(sample),changed_cases=count('frame'),
            old=count('old'),lost=count('lost'),extra=count('extra'),
            lost_pct=100*count('lost')/count('old'),extra_per_old_pct=100*count('extra')/count('old'),
            mean_pixel_mass_err_pct=100*float(np.mean([abs(q['mass_ratio']-1.) for q in sample])),
            max_alpha=maxval('alpha_max',source=sample),
            endpoint_interp_gap=maxval('delta',source=changes) if changes else None)
        desc.append(d)
        print('SPLIT44',mode,*[round(d[k],5) for k in ('max_integral_abs_pct','max_x_variance_pct','center_change',
                'clips','changed_cases','old','lost','extra','mean_pixel_mass_err_pct','max_alpha')],flush=True)
    assert len(set(v['old'] for v in desc))==1
    return desc
def save(root,tables):
    assert root.resolve()==root and not root.exists()
    if os.name=='nt':assert root.drive.upper()=='D:'
    else:assert Path('/UNICOMFS/sysu_xdliang_5/VRLab') in root.parents
    root.mkdir(parents=True)
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    meta=dict(version=sha(Path(__file__)),dataset='analytic only',r=list(R),opacities=list(A),files={})
    for k,rows in tables.items():
        f=root/(k+'.csv')
        with f.open('x',newline='',encoding='utf8') as o:
            writer=csv.DictWriter(o,fieldnames=list(rows[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(rows)
        meta['files'][f.name]=[sha(f),len(rows)]
    out=root/'checked.json'
    out.write_text(json.dumps(meta,indent=2)+'\n',encoding='utf8')
    print('SAVED44',sha(out),flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path)
    opt=p.parse_args()
    rows=continuous();pix=sampled();ang=directional()
    assert len(rows)==242 and len(pix)==11088 and len(ang)==525
    desc=summary(rows,pix,ang)
    print('INTEGRAL44',len(rows),max(r['residual'] for r in rows),len(pix),len(ang))
    save(opt.out.resolve(),dict(analytic=rows,pixels=pix,directions=ang,summary=desc))
if __name__=='__main__':main()

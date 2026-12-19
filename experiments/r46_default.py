"""Default K contract from the researcher. Historical pinned comparisons opt in explicitly."""
from copy import deepcopy
from . import r46_colorread as C
from .r46_colorread import rec,sh,G,SIX
PROFILE={"profile":"K","input":"native_full_frame","dtu":{"resolution":[1600,1200],"views":[22,25,28]},"sh_degree":3,"colour_steps":24,"appearance":"SH3","geometry":"complete_K","extension":"off","source":"user","effective_utc":"2026-12-19T15:24:55Z","caplive_as_separate_ablation":True,"legacy_pins_unchanged":True}
NATIVE='Native'
SH='SH'+str(PROFILE['sh_degree'])
STEPS=PROFILE['colour_steps']
COLOR_LOCK='d9a37fdede102ff61e4bb5d640cd8e8e543950a8e2c360156adfcd3e0f6ab1e1'
COLOR='color1'
def profile():
    assert SH=='SH3' and STEPS==24 and PROFILE['input']=='native_full_frame'
    assert PROFILE['extension']=='off' and PROFILE['dtu']==dict(resolution=[1600,1200],views=list(rec.INPUTS))
    return deepcopy(PROFILE)
def variants(n,aperture=NATIVE):
    assert n in SIX and aperture in G.PARENTS
    obj,pins=C.lookup(aperture,n,COLOR,COLOR_LOCK)
    for name in C.SOLVERS:
        d=C.C.place(n,aperture,COLOR,name);req=rec.read(d/'request.json')
        assert req['scan']==n and req['aperture']==aperture and req['arm']==name and req['degree']==int(name[-1])
        assert req['step']==STEPS and req['reg']==.035
    assert sh.degree(obj[SH])==3 and sh.degree(obj['SH1'])==1
    return obj,pins
def load(n):
    obj,pins=variants(n)
    return obj[SH],dict(config=profile(),scan=n,aperture=NATIVE,book=COLOR_LOCK,asset=pins[SH])

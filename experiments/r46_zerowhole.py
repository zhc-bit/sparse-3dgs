"""K15c. Full reconstruction with Z on the other A100, compared to 41 original R signatures."""
from . import r46_swapchain as S,r46_warp as Z,r46_zerostep as Y
from .r46_swapchain import rec,Path,ExitStack,patch,GPU,G,argparse
HERE=Path(__file__).resolve()
HOME=rec.checked(S.BASE.parent/"46K15-warp"/"whole1")
REPS={"24_0":"9af96eb095e48119a239bd2f8c011350defad59c2f17884fe2e037fd24f14bdf","40_0":"48053bb5150388f0102d0bd1247e0013146b58c7e5a4d1674da6fa40ad03bfa5","24_1":"e71e779fb501c548024da97279bee1aeda43399f0b6d77f9f4ec13a8c685843b","40_1":"2f7283a4f3105ccbb27c17fce6dd02ed18f5b341088b81bf7fa5bc79abc99791","37_0":"58e872138cb9fbae7ecd308e7f085255d92dfa8f51184767c68c7074535520b0","106_0":"91a4735aa2218704cce45690f4ef03fba7e6f09b830c8eb0989431b4dbd3d0dc","37_1":"387f729ea65b57df6c8d5eaa5b1981fdc94b3ab3732286b281a5d306db3281f3","106_1":"ef9dec144839b0d25d0e543860f09e316ef0c0b072d51bdb4d9a993af3427549"}
def use(n):
    e,ref=Y.prior(n);lib,op=Z.lib("Z")
    ids=[];q={}
    for i in (0,1):
        p=Z.ROOT/"replay1"/f"scan{n}"/f"p{i}";h=REPS[f"{n}_{i}"]
        rec.match(p/"verified.json",h);r=rec.verify(p)
        assert r["request"]["mode"]=="Z" and r["request"]["op"]==op and r["request"]["old"]==Y.LOCK[str(n)]
        assert r["request"]["initial"]==Y.OBS[str(n)] and r["request"]["gpu"]!=GPU
        assert r["depth"]==ref["z"] and r["rgb"]==ref["rgb"] and r["files"]["controls.csv"]==ref["files"]["controls.csv"]
        ids.append(r["pid"]);q["replay"+str(i)]=h
    assert len(set(ids))==2
    return lib,op,q
def main(n,t):
    assert n in G.SPLIT[str(1-int(GPU))] and t.isalnum()
    S.cards()
    lib,op,checks=use(n);sigs=S.signatures()
    sigs.update({Path(m.__file__).name:rec.sha(Path(m.__file__)) for m in (S,Y,Z)})
    sigs.update(warp_binary_seal=op,**checks)
    with ExitStack() as ctx:
        ctx.enter_context(patch.object(S,"HERE",HERE))
        ctx.enter_context(patch.object(S,"BASE",HOME))
        ctx.enter_context(patch.object(S,"signatures",lambda:sigs))
        ctx.enter_context(patch.object(S.U,"verify",lambda:(lib,op)))
        S.run(n,t,1)
        S.compare(n,t)
    p=HOME/t/f"scan{n}";m=rec.verify(p)
    assert m["request"]["source"]==S.PRIOR[str(n)] and m["request"]["code"]==rec.sha(HERE)
    assert not m["divergent"] and all(m["same"].values()) and m["err"]<.00002
    print("ZERO_WHOLE",n,GPU,m["err"],rec.sha(p/"verified.json"),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("tag");p.add_argument("scan",type=int,choices=S.SIX)
    a=p.parse_args();assert __debug__;main(a.scan,a.tag)

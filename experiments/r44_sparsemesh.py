"""44G3d. Rebuild the deterministic three-source grid once after exact
work-depth SHA checks. Neither the evaluation bank nor a GPU is needed.
"""
from . import r44_sparsejoint as J,r32_fit as fit,r7_mesh as mesh
from .r44_sparsejoint import A,R,L,P,sh,eq,S,rec,np,Path,DEV,ORDERS,csv,argparse
import tempfile
GUARD='106f78663794b19fa04ea9624677e1987fa1a59a287c363d219688f9ab738b06'
def locked():
    p=S.root('guard1')/'sealed';rec.match(p/'verified.json',GUARD)
    q=rec.verify(p)['request'];assert q['source']=='rank1' and q['training']==S.PIN
    for name,h in q['code'].items():rec.match(Path(__file__).parent/name,h)
    return q
def check(n,q,d):
    parent,m,h,K,E,Z=eq.state(n,'Native')
    assert m['files']['surface.ply']==m['mesh']['sha']
    ext=rec.match(parent/'surface.ply',m['mesh']['sha'])
    work={'work-'+str(v):R.digest(a) for v,a in zip(rec.INPUTS,Z)}
    evidence=[]
    for key in ORDERS:
        p=J.dirs('guard1',n,key)
        rec.match(p/'verified.json',q['pins'][str(n)][key]);r=rec.verify(p)
        assert r['request']['training']==S.PIN and r['stats']['violations']==0
        with (p/'replay.csv').open() as f:check=list(csv.DictReader(f))
        with (p/'alternate.csv').open() as f:extra=list(csv.DictReader(f))
        assert len(check)==len(extra)==36
        assert all(x['passed']=='True' and not int(x['bad']) for x in check)
        verify={k['view']:k['sha_z'] for k in check if k['view'].startswith('work-')}
        assert work==verify and len(work)==3,(work,verify)
        source=[r for r in extra if r['role']=='source']
        assert len(source)==12 and all(float(r['release'])==0. and not int(r['before']) and not int(r['after']) for r in source)
        assert all(int(i['all_z'])==0 for i in check if i['role']=='source')
        evidence.append(dict(scan=n,arm=key,work=len(verify),replay=len(check),source=len(source),unchanged=1,
            parent_sha=rec.sha(ext),sealed=q['pins'][str(n)][key],**work))
    # All joint and reserve inputs are byte-identical. Isolate any Open3D file-format difference.
    with tempfile.TemporaryDirectory(dir=d,prefix='grid-') as w:
        p=Path(w)/'surface.ply'
        info=mesh.write_mesh(p,fit.grid(dict(K=K,E=E),Z))
        assert info['sha']==rec.sha(p)
        same=info['sha']==m['mesh']['sha']
        if not same:
            import open3d as o
            x,y=[o.io.read_triangle_mesh(str(path)) for path in (p,ext)]
            assert np.array_equal(np.asarray(x.vertices),np.asarray(y.vertices))
            assert np.array_equal(np.asarray(x.triangles),np.asarray(y.triangles))
    for r in evidence:r.update(regenerated=info['sha'],same=int(same),vertices=info['vertices'],faces=info['faces'])
    print('REPLAY_GRID',n,info['vertices'],info['faces'],int(same),len(evidence),flush=True)
    return evidence
def run(t):
    q=locked();d=S.root(t)/'grid';d.mkdir(parents=True,exist_ok=True)
    req=dict(tag=t,guard=GUARD,**R.meta(__file__,J.__file__,fit.__file__,mesh.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);return
    rows=sum([check(n,q,d) for n in DEV],[])
    assert len(rows)==16
    rec.table(d/'summary.csv',rows);rec.seal(d,req,[d/'summary.csv']);rec.verify(d,req)
    print('GRID44_LOCK',rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',default='median1')
    a=p.parse_args();assert __debug__;run(a.tag)

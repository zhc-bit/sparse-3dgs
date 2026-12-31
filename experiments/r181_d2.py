"""R181 D2 native-mesh CPU scoring. Keep the R175 evaluator and 15-scene gate.

Set V, J, R181_D2_SHA, EVAL175 and REF175. Stage dependency scripts beside
this entry point, or export their individual paths as in R175. Example:
  python -Bu r181_d2.py audit
  python -Bu r181_d2.py run --scans 24 40 --wait
  python -Bu r181_d2.py run --wait --limit-gib 8
  python -Bu r181_d2.py verify --report PATH --report-sha HEX --wait
This is a CPU-only score of the guarded V100 D2 cohort, not an author result.
"""
import hashlib
import os
from pathlib import Path

_HERE = Path(__file__).absolute()
_BASE = 'f43337df90ad9dbdda860f408fb6115f8d79fe2d784c7f8454665fea2c74eec7'


def _controller():
    """Load the audited R175 program privately and narrow changes to the archive."""
    j = Path(os.environ['J'])
    v = Path(os.environ['V'])
    p = Path(os.environ.get('R175_GUARD_BASE', _HERE.with_name('r175_guardunified.py')))
    if not (__debug__ and j.parent == v and j.name == 'r173-2915348'
            and v.name == 'VRLab' and v.resolve(strict=True) == v
            and j.resolve(strict=True) == j and j in p.parents and p.resolve() == p
            and j in _HERE.parents and _HERE.resolve(strict=True) == _HERE):
        raise ValueError('D2 workspace')
    if os.name != 'nt' and v != Path('/XYAIFS00/HOME/sysu_xdliang/sysu_xdliang_5/VRLab'):
        raise ValueError('wrong server workspace')
    if os.name == 'nt' and v.drive.upper() != 'D:':
        raise ValueError('D drive fixture only')
    raw = p.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _BASE:
        raise ValueError('R175 controller hash')
    if hashlib.sha256(_HERE.read_bytes()).hexdigest() != os.environ['R181_D2_SHA']:
        raise ValueError('R181 entry point hash')
    os.environ['GUARDUNIFIED175_SHA'] = os.environ['R181_D2_SHA']
    source = raw.decode('utf8')
    # The point-order archive identifies the metric mesh (mm), not the DP
    # normalised mesh nor the intermediate world mesh (m). Add only that hash.
    # paths/names must remain the two live VIS files; the metric mesh is kept.
    for before, after in (
        ('    p.twin(x)\n    # Same frozen point-order codec.',
         '    p.twin(x)\n    x.hashes["mesh"] = r["files"]["output/mesh-in-dtu-mm.ply"]\n'
         '    need(p.sha(x.mm)==x.hashes["mesh"],"metric mesh archive identity")\n'
         '    # Same frozen point-order codec.'),
        ('c.dest = t.safe(j,j/"out/R175/guardunified")', 'c.dest = t.safe(j,j/"out/R181/d2")'),
        ('j/"tmp/guardunified"', 'j/"tmp/d2-181"'),
        ('if __name__=="__main__":\n    main()', '')):
        if source.count(before) != 1:
            raise ValueError('unexpected R175 controller layout')
        source = source.replace(before, after)
    return compile(source, str(p), 'exec')


def _configure():
    """Resolve only known paths; historical readers enforce all content pins."""
    j = Path(os.environ['J'])
    src = _HERE.parent
    os.environ.setdefault('V175', str(src))
    os.environ.setdefault('R175_VIEW_SRC', os.environ['V175'])
    os.environ.setdefault('DP', str(j/'official-mast3r/DP-GS'))
    for key, name in {
        'GUARDVIEWS175':'r175_guardviews', 'GUARDREPORT175':'r175_guardreport',
        'GUARDED175':'r175_guarded', 'OREAD':'r175_official_read', 'ULP175':'r175_roundoff',
        'HELD178':'r178_held', 'SCORE173':'r173_score', 'GT173':'r173_score_truth',
        'Q':'r173_queue', 'UNIFIED175':'r175_unified', 'COMPARE175':'r175_compare',
        'POINTORDER176':'r176_pointorder', 'PACK176':'r176_pack'
    }.items():
        os.environ.setdefault(key, str(src/(name+'.py')))
    os.environ['GUARDVIEWS175_SHA'] = GUARD
    os.environ['VIEWS175_SHA'] = '11082bc0408592a001d82401a626682a8cdb7f6213843f4a96375877f6161990'
    os.environ['VIEWBUILD175_SHA'] = '25f287044c30b1836c52846eeeb6037eae874424f3ff4ba02f8738762c761eff'
    os.environ.setdefault('REF175', os.environ.get('REFERENCE175', str(src/'r170-reference.json')))
    os.environ.setdefault('EVAL175', str(src/'eval.py'))


exec(_controller(), globals())
_configure()
if __name__ == '__main__':
    main()

"""R52 prospective readout contract. No geometry, reference mask or held image required.
The existing R52 selection is immutable. This specifies how to expose native
versus matched extractions and uncertainty without selecting among outcomes.
"""
from pathlib import Path
import json,os,sys,hashlib
from experiments import r43_record as R
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab')
J=Path(os.environ['J']);D=J/'results/52';S=D/'selection';B=D/'build';O=D/'score'
assert __debug__ and J==V/'sparse-round48/job-26122025' and J.resolve()==J
HERE=Path(__file__).resolve()
assert J in HERE.parents
LOCK='e20c43bc0bec4a02624940d0c03f585ea11679219b88e58c259e6ef0977e37ab'
Q=R.read(S/'protocol.json',LOCK)
ALL=tuple(Q['dtu']['scans']);SIX=(55,63,65,69,83,97);VIEWS=(22,25,28);HELD=tuple(Q['dtu']['test'])
assert (S/'LOCK').read_text().strip()==LOCK and len(ALL)==15 and len(HELD)==25 and Q['dtu']['inputs']==list(VIEWS)
assert tuple(ALL[4:10])==SIX and len(Q['dtu']['timing'])==18 and Q['dtu']['equivalence']==[-.02,.02]
CAM=R.read(S/'cameras.json',Q['cameras']);NAMES=tuple(CAM['registration']['scenes'])
assert len(NAMES)==6 and sum(len(t['held']) for t in CAM['manifest'].values())==245
SRC=J/'data/52/centered'
METHODS=('K5','DPGS','MAtCha','MAtChaDA3','K5Center')
PRIMARY=('K5Center','DPGS')
GRIDS=('K5Center','DPgrid','K5sil','DPsil','M0grid','M1grid')
CASES=('K5','K5Center','DPGS','MAtCha','MAtChaDA3','DPgrid','K5sil','DPsil','M0grid','M1grid')
ETH=('D7','D0','D3')
ETH_EXTRA=('M0',)
TEST=S/'readout.json'
def document():
    x=R.read(SRC/'sealed.json');assert set(x['checks'])==set(map(str,ALL))
    offsets=[]
    for n in ALL:
        p=SRC/'handoff/inputs'/f'scan{n}.checks.json'
        b=R.read(p,x['checks'][str(n)])
        assert b['protocol']==LOCK and b['script']==x['script'] and b['source']==Q['manifest'][str(n)]
        assert len(b['views'])==3
        for v,q in zip(VIEWS,b['views']):
            assert q['camera']==v and q['crop']==[46,38,1554,1162] and q['same_pixels'] and q['alpha_used']==False
            assert q['pose_error']<1.e-5 and q['ray_error']<1.e-12
            offsets.append(q['offset_exact_minus_center'])
    return dict(
        immutable=LOCK,version=R.sha(HERE),revision=HERE.parent.name,cameras=Q['cameras'],
        matched_crops=R.sha(SRC/'sealed.json'),rows=list(CASES),base=list(METHODS),directions='K5 minus comparator in named units; CD lower, hit/PSNR higher',
        preregistration='Supplement before quality scoring. Does not change selection, budgets, delta, camera sets, original surface, or primary runs.',
        common_inputs=dict(dtu_views=list(VIEWS),held=list(HELD),crop=[46,38,1554,1162],principal_integer_pixel_centers=[776.5,580.5],offset_original_pixels=offsets,
           K5Center='All RGB pixels of that crop, linear 1600x1200 regrid, pixel-centre intrinsics, unchanged optimization; no alpha channel. DP uses its own resizing.',
           DP='Original release poses, MASt3R, normals and training. Native bounded fusion can mask input depth using source alpha. Original cluster schedule kept. No additional visual-hull culling.',
           common='All images evaluated with identical full camera, full/foreground masks. Geometry always the same observation and plane masks; no alignment to test data. Match depth maps on K5Center 672x504 sources only. DP plane depth via R46P DPP calibrated readout, K5 median. Equal grid triangulation does not equalise the physical depth estimator.'),
        dtu=dict(
            full_system_distance='Report K5 vs DPGS; fields of view differ. Also K5 vs each MAtCha on native and common grids. Do not use different FoVs for equivalence.',
            main_complete_system=list(PRIMARY),main_estimand='15 paired CD differences, first valid runs, equal scenes, matched FoV, native extractors including any source mask, same observation volume. This is a complete-pipeline comparison only.',
            companion_unmasked=['K5Center','DPgrid'],companion_masked=['K5sil','DPsil'],
            companions='DPP off-axis readout on the three exact centered cameras. No alpha masks on either side in DPgrid comparison, same author alpha resized once by area, threshold >=.5, for both sil variants. r7_mesh.grid_mesh on each 3x504x672 array without completion.',
            claim='Require complete n=15 and 90% scene interval inside +/- .020 mm for practical equivalence, or upper bound <.020 for noninferiority. Report each contrast separately. Any pipeline claim is qualified by mask asymmetry. No substitution of the best result, no pooling. A geometric claim across extraction conditions would require all three intervals to pass.',
            thresholds=Q['dtu']['target'],measure='R47K seed 23 DTU trace, accuracy and completeness, F1@1mm and F@5mm, cap20. Full and foreground unaltered RGB, SSIM, PSNR, L5, L200, miss, 5mm hit. Mesh retains native units before audit. Fixed source grid field comparison separate from native fusion.',
            repeats='r1 for quality. Disclose scores of r2,r3 separately for six, including spread. Never average across method-specific missing scenes. Average seconds within each of six first. Ratio of paired scene means, bootstrap resample pairs. Count n=6, not 18.',
            timing='A100 single GPU; native K5 process start through verified reload, matched conditioning separately; DP-GS training and mesh process wall plus checks, lower bound excluding production of released inputs. M native end mark minus time of optional common grid, plus full observed end. FPS excludes GT, writing and scoring; 1600x1200, two warmups and three passes of the same 25 views with synchronization. Record native readout and calibrated readout distinction.',
            invalid='Log nonfinite fields and failed readouts, do not sanitize or discard the observation. A finite mesh may still be evaluated when field readout fails. No quality-based retries or omissions. Repair transport, path or measurement adapters only.',
            visuals='Held 1 and 23 for each first-run field. Raw RGB, reference, depth, support, first-layer evidence where observable, error, mesh depth, and three inputs. Keep black pixels. Never label median as the first layer.'),
        external=dict(main=list(ETH),strong='D3',extra=list(ETH_EXTRA),scenes=list(NAMES),independent_site_sensitivity=CAM['registration']['sites'],
            comparison='D7 minus D3 first; D0 is same DA3 without center correction, same remainder. 5 cm near hit, 0.20pp, at least 5 of 6 improvements, all-camera PSNR delta >= -.02 dB. 2/10cm, capped depth incl missing, coverage and region metrics also reported.',
            camera='Per-camera intrinsics and original holdouts; choose no new data or poses. The 47C6 interior construction margin 2.499 and physical 2.5 validation as previously fixed. 672x504 full frame. Three input metric poses normalized by .383673/median baseline; divide depth by scene unit.',
            M0='Attempt posed author MAtCha for all six using the exact three RGB and poses, normalized exactly as K. Audit the centered projection approximation independently of results. Use per-camera calibrated readout for every held view. Not an exact native off-axis training implementation.',
            DP='The DTU native released initial point cloud plus normal package and its scene-scoped scale/cluster protocol do not exist for this protocol. Do not manufacture a native-equivalent ETH3D result.',
            visuals='First and last ranked held by locked overlap, fixed assigned order. Preserve every other view for metrics. No test-derived exclusions or reweighting.'),
        statistics=dict(seed=520023,B=10000,bootstrap='numpy.random.default_rng(seed).integers(0,n,(10000,n)) independently reset per contrast. np.percentile, linear. Equal scenes, cross-camera reduction first. 2.5/97.5 and 5/95 printed for CD.',
           randomization='all 2**n signs of paired scene differences; two-sided inclusive absolute mean, zeros retained. Speed test uses difference in seconds. Unadjusted secondary contrasts are exploratory.',
           distribution='mean, median, wins, losses, ties, worst loss and scene, leave-one-out range of means; no view-level, Gaussian-level or repetition-level pseudoreplication.'),
        control='Seal every DTU and ETH prediction or record specific unavailability before opening held truth. Empty and all-black cameras retained. No completion retests.')
def ensure():
    p=R.read(TEST)
    assert p['immutable']==LOCK and p['version']==R.sha(HERE) and p['cameras']==Q['cameras'] and p['matched_crops']==R.sha(SRC/'sealed.json')
    assert p['rows']==list(CASES) and p['statistics']['seed']==520023
    return R.sha(TEST)
if __name__=='__main__':
    doc=document()
    if not TEST.exists():R.put(TEST,doc)
    assert R.read(TEST)==doc
    print('READOUT_LOCK',ensure(),R.sha(SRC/'sealed.json'),flush=True)

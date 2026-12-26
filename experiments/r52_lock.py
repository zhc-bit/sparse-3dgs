"""52A immutable prospective plan and launch of the unchanged 47K worker.
No read access to any new ETH3D photograph or depth is needed to register.
"""
from pathlib import Path
import sys,os,json,hashlib,argparse,subprocess,time,platform
from unittest.mock import patch
from experiments import r46_fifteen as K
from experiments.r46_fifteen import W,sha,read
PIN='2bad1d48120f1b34c25db70c72872a632a5e3f8f81fbc96bde9522669c3e1b39'
CAM='d8b23ea66480dcf13179d99defb0ffc7a6c56e0531497d2a754a938f07cdfead'
J=Path(os.environ['J']);D=J/'results/52';REG=D/'selection';LOCK=REG/'protocol.json'
HERE=Path(__file__).resolve()
assert __debug__ and J.resolve()==J and K.ROOT in J.parents and J in HERE.parents and K.GPU=='0'
assert sha(K.PLAN)==PIN
plan=read(K.PLAN)
assert plan['files']==W.code() and sha(K.HERE)==plan['launch'] and (K.CODE/'source-commit.txt').read_text().strip()==plan['commit']
K.PART={'0':K.ALL};K.BASE=J
EXTRA=(24,105,37,110,40,114,106,118,122)
assert set(EXTRA)==set(K.ALL)-set(K.SIX)
def schedule():
    tags=['K5','DPGS','MAtCha','MAtChaDA3']
    a=[]
    for rep in range(1,4):
        for j,n in enumerate(K.SIX if rep!=2 else K.SIX[::-1]):
            r=(list(K.SIX).index(n)+rep-1)%4
            seq=[tags[(r+v)%4] for v in (0,1,3,2)]
            a.append(dict(scan=n,repeat=rep,methods=seq))
    return a
def confirm():
    assert read(LOCK)['launcher']==sha(HERE) and sha(REG/'cameras.json')==CAM and sha(LOCK)==(REG/'LOCK').read_text().strip()
def freeze():
    REG.mkdir(parents=True,exist_ok=True)
    assert hashlib.sha256(CAMERAS.encode()).hexdigest()==CAM
    x=json.loads(CAMERAS);a=x['manifest']
    assert x['registration']==read(J/'reports/52-frozen.json')
    assert len(a)==6 and sum(z['all'] for z in a.values())==263 and sum(z['near'] for z in a.values())==88
    for s,b in a.items():
        assert set(b['source']).isdisjoint(t[1] for t in b['held']) and len(b['source'])==3 and len(b['held'])==b['all']-3
        assert len(set(b['source']+[p[1] for p in b['held']]))==b['all']
    f=REG/'cameras.json'
    if not f.exists():
        with f.open('xb') as h:h.write(CAMERAS.encode())
    assert sha(f)==CAM
    p=['49A/decision','50C/decision','51B/decision','51B/six-outcome','51C/dev-outcome']
    files=[J/'results'/(z+'.json') for z in p]
    aa,bb,cc,dd,ee=[read(q) for q in files]
    assert not aa['D8'] and aa['strong']=='D3' and not bb['advance'] and all(q['candidate'] is None for q in (cc,dd,ee))
    receipts=files+[J/'reports/48A-repeat.json',J/'reports/52-frozen.json',J/'reports/50P/comparison/verified.json',J/'reports/51D-basis/verified.json',J/'reports/51D-bench/verified.json',J/'results/51D-cold/verified.json']
    assert read(receipts[len(files)])['delta']==.005
    src={}
    for n in K.ALL:
        K.setup(n);z=read(K.SRC/f'scan{n}.json')
        for v,item in zip(K.VIEWS,z['photos']):
            path=Path(item['file']);assert path.resolve()==path and K.ROOT in path.parents and path.name==f'{v:06d}.png' and sha(path)==item['sha256']
        src[str(n)]=sha(K.SRC/f'scan{n}.json')
    req=dict(launcher=sha(HERE),commit=HERE.parent.name,description='R52. Locked K5 = Kstar. One model, not duplicated. Original native K5 commit and hashes embedded. No generative completion.',
        model=plan,evidence={str(p.relative_to(J)):sha(p) for p in receipts},manifest=src,cameras=CAM,
        decisions='D8 failed; F4 failed; post-hoc 50P outside selection; O9 closed; no O upgrade; C correction stopped. No new extension or adaptive gating.',
        dtu=dict(scans=list(K.ALL),test=list(K.TEST),inputs=list(K.VIEWS),seen=True,extra=list(EXTRA),timing=schedule(),
            methods=['K5 native','DPGS native author MASt3R and normals','K5 matched centered','MAtCha native DA2','MAtCha single DA3'],
            quality='first valid independent run. No post-scoring retry or removal. Repeats on mechanism six for timing and spread. If availability prevents a complete block, keep missing. Pair matching never mix independent protocols.',
            variants='No new upgrade adopted. Reuse same-version 48B 8 cells and 51D appearance. Report native extraction separately, match field of view for DPGS, same cameras, held masks and fixed metric.',
            target=[.82,80,23,30],delta=.005,equivalence=[-.02,.02],score_seed=23,official='scan24 fixed sanity check plus full set if possible',
            visuals='source 22,25,28, held v1 and v23 fixed for every model and scene before scoring'),
        eth=dict(strong='D3',methods=['D7 K5','D0 unchanged DA3','D3 per-image robust affine'],supplement='external baseline only on compatible calibrations, report unsupported cases',
            sites=x['registration']['sites'],protocol=x['registration'],split='88 near, all 245. Report black views. No change to overlap or normalization.',units='metres. 2/5/10 cm. 20 cm capped including missed.',
            visuals='three sources and highest and lowest ranked held cameras, image name resolves ties'),
        analysis='equal weighting per scene after camera and repeat; exact two-sided sign flip, 10000 paired scene resamples with replacement percentiles, seed 520023, 95% CI, 90% CD equivalence. K5 minus DPGS for equivalence. GPU A100 only, cold time from process start, no repeats as new scenes.',
        guard='no target view, scan or mask in construction. Pair protocols first. Score only after complete packs or documented unavailable cases. Core model locked even if an adapter is repaired.',
        hardware=W.query('gpu','name,uuid,driver_version,memory.total'),python=sys.version,root=str(J),quota_bytes=1024000000000)
    K.put(LOCK,req)
    if not (REG/'LOCK').exists():
        with (REG/'LOCK').open('x') as h:h.write(sha(LOCK)+'\n')
    confirm();print('FREEZE52',sha(LOCK),sha(f),W.query('gpu','name,memory.total'),flush=True)
def select(rep):
    assert rep in (1,2,3)
    K.OUT=D/'build/K5'/f'r{rep}'
    K.OUT.mkdir(parents=True,exist_ok=True)
def once(n,rep):
    confirm();select(rep);K.setup(n)
    assert n in K.ALL and (rep==1 or n in K.SIX)
    pop=subprocess.Popen
    def sub(cmd,*a,**kw):
        if isinstance(cmd,list) and 'experiments.r46_kclock' in cmd:
            assert cmd[4]=='experiments.r46_kclock' and cmd[7:10]==['--warm','0','--start']
            cmd=cmd[:3]+[str(HERE),'worker',str(rep),str(n),cmd[6],cmd[-1]]
        return pop(cmd,*a,**kw)
    with patch.object(W,'BASE',K.OUT),patch.object(W,'PART',K.PART),patch.object(subprocess,'Popen',sub):W.run(K.TAG,n,1)
    z=K.inspect(n);assert z['input']==read(LOCK)['manifest'][str(n)]
    K.put(K.OUT/f'seal-{n}.json',z)
    print('K52',n,rep,z['seconds'],z['field'],z['bytes'],z['mesh'],flush=True)
    return z
def main():
    mode=sys.argv[1]
    if mode=='freeze':freeze()
    elif mode=='worker':
        _,_,rep,n,tag,start=sys.argv;select(int(rep))
        K.worker(argparse.Namespace(scan=int(n),tag=tag,warm=0,start=float(start)))
    elif mode=='extra':
        confirm();proof={str(n):once(n,1) for n in EXTRA}
        K.put(K.OUT/'extra.json',proof);print('LOCK52EX',sha(K.OUT/'extra.json'),flush=True)
    elif mode=='single':once(int(sys.argv[2]),int(sys.argv[3]))
    elif mode=='check':confirm()
    else:raise ValueError(mode)
CAMERAS=r'''{
  "manifest": {
    "electro": {
      "all": 45,
      "hash": "d01b1ddcfd743524c71ed4a92487fd56a0fc7c98bddb6d8127ebce3c81265c7b",
      "held": [
        [
          0.9783950617283951,
          "DSC_9297.JPG"
        ],
        [
          0.9537037037037037,
          "DSC_9299.JPG"
        ],
        [
          0.9475308641975309,
          "DSC_9300.JPG"
        ],
        [
          0.9197530864197531,
          "DSC_9296.JPG"
        ],
        [
          0.8888888888888888,
          "DSC_9258.JPG"
        ],
        [
          0.8888888888888888,
          "DSC_9259.JPG"
        ],
        [
          0.8827160493827161,
          "DSC_9301.JPG"
        ],
        [
          0.7839506172839505,
          "DSC_9295.JPG"
        ],
        [
          0.7685185185185186,
          "DSC_9290.JPG"
        ],
        [
          0.7222222222222222,
          "DSC_9302.JPG"
        ],
        [
          0.6635802469135803,
          "DSC_9260.JPG"
        ],
        [
          0.6635802469135803,
          "DSC_9294.JPG"
        ],
        [
          0.558641975308642,
          "DSC_9279.JPG"
        ],
        [
          0.46296296296296297,
          "DSC_9293.JPG"
        ],
        [
          0.43827160493827155,
          "DSC_9289.JPG"
        ],
        [
          0.35802469135802467,
          "DSC_9283.JPG"
        ],
        [
          0.31481481481481477,
          "DSC_9261.JPG"
        ],
        [
          0.2777777777777778,
          "DSC_9298.JPG"
        ],
        [
          0.24691358024691357,
          "DSC_9272.JPG"
        ],
        [
          0.10493827160493827,
          "DSC_9303.JPG"
        ],
        [
          0.09876543209876543,
          "DSC_9281.JPG"
        ],
        [
          0.09259259259259259,
          "DSC_9284.JPG"
        ],
        [
          0.09259259259259259,
          "DSC_9287.JPG"
        ],
        [
          0.07098765432098765,
          "DSC_9271.JPG"
        ],
        [
          0.06172839506172839,
          "DSC_9269.JPG"
        ],
        [
          0.06172839506172839,
          "DSC_9270.JPG"
        ],
        [
          0.06172839506172839,
          "DSC_9277.JPG"
        ],
        [
          0.05864197530864197,
          "DSC_9275.JPG"
        ],
        [
          0.021604938271604937,
          "DSC_9278.JPG"
        ],
        [
          0.018518518518518517,
          "DSC_9268.JPG"
        ],
        [
          0.0,
          "DSC_9262.JPG"
        ],
        [
          0.0,
          "DSC_9263.JPG"
        ],
        [
          0.0,
          "DSC_9264.JPG"
        ],
        [
          0.0,
          "DSC_9265.JPG"
        ],
        [
          0.0,
          "DSC_9266.JPG"
        ],
        [
          0.0,
          "DSC_9267.JPG"
        ],
        [
          0.0,
          "DSC_9276.JPG"
        ],
        [
          0.0,
          "DSC_9280.JPG"
        ],
        [
          0.0,
          "DSC_9282.JPG"
        ],
        [
          0.0,
          "DSC_9285.JPG"
        ],
        [
          0.0,
          "DSC_9291.JPG"
        ],
        [
          0.0,
          "DSC_9292.JPG"
        ]
      ],
      "near": 13,
      "pins": {
        "depth": "6bc610ebaca28411992100d07fed6d06e878b5fdd328f5a5bdfee5a8e2ad12aa",
        "jpg": "79458010d309828aa59daa62e8b7cd88edd7cd5bd282d614b3e1da11bbb7f357",
        "undistorted": "0d2bc31fec0032b8fb20703abba8e45ef7a395c13d2d3476adc1f4dd4ffd7d8b"
      },
      "source": [
        "DSC_9273.JPG",
        "DSC_9257.JPG",
        "DSC_9274.JPG"
      ],
      "unit": 0.4167513580971072
    },
    "facade": {
      "all": 76,
      "hash": "387eb3301acba992a52d3565ce2649a5aecc79e437ada4ab866029d95475d931",
      "held": [
        [
          1.0,
          "DSC_0396.JPG"
        ],
        [
          1.0,
          "DSC_0404.JPG"
        ],
        [
          1.0,
          "DSC_0405.JPG"
        ],
        [
          1.0,
          "DSC_0406.JPG"
        ],
        [
          1.0,
          "DSC_0407.JPG"
        ],
        [
          0.9598765432098766,
          "DSC_0402.JPG"
        ],
        [
          0.9567901234567902,
          "DSC_0398.JPG"
        ],
        [
          0.9537037037037037,
          "DSC_0399.JPG"
        ],
        [
          0.9537037037037037,
          "DSC_0400.JPG"
        ],
        [
          0.9444444444444444,
          "DSC_0401.JPG"
        ],
        [
          0.9259259259259258,
          "DSC_0397.JPG"
        ],
        [
          0.8858024691358024,
          "DSC_0413.JPG"
        ],
        [
          0.8734567901234568,
          "DSC_0349.JPG"
        ],
        [
          0.8518518518518519,
          "DSC_0345.JPG"
        ],
        [
          0.787037037037037,
          "DSC_0350.JPG"
        ],
        [
          0.7777777777777777,
          "DSC_0408.JPG"
        ],
        [
          0.7561728395061729,
          "DSC_0351.JPG"
        ],
        [
          0.7345679012345678,
          "DSC_0352.JPG"
        ],
        [
          0.712962962962963,
          "DSC_0344.JPG"
        ],
        [
          0.5833333333333333,
          "DSC_0353.JPG"
        ],
        [
          0.5617283950617284,
          "DSC_0343.JPG"
        ],
        [
          0.5246913580246914,
          "DSC_0395.JPG"
        ],
        [
          0.5061728395061729,
          "DSC_0409.JPG"
        ],
        [
          0.4907407407407407,
          "DSC_0414.JPG"
        ],
        [
          0.46604938271604934,
          "DSC_0342.JPG"
        ],
        [
          0.46296296296296297,
          "DSC_0329.JPG"
        ],
        [
          0.4351851851851852,
          "DSC_0354.JPG"
        ],
        [
          0.42901234567901236,
          "DSC_0355.JPG"
        ],
        [
          0.41666666666666663,
          "DSC_0341.JPG"
        ],
        [
          0.38888888888888884,
          "DSC_0330.JPG"
        ],
        [
          0.3734567901234568,
          "DSC_0356.JPG"
        ],
        [
          0.37037037037037035,
          "DSC_0340.JPG"
        ],
        [
          0.3179012345679012,
          "DSC_0328.JPG"
        ],
        [
          0.2962962962962963,
          "DSC_0339.JPG"
        ],
        [
          0.2901234567901234,
          "DSC_0410.JPG"
        ],
        [
          0.2777777777777778,
          "DSC_0331.JPG"
        ],
        [
          0.2685185185185185,
          "DSC_0357.JPG"
        ],
        [
          0.25617283950617287,
          "DSC_0415.JPG"
        ],
        [
          0.21604938271604937,
          "DSC_0394.JPG"
        ],
        [
          0.2037037037037037,
          "DSC_0337.JPG"
        ],
        [
          0.2037037037037037,
          "DSC_0338.JPG"
        ],
        [
          0.19753086419753085,
          "DSC_0336.JPG"
        ],
        [
          0.19135802469135804,
          "DSC_0327.JPG"
        ],
        [
          0.1728395061728395,
          "DSC_0334.JPG"
        ],
        [
          0.16666666666666666,
          "DSC_0333.JPG"
        ],
        [
          0.16666666666666666,
          "DSC_0335.JPG"
        ],
        [
          0.16666666666666666,
          "DSC_0411.JPG"
        ],
        [
          0.16358024691358025,
          "DSC_0332.JPG"
        ],
        [
          0.1450617283950617,
          "DSC_0358.JPG"
        ],
        [
          0.11419753086419752,
          "DSC_0393.JPG"
        ],
        [
          0.1111111111111111,
          "DSC_0390.JPG"
        ],
        [
          0.10185185185185185,
          "DSC_0392.JPG"
        ],
        [
          0.09876543209876543,
          "DSC_0421.JPG"
        ],
        [
          0.07407407407407407,
          "DSC_0359.JPG"
        ],
        [
          0.07407407407407407,
          "DSC_0412.JPG"
        ],
        [
          0.06481481481481481,
          "DSC_0422.JPG"
        ],
        [
          0.05864197530864197,
          "DSC_0391.JPG"
        ],
        [
          0.043209876543209874,
          "DSC_0326.JPG"
        ],
        [
          0.040123456790123455,
          "DSC_0389.JPG"
        ],
        [
          0.006172839506172839,
          "DSC_0360.JPG"
        ],
        [
          0.0,
          "DSC_0324.JPG"
        ],
        [
          0.0,
          "DSC_0325.JPG"
        ],
        [
          0.0,
          "DSC_0361.JPG"
        ],
        [
          0.0,
          "DSC_0362.JPG"
        ],
        [
          0.0,
          "DSC_0363.JPG"
        ],
        [
          0.0,
          "DSC_0364.JPG"
        ],
        [
          0.0,
          "DSC_0365.JPG"
        ],
        [
          0.0,
          "DSC_0366.JPG"
        ],
        [
          0.0,
          "DSC_0386.JPG"
        ],
        [
          0.0,
          "DSC_0387.JPG"
        ],
        [
          0.0,
          "DSC_0388.JPG"
        ],
        [
          0.0,
          "DSC_0419.JPG"
        ],
        [
          0.0,
          "DSC_0420.JPG"
        ]
      ],
      "near": 23,
      "pins": {
        "depth": "f44b013efed624fb90b5e10e651ef3dd750cf621017db021c5b7dfcff868131d",
        "jpg": "d9570f38fcb026b6a10946b83fa42b7bd7ff40ed7ead044aab4fd0364329a13b",
        "undistorted": "046e577388db0633eeb2d8d72da6a2de53857434b4a7a98e4c97485795f9ce82"
      },
      "source": [
        "DSC_0346.JPG",
        "DSC_0347.JPG",
        "DSC_0348.JPG"
      ],
      "unit": 0.40871501894214857
    },
    "playground": {
      "all": 38,
      "hash": "ea0860ec1034bd079e1bde812f1504b273e4a178ff602c3f45a098198549f0a1",
      "held": [
        [
          0.9135802469135803,
          "DSC_0575.JPG"
        ],
        [
          0.9074074074074074,
          "DSC_0576.JPG"
        ],
        [
          0.8240740740740741,
          "DSC_0577.JPG"
        ],
        [
          0.7530864197530864,
          "DSC_0578.JPG"
        ],
        [
          0.6728395061728395,
          "DSC_0591.JPG"
        ],
        [
          0.6604938271604939,
          "DSC_0574.JPG"
        ],
        [
          0.5771604938271605,
          "DSC_0587.JPG"
        ],
        [
          0.4598765432098766,
          "DSC_0579.JPG"
        ],
        [
          0.3055555555555555,
          "DSC_0594.JPG"
        ],
        [
          0.28703703703703703,
          "DSC_0592.JPG"
        ],
        [
          0.25308641975308643,
          "DSC_0573.JPG"
        ],
        [
          0.21913580246913578,
          "DSC_0595.JPG"
        ],
        [
          0.17592592592592593,
          "DSC_0580.JPG"
        ],
        [
          0.16358024691358025,
          "DSC_0593.JPG"
        ],
        [
          0.09876543209876543,
          "DSC_0599.JPG"
        ],
        [
          0.06481481481481481,
          "DSC_0596.JPG"
        ],
        [
          0.037037037037037035,
          "DSC_0598.JPG"
        ],
        [
          0.015432098765432098,
          "DSC_0597.JPG"
        ],
        [
          0.0,
          "DSC_0567.JPG"
        ],
        [
          0.0,
          "DSC_0568.JPG"
        ],
        [
          0.0,
          "DSC_0569.JPG"
        ],
        [
          0.0,
          "DSC_0570.JPG"
        ],
        [
          0.0,
          "DSC_0571.JPG"
        ],
        [
          0.0,
          "DSC_0572.JPG"
        ],
        [
          0.0,
          "DSC_0581.JPG"
        ],
        [
          0.0,
          "DSC_0582.JPG"
        ],
        [
          0.0,
          "DSC_0583.JPG"
        ],
        [
          0.0,
          "DSC_0584.JPG"
        ],
        [
          0.0,
          "DSC_0585.JPG"
        ],
        [
          0.0,
          "DSC_0586.JPG"
        ],
        [
          0.0,
          "DSC_0602.JPG"
        ],
        [
          0.0,
          "DSC_0603.JPG"
        ],
        [
          0.0,
          "DSC_0604.JPG"
        ],
        [
          0.0,
          "DSC_0605.JPG"
        ],
        [
          0.0,
          "DSC_0606.JPG"
        ]
      ],
      "near": 7,
      "pins": {
        "depth": "2f11ced045864c0b6fdfc4d6de2fe2e05248ffb74ad340e23fd931163745ff92",
        "jpg": "74ca5cf8e6374b0ba40c9ace36e1b28b6e9b92dfd7be240cf8007b215ecb7fde",
        "undistorted": "efb05cc8d511f2de6d9e41c363dd6cf3a6cfd086ee44bc6761a7ecdb6d23ba50"
      },
      "source": [
        "DSC_0588.JPG",
        "DSC_0589.JPG",
        "DSC_0590.JPG"
      ],
      "unit": 0.5546708441360723
    },
    "relief": {
      "all": 31,
      "hash": "a88d39f903fae15e3145164c4e09f1ff1bf2c4520b3d11ffd3a9f4c11840a526",
      "held": [
        [
          0.9629629629629629,
          "DSC_0445.JPG"
        ],
        [
          0.941358024691358,
          "DSC_0446.JPG"
        ],
        [
          0.9228395061728395,
          "DSC_0447.JPG"
        ],
        [
          0.8518518518518519,
          "DSC_0448.JPG"
        ],
        [
          0.7962962962962963,
          "DSC_0435.JPG"
        ],
        [
          0.7932098765432098,
          "DSC_0434.JPG"
        ],
        [
          0.7932098765432098,
          "DSC_0449.JPG"
        ],
        [
          0.7839506172839505,
          "DSC_0444.JPG"
        ],
        [
          0.7808641975308641,
          "DSC_0433.JPG"
        ],
        [
          0.7746913580246914,
          "DSC_0431.JPG"
        ],
        [
          0.7716049382716049,
          "DSC_0432.JPG"
        ],
        [
          0.7314814814814814,
          "DSC_0430.JPG"
        ],
        [
          0.712962962962963,
          "DSC_0429.JPG"
        ],
        [
          0.7037037037037037,
          "DSC_0452.JPG"
        ],
        [
          0.6975308641975309,
          "DSC_0450.JPG"
        ],
        [
          0.6944444444444444,
          "DSC_0436.JPG"
        ],
        [
          0.6666666666666666,
          "DSC_0453.JPG"
        ],
        [
          0.6450617283950617,
          "DSC_0428.JPG"
        ],
        [
          0.5925925925925926,
          "DSC_0440.JPG"
        ],
        [
          0.5432098765432098,
          "DSC_0451.JPG"
        ],
        [
          0.5123456790123457,
          "DSC_0427.JPG"
        ],
        [
          0.4691358024691358,
          "DSC_0455.JPG"
        ],
        [
          0.4629629629629629,
          "DSC_0456.JPG"
        ],
        [
          0.4537037037037037,
          "DSC_0454.JPG"
        ],
        [
          0.4444444444444444,
          "DSC_0437.JPG"
        ],
        [
          0.3950617283950617,
          "DSC_0457.JPG"
        ],
        [
          0.2962962962962963,
          "DSC_0438.JPG"
        ],
        [
          0.22530864197530864,
          "DSC_0439.JPG"
        ]
      ],
      "near": 21,
      "pins": {
        "depth": "81b16d681b4e30cd43c6d43ae76f262a71ce52503bb64de6255cee7c1e938b2d",
        "jpg": "d7a86256fd578468fdf7550069bde92d0ed5296ad531e29d5bcbc6e1bf763425",
        "undistorted": "6046b3cc59f9a3721812da8290f0cfa26103798563de219fd6442417ae9a6673"
      },
      "source": [
        "DSC_0441.JPG",
        "DSC_0442.JPG",
        "DSC_0443.JPG"
      ],
      "unit": 0.6081509012398518
    },
    "relief_2": {
      "all": 31,
      "hash": "d7ed19f93154efed1462ea043387f9cc7696f2d31c29169dfd892ae244b004c0",
      "held": [
        [
          0.808641975308642,
          "DSC_0461.JPG"
        ],
        [
          0.8055555555555556,
          "DSC_0465.JPG"
        ],
        [
          0.7345679012345678,
          "DSC_0460.JPG"
        ],
        [
          0.7222222222222222,
          "DSC_0482.JPG"
        ],
        [
          0.6851851851851851,
          "DSC_0459.JPG"
        ],
        [
          0.6666666666666667,
          "DSC_0471.JPG"
        ],
        [
          0.6574074074074074,
          "DSC_0466.JPG"
        ],
        [
          0.6512345679012346,
          "DSC_0469.JPG"
        ],
        [
          0.6450617283950617,
          "DSC_0470.JPG"
        ],
        [
          0.6265432098765432,
          "DSC_0481.JPG"
        ],
        [
          0.6203703703703703,
          "DSC_0472.JPG"
        ],
        [
          0.6018518518518519,
          "DSC_0483.JPG"
        ],
        [
          0.5895061728395061,
          "DSC_0468.JPG"
        ],
        [
          0.5802469135802468,
          "DSC_0467.JPG"
        ],
        [
          0.5555555555555556,
          "DSC_0473.JPG"
        ],
        [
          0.5432098765432098,
          "DSC_0458.JPG"
        ],
        [
          0.5308641975308641,
          "DSC_0484.JPG"
        ],
        [
          0.4382716049382716,
          "DSC_0485.JPG"
        ],
        [
          0.3641975308641975,
          "DSC_0486.JPG"
        ],
        [
          0.308641975308642,
          "DSC_0474.JPG"
        ],
        [
          0.24382716049382713,
          "DSC_0487.JPG"
        ],
        [
          0.21296296296296297,
          "DSC_0476.JPG"
        ],
        [
          0.15740740740740738,
          "DSC_0477.JPG"
        ],
        [
          0.12345679012345678,
          "DSC_0480.JPG"
        ],
        [
          0.1111111111111111,
          "DSC_0488.JPG"
        ],
        [
          0.10493827160493827,
          "DSC_0475.JPG"
        ],
        [
          0.06172839506172839,
          "DSC_0478.JPG"
        ],
        [
          0.021604938271604937,
          "DSC_0489.JPG"
        ]
      ],
      "near": 17,
      "pins": {
        "depth": "25b6962f73485ffa1102479ad00540e594baa9e2129335e8dd8d3e0842dd1783",
        "jpg": "54e96f35677af38eaa51e4618ccfc68663bdd92a471e26534bb1c39be480f907",
        "undistorted": "3be0ce44ab6ab4224ebc59c7c05aaf82255bb7a8dccaa41e65055e29c41cca88"
      },
      "source": [
        "DSC_0462.JPG",
        "DSC_0463.JPG",
        "DSC_0464.JPG"
      ],
      "unit": 0.6872195752068022
    },
    "terrains": {
      "all": 42,
      "hash": "a105650f87578005742d8fa52b8f9268c148b55593f099b52a570c6a6c57b402",
      "held": [
        [
          0.8055555555555556,
          "DSC_0632.JPG"
        ],
        [
          0.7407407407407407,
          "DSC_0631.JPG"
        ],
        [
          0.7407407407407407,
          "DSC_0649.JPG"
        ],
        [
          0.7222222222222222,
          "DSC_0653.JPG"
        ],
        [
          0.6851851851851851,
          "DSC_0630.JPG"
        ],
        [
          0.5740740740740741,
          "DSC_0629.JPG"
        ],
        [
          0.537037037037037,
          "DSC_0648.JPG"
        ],
        [
          0.4444444444444444,
          "DSC_0628.JPG"
        ],
        [
          0.2839506172839506,
          "DSC_0627.JPG"
        ],
        [
          0.1419753086419753,
          "DSC_0626.JPG"
        ],
        [
          0.027777777777777776,
          "DSC_0625.JPG"
        ],
        [
          0.012345679012345678,
          "DSC_0668.JPG"
        ],
        [
          0.012345679012345678,
          "DSC_0669.JPG"
        ],
        [
          0.012345679012345678,
          "DSC_0670.JPG"
        ],
        [
          0.009259259259259259,
          "DSC_0666.JPG"
        ],
        [
          0.009259259259259259,
          "DSC_0667.JPG"
        ],
        [
          0.009259259259259259,
          "DSC_0671.JPG"
        ],
        [
          0.0,
          "DSC_0614.JPG"
        ],
        [
          0.0,
          "DSC_0615.JPG"
        ],
        [
          0.0,
          "DSC_0616.JPG"
        ],
        [
          0.0,
          "DSC_0617.JPG"
        ],
        [
          0.0,
          "DSC_0618.JPG"
        ],
        [
          0.0,
          "DSC_0619.JPG"
        ],
        [
          0.0,
          "DSC_0620.JPG"
        ],
        [
          0.0,
          "DSC_0622.JPG"
        ],
        [
          0.0,
          "DSC_0623.JPG"
        ],
        [
          0.0,
          "DSC_0624.JPG"
        ],
        [
          0.0,
          "DSC_0654.JPG"
        ],
        [
          0.0,
          "DSC_0655.JPG"
        ],
        [
          0.0,
          "DSC_0656.JPG"
        ],
        [
          0.0,
          "DSC_0657.JPG"
        ],
        [
          0.0,
          "DSC_0658.JPG"
        ],
        [
          0.0,
          "DSC_0659.JPG"
        ],
        [
          0.0,
          "DSC_0660.JPG"
        ],
        [
          0.0,
          "DSC_0661.JPG"
        ],
        [
          0.0,
          "DSC_0662.JPG"
        ],
        [
          0.0,
          "DSC_0663.JPG"
        ],
        [
          0.0,
          "DSC_0664.JPG"
        ],
        [
          0.0,
          "DSC_0665.JPG"
        ]
      ],
      "near": 7,
      "pins": {
        "depth": "57785263fe658e3836218d7383702324473b459429cac84a913734e31f6ea725",
        "jpg": "12439ea4f997eb3dc3692c40dae1903c61222d44c0ffe2492bbd47cdd872216a",
        "undistorted": "10b57fba67dd644646497263c83e57fd81a6f2954774f670a597a40f0dc43e9d"
      },
      "source": [
        "DSC_0650.JPG",
        "DSC_0651.JPG",
        "DSC_0652.JPG"
      ],
      "unit": 1.4349107048445475
    }
  },
  "registration": {
    "all_held": "all others including zero coverage",
    "caveat": "Six named capture sequences only. Conservative site sensitivity excludes relief_2 (hall as relief), terrains (basement as pipes).",
    "exposure_search": "Prior experiment index, historical ETH3D receipts and R42plus report text, json and tables. Foundation training overlap unknown.",
    "extra_exposure": "candidate names, existence, cameras, byte size and archive checksums only. No access to test scores, GT or target imagery.",
    "indoor": [
      "relief",
      "relief_2",
      "terrains"
    ],
    "issued_utc": "2026-12-26 05:23",
    "license": "ETH3D CC BY-NC-SA 4.0, https://www.eth3d.net/",
    "near": "held iff mean top two frustum overlaps >= .5",
    "outdoor": [
      "electro",
      "facade",
      "playground"
    ],
    "poses": "r46_ethpercam.ranking from f6a52eaef with per-image calibration; .383673/median triplet baseline",
    "reserve": [],
    "scenes": [
      "electro",
      "facade",
      "playground",
      "relief",
      "relief_2",
      "terrains"
    ],
    "scoring": "after all predictions sealed, equal cameras within scene then equal scenes, 2/5/10 cm, cap 20 cm, paired bootstrap 520023",
    "seen": {
      "DTU": [
        24,
        37,
        40,
        106,
        55,
        63,
        65,
        69,
        83,
        97,
        105,
        110,
        114,
        118,
        122
      ],
      "ETH3D": [
        "courtyard",
        "delivery_area",
        "kicker",
        "meadow",
        "office",
        "pipes",
        "terrace"
      ]
    },
    "sites": [
      "electro",
      "facade",
      "playground",
      "relief"
    ],
    "sort": "lexicographic; keep missing counts, no substitutions or scene specific retuning",
    "source": "ETH3D training high resolution DSLR, independent laser depth in metres",
    "strong": "non-K5 D2-D5 best dev-four mean CD, lexicographic tie; report original K5 independently",
    "submissions": "one blinded locked opening only; if Kstar=K5 deduplicate"
  },
  "script": "21efb9c0c5b0d3209eb6bdc345f3ebcbbb31f57e1f4818dd729c9fd638fed5a0",
  "selector": "917c10e91595aba6939e583020455f151ba85908442a7cc1f37e5853fb370b1a"
}'''
if __name__=='__main__':main()

"""Finish R41's separate delivery qualification. Read-only over signed results.
Exports ray attributions, model/measurement indices, gallery and an audited ZIP.
Only human-readable evidence, archives, code, logs and the fixed panels are bundled.
Original large point sets and fields remain next to the checksums in handoff/exports.
"""
from .r41_state import *
import hashlib,zipfile,json,sys,platform,importlib.metadata as packages
from collections import defaultdict
from datetime import datetime,timezone
from .r41_paper import METRICS
from .r34_wrap import compare

def read(p):
    with p.open() as f:return list(csv.DictReader(f))
def check(root,meta):
    for key,h in meta['files'].items():
        path=scoped(root/key);assert root in path.parents
        io.verified(path,h)
def sha(b):return hashlib.sha256(b).hexdigest()
def main(version,pre):
    r=folder('R41');u=r/'handoff';data=defaultdict(list);meta={}
    names=[];arcs=[]
    for i in (39,40,41):
        d=folder('R'+str(i));book=d/'closure-v1'
        original=io.read(book/'verified.json')
        for t,h in original['tables'].items():io.verified(book/(t+'.csv'),h)
        pack=d/'milestones'/f'round{i}-verified-v1.tar.gz'
        sig=pack.with_suffix('.gz.sha256').read_text().split()[0]
        io.verified(pack,sig)
        data['archives'].append(dict(round=i,archive=str(pack),bytes=pack.stat().st_size,
            sha=sig,release_bytes=original['reclaimed'],files=original['counts']['verified']))
        arcs.append(pack)
        print('PARENT',i,' '.join(sig[j:j+8] for j in range(0,64,8)),flush=True)
    original=read(r/'closure-v1/paper_panel.csv')
    A={(int(x['scan']),x['name']):x for x in original}
    assert len(A)==len(original)==190
    for f in sorted(u.glob('recheck-*.csv')):
        data['recheck']+=read(f)
    reference={(int(x['scan']),x['model']):x for x in data['recheck']}
    assert len(reference)==len(data['recheck'])==20
    hnames=['keep','mean','F1','F5','L5','L200','psnr','ssim','miss_rate','good_rate']
    for n in SPLIT:
        b=suffix41(n);split='seen' if b else 'dev'
        m=r/'diagnosis'/('41Viz'+b)/f'scan{n}'
        q=io.read(m/'verified.json');check(m,q)
        assert q['selected']==[1,29,47] and q['scan']==n
        a=read(m/'audit.csv');v=read(m/'rays.csv')
        assert len(a)==100 and len(v)==3150
        assert len({(x['camera'],x['method']) for x in a})==100
        assert len({(x['camera'],x['other'],x['zone'],x['kind']) for x in v})==3150
        data['render_audit']+=a
        for k in ('native','shared','N'):
            group=[t for t in v if t['other']==k]
            label='MAtCha_'+k if k!='N' else 'N'
            assert len(group)==1050
            for what in ['zone','kind']:
                total=0.;difference=0.
                for name in sorted(set(t[what] for t in group)):
                    rows=[t for t in group if t[what]==name]
                    def avg(field):return math.fsum(float(x[field])/float(x['denom']) for x in rows)/25.
                    frac=avg('n');delta=avg('K200')-avg('B200')
                    total+=frac;difference+=delta
                    data['rays_scene'].append(dict(split=split,scan=n,other=k,group=what,category=name,
                        fraction=frac,L5=avg('K5')-avg('B5'),L200=delta,good=avg('goodK')-avg('goodB')))
                assert abs(total-1)<1e-9
                assert abs(difference-(float(A[n,'K']['L200'])-float(A[n,label]['L200'])))<1e-6
        for mode in ['K','N']:
            root=u/'exports'/f'scan{n}'/mode
            cfg=io.read(root/'complete.json');check(root,cfg)
            assert cfg['identity']['manifest']==io.sha(u/'inputs'/f'scan{n}.json')
            assert reference[n,mode]['result']==io.sha(root/'complete.json')
            assert cfg['field']['count']==1016064
            assert all(float(x[j])==0 for x in read(root/'probe.csv') for j in ['rgb','alpha','z'])
            data['models'].append(dict(split=split,scan=n,mode=mode,folder=str(root),field=cfg['field']['sha'],
                 mesh=cfg['mesh']['sha'],field_bytes=cfg['field']['nbytes'],mesh_bytes=(root/'surface.ply').stat().st_size,
                 stamp=io.sha(root/'complete.json')))
        if pre:continue
        d=u/('41Delivery'+b)/f'scan{n}'
        sig=io.read(d/'verified.json');check(d,sig)
        for k,h in sig['lock'].items():assert h==reference[n,k]['result']
        assert len(read(d/'traces.csv'))==50 and len(read(d/'views.csv'))==100
        for row in read(d/'formal.csv'):
            k=row['arm'];assert row['mesh']==reference[n,k]['mesh_sha']
            g=u/'recovery'/(row['ledger']+'.json');v=io.read(g);e=io.read(g.with_suffix('.done'))
            assert v['seed']==int(row['seed'])==23 and v['scan']==n and int(row['released'])==e['released']
            assert io.sha(g)==e['ledger'] and v['metrics']==io.sha(d/k/'output/metrics.json')
            assert not any((d/k/'output'/t).exists() for t in v['sha'])
            data['export_score'].append(dict(split=split,**row))
    for split,ns in [('dev',DEV),('seen',TRANSFER)]:
        a=[x for x in data['rays_scene'] if x['split']==split]
        for k,w,t in sorted(set((x['other'],x['group'],x['category']) for x in a)):
            v=[x for x in a if (x['other'],x['group'],x['category'])==(k,w,t)]
            assert len(v)==len(ns)
            a0={key:float(np.mean([x[key] for x in v])) for key in ('fraction','L5','L200','good')}
            h=a0['fraction']
            data['rays_mean'].append(dict(split=split,other=k,group=w,category=t,conditional=a0['L200']/h if h else '',**a0))
        if pre:continue
        for k in ('K','N'):
            x={int(q['scan']):q for q in data['export_score'] if q['arm']==k and q['split']==split}
            assert set(x)==set(ns)
            for metric in hnames:
                v=np.array([float(x[n][metric]) for n in ns]);w=np.array([float(A[n,k][metric]) for n in ns])
                data['export_agreement'].append(dict(split=split,arm=k,metric=metric,
                    max_abs_mm_or_native=max(abs(v-w)),max_relative=max(abs(v-w)/np.maximum(abs(w),1e-10)),**compare(v,w)))
            print('DEPLOYED',split,k,*['%.7f'%np.mean([float(x[n][field]) for n in ns]) for field in hnames],flush=True)
    print('REPLAY',len(data['render_audit']),len(data['models']),len(data['rays_mean']),flush=True)
    if pre:return
    assert len(data['export_score'])==20 and len(data['export_agreement'])==40
    rc={p.stem:int(p.read_text()) for p in (r/'meta').glob('*.rc')}
    required=('41Close1 41CloseViz 41CloseVizT 41CloseKOne 41CloseNOne 41CloseKMore 41CloseNMore').split()
    assert all(rc[k]==0 for k in required)
    dest=r/('delivery-v'+str(version));dest.mkdir()
    for key,rows in data.items():table(dest/(key+'.csv'),rows)
    h=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>三视图重建 · 固定相机对照</title>',
       '<style>body{max-width:1560px;margin:36px auto;font:17px/1.65 Arial,sans-serif;color:#102c39;padding:0 20px}a{color:#075e76;margin-right:16px}img{width:100%;height:auto}h1{font-size:32px}h2{margin-top:44px;border-top:1px solid #a7b8bb;padding-top:20px}figure{margin:20px 0}small{color:#506772}</style>',
       '<h1>同一相机上的实拍与三视图高斯重建</h1>',
       '<p>每景固定留出机 1、29、47。每幅上排从左到右为实拍、原版 MAtCha、十万起点 MAtCha、完整 K 和轻量 N。下排首格为真值判定的可见性，其余为深度误差。绿色表示两图以上可见，蓝色表示单图可见，黄色表示裁切，红色表示三源严格遮挡。深度误差中，青色为 5 mm 内，黄色为 5 到 20 mm，红色大于 20 mm，紫色为漏射。所有读数按原始分辨率测量。点击查看原尺寸。</p>',
       '<nav>'+''.join(f'<a href="#s{n}">scan{n}</a>' for n in SPLIT)+'</nav>']
    for n in SPLIT:
        tip='开发' if n in DEV else '已见迁移'
        h.append(f'<h2 id="s{n}">{tip} · scan{n}</h2>')
        h.append('<p>三维 CD，单位 mm　'+'　'.join('%s %.4f'%(name,float(A[n,name]['keep'])) for name in ['MAtCha_native','MAtCha_shared','K','N'])+'</p>')
        for v in (1,29,47):
            src=f'../diagnosis/41Viz{suffix41(n)}/scan{n}/view{v:02d}.png'
            assert scoped(dest/src).is_file()
            h.append(f'<figure><small>scan{n} · 相机 {v}</small><a href="{src}"><img loading="lazy" src="{src}" alt="scan{n} camera {v}"></a></figure>')
    (dest/'gallery.html').write_text('\n'.join(h)+'\n</html>',encoding='utf8')
    (dest/'render-example.sh').write_text("""#!/usr/bin/env bash
set -eu
: "${R41:?Source runtime.sh in the R41 job directory first}"
cd "$R41/source/638eb80"
d="$R41/handoff/exports/scan24/K"
"$PY" -B experiments/r34_points.py "$d/field.npz" "$d/camera0.npz" "$R41/replay-scan24.npz"
""")
    for key,name in [('closure-v1','paper_average.csv'),('closure-v1','paper_panel.csv'),('closure-v1','paper_contrasts.csv')]:
        (dest/name).write_bytes((r/key/name).read_bytes())
    env=dict(python=platform.python_version(),cuda=torch.version.cuda)
    for name in ['torch','torchvision','opencv-python','numpy','open3d','scipy','diff-surfel-rasterization','safetensors','einops']:
        try:env[name]=packages.version(name)
        except packages.PackageNotFoundError:env[name]='not reported'
    script=Path(__file__).resolve();src=script.parents[1]
    report=dict(version=version,sha=io.sha(script),commit=(src/'source-commit.txt').read_text().strip(),
        utc=datetime.now(timezone.utc).isoformat(),environment=env,scans=SPLIT,rc=rc,
        counts={k:len(v) for k,v in data.items()},reclaimed=sum(int(x['released']) for x in data['export_score']),
        files={f.name:io.sha(f) for f in dest.iterdir()})
    io.put(dest/'verified.json',report)
    index={}
    def add(p,name):
        assert p.is_file() and not p.is_symlink() and '..' not in Path(name).parts and not Path(name).is_absolute()
        assert not name in index
        index[name]=scoped(p)
    for pack in arcs:add(pack,'evidence/'+pack.name)
    for key in [dest.name,'logs','meta','diagnosis','handoff']:
        for p in (r/key).rglob('*'):
            if p.is_file() and not p.is_symlink() and p.suffix in ('.csv','.json','.jsonl','.log','.png','.rc','.txt','.md','.done','.sh','.html','.tsv','.sha256'):
                add(p,p.relative_to(r).as_posix())
    for p in r.glob('run*.sh'):add(p,p.name)
    add(r/'runtime.sh','runtime.sh')
    for sub in ['experiments','e1']:
        for p in (src/sub).glob('*.py'):add(p,'source/'+sub+'/'+p.name)
    for p in src.glob('source-commit.txt'):add(p,'source/'+p.name)
    zfile=r/'milestones'/f'triplet-delivery-v{version}.zip'
    archive={}
    with zipfile.ZipFile(zfile,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for name,f in sorted(index.items()):
            assert f.stat().st_size<250*2**20
            b=f.read_bytes();archive[name]=sha(b);z.writestr(name,b)
        z.writestr('manifest.json',json.dumps(archive,sort_keys=True))
    with zipfile.ZipFile(zfile) as z:
        assert len(z.namelist())==len(index)+1 and json.loads(z.read('manifest.json'))==archive
        for f,h in archive.items():assert sha(z.read(f))==h
    for f,h in report['files'].items():assert archive[dest.name+'/'+f]==h
    sig=io.sha(zfile);zfile.with_suffix('.zip.sha256').write_text(sig+'  '+str(zfile.relative_to(r))+'\n')
    print('RELEASE',len(index),zfile.stat().st_size,report['reclaimed'],' '.join(sig[j:j+8] for j in range(0,64,8)),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pre',action='store_true');p.add_argument('--version',type=int,default=1)
    a=p.parse_args();main(a.version,a.pre)

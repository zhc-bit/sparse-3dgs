"""Private, post hoc, source-chart error maps plus a portable tabular receipt.
Every panel is computed at its native chart resolution from archived depths.
"""
import sys,torch,numpy as np,cv2,io,base64,hashlib,zipfile,json
from pathlib import Path
from r52_ms_rays import S,R,J,k,eng,sha,read,X,B,load
import r52_ms_rays as Y
from unittest.mock import patch
H=sha(Path(__file__).resolve());DST=J/'reports'/('MS-review-'+H[:12])
TAGS=['C','U70','F32','F63','B32','B63','Gate','Mix','Anchor']
SRC=['MSA','MSB','MSC']
def img(a,palette):
    assert a.shape==(504,672)
    rgb=np.asarray(palette,dtype=np.uint8)[a.cpu().numpy().astype('i4')]
    ok,q=cv2.imencode('.png',rgb[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,7])
    assert ok and np.array_equal(cv2.imdecode(q,cv2.IMREAD_COLOR)[:,:,::-1],rgb)
    return 'data:image/png;base64,'+base64.b64encode(q.tobytes()).decode()
# 0 no target; 1 no crossing; 2: damage recovered; 3: not recovered;
# 4 newly correct and remains; 5 newly correct then lost; 6 solver alone correct;
# 7 solved loss despite no previous damage
colors=[[18,26,40],[56,69,86],[250,194,77],[246,98,91],[78,203,182],[159,136,224],[116,182,246],[232,111,176]]
def masks(a,m,s,sel):
    r=torch.ones_like(a,dtype=torch.int64)
    for i,t in enumerate([a&~m&s,a&~m&~s,~a&m&s,~a&m&~s,~a&~m&s,a&m&~s],2):
        assert not (t&(r!=1)).any()
        r[t]=i
    r[~sel]=0
    return r
@torch.no_grad()
def panel(n):
    _,w,_=B.inputs(n);q=Y.labels(n,w);r,g=q['reliable'],q['weak']
    err=lambda z:(1000*z.double()-truth).abs()
    truth=k.T(X.profiles(n,w)[0],torch.float64)
    init=err(k.T(w['center']))
    charts={};data=[];ch0=Y.motion(n,'U70')
    for j in range(3):
        lab=(r[j].long()+2*g[j].long())+1
        lab[truth[j]<=0]=0
        charts[f'{n}-{j}-partition']=img(lab,[[18,26,40],[56,69,86],[116,182,246],[179,150,217]])
    for t in TAGS:
        d=J/'results'/('MSA' if t in S.TAGS else 'MSB')
        with patch.object(S,'BASE',d):m,s=Y.motion(n,t)
        y,z=err(m),err(s)
        shift=1000.*(s-ch0[1]).abs()
        for j in range(3):
            sp=(shift[j]>.001).long()+(shift[j]>.01).long()+(shift[j]>.1).long()+(shift[j]>1).long()
            sp=torch.where(g[j],sp+1,0)
            charts[f'{n}-{j}-{t}-shift']=img(sp,[[18,26,40],[56,69,86],[104,159,200],[66,206,182],[250,194,77],[246,98,91]])
            for cut in [1,5]:
                mark=masks(init[j]<=cut,y[j]<=cut,z[j]<=cut,truth[j]>0)
                key=f'{n}-{j}-{t}-{cut}'
                charts[key]=img(mark,colors);ct=torch.bincount(mark.flatten(),minlength=8).tolist()
                assert sum(ct)==504*672
                data.append(dict(scan=n,view=j,arm=t,threshold=cut,**{f'n{i}':u for i,u in enumerate(ct)}))
    assert len(charts)==84 and len(data)==54
    print('MSMAP',n,len(charts),sum(map(len,charts.values())),flush=True)
    return charts,data
def panels():
    p=DST/'maps';req=dict(script=H,refs={t:sha(J/f'results/{t}/dev-sealed.json') for t in SRC[:2]},tags=TAGS,scenes=S.DEV)
    if (p/'verified.json').is_file():R.verify(p,req);return
    eng.setup();torch.set_num_threads(2);cv2.setNumThreads(1)
    pack={};rows=[]
    for n in S.DEV:
        maps,raw=panel(n);pack.update(maps);rows+=raw
    assert len(pack)==336 and len(rows)==216
    R.table(p/'counts.csv',rows)
    html="""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>同一面元的误伤、修回与保留</title>
<style>body{margin:auto;padding:1.25rem;max-width:1380px;background:#111b29;color:#deebfc;font:15px/1.6 system-ui,sans-serif}h1{font-size:1.6rem}h2{font-size:1rem}figure{margin:0}select{font:inherit;background:#213b56;color:inherit;padding:.4rem}section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:1rem}img{display:block;width:100%;height:auto;image-rendering:pixelated}nav,aside{display:flex;gap:.9em;flex-wrap:wrap;margin:1em 0}p,figcaption{color:#b7cada}b{padding:0 .45em;border-radius:3px;margin-right:.23em}span{white-space:nowrap}</style>
<header>DTU　/　已见四景　/　源相机 672 × 504</header><h1>同一面元从初值到位置写回</h1>
<p>切换相机和阈值。左侧与右侧共用坐标。越界按源相机轴向绝对误差判断，颜色表达状态变化。下排比较观测分区与右侧方案相对 U70 的位置变化。仅作诊断，未用于选择方法。</p>
<nav><label>场景 <select id="scan"></select></label><label>源机位 <select id="source"></select></label><label>误差界 <select id="cut"></select></label><label>左图 <select id="left"></select></label><label>右图 <select id="right"></select></label></nav>
<aside id="key"></aside><section><figure><h2 id="hl"></h2><img id="a" alt="左侧面元变化"><figcaption id="ca"></figcaption></figure><figure><h2 id="hr"></h2><img id="b" alt="右侧面元变化"><figcaption id="cb"></figcaption></figure>
<figure><h2>初始可观测分区</h2><img id="mask" alt="分区"><figcaption>浅蓝为可靠，浅紫为弱区，灰色为其他，暗底没有参考。</figcaption></figure><figure><h2>右图写回后相对 U70 的绝对变化</h2><img id="drift" alt="弱区位置变化"><figcaption>所有弱区位置均计入。灰色 ≤0.001 mm，蓝色至 0.01 mm，青色至 0.1 mm，黄色至 1 mm，红色 &gt;1 mm。位置变化不代表误伤。</figcaption></figure></section>
<p>Gate 仅放行不会增大两条实拍残差的细层替换。Mix 使用与 Gate 相同的改动总量。Anchor 只退向初始位置。U70 使用原位移的 70%。C、F 和 B 分别为粗层、细层与双层。</p>
<script>
const images=PACK, counts=COUNTS, colors=COLORS, arms=ARMS;
const $=x=>document.getElementById(x);
function options(n,values,v){let s=$(n);for(let x of values)s.add(new Option(x,x));s.value=String(v);s.onchange=paint}
function paint(){const n=$('scan').value,j=['22','25','28'].indexOf($('source').value),q=parseInt($('cut').value),p=n+'-'+j+'-';
for(let [id,head,m] of [['a','hl',$('left').value],['b','hr',$('right').value]]){
$(head).textContent=m+'　·　'+q+' mm';$(id).src=images[p+m+'-'+q];
let v=counts.find(e=>e.scan==n&&e.view===j&&e.arm===m&&e.threshold===q);
let f=z=>(100*z/(504*672-v.n0)).toFixed(3)+'%';$('c'+id).textContent='有效点 '+(504*672-v.n0)+'　误伤 '+f(v.n2+v.n3)+'　误伤后修回 '+f(v.n2)+'　新纠正 '+f(v.n4+v.n5)}
$('mask').src=images[p+'partition'];$('drift').src=images[p+$('right').value+'-shift']}
$('key').innerHTML=['无参考','无越界变化','误伤后修回','误伤未修回','纠正并保留','纠正后丢失','末端新纠正','末端新损伤'].map((t,i)=>'<span><b style="background:rgb('+colors[i].join(',')+')">&nbsp;</b>'+t+'</span>').join('');
options('scan',[24,37,40,106],24);options('source',[22,25,28],25);options('cut',['1 mm','5 mm'],'1 mm');options('left',arms,'C');options('right',arms,'U70');paint();
</script></html>"""
    html=html.replace('COUNTS',json.dumps(rows)).replace('COLORS',json.dumps(colors)).replace('ARMS',json.dumps(TAGS)).replace('PACK',json.dumps(pack))
    assert html.count('data:image/png;base64,')==336 and len(html)<50000000
    with R.produce(p/'index.html','w') as f:f.write(html)
    R.seal(p,req,B.allfiles(p));R.verify(p,req)
    print('MAPS_OK',sha(p/'index.html'),(p/'index.html').stat().st_size,flush=True)
def archive():
    R.verify(DST/'maps')
    files=set()
    for base in [J/'reports'/a for a in ['MSA','MSB','MSC','MS-visibility']]+[J/'results'/(a+b) for a in SRC for b in ['', '-score']]:
        assert base.is_dir()
        for f in base.rglob('*'):
            if f.is_file() and f.suffix in ('.csv','.json') and not f.name.startswith('.') and f.resolve()==f:files.add(f)
    for src in SRC:
        v=read(J/f'results/{src}/dev-sealed.json')
        for n in S.DEV:
            d=J/f'results/{src}/scan{n}';z=read(d/'sealed.json',v[str(n)])
            for t,h in z['cells'].items():
                R.match(d/t/'verified.json',h);R.verify(d/t)
    for f in (J/'src').glob('*/r52_ms*.py'):files.add(f)
    files.update((DST/'maps').glob('*'))
    for l in ['MSAbuild','MSAscore','MSAstats','MSArays','MSAtrack','MSAmm','MSBbuild','MSBscore','MSBreport','MSVis','MSCbuild','MSCscore','MSCreport','MSSpill']:
        for ext in ['.log','.rc']:
            p=J/'logs'/(l+ext)
            if p.is_file():files.add(p)
    meta={str(q.relative_to(J)):dict(size=q.stat().st_size,sha256=sha(q)) for q in sorted(files) if q.is_file()}
    assert len(meta)>500
    f=DST/'catalog.json';R.put(f,dict(program=H,records=meta))
    p=DST/'evidence.zip'
    if not p.exists():
        with R.produce(p) as out:
            with zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
                for q in sorted(meta):z.write(J/q,q)
                z.write(f,'catalog.json')
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist())==len(meta)+1 and z.testzip() is None and z.read('catalog.json')==f.read_bytes()
        for q,h in meta.items():assert hashlib.sha256(z.read(q)).hexdigest()==h['sha256']
    R.put(DST/'archived.json',dict(entries=len(meta),program=H,sha256=sha(p),catalog=sha(f),size=p.stat().st_size))
    print('MSARCHIVE',len(meta),p.stat().st_size,sha(p),sha(f),flush=True)
if __name__=='__main__':
    assert sys.argv[1:] in (['maps'],['archive'])
    if sys.argv[1]=='maps':panels()
    else:archive()

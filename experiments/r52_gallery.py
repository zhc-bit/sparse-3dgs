"""Publish a local review gallery. No network, new fitting or image repairs.
Reads the sealed, predetermined review frames. Native assets remain the authority.
"""
from r52_seal import *
import r52_grids as G
import cv2,numpy as np,base64
from urllib.parse import quote
DIR=O/'visual'
CODE=sha(Path(__file__))
OUT=DIR/'review'
def rel(p):
    p=Path(p)
    assert p.is_file() and p.resolve()==p and J in p.parents
    return quote(os.path.relpath(p,OUT),safe='./_-')
def dpp(n):
    # Preserve the authors' original 4-channel source, independent from K5Center.
    q,_=G.rig(n)
    paths=[]
    for idx,record in zip(VIEWS,q['views']):
        assert record['camera']==idx
        p=match(G.BASE/f'scan{n}/images/{idx:04d}.png',record['hash'])
        u=OUT/'rgba'/f'{n}-{idx}.png'
        with R.produce(u) as f:f.write(p.read_bytes())
        match(u,record['hash'])
        im=cv2.imread(str(u),cv2.IMREAD_UNCHANGED)
        assert im.shape==(1162,1554,4)
        paths.append(rel(u))
    return paths
def listing():
    iso=read(DIR/'index.json')
    assert iso['gate']==gate()[1] and len(iso['rows'])==108 and len(iso['inputs'])==36
    inputs={};extra=[];layers={};notes=[];hashes={}
    for key,h in iso['inputs'].items():
        p=DIR/key;match(p/'verified.json',h);R.verify(p)
        inputs[key]=[rel(p/f'{j}.png') for j in range(3)]
    for n in L.COMPARE:
        inputs[f'DTU/scan{n}/authors']=dpp(n)
    for s in Z.NAMES:
        d=DIR/'boundaries'/s;v=R.verify(d)
        assert v['request']['gate']==iso['gate']
        hashes[s]=sha(d/'verified.json')
        for t in read(d/'regions.json'):
            j=t['view'];layers[s+'-'+str(j)]=dict(**t,support=rel(d/f'v{j}-support.png'),weak=rel(d/f'v{j}-weak.png'))
    assert len(layers)==12
    ref={};counts=0;events=0;seen=set()
    for u in iso['rows']:
        ds,n,t,j=[u[k] for k in ('dataset','scene','tag','camera')]
        isd=ds=='DTU'
        loc=(f'DTU/scan{n}' if isd else 'ETH3D/'+n)
        source=loc+'/'+('authors' if t=='DPGS' else ('centered' if t=='K5Center' else 'inputs'))
        assert source in inputs
        d=J/u['path']
        assert d==DIR/loc/t/f'v{j}'
        match(d/'verified.json',u['sha']);v=R.verify(d);spec=v['request']
        key=(loc,j,t)
        assert key not in seen and spec['gate']==iso['gate'] and u['first']==(t!='DPGS')
        seen.add(key)
        if isd:
            mesh,rec=get(n,t);field,p=get(n,t,'fields')
            assert spec['mesh']==rec['sha'] and spec['model']==p['sha']
        else:
            m=ETH/n/t;w=R.verify(m);mesh=m/'surface.ply';field=m/'field.json'
            assert spec['mesh']==w['mesh']['sha'] and spec['model']==w['field']['sha']
        b=read(d/'display.json');assert b['spec']==spec
        h=(v['files']['reference.png'],v['files']['truth.png'],b['min_m'],b['max_m'])
        assert ref.setdefault((loc,j),h)==h
        mismatch=b['audit'].get('mismatch');count=b['audit'].get('events')
        if u['first']:
            assert type(mismatch)==int and type(count)==int
            counts+=mismatch;events+=count
        else:assert mismatch==count==None
        cols=['panel','reference','rgb','coverage','error','truth','depth','first','mesh']
        imgs={x:rel(d/f'{x}.png') for x in cols}
        notes.append(dict(dataset=ds,n=n,tag=t,v=j,loc=loc,source=source,available=u['first'],images=imgs,
            valid=b['valid'],missing=b['missing'],minimum=b['min_m'],maximum=b['max_m'],limit=b['signed_clip_m'],
            raw=rel(d/'depths.npz'),check=rel(d/'verified.json'),mesh=rel(mesh),model=rel(field),events=count,mismatch=mismatch,
            view=('DTU · '+str(j)) if isd else spec['truth']['name']))
    assert len(ref)==42 and len(seen)==108
    print('GALLERY52_RAW',len(notes),len(inputs),len(ref),counts,events,flush=True)
    sources=[f'DTU/scan{n}' for n in ALL]+['ETH3D/'+s for s in Z.NAMES]
    return dict(gate=iso['gate'],panels=notes,sources=sources,domains=layers,inputs=inputs,replay=counts,events=events),hashes
def encode(link,width):
    from urllib.parse import unquote
    p=(OUT/unquote(link)).resolve(strict=True)
    assert DIR in p.parents and p.suffix=='.png'
    x=cv2.imread(str(p),cv2.IMREAD_UNCHANGED)
    h,w=x.shape[:2];assert x.dtype==np.uint8 and x.ndim==3 and x.shape[2] in (3,4)
    # Uniform box reduction for previews only; no hole filling or correction.
    if w>width:x=cv2.resize(x,(width,round(h*width/w)),interpolation=cv2.INTER_AREA)
    ok,b=cv2.imencode('.png',x);assert ok
    return 'data:image/png;base64,'+base64.b64encode(b).decode('ascii')
def publish():
    gallery,hashes=listing()
    preview={}
    def write(name):
        with R.produce(OUT/name,'w') as f:
            f.write(HTML.replace('%%TABLE%%',json.dumps(gallery,ensure_ascii=False,separators=(',',':'))).replace('%%THUMB%%',json.dumps(preview,separators=(',',':'))))
    write('index.html')
    for r in gallery['panels']:
        p=r['images']['panel'];preview[p]=encode(p,1280)
    for src in gallery['inputs'].values():
        for p in src:preview[p]=encode(p,320)
    for row in gallery['domains'].values():
        for k in ('support','weak'):preview[row[k]]=encode(row[k],480)
    assert len(preview)==108+38*3+12*2
    write('portable.html')
    R.put(OUT/'manifest.json',gallery)
    files=[OUT/n for n in ['index.html','portable.html','manifest.json']]+sorted((OUT/'rgba').glob('*.png'))
    spec=dict(gate=gate()[1],index=sha(DIR/'index.json'),domains=hashes,code=CODE)
    R.seal(OUT,spec,files);R.verify(OUT,spec)
    print('GALLERY52',len(preview),len(files),(OUT/'portable.html').stat().st_size,sha(OUT/'verified.json'),flush=True)
HTML=r'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>K5 · 固定机位图册</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f4ef;color:#152e32;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif}header{background:#103537;color:#f8f8f0;padding:30px max(4vw,20px) 28px}header strong{font-size:clamp(24px,3vw,36px);font-weight:600;letter-spacing:-.6px}header small{font-size:12px;color:#9ae2c9;display:block;letter-spacing:2px}header p{color:#d1e4df;margin:6px 0 0}main{max-width:1640px;padding:0 max(3.5vw,16px) 65px;margin:auto}
#bar{display:flex;flex-wrap:wrap;gap:12px;align-items:end;padding:16px 0;background:#f4f4eff5;position:sticky;top:0;z-index:2;border-bottom:1px solid #c6cfcb}label{color:#53716d;font-size:13px}select,button{display:block;font:600 15px/1.5 system-ui,"Microsoft YaHei",sans-serif;background:white;color:#123c3a;border:1px solid #b9c6c1;padding:9px 12px;border-radius:6px;max-width:90vw}button{cursor:pointer;background:#0a6f63;color:white}h2{font-size:21px;margin:22px 0 7px}p{margin:8px 0}a{color:#06695a;text-underline-offset:4px;margin-right:12px}img{width:100%;display:block;max-width:100%;background:#05080b}a.pic{margin:0}.strip{display:grid;grid-template-columns:repeat(3,1fr);max-width:850px;gap:6px}.double{display:grid;grid-template-columns:repeat(2,1fr);max-width:1100px;gap:8px}.labels{display:grid;grid-template-columns:repeat(4,1fr);padding:5px 0;background:#163638;color:white;text-align:center;font-size:clamp(10px,1.2vw,15px)}.note{background:#fff;border-left:3px solid #328775;padding:10px 15px;margin:12px 0}.tag{padding:2px 6px;white-space:nowrap;display:inline-block;font-size:13px}.sw{width:.95em;height:.95em;border-radius:2px;display:inline-block;margin-right:.38em;vertical-align:-.09em}.flex{display:flex;gap:8px;flex-wrap:wrap;margin-top:11px}.meta{font-variant-numeric:tabular-nums;color:#486465;font-size:14px}details{margin:14px 0}summary{cursor:pointer;color:#086f65;font-weight:600}.badge{display:inline-block;color:#ae5426;background:#ffe5ce;padding:3px 8px}footer{margin-top:28px;font-size:13px;color:#496565;word-break:break-all}#second:empty{display:none}a:focus-visible,button:focus-visible,select:focus-visible{outline:3px solid #e69b4a} @media(max-width:680px){#bar{position:relative;gap:6px}h2{font-size:18px}select,button{font-size:14px;padding:8px}header p,.meta{font-size:13px}} @media print{#bar{position:static}button{display:none}.sheet{break-inside:avoid}header{background:white;color:#132e2e}}
</style><header><small>三视图重建　/　52B　/　固定机位</small><strong>从实拍输入到可见表面</strong><p>DTU 15 景与 ETH3D 6 景　·　42 个固定视角　·　108 组对照图</p></header>
<main><nav id="bar"><label>场景<select id="scene"></select></label><label>相机<select id="cam"></select></label><label>方法<select id="arm"></select></label><label>同机位对照<select id="pair"></select></label><button id="swap">交换顺序</button><button id="next">下一景 →</button></nav>
<p id="mode" class="note"></p><div id="first"></div><div id="second"></div><div id="area"></div>
<details open><summary>读图与数据边界</summary>
<p>上排依次为参考照片、原生渲染、累积不透明度和有符号的中值深度误差。下排为参考深度、渲染深度、首个非零贡献层与网格正向射线深度。DP-GS 返回平面深度，无法直接读取首个贡献层，对应格留黑。网格列与渲染深度列来自不同的读出过程。</p>
<p>各方法共用同机位参考深度的第 1 至 99 百分位色标，近处偏蓝，远处偏红。误差图深灰表示缺少参考，黑色表示有参考但缺测，白色表示接近零，蓝色偏近、红色偏远。DTU 在 ±20 mm 饱和，ETH3D 在 ±20 cm 饱和。原生 RGB 的黑色也可能是物体本色，请结合覆盖看。缩略图用于浏览，定量核对用原始米制数组。</p>
<p>DTU 固定相机 1 和 23。原幅与居中裁剪的输入不同。仅 55 和 63 有同期外部方法读数。ETH3D 展示预先排序后的首尾留出机位，索引从 0 开始，前三个是输入。D7 是完整 K5，D3 将初值改为逐图稳健仿射，D0 保留未校正 DA3。三者均重建其余阶段。所有机位的分数另存，无视场的机位仍计入全留出。</p></details>
<footer>内部科研对照。ETH3D 影像与激光参考依 <a href="https://www.eth3d.net/">ETH3D</a> CC BY-NC-SA 4.0 使用，图中标注为本项目复核所加。DTU 影像与点云沿用原研究许可。切勿将图册推送至公开代码仓库。<br><span id="proof"></span></footer></main>
<script>
'use strict';
const data=%%TABLE%%,pre=%%THUMB%%,small=Object.keys(pre).length>0,el=id=>document.getElementById(id);
const pic=(src,desc)=>small?'<img loading="lazy" alt="'+desc+'" src="'+pre[src]+'">':'<a class="pic" target="_blank" rel="noopener" href="'+src+'"><img alt="'+desc+'" src="'+src+'"></a>';
const names={K5:'K5 · 原幅',K5Center:'K5 · 居中',D7:'D7 · K5',D0:'D0 · 未校正',D3:'D3 · 逐图仿射',DPGS:'DP-GS · 原生',MAtCha:'MAtCha · 原版',MAtChaDA3:'MAtCha · 单图 DA3'};
function select(id,a,v){const box=el(id);box.replaceChildren(...a.map(([k,x])=>new Option(x,k)));if([...box.options].some(t=>t.value==v))box.value=v}
const vals=(a,k)=>Array.from(new Set(a.map(x=>x[k])));
function group(){return data.panels.filter(r=>r.loc===el('scene').value)}
function setScene(){
 let rows=group(),keys=vals(rows,'tag'),v=vals(rows,'v').sort((a,b)=>a-b),isdt=rows[0].dataset==='DTU';
 select('cam',v.map(x=>[x,isdt?('机位 '+x):(x+' · '+rows.find(r=>r.v===x).view)]),el('cam').value);
 let opts=keys.map(k=>[k,names[k]]);select('arm',opts,el('arm').value);
 select('pair',[['','仅当前方法'],...opts],isdt?'K5Center':'D3');
 if(el('pair').value===el('arm').value)el('pair').value=isdt?'K5':'D7';render();
}
function box(r,inputs){
 let a=r.images;const head=['参考照片','原生 RGB','覆盖 α','深度误差'],bottom=['参考深度','渲染深度',r.available?'首个贡献层':'首层不可读取','网格深度'];
 let html='<section class="sheet"><h2>'+names[r.tag]+'　'+r.view+'</h2>';
 if(inputs)html+='<details><summary>查看三张输入照片'+(r.tag==='DPGS'?' · 作者 RGBA 原图':'')+'</summary><div class="strip">'+data.inputs[r.source].map((p,i)=>pic(p,'输入 '+(i+1))).join('')+'</div></details>';
 html+='<div class="labels">'+head.map(x=>'<span>'+x+'</span>').join('')+'</div>'+pic(a.panel,'两行四列，共用同一深度色标')+'<div class="labels">'+bottom.map(x=>'<span>'+x+'</span>').join('')+'</div>';
 const pct=r.valid?(100*r.missing/r.valid).toFixed(2)+'%':'无参考';
 html+='<p class="meta">参考有效 '+r.valid.toLocaleString()+'　·　其中缺测 '+r.missing.toLocaleString()+'（'+pct+'）　·　深度色标 '+r.minimum.toFixed(3)+' 至 '+r.maximum.toFixed(3)+' m　·　'+(r.available?'重放分歧 '+r.mismatch:'无直接首层记录')+'</p>';
 if(!small){const labels=['拼图',...head,...bottom,'深度 NPZ','网格 PLY','高斯场文件','校验记录'];
 let paths=[a.panel,a.reference,a.rgb,a.coverage,a.error,a.truth,a.depth,a.first,a.mesh,r.raw,r.mesh,r.model,r.check];html+='<div class="flex">'+paths.map((v,i)=>(i===7&&!r.available)?'':'<a href="'+v+'">'+labels[i]+'</a>').join('')+'</div>'}
 return html+'</section>';
}
function render(){
 let a=group().filter(r=>r.v==el('cam').value),r=a.find(t=>t.tag===el('arm').value),b=a.find(t=>t.tag===el('pair').value);
 el('first').innerHTML=box(r,true);el('second').innerHTML=b&&r.tag!==b.tag?box(b,r.source!==b.source):'';
 let x=data.domains[r.n+'-'+r.v];el('area').innerHTML='';
 if(r.dataset==='ETH3D'&&x){const labels={multi:['219789','多源同层'],solo:['6398eb','唯一入画且同层'],singleBlocked:['5850a9','仅一处同层，其余遮挡'],singleUnknown:['66bde0','仅一处同层，其余未定'],outside:['d85545','三源画外'],blocked:['ecb035','入画处均被遮挡'],unknown:['7f8384','入画但未定']};
 let key=Object.entries(labels).map(([k,v])=>'<span class="tag"><i class="sw" style="background:#'+v[0]+'"></i>'+v[1]+' '+x[k].toLocaleString()+'</span>').join('');
 el('area').innerHTML='<h2>参考分区与弱纹理提示</h2><p class="meta">视锥重叠 '+(x.overlap*100).toFixed(1)+'%　·　'+(x.kind==='near'?'高重叠':'其他留出')+'　·　参考有效 '+x.valid.toLocaleString()+'</p><div class="double">'+pic(x.support,'按三源参考分区')+pic(x.weak,'弱纹理标注')+'</div><div class="flex">'+key+'</div><p>左图用三源激光深度和相机畸变模型复核可见性，黑色为无参考。右图金色标记局部灰度标准差低于 5/255 的参考有效像素，共 '+x.low.toLocaleString()+' 个。窗口为 9 × 9，只帮助读图，不参加评分或训练。</p>'}
 el('swap').disabled=!b||b.tag===r.tag;
}
el('mode').textContent=small?'便携预览已嵌入全部固定机位和三图输入。单元格宽 320 像素。原始分辨率、网格与浮点深度见同目录 index.html。':'原始图册。点开拼图或下方链接可核对逐层 PNG、原始深度数组、网格与校验记录。各方法同机位等比例显示。';
el('proof').textContent='联合封存 SHA-256　'+data.gate;
select('scene',data.sources.map(v=>[v,v.replace('/',' · ')]),data.sources[0]);el('scene').onchange=setScene;
for(const k of ['cam','arm','pair'])el(k).onchange=render;
el('next').onclick=()=>{let e=el('scene');e.selectedIndex=(e.selectedIndex+1)%e.options.length;setScene()};
el('swap').onclick=()=>{const a=el('arm'),b=el('pair');[a.value,b.value]=[b.value,a.value];render()};setScene();
</script></html>'''
if __name__=='__main__':publish()

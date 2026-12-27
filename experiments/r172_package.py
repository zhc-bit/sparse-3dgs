"""Build an offline, relative-link-only handoff from already signed mesh evidence."""
import csv,hashlib,json,os,sys,zipfile,io
from pathlib import Path
from experiments import r43_record as R
from experiments.r43_record import read,sha,match
J=Path(os.environ['J'])
assert __debug__ and J==R.ROOT/'sparse-round48/job-26122025' and J.resolve()==J
P=sha(Path(__file__))
D=J/'reports/171'
OUT=J/'reports'/('DTU_mesh_paper_'+P[:10]+'.zip')
dev=[24,37,40,106];ids=sorted(dev+[55,63,65,69,83,97,105,110,114,118,122])
aa='A B0 B D H E C'.split();bb='T L F P'.split();cc=['K5','MeanPile','Pile']
raw=D/'original/69ff8c332b3e'
paper=D/'paper/5eb7ad5e3afd'
vis=D/'visibility/9fc60e54c046'
ms=D/'fbeedf5e9b73';mt=D/'chart/7fc8201e82c2'
listed={};numbers={};proofs={}
def add(f,k,h=None):
    assert k not in listed and not k.startswith('/') and '..' not in k and '\\' not in k
    if h:match(f,h)
    assert R.checked(f).is_file()
    listed[k]=(f,h or sha(f))
def csvread(f):
    with f.open() as fp:return list(csv.DictReader(fp))
def seal(d,key):
    r=R.verify(d)
    proofs[key]=sha(d/'verified.json')
    return r
def collect():
    for key,d,h in [('171',D/'analysis/76381ea82459/dev-A_B0_B_D_H_E_C','f7bf3f49b88f308b0cf79405f601f9351a7311c93f1cf76e716d7e95962214d8'),('172',D/'analysis/f1d7a1d64e9d/dev-A_T_L_F_P','afe53305c5b48fc0635cb37e41e76645be440a59735437f1ac6747e1a3a75bf4')]:
        match(d/'verified.json',h)
        for k,s in seal(d,key)['files'].items():add(d/k,'data/'+key+'/'+k,s)
    for n in ids:
        d=raw/f'scan{n}';seal(d,'original-'+str(n))
        items=csvread(d/'manifest.csv')
        assert len(items)==6
        add(d/'manifest.csv',f'data/original-{n}.csv')
        for x in items:
            t=x['tag'];v=int(x['v'])
            assert t in cc and v in (23,11) and int(x['n'])==n
            add(d/x['image'],f'original/{n}/{v}/{t}.png',x['sha'])
            match(R.ROOT/x['source'],x['mesh'])
            numbers[str(n)+t]=[float(x['CD']),float(x['F1']),int(x['faces'])]
        if n not in dev:continue
        p=paper/f'scan{n}';seal(p,'paper-'+str(n))
        a=vis/f'scan{n}';seal(a,'visibility-'+str(n))
        for z in ['means','cameras']:add(a/(z+'.csv'),f'data/paired-{n}-{z}.csv')
        entries=csvread(p/'manifest.csv');assert len(entries)==22
        add(p/'manifest.csv',f'data/mesh-{n}.csv')
        for x in entries:
            t=x['tag'];v=int(x['v']);assert t in aa+bb and v in (11,23)
            d=(ms if t in aa else mt)/t/f'summary/scan{n}'
            r=seal(d,f'cell-{t}-{n}')
            assert read(d/'row.json')['mesh']==x['mesh']
            seal(d/'views',f'views-{t}-{n}')
            add(p/x['file'],f'clay/{n}/{v}/{t}.png',x['sha'])
            add(d/f'views/v{v}/normal.png',f'normal/{n}/{v}/{t}.png')
            if t in aa:add(a/f'v{v}/{t}-error.png',f'error/{n}/{v}/{t}.png')
            if t in ('A','T') and v==23:
                ply=p/f'DTU{n:03d}_Pile_T_m.ply' if t=='T' else J/f'results/R168A/scan{n}/Pile/surface.ply'
                add(ply,f'mesh/DTU{n:03d}_Pile_{t}_m.ply',x['mesh'])
            numbers[str(n)+t]=[float(x['CD']),float(x['F1']),int(x['faces'])]
    assert len(numbers)==89 and sum(x.endswith('.png') for x in listed)==322 and sum(x.endswith('.ply') for x in listed)==8

HTML="<!doctype html>\n<html lang=\"zh-CN\"><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\"><title>DTU · 三实拍网格对比</title>\n<style>\n*{box-sizing:border-box}body{margin:0;color:#193047;background:#f7f8f9;font:15px/1.65 \"Microsoft YaHei\",Arial,sans-serif}main{max-width:1500px;margin:auto;padding:24px}h1{font-size:27px;margin:4px 0}small{font:700 11px Arial;color:#12716e;letter-spacing:1.7px}p{margin:6px 0 16px}header{border-bottom:1px solid #c9d7dc;padding-bottom:13px}section,nav{display:flex;gap:12px;flex-wrap:wrap;align-items:center}nav{margin:14px 0}select,button,a.btn{background:white;border:1px solid #ccdadf;padding:8px;border-radius:6px;color:#18334a;font:inherit}select:focus,button:focus,a:focus{outline:2px solid teal}button{cursor:pointer}a{color:#096963;text-decoration:none}a:hover{text-decoration:underline}label{font-size:13px}article{display:grid;grid-template-columns:1fr 1fr;gap:12px}figure{margin:0;border:1px solid #dde5e7;border-radius:9px;padding:12px;background:white}img{width:100%;display:block;margin:8px auto}figcaption{display:flex;gap:10px;justify-content:space-between;align-items:center;flex-wrap:wrap;font-size:14px}.stats{font-variant-numeric:tabular-nums;color:#425969}aside{padding:14px 16px;border-left:4px solid #21807c;background:#edf6f4;margin:14px 0}footer{font-size:13px;color:#4f6474;margin:18px 0}#blink{position:relative;display:none;max-width:980px;margin:auto}#blink img{margin:0}#over{position:absolute;left:0;top:0}input{width:220px;vertical-align:middle}#play{margin:12px auto;display:none}#caption{font-size:13px;color:#526675}@media(max-width:900px){article{display:block}figure{margin-top:10px}main{padding:12px}}</style>\n<main><header><small>DTU &nbsp; / &nbsp; THREE-VIEW RECONSTRUCTION &nbsp; · &nbsp; 168 – 172</small>\n<h1>三视图重建的网格对照</h1>\n<p>每个机位固定相机和光照。灰模只用三角面法线，像素内采样九次。点击单图可查看原始分辨率。</p>\n<section><label>范围 <select id=\"mode\"><option value=\"original\">十五景 · 原始计分网格</option><option value=\"clay\">四景 · 提面灰模</option><option value=\"normal\">四景 · 相机空间面法线</option><option value=\"error\">四景 · 第 171 轮深度误差</option></select></label>\n<label>场景 <select id=\"scene\"></select></label><label>机位 <select id=\"camera\"><option>23</option><option>11</option></select></label>\n<button id=\"prev\">上一景</button><button id=\"next\">下一景</button><button id=\"switch\">滑动比较</button></section></header>\n<nav><label>左图 <select id=\"left\"></select></label><label>右图 <select id=\"right\"></select></label><button id=\"swap\">交换</button><span id=\"mesh\"></span></nav>\n<article id=\"grid\"><figure><figcaption><b id=\"l1\"></b><span class=\"stats\" id=\"s1\"></span></figcaption><a id=\"a1\" target=\"_blank\"><img id=\"im1\" alt=\"左侧网格视图\"></a></figure>\n<figure><figcaption><b id=\"l2\"></b><span class=\"stats\" id=\"s2\"></span></figcaption><a id=\"a2\" target=\"_blank\"><img id=\"im2\" alt=\"右侧网格视图\"></a></figure></article>\n<div id=\"blink\"><img id=\"under\" alt=\"右侧网格\"><img id=\"over\" alt=\"左侧网格\"></div>\n<div id=\"play\"><label>调节分界线 <input id=\"cut\" type=\"range\" min=\"0\" max=\"100\" value=\"50\"></label></div>\n<aside id=\"comment\"></aside><div id=\"caption\"></div><footer>CD 与 F1@1 mm 是该景整个网格的数值。提面比较只用 24、37、40、106 四个开发景。T 可单独展示，正文数表沿用原始 A。四景 PLY 坐标单位为米，保留三张源视角的独立表面。<br><a href=\"data/171/scores.csv\">171 完整计分</a> · <a href=\"data/172/scores.csv\">172 完整计分</a> · <a href=\"SHA256SUMS.txt\">文件校验</a></footer></main>\n<script>\nconst results=__NUM__,all=__IDS__,dev=[24,37,40,106],names={K5:'原 K5',MeanPile:'相机均值',Pile:'完整 Pile',A:'A 直接三角化',B0:'B0 标准 TSDF',B:'B 等权投影 TSDF',D:'D 一致性加权',H:'H 命中总量',E:'E 首命中分布',C:'C 四面体适配',T:'T 最小清理',L:'L 简单平均',F:'F 条件中心',P:'P 条件中心与平均'}\nconst $=x=>document.getElementById(x),value=x=>$(x).value\nfunction choices(id,items,sel){$(id).replaceChildren(...items.map(v=>new Option(names[v]||('DTU '+v),String(v))));$(id).value=String(items.includes(sel)?sel:items[0])}\nfunction reset(){const m=value('mode'),o=m==='original',items=o?['K5','MeanPile','Pile']:m==='error'?['A','B0','B','D','H','E','C']:['A','T','B0','B','D','H','E','C','L','F','P']\nchoices('scene',o?all:dev,Number(value('scene')));choices('left',items,items[0]);choices('right',items,o?'Pile':m==='error'?'E':'T');render()}\nfunction render(){const m=value('mode'),n=value('scene'),v=value('camera'),l=value('left'),r=value('right');[l,r].forEach((t,i)=>{const idx=i+1,key=n+t,[cd,f,count]=results[key],path=m+'/'+n+'/'+v+'/'+t+'.png';$('l'+idx).textContent=names[t];$('s'+idx).textContent=cd.toFixed(4)+' mm　F1 '+f.toFixed(2)+'%　'+(count/1e6).toFixed(2)+' M 面';$('a'+idx).href=path;$('im'+idx).src=path;$(i?'under':'over').src=path})\n$('mesh').innerHTML=dev.includes(Number(n))?['A','T'].map(t=>'<a class=\"btn\" href=\"mesh/DTU'+n.padStart(3,'0')+'_Pile_'+t+'_m.ply\" download>'+t+' · PLY</a>').join(' '):''\n$('comment').textContent=m==='original'?'十五景均值按场景等权。完整 Pile 相对原 K5 改善 14 景，110 是退步景。相机均值的平均 CD 略低于完整 Pile。':m==='error'?'前景有效参考深度范围内，绿色为 1 mm 以内，蓝色为 1 至 5 mm，橙色超过 5 mm，紫色为漏射。浅灰区域不计入误差。':m==='normal'?'法线以相机坐标显示，逐面计算并朝向相机。孔洞和背景保持浅灰。':'A 对应正式网格。T 仅去掉不超过两个三角形的孤立分量。其余方案均未达到展示判据。C 的覆盖高于 A，但表面距离显著增大。'\n$('caption').textContent='DTU '+n+' · 机位 '+v+' · 左图 '+names[l]+' / 右图 '+names[r]+' · 右减左 CD '+(results[n+r][0]-results[n+l][0]).toFixed(5)+' mm'}\n$('mode').onchange=reset;['scene','left','right','camera'].forEach(k=>$(k).onchange=render)\n$('swap').onclick=()=>{let a=value('left');$('left').value=value('right');$('right').value=a;render()}\nfunction step(d){let el=$('scene');el.selectedIndex=(el.selectedIndex+d+el.length)%el.length;render()}\n$('prev').onclick=()=>step(-1);$('next').onclick=()=>step(1)\nlet split=false;$('switch').onclick=()=>{split=!split;$('switch').textContent=split?'并排比较':'滑动比较';$('blink').style.display=$('play').style.display=split?'block':'none';$('grid').style.display=split?'none':''}\n$('cut').oninput=()=>{$('over').style.clipPath='inset(0 '+(100-Number(value('cut')))+'% 0 0)'};$('cut').oninput();reset()\n</script></html>"

def main():
    collect()
    a=J/'logs/172duA.log'
    assert a.with_suffix('.rc').read_text().strip()=='0'
    total=sum(x[0].stat().st_size for x in listed.values())
    assert int(a.read_text().split()[0])+total+950000000<1024000000000
    print('PACKAGE172_START',len(listed),total,flush=True)
    body=HTML.replace('__NUM__',json.dumps(numbers)).replace('__IDS__',json.dumps(ids))
    aux={'index.html':body.encode('utf-8'),'verified-source.json':json.dumps(dict(program=P,seals=proofs),sort_keys=True,indent=2).encode()}
    chk={k:h for k,(_,h) in listed.items()}
    chk.update({k:hashlib.sha256(v).hexdigest() for k,v in aux.items()})
    txt=''.join(f'{h}  {k}\n' for k,h in sorted(chk.items()))
    aux['SHA256SUMS.txt']=txt.encode()
    if not OUT.exists():
        with R.produce(OUT,'w+b') as handle:
            with zipfile.ZipFile(handle,'w',allowZip64=True,compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
                for k,v in aux.items():z.writestr(k,v)
                for k,(f,h) in sorted(listed.items()):
                    R.match(f,h)
                    z.write(f,k,compress_type=zipfile.ZIP_STORED if k.endswith('.png') else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(OUT,'r') as z:
        assert set(z.namelist())==set(chk)|{'SHA256SUMS.txt'} and len(z.namelist())==len(chk)+1
        assert z.read('SHA256SUMS.txt')==txt.encode()
        for k,h in chk.items():assert hashlib.sha256(z.read(k)).hexdigest()==h
    print('PACKAGE172_DONE',str(OUT.relative_to(J)),len(chk)+1,OUT.stat().st_size,sha(OUT),flush=True)
    with R.produce(OUT.with_suffix('.sha256'),'w') as f:f.write(sha(OUT)+'  '+OUT.name+'\n')
if __name__=='__main__':main()

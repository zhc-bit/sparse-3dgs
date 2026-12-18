"""R43D reader. Require sealed books for all methods. Average images first.
The tables are pure derived data. A new bundle cannot replace an old one.
"""
import math,argparse,csv,re,sys
from collections import defaultdict
from pathlib import Path
from . import r43_record as rec,r43_submit as sub,r43_decide as stats
DEV=rec.DEV
SIDES=(1,2,9,10,11,12,14,15,23,24,26,27,29,30,31,32,33,34,35,41,42,43,45,46,47)
def read_csv(p):
    with rec.checked(p).open(encoding='utf8',newline='') as f:return list(csv.DictReader(f))
def geometry(n,key,info,tag,a):
    if info['mode']=='full':
        d=rec.base()/f'results/score43-{tag}/scan{n}/{key}'
        h=rec.read(d/'done43.json')
        assert h['request']['mesh']==info['mesh_sha']
        rec.match(d/'scratch-pack.json',h['receipt'])
        doc=rec.read(d/'region.json',h['region'])
        expected=info['mesh_sha']
    else:
        d=rec.base(42)/f'results/score42/scan{n}/{a}'
        doc=rec.read(d/'region.json')
        expected=rec.parent(n,a)[1]['mesh']['sha']
    assert doc['request']['mesh']==expected and doc['request']['seed']==23
    for fn,h in doc['files'].items():rec.match(d/fn,h)
    m={r['zone']:r for r in doc['rows']};z=m['all']
    out=dict(cd=z['cd'],uncapped=z['mean'],F1=z['F1'],F5=z['F5'],
        cd_common=m['common']['cd'],cd_fov=m['fov']['cd'],
        d2s=z['d_sum20']/z['d_kept'],s2d=z['s_sum20']/z['s_kept'],
        d_count=z['d_n'],s_count=z['s_n'],kg_d=z['d_kept'],kg_s=z['s_kept'],
        mesh_hash=expected,region_hash=rec.sha(d/'region.json'))
    assert abs(out['cd']-.5*(out['d2s']+out['s2d']))<1.e-9
    return out

def timepath(n,tag,key,lock,static):
    d=rec.path('43Dpath-'+tag,n,key)
    q=rec.verify(d)
    assert q['request']['book']==lock and q['request']['scan']==n and q['request']['arm']==key
    stats0=q['summary'];assert stats0['total_pairs']==30
    if static and key!='Parent':
        h=rec.read(rec.path('43Dpath-'+tag,n,'Parent')/'verified.json')
        assert h['geometry']==q['geometry']
    result=dict(flicker=stats0['mean'],path_share=stats0['fraction'],path_count=stats0['stable'],
        path_mids=stats0['middle'],path_empty=stats0['empty'],path_hash=rec.sha(d/'verified.json'),
        path_above2=stats0['above2'],path_above8=stats0['above8'])
    for j,z in enumerate(q['segments']):
        for k in ('stable','mean','middle','empty'):result['seg'+str(j)+'_'+k]=z[k]
    return result

def exposure(n,key,tag,book,info):
    d=rec.path('43D-'+tag,n,key)
    v=rec.verify(d);a=book['request']['arm'];q=v['request']
    assert (q['base'],q['tag'],q['arm'],q['scan'])==(a,tag,key,n) and q['lock']==book['stamp']
    assert q['candidate']==info['receipt']
    assert q['parent']==rec.parent(n,a)[1]['field']['sha']
    per_view={};paths={}
    for file,h in v['files'].items():
        if file.endswith('/verified.json'):
            z=rec.read(d/file,h);j=z['view']
            assert j in SIDES and j not in per_view and z['request']==q
            assert len(z['metrics'])==3
            paths[j]=dict(scan=n,arm=key,tag=tag,camera=j,record=h,display=z['display'],**z['sha'])
            per_view[j]={r['part']:r for r in z['metrics']}
    assert len(paths)==25
    r={r['part']:r for r in v['summary']};assert set(r)=={'fg','whole','common'}
    for part,z in r.items():
        for c in ('mse','psnr','ssim','L5','L200','H20','miss_rate','repaired','introduced'):
            m=stats.mean(per_view[j][part][c] for j in SIDES)
            assert math.isclose(z[c],m,abs_tol=1.e-11)
    out=dict(r['fg']);out.pop('part')
    out.update(whole=r['whole']['psnr'],whole_ssim=r['whole']['ssim'],common=r['common']['psnr'],
        common_ssim=r['common']['ssim'],common_L200=r['common']['L200'],common_H20=r['common']['H20'],
        whole_over=r['whole']['over'],whole_introduced=r['whole']['introduced'],whole_sat=r['whole']['sat'],
        whole_dark=r['whole']['dark'],tag=tag,static=int(info['mode']!='full'),
        parent=q['parent'],score_hash=rec.sha(d/'verified.json'),submission=info['receipt'],
        raw_sha=info['sha'],mview=v['count'],inference_peak=v['peak'],camera_n=len(paths))
    return out,r,per_view,paths

def bin_summary(n,k,tag,views):
    # Absolute amounts retained even where the proxy mask has no support.
    p=rec.path('43D-'+tag,n,k)/'bins.csv'
    data=read_csv(p)
    by=defaultdict(list);check=defaultdict(lambda:[0,0.,0.,0.])
    for z in data:
        cam=int(z['camera']);a=z['family'];label=z['label']
        assert int(z['scan'])==n and z['arm']==k
        by[a,label].append(z)
        t=check[cam,a];t[0]+=int(z['pixels'])
        for i,field in enumerate(('sse','parent','delta'),1):t[i]+=float(z[field])
    for (j,s),(pixels,error,parent,delta) in check.items():
        fg=views[j]['fg']
        assert pixels==fg['pixels']
        assert abs(error/pixels-fg['mse'])<1.e-9 and abs((error-parent-delta)/pixels)<1.e-8
    rows=[]
    for (name,label),z in sorted(by.items()):
        assert len(z)==25 and set(int(r['camera']) for r in z)==set(SIDES)
        def average(num,den='pixels'):
            x=[float(r[num])/float(r[den]) for r in z if float(r[den])>0]
            return stats.mean(x) if x else None
        def per_fg(num):
            return stats.mean(float(r[num])/views[int(r['camera'])]['fg']['pixels'] for r in z)
        q=dict(scan=n,arm=k,tag=tag,family=name,label=label,supported=sum(int(x['pixels'])>0 for x in z),
            area=per_fg('pixels'),sse_weight=per_fg('sse'),old_weight=per_fg('parent'),delta_weight=per_fg('delta'),
            mse=average('sse'),parent_mse=average('parent'),color_bias=average('delta'),
            sat_rate=average('sat'),hurt_rate=average('hurt'),repair_rate=average('repair'))
        for field in ('pixels','parent','sse','delta','sat','over','hurt','repair'):
            q[field]=math.fsum(float(r[field]) for r in z)
        rows.append(q)
    return rows

def candidate_data(n,info,book):
    p=sub.resolve(info['proof']);q=rec.read(p,info['receipt'])
    f=rec.match(sub.resolve(info['file']),info['sha'])
    source=info.get('full');m=info['mode']
    row=dict(model=m,budget=info.get('budget'),step=info.get('step'),selected=info.get('selected'),
            degree=info['degree'],source=source,std=info.get('std'),fit=info.get('fit'),prep=info.get('prep'),
            peak=info.get('peak'),operator=q.get('operator'),params=info.get('parameters'),
            effective=info.get('effective'),bytes=f.stat().st_size if m!='parent' else 0)
    if m=='split':
        ix,=[r for r in q['history'] if r['step']==info['step']]
        for c in ('frac_clip','shift','obj','reg','deployed','recovery_error'):row[c]=ix[c]
        row.update(run_seconds=q['total'],probes=info['probe'],reserve=q.get('torch_reserved'))
        row.update({'detail_'+k:t for k,t in q['diagnostics'].items()})
    if m=='parent':
        row['peak']=q['peak']
        row.update({k:x for k,x in q['row'].items() if k in ('frac_clip','shift','obj','reg','deployed')})
    if m=='cross':
        assert q['passed'] and q['output']==info['out']
        row.update(eligible=q['active']/q['total'],transfer_seconds=q['seconds'],**q['checks'])
        row['bytes']+=rec.match(sub.resolve(info['recipe']),info['recipe_sha']).stat().st_size
    if m=='full':
        head=q['request'];row['peak']=q.get('peak',row['peak'])
        if 'position_proof' in head:
            bank=book['request']['bank'];N=head['position']
            pre=rec.path('43C-motion-'+bank,n,'Pos'+str(N))
            t=rec.read(pre/'verified.json',head['position_proof'])
            row.update(fit=t['position_seconds']+t['remeasure_seconds']+q['optical_seconds'],
                position=N,position_seconds=t['position_seconds'],optical_steps=head['optical'],
                remeasure_seconds=t['remeasure_seconds'],optical_seconds=q['optical_seconds'],
                mesh_seconds=q['mesh_seconds'],chosen_op=q['rate']['chosen_op'],params=1016064*12,
                selected=q['rate']['chosen'],**q['checks'])
        else:row.update(fit=info.get('elapsed'),params=info.get('parameters',1016064*12))
    return row

def aggregate(books):
    parent,=[b for b in books if b['request']['action']=='seal' and 'Parent' in b['scenes'][str(DEV[0])]['candidates']]
    others=[b for b in books if b is not parent]
    assert others
    bundle=dict(scene=[],bins=[],frames=[],part=[],alias=[],ledger=[])
    for n in DEV:
        choices={};ref=None;shifts=None
        for b in [parent,*others]:
            tag=b['request']['tag'];a=b['request']['arm']
            pc=parent['scenes'][str(n)]['base']
            assert pc==b['scenes'][str(n)]['base'] and parent['request']['arm']==a
            arms=b['scenes'][str(n)]['candidates']
            for key,item in arms.items():
                assert key not in choices
                row,summary,views,paths=exposure(n,key,tag,b,item)
                assert all(item['scan']==n and views[j]['fg']['arm']==key for j in SIDES)
                if b is parent:
                    assert key=='Parent';ref=paths
                    for j in SIDES:
                        assert all(x['H20']==x['H5']==x['introduced']==x['repaired']==0 for x in views[j].values())
                if row['static']:
                    assert all(paths[j][f]==ref[j][f] for j in SIDES for f in ('id','alpha','z'))
                aux=others[0] if b is parent else b
                path=timepath(n,aux['request']['tag'],key,aux['stamp'],row['static'])
                geom=geometry(n,key,item,tag,a)
                costs=candidate_data(n,item,b)
                row.update(**path,**geom,**costs)
                row['gap']=row['source']-row['psnr'] if row.get('source') is not None else None
                row['n_valid']=sum(v['fg']['n'] for v in views.values())
                row['H20_pooled']=math.fsum(v['fg']['H20']*v['fg']['n'] for v in views.values())/row['n_valid']
                row['total_pixels']=sum(v['fg']['pixels'] for v in views.values())
                choices[key]=row;bundle['scene'].append(row)
                bundle['bins']+=bin_summary(n,key,tag,views)
                bundle['frames']+=list(paths.values())
                bundle['part']+=[dict(x,tag=tag) for x in summary.values()]
                bundle['ledger'].append(dict(scan=n,key=key,tag=tag,book=b['stamp'],
                    receipt=item['receipt'],field=item['sha'],score=row['score_hash'],
                    path=row['path_hash'],mesh=row['mesh_hash'],region=row['region_hash']))
            for name,key in b['scenes'][str(n)]['alias'].items():
                assert key in choices and name not in choices
                row=choices[key].copy()
                target='Legacy-'+name.split('-')[-1]
                c=choices[target]
                row.update(arm=name,alias=key,budget=c['budget'],fit=c['fit'],prep=c['prep'])
                choices[name]=row;bundle['scene'].append(row)
                bundle['alias'].append(dict(scan=n,tag=tag,arm=name,key=key,budget=row['budget'],read_step=row['step']))
            if b is not parent and b is not others[0]:
                z=timepath(n,tag,'Parent',b['stamp'],True)
                p0=choices['Parent']
                assert z['path_count']==p0['path_count']
                assert z['flicker']==p0['flicker']
        for k,y in choices.items():
            if y['model']=='cross':
                donor=k.split('to')[0]+'-'+k.split('-')[-1]
                assert donor in choices and choices[donor]['raw_sha']==y['raw_sha']
                # Source and budget belong to the donor. Do not assume bitwise
                # identical source PSNR. Direct source discrepancy is archived.
                y.update(donor=donor,donor_full=choices[donor]['source'],donor_std=choices[donor]['std'])
    # An early snapshot exists only in scenes where the reference control
    # actually used it. Preserve these rows separately instead of fabricating
    # all-four entries. The historical selection aliases DO cover all four.
    bundle['early']=[r for r in bundle['scene'] if '-early-' in r['arm']]
    bundle['scene']=[r for r in bundle['scene'] if '-early-' not in r['arm']]
    return bundle

def reduced(bins):
    by=defaultdict(list)
    for z in bins:
        if '-early-' in z['arm']:continue
        by[z['arm'],z['family'],z['label']].append(z)
    result=[]
    for (k,f,l),group in sorted(by.items()):
        z=sorted(group,key=lambda r:r['scan']);assert tuple(x['scan'] for x in z)==DEV
        report=dict(arm=k,family=f,label=l,covered=sum(y['supported']>0 for y in z))
        for c in ('area','sse_weight','old_weight','mse','parent_mse','sat_rate','hurt_rate','repair_rate'):
            report[c]=stats.optional(y[c] for y in z)
        report.update(stats.distribution([y['delta_weight'] for y in z]))
        result.append(report)
    return result

def run(tag,names):
    assert re.fullmatch('[A-Za-z0-9_-]+',tag) and len(set(names))==len(names)
    d=rec.base()/'reports'/tag
    books=[sub.book_read(x) for x in names]
    req=dict(tag=tag,inputs={k:b['stamp'] for k,b in zip(names,books)},**rec.metadata(__file__,
        stats.__file__,sub.__file__))
    if (d/'verified.json').exists():rec.verify(d,req);print('REUSE43',tag);return
    rec.put(d/'request.json',req)
    bundle=aggregate(books)
    bundle['reduced']=reduced(bundle['bins'])
    out=stats.analyze(bundle['scene']);control=out.pop('selection');bundle.update(out)
    rec.put(d/'choice.json',control)
    files=[d/'request.json',d/'choice.json']
    for filename,data in bundle.items():
        if not data:continue
        f=d/(filename+'.csv');rec.table(f,data);files.append(f)
    rec.seal(d,req,files,rows={k:len(v) for k,v in bundle.items()})
    rec.verify(d,req)
    for k in ('appearance','positions'):
        if k in control:
            v=control[k]
            print('PICK43',k,v['promote'],v['fixed']['arm'],v['fixed']['delta'],v['cv']['delta'],flush=True)
    if 'high' in control:print('HIGH43',control['high']['fixed'],control.get('proposed'),flush=True)
    print('TABLE43',tag,len(bundle['scene']),len(bundle['paired']),len(bundle['frames']),rec.sha(d/'verified.json'),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--books',nargs='+',required=True)
    q=p.parse_args();run(q.tag,q.books)

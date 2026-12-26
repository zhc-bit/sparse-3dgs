"""Read-only census of legacy derived arrays. No input data, model loading,
extraction, or in-place edits. CRC estimates are scheduling hints only.
"""
import sys,os,re,collections,stat,zipfile,json
from pathlib import Path
V=Path('/UNICOMFS/sysu_xdliang_5/VRLab');J=Path(os.environ['J'])
assert __debug__ and J.resolve()==J and V in J.parents and J.name=='job-26122025'
def ok(f):
    p=f.relative_to(V);t=p.parts
    if not re.fullmatch('sparse-round([1-9]|[123][0-9]|4[0-7])',t[0]) or len(t)<4 or not re.fullmatch('job-[0-9]+',t[1]):return
    if any(a.startswith('.') or not re.fullmatch('[-_+.a-zA-Z0-9]+',a) for a in t):return
    if any(a.lower() in ('real','data','raw','gt','sources','source','truth','official','env','external','calibration','input','inputs','datasets','nvs','mip5','references','reference','weights','models','model','assets','downloads','eval-dtu','checkpoints','image','images','archives','archive','handoff','delivery_area','independent','backups','mistakes','src','scripts','cache') for a in t):return
    if f.name.lower().startswith(('calib','camera','scan_gt','input','points3d','evidence','original','gt','prior','source','anchor','raft','depth_map','pose','truth')):return
    n=t[0][12:]
    if f.suffix=='.zip' and (n!='44' or t[2]!='reports' or not t[3].startswith('cold')):return
    if f.suffix not in ('.npz','.zip','.npy','.ply'):return
    return n+'/'+(t[3] if t[2]=='results' else t[2])
def run():
    d=collections.defaultdict(lambda:collections.Counter());seen=set();count=0
    logs=J/'reports'
    for row in (logs/'inv54raw.txt').read_text().splitlines():
        x=row.split(' ',3)
        if len(x)!=4:continue
        s,links,inode,rel=x
        if links!='1' or not rel.startswith('sparse-round') or int(s)>720000000:continue
        f=V/rel;key=ok(f)
        if key is None or not f.exists():continue
        st=f.lstat()
        if st.st_ino!=int(inode) or st.st_size!=int(s) or f.resolve()!=f or not stat.S_ISREG(st.st_mode) or st.st_uid!=os.getuid() or st.st_nlink!=1:continue
        g=d[(key,f.suffix)];g['files']+=1;g['bytes']+=st.st_size
        if f.suffix in ('.npz','.zip'):
            try:
                with zipfile.ZipFile(f) as z:
                    members=z.infolist()
                    for a in members:
                        if a.compress_size<16384:continue
                        mark=(a.CRC,a.file_size,a.compress_size,a.compress_type)
                        if mark in seen:g['reuse']+=a.compress_size
                        elif a.compress_type==0:g['raw']+=a.compress_size
                        else:g['zipped']+=a.compress_size
                        seen.add(mark)
            except (zipfile.BadZipFile,OSError):g['fail']+=1
        count+=1
        if count%2000==0:print('READ',count,flush=True)
    names=['files','bytes','raw','zipped','reuse','fail'];lines=['group,type,'+','.join(names)]
    for key,g in sorted(d.items(),key=lambda a:a[1]['bytes'],reverse=True):
        lines.append(','.join([*key]+[str(g[k]) for k in names]))
    p=logs/'derived56.csv';assert p.resolve()==p
    with p.open('x') as f:f.write('\n'.join(lines)+'\n')
    print('CHECKED',count,len(lines)-1,dict(sum(d.values(),collections.Counter())),flush=True)
if __name__=='__main__':run()

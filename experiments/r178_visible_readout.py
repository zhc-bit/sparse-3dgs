"""R178. One frozen readout with the original frustum and conservative visibility partitions.

Run with the same CLI and READOUT178_SHA as r178_readout.py. Additionally pin
this file in VISIBLE178_SHA. All three source-depth files live directly in V.
"""
from contextlib import ExitStack, contextmanager
import hashlib
import importlib.util
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

HERE=Path(__file__).absolute()
BASE='49d21f52ce31123b03b2776fda639cc021a5beebfde5d3ed377a2d1f755f0074'
CLASSIFIER='4774b171937c62b1427e95fc1f6ac9965f53b46a7185693c7299ab8d4487d327'


def need(ok,msg):
    if not ok:
        raise ValueError(str(msg))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def modules():
    j=Path(os.environ['J'])
    v=Path(os.environ['V'])
    base=HERE.parent/'r178_readout.py'
    need(__debug__ and j.is_absolute() and j.parent==v and v.name=='VRLab' and
         v.resolve(strict=True)==v and j.resolve(strict=True)==j and j in HERE.parents and
         HERE.resolve()==HERE and base.resolve()==base and sha(HERE)==os.environ['VISIBLE178_SHA'] and
         sha(base)==BASE==os.environ['READOUT178_SHA'],'visible readout deployment')
    spec=importlib.util.spec_from_file_location('r178_pinned_readout',base)
    R=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    V=R.load_module(j,HERE.parent/'r178_visibility.py',CLASSIFIER,'r178_visibility')
    return R,V


def check_record(V,row):
    groups=row['groups']
    need(set(groups)==set(V.FRUSTUM+V.VISIBLE),'partition keys')
    total=sum(groups[k]['n'] for k in V.FRUSTUM)
    need(total==sum(groups[k]['n'] for k in V.VISIBLE),'partition denominator')
    stats=row['visibility_by_source']
    need(set(stats)==set(map(str,V.SOURCES)) and all(
        set(s)==set(V.COUNT) and min(s.values())>=0 and sum(s.values())==total
        for s in stats.values()),'camera support conservation')
    for item in row['scores'].values():
        need(item['whole']['n']==total and set(item)==set(groups)|{'whole','fg'} and
             all(item[k]['n']==groups[k]['n'] for k in groups),'metric denominator')


@contextmanager
def adapter(R,V):
    """Extend the pinned driver during this invocation only. Never call a second renderer."""
    original_held,original_frame=R.held,R.frame
    original_publish,original_read=R.publish,R.read
    bound=None
    stamp=dict(wrapper=sha(HERE),source_classifier=CLASSIFIER,base=BASE)

    def held(j,H,n,camera):
        nonlocal bound
        need(bound is None,'one frozen pair per process')
        bank,data=original_held(j,H,n,camera)
        bound=V.Evaluation(H,bank,n)
        data['visibility']=dict(code=stamp,**bound.identity())
        return bank,data

    def regions(view,cams):
        need(bound is not None and bound.audit is None,'score only after input verification')
        return bound.regions(view,cams)

    def frame(M,metric,bank,n,v,K,E,cams,current,reference):
        need(bound is not None and bound.n==n,'wrong scene')
        item=original_frame(M,metric,bank,n,v,K,E,cams,current,reference)
        need(bound.audit is not None,'missing visibility pass')
        item['visibility_by_source']=bound.audit
        bound.audit=None
        check_record(V,item)
        return item

    def read(path,pin=None):
        q=original_read(path,pin)
        if re.fullmatch(r'cam-\d\d\.json',path.name) and 'readout178' in path.parts:
            check_record(V,q['record'])
        if path.name=='manifest.json' and 'readout178' in path.parts:
            need(q['visibility']==V.protocol() and q['identity']['data']['visibility']['code']==stamp,
                 'visibility manifest drift')
        return q

    def publish(path,data):
        if path.name=='manifest.json':
            need(bound is not None and data['visibility'] is None and
                 data['identity']['data']['visibility']==dict(code=stamp,**bound.identity()),
                 'driver or visibility identity changed')
            # The same object is signed by the existing driver for every subsequent checkpoint.
            data['visibility']=V.protocol()
        if path.name=='complete.json':
            bound.check()
            need(sha(HERE)==stamp['wrapper'] and sha(R.HERE)==BASE and sha(V.HERE)==CLASSIFIER,
                 'code changed before sealing')
        return original_publish(path,data)

    with ExitStack() as stack:
        for name,fn in dict(held=held,regions=regions,frame=frame,read=read,publish=publish).items():
            stack.enter_context(patch.object(R,name,fn))
        yield
        if bound is not None:
            bound.check()


if __name__=='__main__':
    core,visibility=modules()
    with adapter(core,visibility):
        core.main()

"""Roundoff-aware readback of R175 metric records. No change to rendered or stored values.
Run and verify with the same CLI as r175_views and the original deployment environment.
"""
import hashlib
import math
import os
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).absolute()
PIN = '11082bc0408592a001d82401a626682a8cdb7f6213843f4a96375877f6161990'

def need(test, name):
    if not test:
        raise ValueError(name)

def validator(original):
    def validate(n,v,r,bank,H):
        corrected=[]
        provenance=[]
        for row in r['rows']:
            value=row['L200']
            if value>200:
                size=row['n']
                need(type(size) is int and 0<size<=1920000 and
                     value==math.nextafter(200.,math.inf)==(200.*size)*(1./size) and
                     row['within5']==row['within1']==0 and
                     abs(row['L20']-20.)<=math.ulp(20.) and abs(row['L5']-5.)<=math.ulp(5.),
                     'not a one-ulp saturated reciprocal reduction')
                provenance.append((row['part'],size,value.hex(),(200.*size/size).hex()))
                # Only evaluate the strict bound on a temporary exact quotient.
                # The original row and the aggregate retain the GPU value.
                row=dict(row,L200=200.*size/size)
            corrected.append(row)
        original(n,v,dict(r,rows=corrected),bank,H)
        if provenance:
            print('ROUNDING175',n,v,provenance,flush=True)
    return validate

def main():
    j=Path(os.environ['J'])
    path=Path(os.environ['V175'])/'r175_views.py'
    need(__debug__ and Path('/XYAIFS00/HOME') in j.parents and j.parent.name=='VRLab'
         and j.resolve()==j and all(j in x.parents and x.resolve()==x for x in (path,HERE)),
         'deployment scope')
    raw=path.read_bytes()
    need(hashlib.sha256(raw).hexdigest()==PIN==os.environ['VIEWS175_SHA'],'views pin')
    seal=hashlib.sha256(HERE.read_bytes()).hexdigest()
    need(seal==os.environ['ULP175_SHA'],'roundoff pin')
    print('VALIDATION175',PIN,seal,flush=True)
    m=ModuleType('views175')
    m.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(m))
    with patch.object(m,'validate',validator(m.validate)):
        m.main()

if __name__=='__main__':
    main()

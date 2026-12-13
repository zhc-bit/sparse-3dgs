"""Evaluate independently reloaded three-photo scenes with committed extra layers.
The inherited scale.csv concerns the original charts only, never the extra surfaces.
"""
from .r32_deploy import loadadd32
from .r32_sources import *
from . import r32_audit as audit
from unittest.mock import patch
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=int,nargs='+',choices=SPLIT,required=True)
    p.add_argument('--src',required=True);p.add_argument('--out',required=True);p.add_argument('--arms',nargs='+')
    a=p.parse_args();ns=DEV if set(a.scan)<=set(DEV) else TRANSFER;assert set(a.scan)<=set(ns)
    lock=freeze(a.src,ns)
    with patch.object(audit,'payload',loadadd32):
        for n in a.scan:audit.run_eval(n,a.out,a.src,lock,a.arms,'raw',False)

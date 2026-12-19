"""Validate the unchanged legacy task book with its original metadata producer before installing F2 output provenance."""
from unittest.mock import patch
from . import r44_fprotected as F,r44_holdarea as A
from .r44_fprotected import argparse,rec
def run(a):
    assert a.stage=='area'
    p=A.P
    control=p.controls()
    for n in a.scan:
        r,h,_=p.W.source(n,'tasks1',control)
        assert r['hash']==control['book'][str(n)]['digest']
        assert len(h['centres'])==24
    old=F.configure
    def scoped(stack,src):
        old(stack,src);meta=F.R.meta
        stack.enter_context(patch.object(F.R,'meta',lambda *k:meta(__file__,*k)))
    with patch.object(p,'controls',lambda:control),patch.object(F,'configure',scoped):
        F.main(a)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=('area',));p.add_argument('--depth',required=True)
    p.add_argument('--scan',nargs='+',type=int,choices=rec.DEV,required=True)
    p.add_argument('--lock',required=True);p.add_argument('--previous',nargs='+',required=True)
    run(p.parse_args())

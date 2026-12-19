"""Independent deterministic tests for score-only ray bookkeeping."""
import unittest,numpy as np
from . import r44_effects as E

class TestEvents(unittest.TestCase):
    def test_categories(self):
        old=np.array([0,1,1,0,.97,1,0,1,1,1,1,1],dtype='f4')
        cur=np.array([1,0,1,1.03,1,1.01,0,.9,.98,1.,1.,1.],dtype='f4')
        uid=np.array([0,2,9,10]);layer=np.array([0,0,1,2])
        now=np.array([3,-1,1,2,0,0,-1,2,3,1,0,2]);prior=np.array([-1,0,2,-1,2,0,-1,0,0,0,0,0])
        rows=E.transitions(np.repeat(np.arange(6),2),np.full(12,1000.),old,cur,prior,now,uid,layer)
        self.assertEqual(rows[0]['repair5_added'],1)
        self.assertEqual(rows[0]['lost_good'],1)
        self.assertEqual(rows[1]['changed'],1)
        self.assertEqual(rows[1]['gain_bad'],1)
        self.assertEqual(rows[2]['exposed_good'],1)
        self.assertEqual(rows[3]['spoiled_by_added'],1)
        self.assertEqual(rows[3]['early20'],1)
        self.assertEqual(rows[5]['zchanged'],0)
        self.assertEqual(rows[5]['changed'],1)
        self.assertEqual(E.reduce(rows)['net5'],-2/12)
    def test_edges(self):
        y=np.array([995,1005,980,1020,1021,979,995.001])
        z=np.ones_like(y);i=np.arange(len(z))
        q=E.transitions(np.zeros_like(i),y,z,z,i,i,i,np.zeros_like(i))
        self.assertEqual(q[0]['correct5'],3)
        self.assertEqual(q[0]['early20'],1)
        self.assertEqual(q[0]['late20'],1)
        self.assertEqual(E.reduce(q)['changed_fraction200'],0.)
        self.assertIsNone(E.reduce(q[1:])['net5'])
        with self.assertRaises(AssertionError):
            E.transitions(np.zeros_like(i),y,z,z,i,i-1,i,np.zeros_like(i))
    def test_random(self):
        rng=np.random.default_rng(44)
        for rep in range(80):
            n=1100
            o=rng.integers(-1,6,n);w=rng.integers(-1,7,n)
            a=rng.integers(0,6,n);y=rng.integers(965,1035,n)
            p,q=[np.where(j<0,0,rng.uniform(.98,1.02,n)).astype('f4') for j in (o,w)]
            out=E.transitions(a,y,p,q,o,w,np.arange(7),np.arange(7)>=6)
            for k,r in enumerate(out):
                u=a==k
                err=np.where(w[u]<0,200,abs(q[u].astype(float)*1000-y[u]))
                baseline=np.where(o[u]<0,200,abs(p[u].astype(float)*1000-y[u]))
                self.assertAlmostEqual(r['L200'],err.sum())
                self.assertEqual(r['H20'],np.count_nonzero((err>20)&(baseline<=20)))
                self.assertEqual(r['repair5_added'],np.count_nonzero((err<=5)&(baseline>5)&(w[u]>=6)))
if __name__=='__main__':unittest.main()

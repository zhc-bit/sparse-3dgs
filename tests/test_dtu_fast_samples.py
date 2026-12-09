import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments import dtu_fast_samples as s


class DTUExactSampleTest(unittest.TestCase):
    def test_coordinates_and_order_agree_with_simple_face_loop(self):
        rng=np.random.default_rng(5);vertices=rng.normal(size=(33,3));faces=rng.integers(0,len(vertices),(48,3))
        expected=[vertices]
        for p,q,r in vertices[faces]:
            a=q-p;b=r-p;area=np.linalg.norm(np.cross(a,b))
            if area==0:continue
            la=np.linalg.norm(a);lb=np.linalg.norm(b);h=.2*np.sqrt(la*lb/area)
            nx=np.floor(la/h);ny=np.floor(lb/h);grid=np.mgrid[:nx+1,:ny+1]
            grid+=.5;grid[0]/=max(nx,1e-7);grid[1]/=max(ny,1e-7)
            k=grid.transpose(1,2,0);k=k[k.sum(-1)<1]
            expected.append(a*k[:,:1]+b*k[:,1:]+p)
        self.assertTrue(np.array_equal(s.sample(vertices,faces),np.concatenate(expected)))

    def test_greedy_matches_explicit_ordered_radius_rule(self):
        cc=shutil.which("c++") or shutil.which("g++")
        if not cc:self.skipTest("A local C++ compiler is required for the native check")
        rng=np.random.default_rng(23);a=rng.normal(size=(270,3))*.45
        a=np.vstack([a,[[0,0,0],[.2,0,0],[.40000000001,0,0]],a[:12]])
        rng.shuffle(a,axis=0)
        keep=np.ones(len(a),bool)
        for j,p in enumerate(a):
            if keep[j]:
                keep[((a-p)**2).sum(1)<=.2**2]=False
                keep[j]=True
        with TemporaryDirectory(dir=".") as d:
            if os.name=="nt":
                # The production ABI is Linux. Run exactly the same C++ kernel
                # in a small native harness on Windows without loading a DLL.
                src=Path(d)/"check.cc";exe=Path(d)/"check.exe";pts=Path(d)/"points.bin"
                a.tofile(pts)
                src.write_text(s.GREEDY+'''
#include <cstdio>
#include <cstdlib>
int main(int argc,char** argv){
    int n=std::atoi(argv[1]);std::vector<double> x(3*n);std::vector<unsigned char> k(n);
    FILE* f=std::fopen(argv[2],"rb");if(!f||std::fread(x.data(),sizeof(double),3*n,f)!=size_t(3*n))return 2;
    greedy(x.data(),n,.2,k.data());for(auto b:k)std::putchar(b?'1':'0');
}
''',encoding="ascii")
                subprocess.run([cc,"-std=c++11","-O3","-ffp-contract=off","-static",str(src),"-o",str(exe)],check=True)
                output=subprocess.check_output([str(exe.resolve()),str(len(a)),pts.name],cwd=d)
                out=np.array([b==ord("1") for b in output])
            else:
                out,_=s.thin(a,Path(d))
            np.testing.assert_array_equal(out,keep)


if __name__=="__main__":unittest.main()

"""Enable reversible storage for the additional 30 seen R2 shared-native intermediate checkpoints only.
Keep step 6000, point_cloud/iteration_7000 and all resulting products in their original locations.
"""
from . import r44_cold as C
import sys
from pathlib import Path
assert __debug__ and C.sha(Path(C.__file__))=='93a0eb37e3d1d8f46ff4204d17ef8a94c13b4cacf0c6511ee267f3df8b7c4d93'
C.EXTRA.clear()
C.EXTRA['shared2']=[(C.R2+'e2-surface-v2/e2',C.SEEN,'models/shared_native',range(1000,6000,1000),6000)]
def validate():
    items=list(C.pairs('shared2'))
    assert len(items)==30 and len(set(k for k,_ in items))==30
    for k,last in items:
        assert k.parent==last.parent and str(k.parent.name)=='shared_native'
        assert C.signature(C.safe(last))[2]>50000000
        assert C.signature(k.parent/'point_cloud/iteration_7000/point_cloud.ply')[2]>1000000
        assert k!=last and k.parent.parent.parent.name in {f'scan{i}' for i in C.SEEN}
        if k.is_file():assert C.signature(k)[2]>50000000
        else:assert all(p.is_file() for p in C.names(k))
if __name__=='__main__':
    validate()
    C.main()

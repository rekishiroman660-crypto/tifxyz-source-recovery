"""Offline safety checks for the PHercParis4 preset."""
import numpy as np
from restore import restore


def must_reject(a, b):
    try:
        restore(a,b)
    except ValueError:
        return
    raise AssertionError('wrong source accepted')


def tests():
    y,x = np.mgrid[:31,:39].astype('f')
    p = np.stack((20*x,20*y,100+x*0), -1)
    def border(q):
        return np.pad(q[::-1,::-1], ((1,1),(1,1),(0,0)), constant_values=-1)
    f = border(p)
    q = p.copy()
    q[:,10] = -1
    saved = q.copy()
    z,k = restore(q,f)
    assert k.sum()==29 and (z[k]==p[k]).all() and (saved==q).all()
    assert (z[~k]==q[~k]).all() and not restore(z,f)[1].any()
    must_reject(q,f[::-1])
    must_reject(q,f[1:])
    must_reject(q,f+1)
    for cols in ([10,11],[0],[1]):
        bad = p.copy()
        bad[:,cols] = -1
        assert not restore(bad,f)[1].any()
    for change in (-1000, 5, 1000):
        bad = p.copy()
        bad[:,10,2] += change
        assert not restore(q,border(bad))[1].any()
    isolated = p.copy()
    isolated[2,11] = -1
    assert not restore(isolated,f)[1].any()
    print('geometry, alignment, abstention and idempotence checks passed')


if __name__ == '__main__':
    tests()

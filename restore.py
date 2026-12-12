import numpy as np


def valid(p):
    return np.isfinite(p).all(-1) & (p[..., 2] > 0) & (p != -1).all(-1)


def length(x):
    return np.linalg.norm(x, axis=-1)


def restore(dst, flattened, step=20.0):
    """Copy verified source positions into narrow recurring interior gaps."""
    if dst.ndim != 3 or dst.shape[2] != 3 or min(dst.shape[:2]) < 7:
        raise ValueError('expected H x W x 3')
    if flattened.shape != (dst.shape[0]+2, dst.shape[1]+2, 3):
        raise ValueError('expected one border vertex on each side')
    if dst.dtype != np.float32 or flattened.dtype != dst.dtype or step != 20.0:
        raise ValueError('requires float32 grids and the 20 voxel preset')
    src = flattened[-2:0:-1, -2:0:-1]
    v, w = valid(dst), valid(src)
    if v.mean() < 0.5 or np.any(v & ~w):
        raise ValueError('insufficient shared support')
    if length(dst[v] - src[v]).max() > 0.01:
        raise ValueError('source alignment failed')
    gap = (dst == -1).all(-1) & w
    gap[:, [0, -1]] = False
    gap[:, 1:-1] &= v[:, :-2] & v[:, 2:]
    gap &= gap.sum(0) >= max(5, dst.shape[0] // 5)
    gap[[0, -1]] = False
    gap[:, [1, -2]] = False
    r, c = np.where(gap)
    ok = np.ones(r.size, bool)
    for dy in (-1, 0, 1):
        for dx in (-2, -1, 1, 2):
            ok &= v[r+dy, c+dx]
        ok &= w[r+dy, c]
    r, c = r[ok], c[ok]
    p = src[r, c]
    a, b = dst[r, c-1], dst[r, c+1]
    up, down = src[r-1, c], src[r+1, c]
    ok = length(p - (a+b)/2) <= 0.12 * step
    ok &= length(p - (up+down)/2) <= 0.12 * step
    ok &= length((p-a) - (a-dst[r, c-2])) <= 0.25 * step
    ok &= length((b-p) - (dst[r, c+2]-b)) <= 0.25 * step
    for n in (a, b, up, down):
        ok &= np.abs(length(n-p) - step) <= 0.15 * step
    ok &= length(np.cross(b-a, down-up)) >= 2.8 * step**2
    take = np.zeros_like(v)
    take[r[ok], c[ok]] = True
    result = dst.copy()
    result[take] = src[take]
    return result, take

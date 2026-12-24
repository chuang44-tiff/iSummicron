"""s43: the MLX backend of the edge layers (``--engine gpu``; see ``_layers.CpuOps``).

``mlx`` is imported only inside functions. A failure here is an error: there is
no fall back to the CPU. Window filters (min/max) and ``claim_strip`` stay on
the CPU.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from summicron.render import _layers as L

_NONE = 1 << 29     # squared distance of a column without a site


@lru_cache(maxsize=1)
def _envelope_kernel():
    """Row pass of the exact Euclidean feature transform (lower envelope of
    parabolas), one thread per row. Ties go to the smaller column, as in scipy."""
    import mlx.core as mx

    return mx.fast.metal_kernel(name="summicron_edt_rows", input_names=["g"], output_names=["fx", "s", "t"], source="""
    int W = g_shape[1];
    int y = thread_position_in_grid.x;
    auto G = g + (long)y * W;          // MLX passes tiny inputs in constant memory
    device int* S = s + (long)y * W;
    device int* T = t + (long)y * W;
    device int* F = fx + (long)y * W;
    int q = -1;
    for (int u = 0; u < W; u++) {
        int gu = G[u];
        if (gu >= (1 << 29)) continue;
        while (q >= 0) {
            long a = T[q] - S[q], b = T[q] - u;
            if (a * a + G[S[q]] > b * b + gu) q--; else break;
        }
        if (q < 0) { q = 0; S[0] = u; T[0] = 0; }
        else {
            long i = S[q];
            long num = (long)u * u - i * i + gu - G[i], den = 2 * (u - i);
            long sep = num >= 0 ? num / den : -((-num + den - 1) / den);
            long w = sep + 1;
            if (w < W) { q++; S[q] = u; T[q] = (int)max(w, 0L); }
        }
    }
    for (int x = W - 1; x >= 0; x--) {
        F[x] = q >= 0 ? S[q] : x;
        if (q > 0 && x == T[q]) q--;
    }
""")


class MlxOps(L.CpuOps):
    def __init__(self):
        import mlx.core as mx

        self.xp = mx

    def array(self, a):
        return self.xp.array(np.ascontiguousarray(a)) if isinstance(a, np.ndarray) else a

    def host(self, a):
        if isinstance(a, np.ndarray):
            return a
        self.xp.eval(a)
        return np.array(a)

    def release(self):
        self.xp.clear_cache()

    def pixels(self, fn, *args):
        mx = self.xp
        out = fn(mx, *[self.array(a) for a in args])
        mx.eval(*out)
        return out

    def nearest(self, core):
        """``(iy, ix)`` int32 MLX planes of the nearest True pixel of ``core``:
        scipy's ``distance_transform_edt`` indices, ties included."""
        mx = self.xp
        H, W = core.shape
        if max(H, W) >= 23000 or not core.any():        # squared distances must stay below _NONE
            raise ValueError(f"gpu nearest search: empty mask or frame {H}x{W} too large")
        site = self.array(core)
        rows = mx.arange(H, dtype=mx.int32)[:, None]
        up = mx.cummax(mx.where(site, rows, -_NONE), axis=0)
        down = mx.cummin(mx.where(site, rows, _NONE), axis=0, reverse=True)
        near = mx.where(rows - up <= down - rows, up, down)     # tie: the smaller row
        d = mx.minimum(rows - up, down - rows)
        g = mx.where(d < (1 << 15), d * d, _NONE)
        mx.eval(near, g)
        ix = _envelope_kernel()(inputs=[g], grid=(H, 1, 1), threadgroup=(min(H, 64), 1, 1),
                                output_shapes=[(H, W)] * 3, output_dtypes=[mx.int32] * 3)[0]
        iy = mx.take_along_axis(near, ix, axis=1)
        mx.eval(iy, ix)
        return iy, ix

    def take(self, a, idx):
        mx = self.xp
        iy, ix = idx
        out = mx.take(a.reshape(-1), (iy * a.shape[1] + ix).reshape(-1)).reshape(a.shape)
        mx.eval(out)
        return out

    def sides(self, D, n, r, flat):
        """As ``CpuOps.sides``; the min filters run on the CPU, the search here."""
        cores = L._map(lambda side: L._core(side, r, flat) if side.any() else None, [n, ~n])
        Dg = self.array(D)
        return [Dg if core is None else self.take(Dg, self.nearest(core)) for core in cores]

    def donor(self, keep, r):
        if not keep.any():
            return tuple(np.indices(keep.shape))
        return tuple(self.host(i) for i in self.nearest(L._core(keep, r)))

    def gauss(self, a, sigma):
        """``scipy.ndimage.gaussian_filter`` (reflect, truncate 4) in float32."""
        mx = self.xp
        a = self.array(a)
        r = int(4 * sigma + .5)
        w = np.exp(-.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        w = mx.array((w / w.sum()).astype(np.float32))
        H, W = a.shape
        y = mx.conv2d(mx.take(a, self._symmetric(H, r), axis=0)[None, :, :, None], w.reshape(1, -1, 1, 1))
        y = mx.take(y, self._symmetric(W, r), axis=2)
        out = mx.conv2d(y, w.reshape(1, 1, -1, 1))[0, :, :, 0]
        mx.eval(out)
        return out

    def box(self, f, size):
        """Window mean of the 0/1 plane ``f`` from integer counts: exactly 0 and 1 on flat windows."""
        mx = self.xp
        a = self.array(f).astype(mx.int32)
        r = size // 2
        for axis in (0, 1):
            v = mx.moveaxis(mx.take(a, self._symmetric(a.shape[axis], r), axis=axis), axis, 0)
            c = mx.concatenate([mx.zeros((1, v.shape[1]), mx.int32), mx.cumsum(v, axis=0)], axis=0)
            a = mx.moveaxis(c[size:] - c[:-size], 0, axis)
            mx.eval(a)
        out = a.astype(mx.float32) / float(size * size)
        mx.eval(out)
        return out

    def _symmetric(self, n, r):
        """Indices that pad ``n`` by ``r`` each side the way scipy's "reflect" does."""
        i = np.arange(-r, n + r) % (2 * n)
        return self.xp.array(np.where(i < n, i, 2 * n - 1 - i).astype(np.int32))

    def surface(self, pma, D, nodes, front, take):
        """As ``CpuOps.surface``, in float32 on the GPU; host arrays go to the gather."""
        mx = self.xp
        weights = np.zeros((len(nodes), *D.shape), np.float32)
        d = -D if front else D
        lo, hi = (min(max(float(v), 0.0), float(nodes[-1])) for v in (d.min(), d.max()))
        x = mx.minimum(mx.maximum(self.array(d), 0), float(nodes[-1]))
        snap = mx.cos(0.5 * np.pi * mx.minimum(x / L.SNAP_KNEE_D, 1.0)) ** 2
        total = mx.zeros(D.shape, mx.float32)
        for j in range(1, len(nodes)):
            if hi <= nodes[j - 1] or (j + 1 < len(nodes) and lo >= nodes[j + 1]):
                continue
            ww = (x - float(nodes[j - 1])) / float(nodes[j] - nodes[j - 1])
            if j + 1 < len(nodes):
                ww = mx.minimum(ww, (float(nodes[j + 1]) - x) / float(nodes[j + 1] - nodes[j]))
            ww = mx.minimum(mx.maximum(ww, 0), 1) * (1 - snap)
            total = total + ww
            mx.eval(ww, total)
            weights[j] = np.array(ww)
        rest = self.array(take).astype(mx.float32) - total
        return weights, self.host(self.array(pma) * rest[..., None])

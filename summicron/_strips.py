"""Row strips on threads (s43): numpy and scipy release the GIL.

Only for work that gives the same bytes strip by strip: per-pixel arithmetic,
independent rows or columns, and filters given their full halo. stdlib only.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

WORKERS = min(8, os.cpu_count() or 1)


def pmap(fn, items):
    """``[fn(x) for x in items]`` on the threads."""
    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, items))


def strips(n):
    """Slices covering ``range(n)``, four per thread."""
    step = max(1, -(-n // (4 * WORKERS)))
    return [slice(a, min(a + step, n)) for a in range(0, n, step)]

"""Exact Report 8 prefix features without a pairwise matrix. Use iter_slots to stream output."""

import numpy as np


def xlogx(n):
    return n * np.log(np.maximum(n, 1))


def iter_slots(a, b, *, full=True):
    """Yield (0-based slot, columns for all A queries). A excludes only the query itself."""
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[1] or len(a) == 0:
        raise ValueError("need nonempty A and aligned two-dimensional token arrays")
    if any(x.dtype.kind not in "iu" for x in [a, b]) or np.result_type(a, b).kind not in "iu":
        raise TypeError("use compatible integer token IDs")
    n = len(a)
    x = np.concatenate((a, b), axis=0)
    order = np.lexsort(x.T[::-1]) if x.shape[1] else np.arange(len(x))
    which = order < n
    in_a = order[which]
    # Lexicographically sorted prefixes always form contiguous groups.
    parent = np.zeros(len(order), dtype=np.intp)
    split = np.zeros(len(order), bool)
    totals = [np.array([len(a)]), np.array([len(b)])]
    for j in range(x.shape[1]):
        col = x[order, j]
        split[1:] |= col[1:] != col[:-1]
        child = np.cumsum(split, dtype=np.intp)
        parents = parent[np.r_[True, split[1:]]] if full else None
        pa = parent[which]
        ch = child[which]
        if full:
            _, codes = np.unique(x[:, j], return_inverse=True)

        def original(v):
            r = np.empty_like(v)
            r[in_a] = v
            return r

        out = {}
        for i, (k, sel) in enumerate([("a", which), ("b", ~which)]):
            remove = int(i == 0)
            count = np.bincount(child[sel], minlength=int(child[-1]) + 1)
            m = totals[i][pa] - remove
            s = count[ch] - remove
            out[k + "_branch"] = original(np.log((m + 1) / (s + 1)))
            if full:
                out[k + "_match"] = original(m)
                out[k + "_support"] = original(s)
                out[k + "_conflict"] = original(m - s)
                pop = np.bincount(codes[:n] if i == 0 else codes[n:], minlength=int(codes.max()) + 1)
                out[k + "_freq"] = pop[codes[:n]] - remove
                summands = xlogx(count)
                mass = np.bincount(parents, weights=summands, minlength=len(totals[i]))[pa]
                if remove:
                    mass += xlogx(s) - summands[ch]
                h = np.log(np.maximum(1, m)) - mass / np.maximum(1, m)
                out[k + "_entropy"] = original(np.where(m > 0, np.maximum(0, h), 0))
            totals[i] = count
        parent = child
        yield j, out


def prefix(a, b, *, full=True):
    """Drop-in replacement for matching_probes.prefix. Materializes all requested columns."""
    result = {}
    for j, out in iter_slots(a, b, full=full):
        for k, v in out.items():
            if k not in result:
                result[k] = np.empty(np.shape(a), dtype=v.dtype)
            result[k][:, j] = v
    return result

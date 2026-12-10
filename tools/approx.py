"""This CPU's rcpps / rsqrtps (approximate reciprocal and reciprocal square root), bit for bit.

The game's simulation DLL uses these SSE instructions instead of division and square root, and their
results differ between CPU makers (AMD and Intel tables are not the same), so the game itself is
only bit-identical between PCs with the same kind of CPU. On a given CPU the result depends only on
the top 12 mantissa bits of the input (rsqrtps also on the exponent's parity) and scales exactly with
the exponent (`tools/simstep/approxtable.cpp check`), so two small tables reproduce it:
`data/sim/approx_table.bin` (4096 rcpps + 8192 rsqrtps results; `approxtable write`), made on an AMD
Ryzen 7 5800X. On another PC, rebuild it there with `tools/simstep/build/approxtable.exe write`.

`python approx.py <samples.bin>` checks the emulation against `approxtable samples` output.
"""
import os
import sys

import numba
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TABLE_FILE = os.path.join(HERE, '..', 'data', 'sim', 'approx_table.bin')


def load_tables(path=TABLE_FILE):
    t = np.fromfile(path, np.uint32)
    return t[:4096].copy(), t[4096:4096 + 8192].copy()


RCP_TAB, RSQ_TAB = load_tables()


@numba.njit(inline='always')
def rcp_bits(u, tab):
    """rcpps on raw float bits (uint32) -> result bits."""
    s = u & np.uint32(0x80000000)
    e = (u >> np.uint32(23)) & np.uint32(0xFF)
    if e == 0:                                   # zero or denormal: treated as zero -> infinity
        return s | np.uint32(0x7F800000)
    if e == 255:
        if u & np.uint32(0x7FFFFF):              # nan stays nan (quiet)
            return u | np.uint32(0x400000)
        return s                                 # infinity -> 0
    r = np.int64(tab[(u & np.uint32(0x7FFFFF)) >> np.uint32(11)])
    re = ((r >> 23) & 0xFF) - (np.int64(e) - 127)
    if re <= 0:                                  # result too small: flushed to zero
        return s
    return s | np.uint32((re << 23) | (r & 0x7FFFFF))


@numba.njit(inline='always')
def rsqrt_bits(u, tab):
    """rsqrtps on raw float bits (uint32) -> result bits."""
    s = u & np.uint32(0x80000000)
    e = (u >> np.uint32(23)) & np.uint32(0xFF)
    if e == 0:                                   # +-0 / denormal -> +-infinity
        return s | np.uint32(0x7F800000)
    if e == 255 and (u & np.uint32(0x7FFFFF)):
        return u | np.uint32(0x400000)
    if s:                                        # negative -> default nan
        return np.uint32(0xFFC00000)
    if e == 255:
        return np.uint32(0)
    k2 = np.int64(e) - 127
    par = k2 & 1
    r = np.int64(tab[par * 4096 + ((u & np.uint32(0x7FFFFF)) >> np.uint32(11))])
    re = ((r >> 23) & 0xFF) - ((k2 - par) >> 1)
    return np.uint32((re << 23) | (r & 0x7FFFFF))


@numba.njit(inline='always')
def rcpps(x, tab):
    """rcpps of one float32."""
    a = np.empty(1, np.float32)
    a[0] = x
    b = a.view(np.uint32)
    b[0] = rcp_bits(b[0], tab)
    return a[0]


@numba.njit(inline='always')
def rsqrtps(x, tab):
    """rsqrtps of one float32."""
    a = np.empty(1, np.float32)
    a[0] = x
    b = a.view(np.uint32)
    b[0] = rsqrt_bits(b[0], tab)
    return a[0]


@numba.njit(inline='always')
def rcp_refined(x, tab):
    """The DLL's reciprocal: r = rcpps(x); ((1 - r * x) * r) + r (one Newton step, float32)."""
    r = rcpps(x, tab)
    return ((np.float32(1) - r * x) * r) + r


@numba.njit
def _rcp_array(u, tab):
    out = np.empty_like(u)
    for i in range(u.size):
        out[i] = rcp_bits(u[i], tab)
    return out


@numba.njit
def _rsqrt_array(u, tab):
    out = np.empty_like(u)
    for i in range(u.size):
        out[i] = rsqrt_bits(u[i], tab)
    return out


def rcp_array(x):
    x = np.ascontiguousarray(x, np.float32)
    return _rcp_array(x.view(np.uint32).ravel(), RCP_TAB).view(np.float32).reshape(x.shape)


def rsqrt_array(x):
    x = np.ascontiguousarray(x, np.float32)
    return _rsqrt_array(x.view(np.uint32).ravel(), RSQ_TAB).view(np.float32).reshape(x.shape)


def main():
    s = np.fromfile(sys.argv[1], np.uint32).reshape(2, -1, 2)
    for name, (inp, want), f, tab in [('rcpps', s[0].T, _rcp_array, RCP_TAB), ('rsqrtps', s[1].T, _rsqrt_array, RSQ_TAB)]:
        got = f(inp.copy(), tab)
        bad = got != want
        print('%s: %d of %d differ' % (name, bad.sum(), bad.size))
        for i in np.nonzero(bad)[0][:8]:
            print('   in %08X  cpu %08X  emulated %08X' % (inp[i], want[i], got[i]))


if __name__ == '__main__':
    main()

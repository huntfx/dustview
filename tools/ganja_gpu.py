"""GPU (CUDA) version of From Dust's vegetation / fire step: the same rules as ganja_step_nb.step_cells, as two
numba-cuda kernels. Drop-in for ganja_step.step_arrays: step_arrays(c6, c7, T, So, W, block, propagate, ...).

Bit-identical to the CPU step (unlike the water step, dustsim_gpu): the rules are integer logic, and the only
float work (x 128 rounding, the rcpps lookup x rel x 256) is single multiplies the compiler cannot fuse, rounded
with rintf (round half to even, as cvtps2dq). `python ganja_gpu.py` checks that against numba on two levels and
random stress grids, and times both.

  prep  per cell in the processed area (rows / cols 32-479): plant byte incl. the lava fire bit, water depth
        x 128, sand ok, burning                                         (kernel _prep)
  cell  per cell of the whole grid: viability, heat / burn timer, growth phases, new plants, display bytes;
        outside the processed area the cell is copied unchanged         (kernel _cells)

Phase 1 (2026-12-11), as for the water step: components 6 / 7 and ground / sand / water are copied up and the
new components 6 / 7 back every tick. step_device() takes and returns device arrays, for when the grid stays
on the GPU (phase 2).

Needs numba-cuda and an NVIDIA GPU (dustsim_gpu.available(); the same check).
"""
import os
import sys
import threading
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim_gpu                       # numba-cuda import (with its numpy shim) and available() / why()

cuda = dustsim_gpu.cuda
available, why = dustsim_gpu.available, dustsim_gpu.why
f32 = np.float32
BORDER = 32
FI, DUR, RGT, EVO, ADULT, NEXT, FS, FT, LWMIN, LWMAX, ANIM, RESIST, SWMIN, SWMAX, SDM = range(15)

if cuda is not None:
    from numba.cuda import libdevice

    @cuda.jit(device=True, inline=True)
    def s16(x):
        return ((x + 0x8000) & 0xFFFF) - 0x8000

    @cuda.jit(device=True, inline=True)
    def q128(x):
        """float32 x 128 -> round to nearest even -> saturate to int16 (cvtps2dq + packssdw)."""
        r = libdevice.rintf(x * f32(128.0))
        if r > f32(32767.0):
            return 32767
        if r < f32(-32768.0):
            return -32768
        return np.int32(r)

    @cuda.jit(cache=True)
    def _prep(c6_in, So, W, soft_min, b0w, wq, sok, fin):
        c, r = cuda.grid(2)
        N = c6_in.shape[0]
        lo, hi = BORDER, N - BORDER
        if r < lo or r >= hi or c < lo or c >= hi:
            return
        v6 = np.int32(c6_in[r, c] & 0xFFFF)
        if c == lo or c == hi - 1 or r == lo:
            v6 = 0
        b0 = v6 & 0xFF
        t = b0 & 15
        w = W[r, c]
        lava = w < f32(0.0)
        if lava and t != 0:
            b0 |= 0x40
        b0w[r, c] = b0
        fin[r, c] = 1 if (b0 & 0x40) != 0 else 0
        if lava:
            wq[r, c] = 0
            sok[r, c] = 0 > soft_min
        else:
            wq[r, c] = q128(abs(w))
            sok[r, c] = q128(So[r, c]) > soft_min

    @cuda.jit(cache=True)
    def _cells(c6_in, c7_in, T, b0w, wq, sok, fin, tab, prop, rcp,
               default_growing, fire_progress, burned_time, c6n, c7n):
        c, r = cuda.grid(2)
        N = c6_in.shape[0]
        if r >= N or c >= N:
            return
        lo, hi = BORDER, N - BORDER
        if r < lo or r >= hi or c < lo or c >= hi:
            c6n[r, c] = c6_in[r, c]
            c7n[r, c] = c7_in[r, c]
            return
        if r == lo or r == hi - 1:       # ring rows come out cleared
            c6n[r, c] = 0
            c7n[r, c] = 0
            return
        v6 = np.int64(c6_in[r, c])
        if c == lo or c == hi - 1:
            v6 = 0
        v7 = np.int64(c7_in[r, c])
        b0 = v6 & 0xFF
        b1 = (v6 >> 8) & 0xFF
        t = b0 & 15
        rnd = b1 & 15
        vt = v7 & 0xFFFF
        ft = v7 >> 16
        burned = (b0 & 0x80) != 0
        has = t != 0
        w = np.int64(wq[r, c])
        sand_ok = sok[r, c]

        # ---- viability, burning neighbours, spread
        same4 = has
        nfire = 0
        spread = 0
        Tc = T[r, c]
        for k in range(4):
            rr = r - 1 if k == 0 else (r + 1 if k == 1 else r)
            cc = c - 1 if k == 2 else (c + 1 if k == 3 else c)
            inside = lo <= rr and rr < hi and lo <= cc and cc < hi
            nb = np.int64(b0w[rr, cc]) if inside else 0
            nt = nb & 15
            if nt != t:
                same4 = False
            if inside:
                nfire += fin[rr, cc]
            if (nb & 0x70) == 0x30:
                dh = q128(abs(Tc - T[rr, cc]))
                if dh < tab[SDM, nt] and tab[SWMIN, nt] <= w and w < tab[SWMAX, nt] and sand_ok:
                    if nt > spread:
                        spread = nt
        nfire &= 3
        life_ok = tab[LWMIN, t] <= w and w < tab[LWMAX, t]
        viable = has and ((life_ok and sand_ok) or same4)
        spread_t = prop[spread]

        # ---- heat / burn timer
        thr = tab[FI, t] + 8 * rnd
        heating = (not burned) and s16(ft) < s16(thr)
        if heating:
            ft1 = (ft + 1) >> 1 if nfire == 0 else ft + 8 * nfire
        else:
            ft1 = ft + fire_progress
        ft1 &= 0xFFFF
        if not (s16(tab[RESIST, t]) > s16(w)):
            ft1 = 0
        fire = (not burned) and s16(ft1) > s16(thr)

        # ---- vegetation time and phases
        E = tab[EVO, t]
        RE = (tab[RGT, t] + rnd + E) & 0xFFFF
        RAE = (RE + tab[ADULT, t]) & 0xFFFF
        END = (RAE + E) & 0xFFFF
        past_young = s16(vt) > s16(RE)
        dying = (not (s16(RAE) > s16(vt))) and past_young
        if viable or dying:
            v1 = vt + default_growing
        elif past_young:
            v1 = RAE
        else:
            v1 = END - vt
        v1 &= 0xFFFF
        entered = viable and (not dying) and not (s16(RAE) > s16(v1))
        if entered and (tab[NEXT, t] & 0x8000) == 0:
            v1 = (v1 - (tab[ADULT, t] - 1)) & 0xFFFF
        if not has:
            v1 = 0
        status = 0x20 if s16(v1) > s16(RE) else 0x10
        if (not (s16(tab[FS, t] + RE) > s16(v1))) and s16(tab[FT, t] + RE) > s16(v1):
            status |= 0x10
        if not (s16(RAE) > s16(v1)):
            status = 0
        dead = s16(v1) > s16(END)
        newb = t | status | (0x40 if fire else 0)
        nxt = 0
        if dead and ft1 == 0:
            nxt = tab[NEXT, t] & 0xFF
            n4 = nxt & 15
            if not (tab[LWMIN, n4] <= w and w < tab[LWMAX, n4] and nxt != 0 and sand_ok):
                nxt = 0
        if dead:
            newb = 0
            v1 = 0
            ft1 = 0

        # ---- fire end, burned phase
        if fire and s16(ft1) > s16(tab[DUR, t] - tab[ANIM, t]):
            if RAE > v1:
                v1 = RAE
        burnout = s16(ft1) > s16(tab[DUR, t])
        if burnout:
            newb = 0
        if burnout or burned:
            ftb = 0 if burnout else (ft + 1) & 0xFFFF
            if ftb > burned_time:
                ft1 = 0
            else:
                ft1 = ftb
                newb = 0x80

        # ---- empty: new plant
        if (newb & 0x8F) == 0:
            newb = (nxt if nxt != 0 else spread_t) | 0x10
            v1 = 0
            ft1 = 0

        # ---- byte 1 and display bytes
        die = (has and not viable) or (b1 & 0x10) != 0
        t2 = newb & 15
        E2 = tab[EVO, t2]
        RE2 = (E2 + rnd + tab[RGT, t2]) & 0xFFFF
        FS2 = tab[FS, t2]
        FT2 = tab[FT, t2]
        X1 = (RE2 + FS2) & 0xFFFF
        idx = 0
        rel = v1
        length = RE2
        ln2 = ((FT2 - FS2) & 0xFFFF) >> 3
        if s16(v1) > s16(X1):
            idx += 1
            rel = (v1 - X1) & 0xFFFF
            length = ln2
        X2 = (RE2 + FT2 - ln2) & 0xFFFF
        if s16(v1) > s16(X2):
            idx += 1
            rel = (v1 - X2) & 0xFFFF
            length = ln2
        X3 = (RE2 + tab[ADULT, t2]) & 0xFFFF
        if s16(v1) > s16(X3):
            idx += 1
            rel = (v1 - X3) & 0xFFFF
            length = E2
        x = (rcp[length] * f32(rel)) * f32(256.0)
        ai = 255
        if x < f32(2147483648.0):            # false for inf / nan too
            ai = np.int64(libdevice.rintf(x))
            if ai > 255:
                ai = 255
        static = 1 if s16(rel) > s16(length) else 0
        b1n = rnd | (0x10 if die else 0)
        if t2 != 0:
            b1n |= (static << 5) | ((idx & 3) << 6)
        thr2 = tab[FI, t2] + rnd
        fu = ft1 & 0xFFFF
        bb = 0
        if fu > (thr2 & 0xFFFF):
            bb = (fu - thr2) & 0xFFFF
            if bb > 255:
                bb = 255
        c6n[r, c] = np.uint32(newb | (b1n << 8) | (ai << 16) | (bb << 24))
        c7n[r, c] = np.uint32((v1 & 0xFFFF) | ((ft1 & 0xFFFF) << 16))


BLOCK = (32, 8)


class Scratch:
    """The step's in-between device arrays and tables for one grid size, owned by one caller: step_device with
    an own Scratch needs no lock (resident_gpu keeps one per DustView model)."""

    def __init__(self, N):
        e = lambda dt: cuda.device_array((N, N), dt)
        self.b0w, self.wq, self.fin = e(np.int32), e(np.int32), e(np.int32)
        self.sok = e(np.bool_)
        self.tab = self.prop = self.rcp = None
        self.key = None


class _Buffers(Scratch):
    """Device arrays for one grid size, allocated once and reused every tick (phase 1: step_arrays)."""

    def __init__(self, N):
        Scratch.__init__(self, N)
        e = lambda dt: cuda.device_array((N, N), dt)
        self.stream = cuda.stream()
        self.c6, self.c7 = e(np.uint32), e(np.uint32)
        self.T, self.So, self.W = e(f32), e(f32), e(f32)
        self.c6n, self.c7n = e(np.uint32), e(np.uint32)
        self.h_u = [cuda.pinned_array((N, N), np.uint32) for _ in range(2)]
        self.h_f = [cuda.pinned_array((N, N), f32) for _ in range(3)]
        self.h_out = [cuda.pinned_array((N, N), np.uint32) for _ in range(2)]


_BUF = {}


def _buffers(N):
    b = _BUF.get(N)
    if b is None:
        b = _BUF[N] = _Buffers(N)
    return b


def _tables(b, block, propagate):
    import ganja_step
    key = (bytes(block), bytes(propagate))
    if key != b.key:
        tab = np.stack([ganja_step.table(block, off) for off in ganja_step.TABLE_ORDER]).astype(np.int64)
        prop = np.frombuffer(bytes(propagate), np.uint8).astype(np.int64)
        b.tab, b.prop = cuda.to_device(tab), cuda.to_device(prop)
        if b.rcp is None:
            b.rcp = cuda.to_device(np.ascontiguousarray(ganja_step.rcp_table(), f32))
        b.key = key


def step_device(c6, c7, T, So, W, block, propagate, soft_min=10, default_growing=1, fire_progress=10,
                burned_time=246, out=None, stream=0, scratch=None):
    """One step on device arrays (c6 / c7 uint32, T / So / W float32, N x N); returns device (c6n, c7n)
    (out's arrays when given; must not be c6 / c7). Queued on stream, not synchronised. With scratch (a
    Scratch the caller owns) no shared module buffers are touched; then out is required."""
    N = c6.shape[0]
    b = scratch if scratch is not None else _buffers(N)
    _tables(b, block, propagate)
    c6n, c7n = out if out is not None else (b.c6n, b.c7n)
    grid2 = ((N + BLOCK[0] - 1) // BLOCK[0], (N + BLOCK[1] - 1) // BLOCK[1])
    _prep[grid2, BLOCK, stream](c6, So, W, soft_min, b.b0w, b.wq, b.sok, b.fin)
    _cells[grid2, BLOCK, stream](c6, c7, T, b.b0w, b.wq, b.sok, b.fin, b.tab, b.prop, b.rcp,
                                 default_growing, fire_progress, burned_time, c6n, c7n)
    return c6n, c7n


def step_arrays(c6, c7, T, So, W, block, propagate, soft_min=10, default_growing=1, fire_progress=10,
                burned_time=246):
    """Same as ganja_step.step_arrays (bit-identical), on the GPU: host arrays in, fresh host (c6, c7) out."""
    with _LOCK:      # shared buffers: one step at a time (two DustView model threads overlap while a map loads)
        return _step_arrays(c6, c7, T, So, W, block, propagate, soft_min, default_growing, fire_progress,
                            burned_time)


_LOCK = threading.Lock()


def _step_arrays(c6, c7, T, So, W, block, propagate, soft_min, default_growing, fire_progress, burned_time):
    N = c6.shape[0]
    b = _buffers(N)
    s = b.stream
    for h, src, d in zip(b.h_u, (c6, c7), (b.c6, b.c7)):
        h[...] = src
        d.copy_to_device(h, stream=s)
    for h, src, d in zip(b.h_f, (T, So, W), (b.T, b.So, b.W)):
        h[...] = src
        d.copy_to_device(h, stream=s)
    step_device(b.c6, b.c7, b.T, b.So, b.W, block, propagate, soft_min, default_growing, fire_progress,
                burned_time, stream=s)
    for h, d in zip(b.h_out, (b.c6n, b.c7n)):
        d.copy_to_host(h, stream=s)
    s.synchronize()
    return b.h_out[0].copy(), b.h_out[1].copy()


def main():
    """Check against numba (must be identical) on two levels and random stress grids; time both.
    Usage: python ganja_gpu.py [ticks] [--time]"""
    import time
    import vegsim
    import compare_sim
    import galileo as g
    import ganja_step as gs
    from stress_ganja import random_grid
    if not available():
        sys.exit('GPU step not available: ' + why())
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    ticks = int(args[0]) if args else 20
    grids = [('Map6', vegsim.from_sav(os.path.join(compare_sim.SAVES, 'ALPHA_Map6_Fire.sav')), 0),
             ('BigWave', vegsim.from_sav(os.path.join(compare_sim.SAVES, 'Defi_006_BigWave.sav')), 0)]
    grids += [(f'random {s} set {s % 4}', random_grid(s), s % 4) for s in (10, 21, 32, 43)]
    prop = vegsim.propagate_table()
    ok = True
    for name, grid, vset in grids:
        blk = vegsim.ganja_block(vset)
        T = grid[g.TERRAIN].view(np.float32)
        So = grid[g.SOFT].view(np.float32)
        W = grid[g.WATER].view(np.float32)
        a6, a7 = grid[6].copy(), grid[7].copy()
        b6, b7 = a6.copy(), a7.copy()
        for i in range(ticks):
            a6, a7 = gs.step_arrays(a6, a7, T, So, W, blk, prop)
            b6, b7 = step_arrays(b6, b7, T, So, W, blk, prop)
            nb = int((a6 != b6).sum() + (a7 != b7).sum())
            if nb:
                ok = False
                r, c = np.argwhere((a6 != b6) | (a7 != b7))[0]
                print(f'{name} tick {i + 1}: {nb} differences, e.g. r{r} c{c} numba {a6[r, c]:08x} {a7[r, c]:08x}'
                      f' GPU {b6[r, c]:08x} {b7[r, c]:08x}', flush=True)
                break
        else:
            print(f'{name}: numba and GPU identical over {ticks} ticks', flush=True)
    if '--time' in sys.argv:
        name, grid, vset = grids[0]
        blk = vegsim.ganja_block(vset)
        T, So, W = (grid[k].view(np.float32) for k in (g.TERRAIN, g.SOFT, g.WATER))
        for label, fn in (('numba', gs.step_arrays), ('GPU, copies included', step_arrays)):
            fn(grid[6], grid[7], T, So, W, blk, prop)
            t0 = time.perf_counter()
            for _ in range(100):
                fn(grid[6], grid[7], T, So, W, blk, prop)
            print('%-22s %.2f ms per tick' % (label, (time.perf_counter() - t0) * 10), flush=True)
        b = _buffers(grid.shape[1])
        step_arrays(grid[6], grid[7], T, So, W, blk, prop)      # leaves the inputs on the device
        cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(100):
            step_device(b.c6, b.c7, b.T, b.So, b.W, blk, prop, stream=b.stream)
        b.stream.synchronize()
        print('%-22s %.2f ms per tick' % ('GPU, kernels only', (time.perf_counter() - t0) * 10), flush=True)
    print('IDENTICAL' if ok else 'DIFFERENT')


if __name__ == '__main__':
    main()

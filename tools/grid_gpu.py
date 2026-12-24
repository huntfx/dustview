"""GPU (CUDA) versions of the whole-grid jobs a model tick does outside the water and plant steps (GPU phase 2,
item 2; docs/dustview-performance.md "Phase 2: what is still missing"). They work on **device arrays**, so the
grid can stay on the GPU between ticks: resident_gpu.ResidentGrid (DustView's model with both GPU steps) uses
the ring, band and counts; the wave edges stay on the CPU there (the host copy of the grid is at hand anyway).

  set_border_ring(T, soft, W, sed, P)      = dustsim.set_border_ring  (ring at rows / cols 32 and 479; with
                                              save= / restore_ring the old ring is put back afterwards)
  restore_band(dst, src)                   = dustsim.restore_band     (the fixed 32-cell band, T soft W sed F)
  apply_edges(T, W, border_level, profiles) = dustsim.apply_edges     (waves / tsunamis on the 4 edge lines)
  vegetation_counts(c6)                    -> (plant count, burning cells): creatures.plant_count and the
                                              fire test of DustView's ModelSource._any_fire, in one pass

All four are only assignments, max, add and subtract (no multiply-adds to fuse), so they are **bit-identical**
to the CPU versions; `python grid_gpu.py [map ...]` checks that on real maps and random grids and times both.

No module-level device buffers on purpose: small inputs (wave profiles, the count result) are allocated per call
(a few KB), so two model threads (DustView while a map loads) cannot share them (the 2026-12-13 map-switch bug,
docs/dustview-performance.md "GPU steps and switching maps"). Every function takes an optional CUDA stream.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim_gpu                        # numba-cuda import + numpy 2.5 shim live there
from dustsim_gpu import cuda, available, why   # noqa: F401  (available / why re-exported)
import dustsim

f32 = np.float32
RING_A, RING_B = dustsim.RING             # 32, 479
EDGE_FIRST, EDGE_COUNT = 36, 440          # dustsim.edge_cells: buffer entries i = 36..475 of each side
BLOCK = dustsim_gpu.BLOCK                 # (32, 8)
COUNT_THREADS, COUNT_BLOCKS = 256, 128    # vegetation_counts: grid-stride loop, ~8 cells per thread


if cuda is not None:
    from numba import int32

    @cuda.jit(cache=True)
    def _ring(T, So, W, Sd, a, b, g, s, w):
        i = cuda.grid(1)
        if i > b - a:
            return
        j = a + i
        z = f32(0)
        T[a, j] = g; So[a, j] = s; W[a, j] = w; Sd[a, j] = z
        T[b, j] = g; So[b, j] = s; W[b, j] = w; Sd[b, j] = z
        T[j, a] = g; So[j, a] = s; W[j, a] = w; Sd[j, a] = z
        T[j, b] = g; So[j, b] = s; W[j, b] = w; Sd[j, b] = z

    @cuda.jit(cache=True)
    def _ring_copy(T, So, W, Sd, a, b, buf, back):
        # buf[array, side, i]: side 0 row a, 1 row b, 2 col a, 3 col b; back = 0 save into buf, 1 write buf back
        i = cuda.grid(1)
        if i > b - a:
            return
        j = a + i
        for k in range(4):
            if k == 0:
                A = T
            elif k == 1:
                A = So
            elif k == 2:
                A = W
            else:
                A = Sd
            if back == 0:
                buf[k, 0, i] = A[a, j]; buf[k, 1, i] = A[b, j]; buf[k, 2, i] = A[j, a]; buf[k, 3, i] = A[j, b]
            else:
                A[a, j] = buf[k, 0, i]; A[b, j] = buf[k, 1, i]; A[j, a] = buf[k, 2, i]; A[j, b] = buf[k, 3, i]

    @cuda.jit(cache=True)
    def _band(T, So, W, Sd, F, T0, So0, W0, Sd0, F0, a, b):
        x, y = cuda.grid(2)
        N, M = T.shape
        if y >= N or x >= M:
            return
        if y >= a and y <= b and x >= a and x <= b:
            return                        # inside the processed area: the step's values stay
        T[y, x] = T0[y, x]; So[y, x] = So0[y, x]; W[y, x] = W0[y, x]; Sd[y, x] = Sd0[y, x]
        F[0, y, x] = F0[0, y, x]; F[1, y, x] = F0[1, y, x]
        F[2, y, x] = F0[2, y, x]; F[3, y, x] = F0[3, y, x]

    @cuda.jit(cache=True)
    def _edges(T, W, level, prof):
        k = cuda.grid(1)
        if k >= 4 * EDGE_COUNT:
            return
        side = k // EDGE_COUNT
        if prof[side, 512] == f32(0):     # column 512: 1 = this side has a wave this tick
            return
        i = EDGE_FIRST + k % EDGE_COUNT
        if side == 0:
            y = i; x = 36
        elif side == 1:
            y = 476; x = i
        elif side == 2:
            y = 512 - i; x = 476
        else:
            y = 36; x = 512 - i
        W[y, x] = max(level - T[y, x], f32(0)) + prof[side, i]

    @cuda.jit(cache=True)
    def _veg_counts(c6, out):
        sn = cuda.shared.array(COUNT_THREADS, int32)
        sf = cuda.shared.array(COUNT_THREADS, int32)
        tid = cuda.threadIdx.x
        N, M = c6.shape
        i = cuda.grid(1)
        step = cuda.gridsize(1)
        n = 0
        f = 0
        while i < N * M:
            v = c6[i // M, i % M]
            t = v & 15
            if t == 1 or t == 13:         # creatures.plant_count: the script's m_vegetToCount species
                n += 1
            if v & 0x40:                  # fire bit (ModelSource._any_fire, dustsim.VillageRepels)
                f += 1
            i += step
        sn[tid] = n
        sf[tid] = f
        cuda.syncthreads()
        s = COUNT_THREADS // 2
        while s > 0:
            if tid < s:
                sn[tid] += sn[tid + s]
                sf[tid] += sf[tid + s]
            cuda.syncthreads()
            s //= 2
        if tid == 0:
            cuda.atomic.add(out, 0, sn[0])
            cuda.atomic.add(out, 1, sf[0])


def _grid2(shape):
    N, M = shape
    return ((M + BLOCK[0] - 1) // BLOCK[0], (N + BLOCK[1] - 1) // BLOCK[1])


def ring_buffer():
    """A device buffer for set_border_ring(save=...) / restore_ring: the 4 ring lines of T, soft, W, sed."""
    return cuda.device_array((4, 4, RING_B - RING_A + 1), f32)


def set_border_ring(T, soft, W, sed, P, stream=0, save=None):
    """dustsim.set_border_ring on device arrays (in place): rows / cols RING get the border ground, sand,
    water depth max(border water surface - ground, 0) and no sediment. With save (ring_buffer()) the old ring
    values are kept there first, for restore_ring (the CPU path resets the ring on a copy; the vegetation step
    reads the state from before the reset)."""
    n = RING_B - RING_A + 1
    if save is not None:
        _ring_copy[(n + 127) // 128, 128, stream](T, soft, W, sed, RING_A, RING_B, save, 0)
    g = f32(P['BorderHardgroundSurfaceHeight'])
    s = f32(P['BorderSoftgroundSurfaceHeight'])
    w = max(f32(P['BorderWaterSurfaceHeight']) - g, f32(0))
    _ring[(n + 127) // 128, 128, stream](T, soft, W, sed, RING_A, RING_B, g, s, w)


def restore_ring(T, soft, W, sed, save, stream=0):
    """Put back the ring values set_border_ring(save=save) kept."""
    n = RING_B - RING_A + 1
    _ring_copy[(n + 127) // 128, 128, stream](T, soft, W, sed, RING_A, RING_B, save, 1)


def restore_band(dst, src, stream=0):
    """dustsim.restore_band on device arrays: dst / src are dicts with 'T', 'soft', 'W', 'sed' (N x M float32)
    and 'F' (4 x N x M int32); the band outside RING is copied from src into dst."""
    _band[_grid2(dst['T'].shape), BLOCK, stream](dst['T'], dst['soft'], dst['W'], dst['sed'], dst['F'],
                                                 src['T'], src['soft'], src['W'], src['sed'], src['F'],
                                                 RING_A, RING_B)


def apply_edges(T, W, border_level, profiles, stream=0):
    """dustsim.apply_edges on device arrays (W in place): profiles {side: 512 float32} as level_schedule builds
    them (only the sides with an active wave are present). One 8 KB upload when there is a profile (the 4
profiles plus an active flag per side in column 512)."""
    if not profiles:
        return
    prof = np.zeros((4, 513), f32)
    for side, p in profiles.items():
        prof[side, :512] = p
        prof[side, 512] = 1
    _edges[(4 * EDGE_COUNT + 127) // 128, 128, stream](T, W, f32(border_level), cuda.to_device(prof, stream=stream))


def vegetation_counts(c6, stream=0):
    """(cells of plant type 1 or 13, burning cells) of grid component 6 (device array, uint32) in one pass.
    The first is creatures.plant_count (the script's plant cover), the second > 0 is ModelSource._any_fire.
    Waits for the result (8 bytes down)."""
    out = cuda.to_device(np.zeros(2, np.int32), stream=stream)
    _veg_counts[COUNT_BLOCKS, COUNT_THREADS, stream](c6, out)
    h = out.copy_to_host(stream=stream)
    if stream:
        stream.synchronize()
    return int(h[0]), int(h[1])


# ---------------------------------------------------------------- check + timing

def _same(a, b):
    a, b = np.ascontiguousarray(a), np.ascontiguousarray(b)
    return a.shape == b.shape and a.tobytes() == b.tobytes()     # bit for bit (NaN-safe)


def _timed(fn, reps=50):
    import time
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    cuda.synchronize()
    return 1000 * (time.perf_counter() - t0) / reps


def _plants(name, rng):
    """Component 6 for a check: the map's own plants from its .sav when it has any, else random types with
    fire bits."""
    if not name.startswith('random'):
        import compare_sim, sav
        _, u = sav.read_sav(os.path.join(compare_sim.SAVES, name + '.sav'))
        c6, _ = sav.vegetation_components(u)
        if c6 is not None and c6.any():
            return np.ascontiguousarray(c6, np.uint32)
    c6 = rng.integers(0, 1 << 16, (512, 512)).astype(np.uint32)
    c6[rng.random((512, 512)) < 0.9] &= ~np.uint32(0x40)          # ~5 % burning
    return c6


def check(maps):
    import level_schedule
    from check_nb import state
    rng = np.random.default_rng(1)
    ok = True
    for name in maps:
        G, P = state(name)
        dev = {k: cuda.to_device(np.ascontiguousarray(G[k])) for k in ('T', 'soft', 'W', 'sed', 'F')}
        res = []

        # border ring
        C = {k: G[k].copy() for k in ('T', 'soft', 'W', 'sed')}
        dustsim.set_border_ring(C, P)
        set_border_ring(dev['T'], dev['soft'], dev['W'], dev['sed'], P)
        r = all(_same(C[k], dev[k].copy_to_host()) for k in C)
        res.append('ring %s' % ('same' if r else 'DIFFERENT'))
        ok &= r
        d2 = {k: cuda.to_device(np.ascontiguousarray(G[k])) for k in ('T', 'soft', 'W', 'sed')}
        buf = ring_buffer()
        set_border_ring(d2['T'], d2['soft'], d2['W'], d2['sed'], P, save=buf)
        r = all(_same(C[k], d2[k].copy_to_host()) for k in d2)
        restore_ring(d2['T'], d2['soft'], d2['W'], d2['sed'], buf)
        r = r and all(_same(G[k], d2[k].copy_to_host()) for k in d2)
        res.append('ring save/restore %s' % ('same' if r else 'DIFFERENT'))
        ok &= r

        # band: a stepped state (new values everywhere) gets the old band back
        out = dustsim.step(G, P)
        CO = {k: out[k].copy() for k in ('T', 'soft', 'W', 'sed', 'F')}
        dustsim.restore_band(CO, G)
        dsrc = {k: cuda.to_device(np.ascontiguousarray(G[k])) for k in CO}
        ddst = {k: cuda.to_device(np.ascontiguousarray(out[k])) for k in CO}
        restore_band(ddst, dsrc)
        r = all(_same(CO[k], ddst[k].copy_to_host()) for k in CO)
        changed = sum(int((out[k] != G[k]).sum()) for k in ('T', 'W'))
        res.append('band %s' % ('same' if r else 'DIFFERENT'))
        ok &= r

        # edges: a real wave on two sides (level_schedule's own profile builder), then random profiles on all four
        for label, prof in (('wave', None), ('random', {s: rng.uniform(0, 40, 512).astype(f32) for s in range(4)})):
            if prof is None:
                prof = {}
                level_schedule.add_wave_profile(prof, 0, 12.0, 1.5, 6.0)
                level_schedule.add_wave_profile(prof, 2, 30.0, 2.5, 6.0)
            level = float(rng.uniform(0, 80))
            C = {'T': G['T'].copy(), 'W': G['W'].copy()}
            dustsim.apply_edges(C, level, prof)
            dT, dW = cuda.to_device(G['T']), cuda.to_device(np.ascontiguousarray(G['W']))
            apply_edges(dT, dW, level, prof)
            r = _same(C['W'], dW.copy_to_host())
            res.append('edges/%s %s' % (label, 'same' if r else 'DIFFERENT'))
            ok &= r

        # plant count + fire
        import creatures
        c6 = _plants(name, rng)
        want = (creatures.plant_count(c6), int(np.count_nonzero(c6 & 0x40)))
        got = vegetation_counts(cuda.to_device(c6))
        r = got == want
        res.append('counts %s (plants %d, burning %d)' % ('same' if r else 'DIFFERENT %s' % (got,), *want))
        ok &= r
        print('%-28s %s  [step changed %d cells]' % (name, ', '.join(res), changed), flush=True)

    # plant count + fire on players' saves with real plant cover and fires (read only; level files have neither)
    import glob, sav
    for path in sorted(glob.glob(os.path.expanduser(SAVE_GLOB)))[:12]:
        _, u = sav.read_sav(path)
        c6, _ = sav.vegetation_components(u)
        if c6 is None or not (c6 & 0x40).any():
            continue
        c6 = np.ascontiguousarray(c6, np.uint32)
        want = (creatures.plant_count(c6), int(np.count_nonzero(c6 & 0x40)))
        got = vegetation_counts(cuda.to_device(c6))
        r = got == want
        print('%-28s counts %s (plants %d, burning %d)' % (os.path.basename(path), 'same' if r else 'DIFFERENT %s' % (got,), *want))
        ok &= r
    return ok


SAVE_GLOB = '~/Documents/Dust/DustSave/profile_*/ingame/MAP_*.SAV'


def timing(name):
    from check_nb import state
    import creatures
    G, P = state(name)
    rng = np.random.default_rng(1)
    c6 = _plants(name, rng)
    dev = {k: cuda.to_device(np.ascontiguousarray(G[k])) for k in ('T', 'soft', 'W', 'sed', 'F')}
    dev2 = {k: cuda.to_device(np.ascontiguousarray(G[k])) for k in dev}
    d6 = cuda.to_device(c6)
    prof = {s: rng.uniform(0, 40, 512).astype(f32) for s in (0, 2)}
    C = {k: G[k].copy() for k in ('T', 'soft', 'W', 'sed', 'F')}
    rows = [
        ('border ring', lambda: dustsim.set_border_ring(C, P),
         lambda: set_border_ring(dev['T'], dev['soft'], dev['W'], dev['sed'], P)),
        ('band restore', lambda: dustsim.restore_band(C, G), lambda: restore_band(dev2, dev)),
        ('edges (2 sides)', lambda: dustsim.apply_edges(C, 20.0, prof), lambda: apply_edges(dev['T'], dev['W'], 20.0, prof)),
        ('plant count + fire', lambda: (creatures.plant_count(c6), bool((c6 & 0x40).any())), lambda: vegetation_counts(d6)),
    ]
    print('\n%s, ms per call (GPU: launch + wait; counts include the 8-byte download)' % name)
    for label, cpu, gpu in rows:
        print('  %-20s CPU %6.3f   GPU %6.3f' % (label, _timed(cpu), _timed(gpu)), flush=True)


def main():
    if not available():
        sys.exit('GPU not available: ' + why())
    from check_nb import DEFAULT_MAPS
    maps = sys.argv[1:] or DEFAULT_MAPS
    ok = check(maps)
    timing(maps[0])
    print('\nall bit-identical' if ok else '\nDIFFERENCES FOUND')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

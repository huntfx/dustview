"""GPU (CUDA) version of the water / lava / sand step: the same rules as dustsim_nb._step, one CUDA kernel per
pass, via numba-cuda. Drop-in for dustsim.step: step(G, P) takes and returns the same dict.

step_device() runs the step on device arrays with a caller-owned Scratch (GPU phase 2: resident_gpu keeps the grid
on the GPU between ticks). Phase 1 (2026-12-11, step()): only the step runs on the GPU. The grid is copied up and back every tick, so everything
outside the step (border ring, springs / vents / drains, village repels, edges, plants) stays on the CPU and
unchanged. Passes:
  A  per cell: erosion / deposit, lava cooling / solidifying            (kernel _pass_a)
  B  per cell: outflows, lateral erosion (reads A's neighbours)        (kernel _pass_b)
  C  per cell: what each cell receives from its 4 neighbours           (kernel _pass_c)
  D  mixing: each row depends on the row below it, but only within its column, so one thread per column
     walks the rows in order                                           (kernel _pass_d)

Not bit-exact with the CPU step: the GPU compiler fuses multiply-adds (one rounding instead of two). Division
and sqrt are IEEE-rounded (no fastmath). tools/check_gpu.py compares it with dustsim_nb and times both.

Needs numba-cuda (`pip install "numba-cuda[cu12]"` in FromDust/.venv) and an NVIDIA GPU; available() says
whether it can run. numba-cuda 0.30.4 still uses np.row_stack, which numpy 2.5 removed: shimmed below.
"""
import math
import threading
import warnings
import numpy as np

warnings.filterwarnings('ignore', message='Grid size .* under-utilization')   # pass D: one thread per column, by design

if not hasattr(np, 'row_stack'):          # numba-cuda 0.30.4 registers an overload for it on import
    np.row_stack = np.vstack

try:
    from numba import cuda
    from numba.cuda import libdevice
    _IMPORT_ERROR = None
except Exception as e:                    # numba-cuda not installed
    cuda = None
    _IMPORT_ERROR = e

import dustsim_nb as _nb

f32 = np.float32
c_ = _nb                                  # constant indices (SEF, ..., RAMP0, WET) as in dustsim_nb
SEF, SET, SEM, SEWHM, SDF, SDT, SDM = c_.SEF, c_.SET, c_.SEM, c_.SEWHM, c_.SDF, c_.SDT, c_.SDM
TDF, WHTDF, WHTDT, TDT, WTM, LFM, WFM, LFT = c_.TDF, c_.WHTDF, c_.WHTDT, c_.TDT, c_.WTM, c_.LFM, c_.WFM, c_.LFT
THR_L, THR_R, THR_U, THR_D, KLAT, ESFST, RAMP0, WET = (c_.THR_L, c_.THR_R, c_.THR_U, c_.THR_D, c_.KLAT, c_.ESFST,
                                                       c_.RAMP0, c_.WET)

_reason = None


def available():
    """True if a CUDA GPU can run the step. why() gives the reason when not."""
    global _reason
    if _reason is None:
        if cuda is None:
            _reason = 'numba-cuda not installed (%s)' % _IMPORT_ERROR
        else:
            try:
                _reason = '' if cuda.is_available() else 'no CUDA GPU / driver found'
            except Exception as e:
                _reason = 'CUDA check failed: %s' % e
    return _reason == ''


def why():
    available()
    return _reason


if cuda is not None:
    @cuda.jit(device=True, inline=True)
    def _ramp(x, c, i):
        t = (x - c[i]) / c[i + 1]
        t = min(max(t, f32(0)), f32(1))
        return c[i + 2] + t * c[i + 3]

    @cuda.jit(cache=True)
    def _pass_a(T0, So0, W0, sed0, F, plants, blocking, c, T1, So1, H1, Sd1, Tm1, lava1):
        x, y = cuda.grid(2)
        N, M = T0.shape
        if y >= N or x >= M:
            return
        z = f32(0)
        w = W0[y, x]
        lava = w < z
        water = not lava
        H = abs(w)
        Sd = z if lava else sed0[y, x]
        Tm = sed0[y, x] if lava else z
        So = z if lava else So0[y, x]
        T = T0[y, x]
        sumf = f32(F[0, y, x] + F[1, y, x] + F[2, y, x] + F[3, y, x]) / f32(256)
        wet = water and H > c[WET]
        v = sumf / math.sqrt(H) if wet else z
        e = min(max(c[SEF] * (v - c[SET]), z), c[SEM])
        if not (wet and H <= c[SEWHM]):
            e = z
        e = min(e, So)
        if blocking[plants[y, x] & 15] != 0:
            e = z
        So = So - e; T = T - e; Sd = Sd + e; H = H + e
        d = min(max(c[SDF] * (c[SDT] - v) * Sd, z), c[SDM])
        d = max(d, Sd - H)
        d = min(d, Sd) if water else z
        So = So + d; T = T + d; Sd = Sd - d
        if water:
            H = max(H - d, z)
        k = c[TDF] + c[WHTDF] * max(z, c[WHTDT] - H)
        if lava and Tm >= c[TDT]:
            Tm = max(Tm - k, z)
        if lava and Tm <= c[WTM]:
            T = T + H; H = z; Tm = z; lava = False
        T1[y, x] = T; So1[y, x] = So; H1[y, x] = H; Sd1[y, x] = Sd; Tm1[y, x] = Tm; lava1[y, x] = lava

    @cuda.jit(cache=True)
    def _pass_b(T1, So1, H1, Sd1, Tm1, lava1, F, plants, blocking, c, Fq, T2, So2, Sd2, ratio2, outs, rem):
        x, y = cuda.grid(2)
        N, M = T1.shape
        if y >= N or x >= M:
            return
        z, one = f32(0), f32(1)
        H = H1[y, x]; T = T1[y, x]; Sd = Sd1[y, x]; lava = lava1[y, x]
        ratio = Sd / H if H > z else z
        if lava:
            damp = _ramp(Tm1[y, x], c, RAMP0)
            fluid = _ramp(Tm1[y, x], c, RAMP0 + 8)
            cap = c[LFM]
        else:
            damp = _ramp(ratio, c, RAMP0 + 4)
            fluid = _ramp(ratio, c, RAMP0 + 12)
            cap = c[WFM]
        S = T + H
        SL = T1[y, x - 1] + H1[y, x - 1] if x > 0 else z
        SR = T1[y, x + 1] + H1[y, x + 1] if x < M - 1 else z
        SU = T1[y + 1, x] + H1[y + 1, x] if y < N - 1 else z
        SD = T1[y - 1, x] + H1[y - 1, x] if y > 0 else z
        f0 = min(max(z, damp * (f32(F[0, y, x]) / f32(256)) + fluid * (S - SL)), cap)
        f1 = min(max(z, damp * (f32(F[1, y, x]) / f32(256)) + fluid * (S - SR)), cap)
        f2 = min(max(z, damp * (f32(F[2, y, x]) / f32(256)) + fluid * (S - SU)), cap)
        f3 = min(max(z, damp * (f32(F[3, y, x]) / f32(256)) + fluid * (S - SD)), cap)
        if lava and ((f0 + f1) + f2) + f3 < c[LFT]:
            f0 = z; f1 = z; f2 = z; f3 = z
        tot = ((f0 + f1) + f2) + f3
        if tot > H:
            s = H / tot
            f0 = f0 * s; f1 = f1 * s; f2 = f2 * s; f3 = f3 * s
        Fq[0, y, x] = np.int32(libdevice.rintf(f0 * f32(256)))
        Fq[1, y, x] = np.int32(libdevice.rintf(f1 * f32(256)))
        Fq[2, y, x] = np.int32(libdevice.rintf(f2 * f32(256)))
        Fq[3, y, x] = np.int32(libdevice.rintf(f3 * f32(256)))
        TL = T1[y, x - 1] if x > 0 else z
        TR = T1[y, x + 1] if x < M - 1 else z
        TU = T1[y + 1, x] if y < N - 1 else z
        TD = T1[y - 1, x] if y > 0 else z
        drop = c[KLAT] * ((T - TL) - c[THR_L])
        drop = max(drop, c[KLAT] * ((T - TR) - c[THR_R]))
        drop = max(drop, c[KLAT] * ((T - TU) - c[THR_U]))
        drop = max(drop, c[KLAT] * ((T - TD) - c[THR_D]))
        fs = ((f0 + f1) + f2) + f3
        share = fs / H if H > z else one
        if not share > c[ESFST]:
            share = z
        So = So1[y, x]
        lat = z if (lava or blocking[plants[y, x] & 15] != 0) else min(max(drop, z) * share, So)
        So = So - lat; T = T - lat
        HL = H + lat
        ratio = (Sd + lat) / HL if HL > z else z
        Sd = Sd + lat
        r = HL - fs
        if lava and abs(r) < f32(1e-6):
            r = z
        elif (not lava) and r < z:
            r = z
        T2[y, x] = T; So2[y, x] = So; Sd2[y, x] = Sd; ratio2[y, x] = ratio; outs[y, x] = fs; rem[y, x] = r

    @cuda.jit(cache=True)
    def _pass_c(Fq, lava1, Tm1, ratio2, Sd2, outs, rem, Sn, lv0, wv0, num0, fD, lin0):
        x, y = cuda.grid(2)
        N, M = Tm1.shape
        if y >= N or x >= M:
            return
        z = f32(0)
        sed_in = z
        lsum = z; wsum = z; hsum = z
        for kk in range(4):
            if kk == 0:
                ny = y; nx = x - 1; dr = 1
            elif kk == 1:
                ny = y; nx = x + 1; dr = 0
            elif kk == 2:
                ny = y + 1; nx = x; dr = 3
            else:
                ny = y - 1; nx = x; dr = 2
            if ny < 0 or ny >= N or nx < 0 or nx >= M:
                fin = z; nl = False; ntm = z; nr = z
            else:
                fin = f32(Fq[dr, ny, nx]) / f32(256)
                nl = lava1[ny, nx]; ntm = Tm1[ny, nx]; nr = ratio2[ny, nx]
            sq = libdevice.rintf(fin * (z if nl else nr) * f32(4096))
            sed_in = sed_in + sq
            if kk < 3:
                lsum = lsum + (fin if nl else z)
                wsum = wsum + (z if nl else fin)
                hsum = hsum + (fin * ntm if nl else z)
            else:
                fD[y, x] = fin if y > 0 else z
        lava = lava1[y, x]
        r = rem[y, x]
        Sn[y, x] = (z if lava else Sd2[y, x] - outs[y, x] * ratio2[y, x]) + sed_in / f32(4096)
        lv0[y, x] = (r if lava else z) + lsum
        lin0[y, x] = lsum
        wv0[y, x] = (z if lava else r) + wsum
        num0[y, x] = (r * Tm1[y, x] if lava else z) + hsum

    @cuda.jit(cache=True)
    def _pass_d(fD, lv0, lin0, wv0, num0, lava1, Sn, c, T2, Wn, C3):
        x = cuda.grid(1)
        N, M = fD.shape
        if x >= M:
            return
        z = f32(0)
        Tmax = c[WTM]
        bL = False
        bC3 = z
        for y in range(N):
            f = fD[y, x]
            lv = lv0[y, x] + (f if bL else z)
            lin = lin0[y, x] + (f if bL else z)
            wv = wv0[y, x] + (z if bL else f)
            bl = lv > z
            tn = (num0[y, x] + (f * bC3 if bL else z)) / (lv + wv) if bl else z
            old = lava1[y, x]
            if bl and tn <= Tmax:
                T2[y, x] = T2[y, x] + (((lv + lin) + wv) if old else lv)
                bl = False
            elif old and (not bl) and wv > z:
                T2[y, x] = T2[y, x] + ((lv + lin) + wv)
            cc = tn if bl else Sn[y, x]
            C3[y, x] = cc
            Wn[y, x] = -lv if bl else wv
            bL = bl
            bC3 = cc


class Scratch:
    """The step's in-between device arrays for one grid shape (passes A-C), owned by one caller: step_device
    with an own Scratch needs no lock (grid_gpu / resident_gpu keep one per DustView model)."""

    def __init__(self, N, M):
        e = lambda dt=f32: cuda.device_array((N, M), dt)
        self.shape = (N, M)
        self.T1, self.So1, self.H1, self.Sd1, self.Tm1 = e(), e(), e(), e(), e()
        self.lava1 = e(np.bool_)
        self.Sd2, self.ratio2, self.outs, self.rem = e(), e(), e(), e()
        self.Sn, self.lv0, self.wv0, self.num0, self.fD, self.lin0 = e(), e(), e(), e(), e(), e()


def step_device(T0, So0, W0, sed0, F, plants, blocking, c, T2, So2, Wn, C3, Fq, scratch, stream=0):
    """One step on device arrays, queued on stream (not synchronised): inputs T0 / So0 / W0 / sed0 (float32),
    F (4 x N x M int32 outflows), plants (uint32 component 6, erosion blocking), blocking (16 uint8 per plant
    type), c (dustsim_nb.constants); outputs T2 / So2 / Wn / C3 (float32) and Fq (int32 outflows), which must
    not be the inputs. The fixed band and the border ring are the caller's (grid_gpu)."""
    b = scratch
    N, M = T0.shape
    grid2 = ((M + BLOCK[0] - 1) // BLOCK[0], (N + BLOCK[1] - 1) // BLOCK[1])
    _pass_a[grid2, BLOCK, stream](T0, So0, W0, sed0, F, plants, blocking, c,
                                  b.T1, b.So1, b.H1, b.Sd1, b.Tm1, b.lava1)
    _pass_b[grid2, BLOCK, stream](b.T1, b.So1, b.H1, b.Sd1, b.Tm1, b.lava1, F, plants, blocking, c,
                                  Fq, T2, So2, b.Sd2, b.ratio2, b.outs, b.rem)
    _pass_c[grid2, BLOCK, stream](Fq, b.lava1, b.Tm1, b.ratio2, b.Sd2, b.outs, b.rem,
                                  b.Sn, b.lv0, b.wv0, b.num0, b.fD, b.lin0)
    _pass_d[(M + 63) // 64, 64, stream](b.fD, b.lv0, b.lin0, b.wv0, b.num0, b.lava1, b.Sn, c, T2, Wn, C3)


class _Buffers(Scratch):
    """Device arrays for one grid shape, allocated once and reused every tick (phase 1: step())."""

    def __init__(self, N, M):
        Scratch.__init__(self, N, M)
        e = lambda dt=f32: cuda.device_array((N, M), dt)
        self.stream = cuda.stream()
        self.T0, self.So0, self.W0, self.sed0 = e(), e(), e(), e()
        self.F = cuda.device_array((4, N, M), np.int32)
        self.plants = e(np.uint32)
        self.Fq = cuda.device_array((4, N, M), np.int32)
        self.T2, self.So2 = e(), e()
        self.Wn, self.C3 = e(), e()
        self.blocking = cuda.to_device(np.zeros(16, np.uint8))
        self.c = cuda.to_device(np.zeros(_nb.NCONST, f32))
        self.c_key = self.blk_key = self.plants_key = None
        # pinned host staging, so the copies run at full PCIe speed
        self.h_in = [cuda.pinned_array((N, M), f32) for _ in range(4)]
        self.h_F = cuda.pinned_array((4, N, M), np.int32)
        self.h_pl = cuda.pinned_array((N, M), np.uint32)
        self.h_out = [cuda.pinned_array((N, M), f32) for _ in range(4)]
        self.h_Fq = cuda.pinned_array((4, N, M), np.int32)


_BUF = {}
_ZERO_PLANTS = {}
BLOCK = (32, 8)


_LOCK = threading.Lock()   # one set of buffers per grid size, shared by every caller: one step at a time
                           # (DustView runs two model threads for a moment while a new map loads; without the
                           # lock their uploads / downloads interleaved and each map got parts of the other's grid)


def step(G, P):
    """Same as dustsim_nb.step (within float rounding), on the GPU. Returns fresh host arrays."""
    with _LOCK:
        return _step(G, P)


def _step(G, P):
    from dustsim import EROSION_BLOCKING
    N, M = G['T'].shape
    b = _BUF.get((N, M))
    if b is None:
        b = _BUF[(N, M)] = _Buffers(N, M)
    s = b.stream
    key = tuple(sorted((k, float(v)) for k, v in P.items() if isinstance(v, (int, float, np.floating))))
    if key != b.c_key:
        b.c.copy_to_device(_nb.constants(P), stream=s)
        b.c_key = key
    blk = EROSION_BLOCKING.tobytes()
    if blk != b.blk_key:
        b.blocking.copy_to_device(np.ascontiguousarray(EROSION_BLOCKING, np.uint8), stream=s)
        b.blk_key = blk
    for h, k, d in zip(b.h_in, ('T', 'soft', 'W', 'sed'), (b.T0, b.So0, b.W0, b.sed0)):
        h[...] = G[k]
        d.copy_to_device(h, stream=s)
    b.h_F[...] = G['F']
    b.F.copy_to_device(b.h_F, stream=s)
    pl = G.get('plants')
    if pl is None:
        if b.plants_key != 'zero':
            b.h_pl[...] = 0
            b.plants.copy_to_device(b.h_pl, stream=s)
            b.plants_key = 'zero'
    else:
        b.h_pl[...] = np.asarray(pl).view(np.uint32) if np.asarray(pl).dtype.itemsize == 4 else pl
        b.plants.copy_to_device(b.h_pl, stream=s)
        b.plants_key = None

    step_device(b.T0, b.So0, b.W0, b.sed0, b.F, b.plants, b.blocking, b.c, b.T2, b.So2, b.Wn, b.C3, b.Fq, b, s)

    for h, d in zip(b.h_out, (b.T2, b.So2, b.Wn, b.C3)):
        d.copy_to_host(h, stream=s)
    b.Fq.copy_to_host(b.h_Fq, stream=s)
    s.synchronize()
    T, So, W, C3 = (h.copy() for h in b.h_out)
    return {'T': T, 'soft': So, 'W': W, 'sed': C3, 'F': b.h_Fq.copy()}

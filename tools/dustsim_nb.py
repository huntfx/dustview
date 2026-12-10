"""Compiled (numba) version of dustsim.step_numpy: same rules, same float32 operations in the same
order, so the results are bit-identical (tools/check_nb.py compares the two; tools/compare_sim.py
compares with the game's DLL). Imported by dustsim.step when numba is available.

No fastmath: every float32 operation must round exactly as numpy does. Constants are passed as a
float32 array (a Python float literal would turn the arithmetic into float64 under numba).
Passes: A = Step1 per cell (erosion / deposit, lava cooling / solidifying); B = outflows, lateral
erosion; C = what each cell receives from its neighbours; D = the row-by-row lava/water mixing
(each row depends on the row below, so it runs in order).
"""
import numba
import numpy as np

f32 = np.float32

_SCALARS = ['SoftGroundErosionFactor', 'SoftGroundErosionThreshold', 'SoftGroundErosionMax',
            'SoftGroundErosionWaterHeightMax', 'SedimentDepotFactor', 'SedimentDepotThreshold',
            'SedimentDepotMax', 'TemperatureDampingFactor', 'WaterHeightTemperatureDampingFactor',
            'WaterHeightTemperatureDampingThreshold', 'TemperatureDampingThreshold', 'WaterTemperatureMax',
            'LavaFluxMask', 'WaterFluxMask', 'LavaFluxThreshold',
            'LateralErosionSlopeThresholdLeft', 'LateralErosionSlopeThresholdRight',
            'LateralErosionSlopeThresholdUp', 'LateralErosionSlopeThresholdDown',
            'ErosionSumFluxSumFactor', 'ErosionSumFluxSumThreshold']
_RAMPS = [('LavaFluxDampingThresholdMin', 'LavaFluxDampingThresholdMax', 'LavaFluxDampingMin', 'LavaFluxDampingMax'),
          ('SedimentRatioThreshold0', 'SedimentRatioThreshold1', 'WaterFluxDamping', 'WaterFluxDampingMin'),
          ('LavaFluidityThreshold0', 'LavaFluidityThreshold1', 'LavaFluidityValue0', 'LavaFluidityValue1'),
          ('SedimentRatioThreshold0', 'SedimentRatioThreshold1', 'WaterFluidity', 'WaterFluidityMin')]
# indices into the constant array
(SEF, SET, SEM, SEWHM, SDF, SDT, SDM, TDF, WHTDF, WHTDT, TDT, WTM, LFM, WFM, LFT,
 THR_L, THR_R, THR_U, THR_D, KLAT, ESFST) = range(21)
RAMP0 = 21      # 4 ramps x (x0, x1 - x0, y0, y1 - y0): lava damping, water damping, lava fluidity, water fluidity
WET = RAMP0 + 16
NCONST = WET + 1


def constants(P):
    """Parameter dict -> float32 constant array, rounded exactly as dustsim.step_numpy's numpy
    expressions round them (ramp: (x1 - x0) and (y1 - y0) in double, then float32)."""
    c = np.zeros(NCONST, f32)
    for i, n in enumerate(_SCALARS):
        c[i] = P[n]
    for j, (a, b, ya, yb) in enumerate(_RAMPS):
        x0, x1, y0, y1 = float(P[a]), float(P[b]), float(P[ya]), float(P[yb])
        c[RAMP0 + 4 * j:RAMP0 + 4 * j + 4] = (x0, x1 - x0, y0, y1 - y0)
    c[WET] = 1 / 255
    return c


@numba.njit(inline='always')
def _ramp(x, c, i):
    t = (x - c[i]) / c[i + 1]
    t = min(max(t, f32(0)), f32(1))
    return c[i + 2] + t * c[i + 3]


@numba.njit(parallel=True, nogil=True, cache=True)     # nogil: DustView's window keeps drawing meanwhile
def _step(T0, So0, W0, sed0, F, plants, blocking, c):
    N, M = T0.shape
    z, one = f32(0), f32(1)
    T1 = np.empty_like(T0); So1 = np.empty_like(T0); H1 = np.empty_like(T0)
    Sd1 = np.empty_like(T0); Tm1 = np.empty_like(T0); lava1 = np.empty((N, M), np.bool_)

    # ---------------- A: Step1 (water: erosion and deposit; lava: cooling and solidifying)
    for y in numba.prange(N):
        for x in range(M):
            w = W0[y, x]
            lava = w < z
            water = not lava
            H = abs(w)
            Sd = z if lava else sed0[y, x]
            Tm = sed0[y, x] if lava else z
            So = z if lava else So0[y, x]               # lava turns the sand under it into rock (DLL)
            T = T0[y, x]
            sumf = f32(F[0, y, x] + F[1, y, x] + F[2, y, x] + F[3, y, x]) / f32(256)
            wet = water and H > c[WET]
            v = sumf / np.sqrt(H) if wet else z
            e = min(max(c[SEF] * (v - c[SET]), z), c[SEM])
            if not (wet and H <= c[SEWHM]):
                e = z
            e = min(e, So)
            if blocking[plants[y, x] & 15] != 0:            # erosion-blocking plant (dustsim.EROSION_BLOCKING)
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
            if lava and Tm <= c[WTM]:                           # solidifies
                T = T + H; H = z; Tm = z; lava = False
            T1[y, x] = T; So1[y, x] = So; H1[y, x] = H; Sd1[y, x] = Sd; Tm1[y, x] = Tm; lava1[y, x] = lava

    # ---------------- B: outflows (each cell with its own material's parameters), lateral erosion
    Fq = np.empty((4, N, M), np.int32)
    T2 = np.empty_like(T0); So2 = np.empty_like(T0); Sd2 = np.empty_like(T0)
    ratio2 = np.empty_like(T0); outs = np.empty_like(T0); rem = np.empty_like(T0)
    for y in numba.prange(N):
        for x in range(M):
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
            # neighbours L (x-1), R (x+1), U (y+1), D (y-1); 0 outside the grid
            SL = T1[y, x - 1] + H1[y, x - 1] if x > 0 else z
            SR = T1[y, x + 1] + H1[y, x + 1] if x < M - 1 else z
            SU = T1[y + 1, x] + H1[y + 1, x] if y < N - 1 else z
            SD = T1[y - 1, x] + H1[y - 1, x] if y > 0 else z
            f0 = min(max(z, damp * (f32(F[0, y, x]) / f32(256)) + fluid * (S - SL)), cap)
            f1 = min(max(z, damp * (f32(F[1, y, x]) / f32(256)) + fluid * (S - SR)), cap)
            f2 = min(max(z, damp * (f32(F[2, y, x]) / f32(256)) + fluid * (S - SU)), cap)
            f3 = min(max(z, damp * (f32(F[3, y, x]) / f32(256)) + fluid * (S - SD)), cap)
            if lava and ((f0 + f1) + f2) + f3 < c[LFT]:         # lava yield: too little push, no flow
                f0 = z; f1 = z; f2 = z; f3 = z
            tot = ((f0 + f1) + f2) + f3
            if tot > H:
                s = H / tot
                f0 = f0 * s; f1 = f1 * s; f2 = f2 * s; f3 = f3 * s
            Fq[0, y, x] = np.int32(np.rint(f0 * f32(256)))
            Fq[1, y, x] = np.int32(np.rint(f1 * f32(256)))
            Fq[2, y, x] = np.int32(np.rint(f2 * f32(256)))
            Fq[3, y, x] = np.int32(np.rint(f3 * f32(256)))
            # lateral erosion (sand slumping into mud), water / dry cells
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
            lat = z if lava or blocking[plants[y, x] & 15] != 0 else min(max(drop, z) * share, So)
            So = So - lat; T = T - lat
            HL = H + lat
            ratio = (Sd + lat) / HL if HL > z else z
            Sd = Sd + lat
            r = HL - fs                                          # what stays in the cell
            if lava and abs(r) < f32(1e-6):
                r = z
            elif not lava and r < z:                     # drained water's negative float leftover (see dustsim)
                r = z
            T2[y, x] = T; So2[y, x] = So; Sd2[y, x] = Sd; ratio2[y, x] = ratio; outs[y, x] = fs; rem[y, x] = r

    # ---------------- C: what each cell receives (from neighbour n, through n's outflow towards it)
    Sn = np.empty_like(T0); lv0 = np.empty_like(T0); wv0 = np.empty_like(T0)
    num0 = np.empty_like(T0); fD = np.empty_like(T0); lin0 = np.empty_like(T0)
    for yp in numba.prange(N):
        y = np.int64(yp)                 # (prange's index is unsigned: y - 1 would become float)
        for x in range(M):
            sed_in = z
            lsum = z; wsum = z; hsum = z
            for kk in range(4):          # L, R, U, D: neighbour and its direction towards this cell
                if kk == 0:
                    ny, nx, dr = y, x - 1, 1
                elif kk == 1:
                    ny, nx, dr = y, x + 1, 0
                elif kk == 2:
                    ny, nx, dr = y + 1, x, 3
                else:
                    ny, nx, dr = y - 1, x, 2
                if ny < 0 or ny >= N or nx < 0 or nx >= M:
                    fin = z; nl = False; ntm = z; nr = z
                else:
                    fin = f32(Fq[dr, ny, nx]) / f32(256)
                    nl = lava1[ny, nx]; ntm = Tm1[ny, nx]; nr = ratio2[ny, nx]
                sq = np.rint(fin * (z if nl else nr) * f32(4096))
                sed_in = sed_in + sq
                if kk < 3:
                    lsum = lsum + (fin if nl else z)
                    wsum = wsum + (z if nl else fin)
                    hsum = hsum + (fin * ntm if nl else z)
                else:
                    fD[y, x] = fin if (y > 0) else z     # inflow from row y - 1 (any fluid)
            lava = lava1[y, x]
            r = rem[y, x]
            Sn[y, x] = (z if lava else Sd2[y, x] - outs[y, x] * ratio2[y, x]) + sed_in / f32(4096)
            lv0[y, x] = (r if lava else z) + lsum
            lin0[y, x] = lsum                                 # lava inflow from 3 sides
            wv0[y, x] = (z if lava else r) + wsum
            num0[y, x] = (r * Tm1[y, x] if lava else z) + hsum

    # ---------------- D: mixing, row by row (inflow from row y - 1 classified by its NEW state)
    Tmax = c[WTM]
    Wn = np.empty_like(T0); C3 = np.empty_like(T0)
    below_lava = np.zeros(M, np.bool_); below_C3 = np.zeros(M, f32)
    for y in range(N):
        for x in range(M):
            f = fD[y, x]
            bL = below_lava[x]
            lv = lv0[y, x] + (f if bL else z)
            lin = lin0[y, x] + (f if bL else z)
            wv = wv0[y, x] + (z if bL else f)
            bl = lv > z
            tn = (num0[y, x] + (f * below_C3[x] if bL else z)) / (lv + wv) if bl else z
            old = lava1[y, x]                            # the cell was lava at the start of the step
            if bl and tn <= Tmax:                       # diluted below WaterTemperatureMax: hardens
                T2[y, x] = T2[y, x] + (((lv + lin) + wv) if old else lv)   # was lava: + inflow again + water (DLL)
                bl = False
            elif old and not bl and wv > z:             # its lava all left and water came in: hardens too
                T2[y, x] = T2[y, x] + ((lv + lin) + wv)
            C3[y, x] = tn if bl else Sn[y, x]
            Wn[y, x] = -lv if bl else wv
            below_lava[x] = bl
            below_C3[x] = C3[y, x]
    return T2, So2, Wn, C3, Fq


_CONST_CACHE = {}
_NO_PLANTS = np.zeros((512, 512), np.uint32)


def step(G, P):
    """Same as dustsim.step_numpy (bit-identical), compiled."""
    key = tuple(sorted((k, float(v)) for k, v in P.items() if isinstance(v, (int, float, np.floating))))
    c = _CONST_CACHE.get(key)
    if c is None:
        c = _CONST_CACHE[key] = constants(P)
    a = lambda k: np.ascontiguousarray(G[k], f32)
    pl = G.get('plants')                               # grid component 6: erosion-blocking plant types, looked up per cell
    pl = _NO_PLANTS if pl is None else np.ascontiguousarray(pl).view(np.uint32)
    from dustsim import EROSION_BLOCKING
    T, So, W, sed, F = _step(a('T'), a('soft'), a('W'), a('sed'), np.ascontiguousarray(G['F'], np.int32), pl,
                             EROSION_BLOCKING, c)
    return {'T': T, 'soft': So, 'W': W, 'sed': sed, 'F': F}


# ---------------------------------------------------------------- springs, vents, drains (dustsim.fluid_modifier,
# dustsim.apply_sources, dustsim.ground_at / update_bury). Compiled 2026-12-10, replacing numpy / Python versions;
# bit-identical to them (random grids, every modifier kind; 300 ticks of Map 5 and Map 9), except the sign bit of
# NaN results. Map 5 at its start: 3.6 ms -> 0.3 ms a tick; in a running DustView ~1 ms, almost all of it the
# cell updates themselves (~35 active springs of up to 7,400 cells). np.maximum / np.minimum semantics kept.

@numba.njit(inline='always')
def _npmax(a, b):
    return a if (a >= b or a != a) else b


@numba.njit(inline='always')
def _npmin(a, b):
    return a if (a <= b or a != a) else b


@numba.njit(nogil=True, cache=True)
def fluid_modifier(W, Sd, T, F, ys, xs, rate, sediment, temperature, E, Tmax):
    """kModifier_Fluid on the cells ys, xs (rules in dustsim.fluid_modifier). rate, sediment,
    temperature, E, Tmax are float32; W, Sd, T float32 grids, F the int outflows (4, N, N)."""
    z = np.float32(0.0)
    one = np.float32(1.0)
    for i in range(ys.shape[0]):
        y, x = ys[i], xs[i]
        w, s0 = W[y, x], Sd[y, x]
        if temperature <= z:
            if rate > z:                                            # AddWater
                if w > z:
                    W[y, x] = w + rate
                    Sd[y, x] = _npmin(s0 + rate * sediment, w)
                elif w == z:
                    W[y, x] = rate
                else:                                               # lava (or NaN, kept as the numpy version did)
                    lava = w < z
                    d = -w
                    cooled = s0 - E * rate / (d if lava else one)
                    if lava and cooled <= Tmax:                     # hardens, becomes water
                        T[y, x] = T[y, x] + d
                        W[y, x] = d + _npmax(z, E * rate - s0 * d)
                        Sd[y, x] = z
                    else:
                        Sd[y, x] = cooled
            else:                                                   # RemoveWater
                if w > z:
                    W[y, x] = _npmax(w + rate, z)
                    if sediment != z:
                        Sd[y, x] = _npmax(s0 + rate * sediment, z)
        else:
            if rate > z:                                            # AddLava
                if w > z:
                    h = w * E / temperature
                    if h <= rate:
                        T[y, x] = T[y, x] + h
                        W[y, x] = -(rate - h)
                        Sd[y, x] = temperature
                    else:
                        T[y, x] = T[y, x] + rate
                        W[y, x] = w - rate * temperature / E
                    for k in range(F.shape[0]):
                        F[k, y, x] = 0
                else:
                    W[y, x] = -(_npmax(-w, z) + rate)
                    Sd[y, x] = temperature
            else:                                                   # RemoveLava
                if w < z:
                    left = _npmax(-w + rate, z)
                    if left == z:
                        W[y, x] = z
                        Sd[y, x] = z
                    else:
                        W[y, x] = -left


@numba.njit(nogil=True, cache=True)
def apply_sources(W, Sd, T, F, ys, xs, starts, rates, seds, temps, E, Tmax):
    """fluid_modifier for each source k on cells starts[k]:starts[k + 1], in list order."""
    for k in range(rates.shape[0]):
        a, b = starts[k], starts[k + 1]
        fluid_modifier(W, Sd, T, F, ys[a:b], xs[a:b], rates[k], seds[k], temps[k], E, Tmax)


@numba.njit(inline='always')
def _cell_centre(c):
    return np.float64(np.float32(np.float32(c) * np.float32(1.5) + np.float32(0.75)) + np.float32(-384.0))


@numba.njit(inline='always')
def _corner(T, r0, r1, c0, c1):
    return (T[r0, c0] + T[r0, c1] + (T[r1, c0] + T[r1, c1])) * np.float32(0.25)


@numba.njit(inline='always')
def _fu(t):
    return min(max((t - 0.033203125) * 30.117647, 0.0), 1.0)


@numba.njit(nogil=True, cache=True)
def ground_at(T, x, y, g, s, border):
    """dustsim.ground_at (rules there); g, s = border hard ground / water surface, used if border."""
    f = np.float32
    c = min(max(int(f(f(x) - f(-384.0)) * f(2 / 3)), 0), 511)
    r = min(max(int(f(f(y) - f(-384.0)) * f(2 / 3)), 0), 511)
    lo, hi = 34, 477
    if r < lo:
        r0, r2 = lo, lo + 1
    else:
        r0, r2 = r - 1, (r if r > hi else r + 1)
    if c < lo:
        c0, c2 = lo, lo + 1
    else:
        c0, c2 = c - 1, (c if c > hi else c + 1)
    A = np.float64(_corner(T, r0, r, c0, c))
    B = np.float64(_corner(T, r0, r, c, c2))
    C = np.float64(_corner(T, r, r2, c0, c))
    D = np.float64(_corner(T, r, r2, c, c2))
    u = (x - (_cell_centre(c) - 0.75)) / 1.5
    v = (y - (_cell_centre(r) - 0.75)) / 1.5
    if (c + r) & 1:                                       # diagonal A-D
        H = A + u * (B - A) + v * (D - B) if u >= v else A + v * (C - A) + u * (D - C)
    elif u + v >= 1:                                      # triangle B C D
        H = D + (1 - u) * (C - D) + (1 - v) * (B - D)
    else:                                                 # triangle A B C
        H = A + u * (B - A) + v * (C - A)
    uu = min(max(x + 384.0 - 0.75, 0.0), 768.0) / 768.0
    vv = min(max(y + 384.0 - 0.75, 0.0), 768.0) / 768.0
    w = _fu(uu) * _fu(1 - uu) * _fu(vv) * _fu(1 - vv)
    w = w * w
    if w >= 1.0 or not border:
        return H
    return max(g + (H - g) * w, s + (H - s) * w)


@numba.njit(nogil=True, cache=True)
def bury(T, xs, ys, zs, modes, thr, g, s, border):
    """The bury rule (dustsim.update_bury) for sources with a height, mode 0 or 1. Returns the activities;
    lowers zs in place for mode 0 as the game does."""
    act = np.empty(xs.shape[0])
    for k in range(xs.shape[0]):
        h = ground_at(T, xs[k], ys[k], g, s, border)
        if modes[k] == 0:
            if 0 < h < zs[k]:
                zs[k] = h
            z = zs[k]
        else:
            z = zs[k] + h
        t = thr[k]
        act[k] = 1.0 - min(max(h - z, 0.0), t) / t if t > 0 else 1.0
    return act

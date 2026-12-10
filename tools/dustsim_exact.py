"""The game's water / sand / lava step in the DLL's own float32 operation order (numba).

Same rules as dustsim_nb.py, but every operation follows the order read from the DLL with
tools/sse_trace.py (Step1, Step2_split, Step4 of SimulatorWaterIterator; findings/water-lava-sim.md
"Bit-exact step"), including the approximate instructions: rcpps with one Newton step wherever the
DLL divides, and an unrefined rsqrtps for the erosion speed, reproduced from this CPU's tables
(tools/approx.py). Aim: bit-identical to the DLL on the PC the tables were made on.

Main differences from dustsim_nb (the older model): the depth is rebuilt from the surface each step
(max((ground + |fluid|) - ground, 0)); ramps are clamp((x - threshold) * scale, min, max) with the
ConstParam values; the outflow scale is min(depth * rcp(total), 1) whenever the total passes the
lava yield (0 for water); outflows summed (D + U) + (R + L); fluid after the step = total - the
other material's inflow; sediment only leaves when the outflow sum passes
SedimentTransportThreshold; the left neighbour's lava temperature reaches the first cell of each
16-cell block rounded to 1/256.

Usage: dustsim.step(..., exact=True) or dustsim_exact.step(G, P); compare_sim.py --exact.
"""
import numba
import numpy as np

import approx

f32 = np.float32

# ---------------------------------------------------------------- ConstParam (as the DLL builds it)
(C_WFD_T, C_WFD_S, C_WFD_MIN, C_WFD_MAX, C_WFL_T, C_WFL_S, C_WFL_MIN, C_WFL_MAX,
 C_SE_TF, C_SE_F, C_ST_T, C_ST_F, C_SD_TF, C_SD_F, C_LFT, C_WTM, C_SEM, C_SDM,
 C_TDT, C_TDF, C_WFS, C_LFS, C_WFM, C_LFM, C_LFD_MIN, C_LFD_MAX, C_SEWHM,
 C_LAT0, C_LAT1, C_LAT2, C_LAT3, C_LTH_L, C_LTH_R, C_LTH_U, C_LTH_D,
 C_WHTDT, C_WHTDF, C_LFL_T, C_LFL_S, C_LFL_MIN, C_LFL_MAX, C_LFD_RANGE, C_LFD_TMIN, C_R255,
 NCONST) = range(45)


def rcpn(x):
    """The DLL's refined reciprocal of a float32 scalar: r = rcpps(x); ((1 - r * x) * r) + r."""
    x = f32(x)
    r = approx.rcp_array(np.array([x], f32))[0]
    return f32(f32(f32(f32(1) - f32(r * x)) * r) + r)


def constants(P):
    """Parameter dict -> float32 ConstParam values, computed in the DLL's order
    (GalileoSimulatorWater_9_9.dll ConstParam constructor, traced 2026-12-04)."""
    p = lambda n: f32(P[n])
    c = np.zeros(NCONST, f32)
    P0, P1, P8, P9, P10, P11 = (p('WaterFluxDamping'), p('WaterFluidity'), p('SedimentRatioThreshold0'),
                                p('SedimentRatioThreshold1'), p('WaterFluxDampingMin'), p('WaterFluidityMin'))
    r98 = rcpn(P9 - P8) if P8 < P9 else f32(0)
    r0 = rcpn(P0 - P10) if P10 < P0 else f32(0)
    r1 = rcpn(P1 - P11) if P11 < P1 else f32(0)
    c[C_WFD_T] = f32(r0 * f32(f32(P9 - P8) * P10)) + P9
    c[C_WFD_S] = f32(P0 - P10) * r98
    c[C_WFD_MIN], c[C_WFD_MAX] = P10, P0
    c[C_WFL_T] = f32(r1 * f32(f32(P9 - P8) * P11)) + P9
    c[C_WFL_S] = f32(P1 - P11) * r98
    c[C_WFL_MIN], c[C_WFL_MAX] = P11, P1
    c[C_SE_TF] = f32(-p('SoftGroundErosionFactor')) * p('SoftGroundErosionThreshold')
    c[C_SE_F] = p('SoftGroundErosionFactor')
    c[C_ST_T] = max(p('SedimentTransportThreshold'), f32(2.0 ** -16))      # (1 << 0) x 2^-16
    c[C_ST_F] = p('SedimentTransportFactor')
    c[C_SD_TF] = p('SedimentDepotFactor') * p('SedimentDepotThreshold')
    c[C_SD_F] = p('SedimentDepotFactor')
    c[C_LFT], c[C_WTM], c[C_SEM], c[C_SDM] = (p('LavaFluxThreshold'), p('WaterTemperatureMax'),
                                              p('SoftGroundErosionMax'), p('SedimentDepotMax'))
    c[C_TDT], c[C_TDF] = p('TemperatureDampingThreshold'), p('TemperatureDampingFactor')
    c[C_WFS], c[C_LFS] = p('WaterFluxScale'), p('LavaFluxScale')
    c[C_WFM], c[C_LFM] = p('WaterFluxMask'), p('LavaFluxMask')
    c[C_LFD_MIN], c[C_LFD_MAX] = p('LavaFluxDampingMin'), p('LavaFluxDampingMax')
    c[C_SEWHM] = p('SoftGroundErosionWaterHeightMax')
    th = [p('LateralErosionSlopeThreshold' + s) for s in ('Left', 'Right', 'Up', 'Down')]
    smax = max(max(th[0], th[1]), max(th[2], th[3]))
    c[C_LAT0] = f32(-p('ErosionSumFluxSumFactor')) * smax
    c[C_LAT1] = p('ErosionSumFluxSumFactor')
    c[C_LAT2] = p('LateralErosionWaterHeightThreshold')
    c[C_LAT3] = p('ErosionSumFluxSumThreshold')
    c[C_LTH_L], c[C_LTH_R], c[C_LTH_U], c[C_LTH_D] = [smax - t for t in th]
    c[C_WHTDT], c[C_WHTDF] = p('WaterHeightTemperatureDampingThreshold'), p('WaterHeightTemperatureDampingFactor')
    P12, P13, P14, P15 = (p('LavaFluidityThreshold0'), p('LavaFluidityValue0'), p('LavaFluidityThreshold1'),
                          p('LavaFluidityValue1'))
    r1513 = rcpn(P15 - P13) if P13 < P15 else f32(0)
    r1412 = rcpn(P14 - P12) if P12 < P14 else f32(0)
    c[C_LFL_T] = P12 - f32(r1513 * f32(f32(P14 - P12) * P13))
    c[C_LFL_S] = r1412 * f32(P15 - P13)
    c[C_LFL_MIN], c[C_LFL_MAX] = P13, P15
    c[C_LFD_RANGE] = rcpn(p('LavaFluxDampingThresholdMax') - p('LavaFluxDampingThresholdMin')) * \
        f32(p('LavaFluxDampingMax') - p('LavaFluxDampingMin'))
    c[C_LFD_TMIN] = p('LavaFluxDampingThresholdMin')
    c[C_R255] = rcpn(f32(255))
    return c


# ---------------------------------------------------------------- the step
@numba.njit(inline='always')
def _rcpn(x, rt):
    r = approx.rcpps(x, rt)
    return ((f32(1) - r * x) * r) + r


@numba.njit(parallel=True, nogil=True, cache=True)
def _step(T0, So0, W0, sed0, F, plants, blocking, c, rt, st, quant_left):
    N, M = T0.shape
    z, one = f32(0), f32(1)
    i256 = f32(1 / 256)
    # ---------------- A: Step1
    T1 = np.empty_like(T0); So1 = np.empty_like(T0); H1 = np.empty_like(T0)
    Sd1 = np.empty_like(T0); lava1 = np.empty((N, M), np.bool_)
    for y in numba.prange(N):
        for x in range(M):
            w = W0[y, x]
            lava = w < z
            T = T0[y, x]
            S = T + abs(w)
            H = max(S - T, z)
            Tm = sed0[y, x] if lava else z
            k = (c[C_WHTDF] * max(c[C_WHTDT] - H, z)) + c[C_TDF]
            Tm1 = max(Tm - (z if Tm < c[C_TDT] else k), z)
            still = c[C_WTM] < Tm1
            solid = lava and not still
            H57 = z if solid else H
            fsum = f32(F[0, y, x] + F[1, y, x] + F[2, y, x] + F[3, y, x]) * i256
            v = fsum * (approx.rsqrtps(H57, st) if c[C_R255] < H57 else z)
            So = z if lava else So0[y, x]
            e = min(max((c[C_SE_F] * v) + c[C_SE_TF], z), c[C_SEM])
            if c[C_SEWHM] < H57 or blocking[plants[y, x] & 15] != 0:
                e = z
            e = min(e, So)
            Sd = (z if lava else sed0[y, x]) + e
            Hp = H57 + e
            d = max(Sd - Hp, min(min(max((c[C_SD_TF] - (c[C_SD_F] * v)) * Sd, z), c[C_SDM]), Sd))
            So1[y, x] = (So - e) + d
            T1[y, x] = d + (((H if solid else z) + T) - e)
            H1[y, x] = max(Hp - d, z)
            lava1[y, x] = still
            Sd1[y, x] = Tm1 if still else max(Sd - d, z)

    # ---------------- B: Step2 (outflows, lateral erosion), per cell with its Step1 neighbours
    Fq = np.empty((4, N, M), np.int32)
    T2 = np.empty_like(T0); So2 = np.empty_like(T0); HL2 = np.empty_like(T0); Sd2 = np.empty_like(T0)
    fs2 = np.empty_like(T0); conc2 = np.empty_like(T0)
    for y in numba.prange(N):
        for x in range(M):
            T = T1[y, x]; H = H1[y, x]; lava = lava1[y, x]; sd = Sd1[y, x]
            S = H + T
            SL = H1[y, x - 1] + T1[y, x - 1] if x > 0 else z
            SR = H1[y, x + 1] + T1[y, x + 1] if x < M - 1 else z
            SU = H1[y + 1, x] + T1[y + 1, x] if y < N - 1 else z
            SD = H1[y - 1, x] + T1[y - 1, x] if y > 0 else z
            rH = _rcpn(H, rt) if z < H else z
            if lava:
                tm = sd
                damp = min(max(((tm - c[C_LFD_TMIN]) * c[C_LFD_RANGE]) + c[C_LFD_MIN], c[C_LFD_MIN]), c[C_LFD_MAX])
                fluid = min(max((tm - c[C_LFL_T]) * c[C_LFL_S], c[C_LFL_MIN]), c[C_LFL_MAX]) * c[C_LFS]
                cap = c[C_LFM]
            else:
                ratio = rH * sd
                damp = min(max((c[C_WFD_T] - ratio) * c[C_WFD_S], c[C_WFD_MIN]), c[C_WFD_MAX])
                fluid = min(max((c[C_WFL_T] - ratio) * c[C_WFL_S], c[C_WFL_MIN]), c[C_WFL_MAX]) * c[C_WFS]
                cap = c[C_WFM]
            fD = min(max((damp * (f32(F[3, y, x]) * i256)) + (fluid * (S - SD)), z), cap)
            fU = min(max((damp * (f32(F[2, y, x]) * i256)) - (fluid * (SU - S)), z), cap)
            fR = min(max((damp * (f32(F[1, y, x]) * i256)) + (fluid * (S - SR)), z), cap)
            fL = min(max((damp * (f32(F[0, y, x]) * i256)) + (fluid * (S - SL)), z), cap)
            tot = (fD + fU) + (fR + fL)
            thr = c[C_LFT] if lava else z
            s = min(_rcpn(tot, rt) * H, one) if thr < tot else z
            fL = min(s * fL, f32(255)); fR = min(s * fR, f32(255))
            fU = min(s * fU, f32(255)); fD = min(s * fD, f32(255))
            Fq[0, y, x] = np.int32(np.rint(fL * f32(256)))
            Fq[1, y, x] = np.int32(np.rint(fR * f32(256)))
            Fq[2, y, x] = np.int32(np.rint(fU * f32(256)))
            Fq[3, y, x] = np.int32(np.rint(fD * f32(256)))
            fs = (fR + fL) + (fD + fU)
            # lateral erosion: neighbours count if their depth > LateralErosionWaterHeightThreshold
            TL = T1[y, x - 1] if x > 0 else z
            TR = T1[y, x + 1] if x < M - 1 else z
            TU = T1[y + 1, x] if y < N - 1 else z
            TD = T1[y - 1, x] if y > 0 else z
            HU = H1[y + 1, x] if y < N - 1 else z
            HD = H1[y - 1, x] if y > 0 else z
            cL = ((T - TL) + c[C_LTH_L]) if (TL + c[C_LAT2]) < SL else z
            cR = ((T - TR) + c[C_LTH_R]) if (TR + c[C_LAT2]) < SR else z
            cD = ((T - TD) + c[C_LTH_D]) if c[C_LAT2] < HD else z
            cU = (c[C_LTH_U] + (T - TU)) if c[C_LAT2] < HU else z
            m = max(max(max(cL, cR), cD), cU)
            drop = max((m * c[C_LAT1]) + c[C_LAT0], z)
            if z < H:
                sh = rH * fs
                sh = sh if c[C_LAT3] < sh else z
            else:
                sh = one
            So = So1[y, x]
            lat = z if blocking[plants[y, x] & 15] != 0 else min(sh * drop, So)
            T2[y, x] = T - lat
            So2[y, x] = So - lat
            HL = lat + H
            HL2[y, x] = HL
            sdn = sd if lava else sd + lat
            Sd2[y, x] = sdn
            fs2[y, x] = fs
            # sediment concentration leaving with the outflows (Step4)
            conc2[y, x] = (c[C_ST_F] * (sdn * _rcpn(HL, rt))) if (not lava and c[C_ST_T] < fs) else z

    # ---------------- C: Step4 parts that do not depend on row y - 1's new state
    rem = np.empty_like(T0); fin = np.empty((4, N, M), np.float32); hpart = np.empty_like(T0)
    hLR = np.empty_like(T0); lLR = np.empty_like(T0); fA = np.empty_like(T0); lA = np.empty((N, M), np.bool_)
    tmA = np.empty_like(T0); pk = np.zeros((N, M), np.int32); sedp = np.empty_like(T0)
    for yp in numba.prange(N):
        y = np.int64(yp)
        for x in range(M):
            r = HL2[y, x] - fs2[y, x]
            rem[y, x] = r
            # inflows (stored outflows of the neighbours towards this cell)
            fA_ = f32(Fq[3, y + 1, x]) * i256 if y < N - 1 else z        # from y + 1 (its D)
            fB_ = f32(Fq[2, y - 1, x]) * i256 if y > 0 else z            # from y - 1 (its U)
            fL_ = f32(Fq[1, y, x - 1]) * i256 if x > 0 else z            # from x - 1 (its R)
            fR_ = f32(Fq[0, y, x + 1]) * i256 if x < M - 1 else z        # from x + 1 (its L)
            fin[0, y, x] = fA_; fin[1, y, x] = fB_; fin[2, y, x] = fL_; fin[3, y, x] = fR_
            lavA = lava1[y + 1, x] if y < N - 1 else False
            fA[y, x] = fA_; lA[y, x] = lavA
            tmA[y, x] = Sd2[y + 1, x] if lavA else z
            lavL = lava1[y, x - 1] if x > 0 else False
            lavR = lava1[y, x + 1] if x < M - 1 else False
            tmL = Sd2[y, x - 1] if lavL else z
            if quant_left and (x % 16) == 0:                        # first cell of a 16-cell block
                tmL = f32(np.rint(tmL * f32(256))) * i256
            hL = tmL * fL_
            hR = (Sd2[y, x + 1] if lavR else z) * fR_
            hLR[y, x] = hL + hR
            lLR[y, x] = (fL_ if (c[C_WTM] * fL_) < hL else z) + (fR_ if (fR_ * c[C_WTM]) < hR else z)
            hpart[y, x] = (Sd2[y, x] if lava1[y, x] else z) * r
            # sediment: what stays, and the packets arriving from the four neighbours (1/4096 units,
            # 16-bit words in the DLL)
            sedp[y, x] = max((z if lava1[y, x] else Sd2[y, x]) - (fs2[y, x] * conc2[y, x]), z)
            p = np.int32(0)
            if y < N - 1:
                p += np.int32(np.rint((conc2[y + 1, x] * fA_) * f32(4096))) & 0xFFFF
            if y > 0:
                p += np.int32(np.rint((conc2[y - 1, x] * fB_) * f32(4096))) & 0xFFFF
            if x > 0:
                p += np.int32(np.rint((conc2[y, x - 1] * fL_) * f32(4096))) & 0xFFFF
            if x < M - 1:
                p += np.int32(np.rint((conc2[y, x + 1] * fR_) * f32(4096))) & 0xFFFF
            pk[y, x] = p

    # ---------------- D: Step4, row by row (inflow from row y - 1 classified by its new state)
    Wn = np.empty_like(T0); C3 = np.empty_like(T0)
    eps = f32(2.0 ** -15)
    WTM = c[C_WTM]
    newlava = np.zeros((N, M), np.bool_)
    for y in range(N):
        for x in range(M):
            r = rem[y, x]
            fA_ = fin[0, y, x]; fB_ = fin[1, y, x]
            t12 = fA_ + fB_
            t13 = fin[2, y, x] + fin[3, y, x]
            tot = max((r + t12) + t13, z)
            lB = newlava[y - 1, x] if y > 0 else False
            tmB = C3[y - 1, x] if lB else z
            heat = (hpart[y, x] + ((fA_ * tmA[y, x]) + (fB_ * tmB))) + hLR[y, x]
            tn = max((heat * _rcpn(tot, rt)) if eps < tot else z, z)
            still = WTM < tn
            lin = (fA_ if lA[y, x] else z) + ((fB_ if lB else z) + lLR[y, x])
            was = lava1[y, x]
            changed = still != was
            T2[y, x] = ((z if still else lin) + (tot if (changed and was) else z)) + T2[y, x]
            other = ((t12 + t13) - lin) if was else lin
            w = other if changed else max(tot - other, z)
            Wn[y, x] = -w if still else w
            newlava[y, x] = still
            C3[y, x] = tn if still else sedp[y, x] + f32(pk[y, x]) * f32(1 / 4096)
    return T2, So2, Wn, C3, Fq


_CONST_CACHE = {}


_NO_PLANTS = np.zeros((512, 512), np.uint32)


def step(G, P, quant_left=True):
    """One step, bit-identical to the DLL on this CPU (aim). Same interface as dustsim_nb.step."""
    key = tuple(sorted((k, float(v)) for k, v in P.items() if isinstance(v, (int, float, np.floating))))
    c = _CONST_CACHE.get(key)
    if c is None:
        c = _CONST_CACHE[key] = constants(P)
    a = lambda k: np.ascontiguousarray(G[k], f32)
    pl = G.get('plants')                               # grid component 6: erosion-blocking plant types, looked up per cell
    pl = _NO_PLANTS if pl is None else np.ascontiguousarray(pl).view(np.uint32)
    from dustsim import EROSION_BLOCKING
    T, So, W, sed, F = _step(a('T'), a('soft'), a('W'), a('sed'), np.ascontiguousarray(G['F'], np.int32), pl,
                             EROSION_BLOCKING, c,
                             approx.RCP_TAB, approx.RSQ_TAB, quant_left)
    return {'T': T, 'soft': So, 'W': W, 'sed': sed, 'F': F}

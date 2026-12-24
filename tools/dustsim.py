"""Re-implementation of From Dust's water/sand/lava step, checked against the game's own DLL.

step(G, P) does one full tick; from_grid() converts a galileo.py grid; P is a dict name -> value
(e.g. {n: float(v) for n, v in zip(galileo.PARAM_NAMES, galileo.fluid_params())}).
Check against the game with tools/compare_sim.py.

Built rule by rule from GalileoSimulatorWater_9_9.dll (SimulatorWaterIterator::Step1/Step2/Step4)
and from experiments with tools/galileo.py (which runs the real DLL). Findings and the
evidence for every rule: findings/water-lava-sim.md.

Grid convention: arrays [y, x], 512 x 512, same components as galileo.py.
Fluxes are kept as integers in 1/256 units, exactly like the game (u16 pairs).
"""
import numpy as np

L, R, U, D = range(4)   # flux directions (kFluxLeft/Right/Up/Down)


def shift(a, dy, dx, fill=0):
    """out[y, x] = a[y + dy, x + dx] (neighbour value), `fill` outside the grid."""
    out = np.full_like(a, fill)
    H, W = a.shape
    ys, yd = (slice(dy, H), slice(0, H - dy)) if dy >= 0 else (slice(0, H + dy), slice(-dy, H))
    xs, xd = (slice(dx, W), slice(0, W - dx)) if dx >= 0 else (slice(0, W + dx), slice(-dx, W))
    out[yd, xd] = a[ys, xs]
    return out

# neighbour offsets per direction: left = x-1, right = x+1, up = y+1, down = y-1 (game convention,
# found by matching the DLL: kFluxUp is the y+1 neighbour in the grid layout)
NB = {L: (0, -1), R: (0, 1), U: (1, 0), D: (-1, 0)}
OPP = {L: R, R: L, U: D, D: U}
DEBUG = False

# mv_ErosionBlocking (SimulatorParam ParamU8 bytes 16-31), indexed by the vegetation type (low nibble of grid
# component 6): 255 = no erosion and no slumping out of that cell (deposit still lands there). The game sets 255 for
# types 9 and 10 (species with m_erosionBlocking = 1), 0 for the rest (read live, Story 9, 2026-12-01; rule checked
# against the DLL: findings/water-lava-sim.md "Erosion blocking by plants").
EROSION_BLOCKING = np.zeros(16, np.uint8)
EROSION_BLOCKING[[9, 10]] = 255


def erosion_block(c6):
    """(N, N) uint8 mask, 1 where the cell's plant blocks erosion / slumping, from grid component 6 (or None)."""
    if c6 is None:
        return None
    return (EROSION_BLOCKING[np.asarray(c6) & 0xF] != 0).astype(np.uint8)


def ramp(x, x0, x1, y0, y1):
    """Linear from y0 at x0 to y1 at x1, clamped to the end values (ConstParam ...ThresholdScaleMinMax)."""
    t = np.clip((x - x0) / (x1 - x0), 0, 1)
    return (y0 + t * (y1 - y0)).astype(np.float32)


def step(G, P):
    """One full simulation step: the compiled version (dustsim_nb, numba) when available and DEBUG is
    off, otherwise step_numpy. Both give bit-identical results (checked with tools/check_nb.py)."""
    if _nb is not None and not DEBUG:
        return _nb.step(G, P)
    return step_numpy(G, P)


def step_numpy(G, P):
    """One full simulation step (water, sand, sediment and lava). G: dict with
    T (terrain surface), soft (soft ground), W (fluid height; negative = lava),
    sed (sediment for water / temperature for lava), F (int32[4] stored outflows, 1/256 units),
    optional plants ((N, N) uint32 grid component 6: types in EROSION_BLOCKING stop erosion / slumping there).
    Returns a new dict in the same layout. Order follows the DLL (Step1, then flow + transport)."""
    f32 = np.float32
    T, So, F = G['T'].copy(), G['soft'].copy(), G['F']
    lava = G['W'] < 0
    H = np.abs(G['W']).astype(f32)                     # fluid depth, either kind
    Sd = np.where(lava, 0, G['sed']).astype(f32)       # sediment (water cells)
    Tm = np.where(lava, G['sed'], 0).astype(f32)       # temperature (lava cells)
    water = ~lava
    So = np.where(lava, f32(0), So).astype(f32)         # lava turns the sand under it into rock (T unchanged; DLL, 2026-11-18)

    # ---------------- Step1: water cells -- erosion and deposit
    sumf = F.sum(0).astype(f32) / f32(256)
    wet = water & (H > f32(1 / 255))
    v = np.where(wet, sumf / np.sqrt(np.where(wet, H, 1)), 0).astype(f32)
    e = np.clip(f32(P['SoftGroundErosionFactor']) * (v - f32(P['SoftGroundErosionThreshold'])),
                0, f32(P['SoftGroundErosionMax']))
    e = np.where(wet & (H <= f32(P['SoftGroundErosionWaterHeightMax'])), e, 0)
    e = np.minimum(e, So).astype(f32)
    blk = erosion_block(G.get('plants'))               # erosion-blocking plants
    if blk is not None:
        e = np.where(blk != 0, f32(0), e).astype(f32)
    So -= e; T -= e; Sd += e; H += e
    d = np.clip(f32(P['SedimentDepotFactor']) * (f32(P['SedimentDepotThreshold']) - v) * Sd,
                0, f32(P['SedimentDepotMax']))
    d = np.maximum(d, Sd - H)            # more sediment than fluid (not reachable in play): dump the excess
    d = np.where(water, np.minimum(d, Sd), 0).astype(f32)
    So += d; T += d; Sd -= d; H = np.where(water, np.maximum(H - d, 0), H).astype(f32)

    # ---------------- Step1: lava cells -- cooling and solidifying
    k = f32(P['TemperatureDampingFactor']) + f32(P['WaterHeightTemperatureDampingFactor']) *         np.maximum(0, f32(P['WaterHeightTemperatureDampingThreshold']) - H)
    Tm = np.where(lava & (Tm >= f32(P['TemperatureDampingThreshold'])), np.maximum(Tm - k, 0), Tm).astype(f32)
    solid = lava & (Tm <= f32(P['WaterTemperatureMax']))
    T = np.where(solid, T + H, T).astype(f32)
    H = np.where(solid, 0, H).astype(f32)
    Tm = np.where(solid, 0, Tm).astype(f32)
    lava &= ~solid

    # ---------------- flow (each cell with its own material's parameters)
    ratio = np.where(H > 0, Sd / np.where(H > 0, H, 1), 0).astype(f32)
    damp = np.where(lava,
                    ramp(Tm, P['LavaFluxDampingThresholdMin'], P['LavaFluxDampingThresholdMax'],
                         P['LavaFluxDampingMin'], P['LavaFluxDampingMax']),
                    ramp(ratio, P['SedimentRatioThreshold0'], P['SedimentRatioThreshold1'],
                         P['WaterFluxDamping'], P['WaterFluxDampingMin'])).astype(f32)
    fluid = np.where(lava,
                     ramp(Tm, P['LavaFluidityThreshold0'], P['LavaFluidityThreshold1'],
                          P['LavaFluidityValue0'], P['LavaFluidityValue1']),
                     ramp(ratio, P['SedimentRatioThreshold0'], P['SedimentRatioThreshold1'],
                          P['WaterFluidity'], P['WaterFluidityMin'])).astype(f32)
    S = T + H
    f = np.zeros((4,) + T.shape, f32)
    for kk, (dy, dx) in NB.items():
        f[kk] = np.maximum(0, damp * (F[kk].astype(f32) / f32(256)) + fluid * (S - shift(S, dy, dx)))
    f = np.minimum(f, np.where(lava, f32(P['LavaFluxMask']), f32(P['WaterFluxMask'])))   # per-direction cap
    f *= ~(lava & (f.sum(0) < f32(P['LavaFluxThreshold'])))      # lava yield: too little push, no flow
    tot = f.sum(0)
    f *= np.where(tot > H, H / np.where(tot > 0, tot, 1), 1).astype(f32)
    Fq = np.rint(f * 256).astype(np.int32)
    f_flow = f                                       # (debug: flows before rounding)

    # ---------------- lateral erosion (sand slumping into mud), water/dry cells
    thr = [P['LateralErosionSlopeThresholdLeft'], P['LateralErosionSlopeThresholdRight'],
           P['LateralErosionSlopeThresholdUp'], P['LateralErosionSlopeThresholdDown']]
    k_lat = f32(P['ErosionSumFluxSumFactor'])
    drop = np.max([k_lat * (T - shift(T, *NB[kk]) - f32(thr[kk])) for kk in NB], axis=0)
    share = np.where(H > 0, f.sum(0) / np.where(H > 0, H, 1), 1)
    share = np.where(share > f32(P['ErosionSumFluxSumThreshold']), share, 0)
    lat = np.where(lava, 0, np.minimum(np.clip(drop, 0, None) * share, So)).astype(f32)
    if blk is not None:
        lat = np.where(blk != 0, f32(0), lat).astype(f32)
    So -= lat; T -= lat
    ratio = np.where(H + lat > 0, (Sd + lat) / np.where(H + lat > 0, H + lat, 1), 0).astype(f32)
    H = H + lat; Sd = Sd + lat

    # ---------------- transport
    out = f.sum(0)
    rem = H - out                                    # what stays in the cell
    # float leftovers of a fully drained lava cell (~1e-7) count as empty: the DLL (approximate
    # reciprocals, other summation order) ends at exactly 0 there and keeps no lava below 1/256
    rem = np.where(lava & (np.abs(rem) < f32(1e-6)), f32(0), rem).astype(f32)
    # a drained water cell's float leftover can come out slightly negative (-1.2e-7 seen: 1.56 out as
    # 399/256); negative fluid means lava, so a spring then 'hardened' it and made 8 x its rate of water
    # (Map 4, 2026-11-18). The DLL ends at 0 there.
    rem = np.where(~lava & (rem < 0), f32(0), rem).astype(f32)
    fin = Fq.astype(f32) / f32(256)                  # what receivers get (rounded)
    def gather(a):                                   # sum over the 4 neighbours of a[opposite dir]
        return sum(shift(a[OPP[kk]], *NB[kk]) for kk in NB)
    lava_in = gather(np.where(lava, fin, 0))
    water_in = gather(np.where(lava, 0, fin))
    heat_in = gather(np.where(lava, fin * Tm, 0))
    sq = np.rint(fin * np.where(lava, 0, ratio) * f32(4096))   # sediment, 1/4096 units
    sed_in = gather(sq).astype(f32) / f32(4096)
    Sn = (np.where(lava, 0, Sd - out * ratio) + sed_in).astype(f32)
    # Mixing, row by row as the DLL does it (found 2026-11-13 against the DLL on flowing lava; this is
    # also the old "drained lava" quirk). The inflow from the row below (y - 1, through that cell's Up
    # outflow) is classified by that cell's NEW state from this step: if it ended as lava, the inflow is
    # lava at its new temperature; otherwise (drained, water) it counts as water. The other three
    # neighbours count by their old state, lava at its cooled temperature. Lava + water: the water boils
    # away but dilutes the temperature; diluted to WaterTemperatureMax or below, the lava hardens at once
    # and the cell stays water. Ground += the lava volume if the cell was water; if it was lava: lava volume +
    # the lava that flowed in this step (counted a second time) + the water volume, and this also happens
    # when all its lava left and water came in (2026-11-18, against the DLL with the running game's
    # parameters, WaterEnergy 8, on the Fire and Water map; earlier checks used 0 and missed it).
    noD = [kk for kk in NB if kk != D]
    lin0 = sum(shift(np.where(lava, fin, 0)[OPP[kk]], *NB[kk]) for kk in noD).astype(f32)   # lava inflow (3 sides)
    lv0 = (np.where(lava, rem, 0) + lin0).astype(f32)
    wv0 = (np.where(lava, 0, rem) + sum(shift(np.where(lava, 0, fin)[OPP[kk]], *NB[kk]) for kk in noD)).astype(f32)
    num0 = (np.where(lava, rem * Tm, 0) + sum(shift(np.where(lava, fin * Tm, 0)[OPP[kk]], *NB[kk]) for kk in noD)).astype(f32)
    fD = shift(fin[U], *NB[D])                                 # inflow from row y - 1 (any fluid)
    Tmax = f32(P['WaterTemperatureMax'])
    C3 = np.empty_like(Sn); Wn = np.empty_like(Sn)
    lava_vol = np.empty_like(Sn); water_vol = np.empty_like(Sn)
    below_lava = np.zeros(Sn.shape[1], bool); below_C3 = np.zeros(Sn.shape[1], f32)
    rows = range(Sn.shape[0]) if (lv0 > 0).any() else ()      # no lava anywhere: vectorised below
    if not rows:
        lava_vol, water_vol = lv0, wv0 + fD
        C3, Wn = Sn.copy(), water_vol.astype(f32)
    for y in rows:
        f = fD[y]
        lv = lv0[y] + np.where(below_lava, f, 0)
        lin = lin0[y] + np.where(below_lava, f, 0)
        wv = wv0[y] + np.where(below_lava, 0, f)
        bl = lv > 0
        tn = np.where(bl, (num0[y] + np.where(below_lava, f * below_C3, 0)) / np.where(bl, lv + wv, 1), 0).astype(f32)
        fr = bl & (tn <= Tmax)
        old = lava[y]                            # the cell was lava at the start of the step
        fr_old = old & ~bl & (wv > 0)            # its lava all left and water came in: hardens too (DLL)
        if fr.any() or fr_old.any():             # was lava: ground += lava + lava inflow again + water;
            T[y] = np.where(fr | fr_old, T[y] + np.where(old, (lv + lin) + wv, lv), T[y])   # was water: += lava
            bl = bl & ~fr
        C3[y] = np.where(bl, tn, Sn[y])
        Wn[y] = np.where(bl, -lv, wv)
        lava_vol[y], water_vol[y] = lv, wv
        below_lava, below_C3 = bl, C3[y]
    T = T.astype(f32)
    out_d = {'T': T, 'soft': So, 'W': Wn.astype(f32), 'sed': C3.astype(f32), 'F': Fq}
    if DEBUG:
        out_d['_dbg'] = dict(lava_vol=lava_vol, water_vol=water_vol, rem=rem, lava_in=lava_in, water_in=water_in, heat_in=heat_in, Tm=Tm, lava=lava, f=f_flow, Fq=Fq)
    return out_d


try:                                   # compiled step (needs numba, e.g. the FromDust/.venv)
    import dustsim_nb as _nb
except ImportError:
    _nb = None


def from_grid(grid):
    """galileo.py grid (8, 512, 512) uint32 -> dict for step()."""
    gf = lambda c: grid[c].view(np.float32).copy()
    lr, ud = grid[4], grid[5]
    F = np.stack([lr & 0xFFFF, lr >> 16, ud & 0xFFFF, ud >> 16]).astype(np.int32)
    return {'T': gf(0), 'soft': gf(1), 'W': gf(2), 'sed': gf(3), 'F': F,
            'plants': grid[6] if grid.shape[0] > 6 else None}





# ---------------------------------------------------------------- outside the step: border and sources
SKIP = 32           # SkipBorderSize 2 (x 16 cells): rows/cols 0-31 and 480-511 never change
RING = (SKIP, 511 - SKIP)


def set_border_ring(G, P):
    """Reset the outermost processed ring (row/col 32 and 479) to the map's border values. The game
    does this before each step (live: the ring reads just below the border level after a step)."""
    ground = np.float32(P['BorderHardgroundSurfaceHeight'])
    soft = np.float32(P['BorderSoftgroundSurfaceHeight'])
    water = max(np.float32(P['BorderWaterSurfaceHeight']) - ground, np.float32(0))
    a, b = RING
    for sl in ((a, slice(a, b + 1)), (b, slice(a, b + 1)), (slice(a, b + 1), a), (slice(a, b + 1), b)):
        G['T'][sl], G['soft'][sl], G['W'][sl], G['sed'][sl] = ground, soft, water, 0


_DISC_CACHE = {}


def disc(col, row, radius):
    """Cells of a source: dx^2 + dy^2 <= r^2 around the centre cell (as measured in the game).
    Cached (the returned arrays are shared: don't modify them)."""
    key = (int(col), int(row), float(radius))
    hit = _DISC_CACHE.get(key)
    if hit is None:
        if len(_DISC_CACHE) > 4096:
            _DISC_CACHE.clear()
        hit = _DISC_CACHE[key] = _disc(*key)
    return hit


def _disc(col, row, radius):
    r = int(np.ceil(radius))
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    keep = dx * dx + dy * dy <= radius * radius
    ys, xs = (dy[keep] + int(row)), (dx[keep] + int(col))
    ok = (ys >= 0) & (ys < 512) & (xs >= 0) & (xs < 512)
    return ys[ok], xs[ok]


CELL, ORIGIN = 1.5, -384.0      # world units per cell; world coordinate of cell 0's lower edge


def cell_centre(c):
    """World coordinate of a cell's centre (dustai 0x10012EE0: c x 1.5 + 0.75 - 384)."""
    return float(np.float32(np.float32(c) * np.float32(CELL) + np.float32(0.75)) + np.float32(ORIGIN))


def ground_at(T, x, y, P=None):
    """The ground height the game's AI measures at world point (x, y) (dustai 0x10142B20; used by the bury
    rule and the entity height update; read 2026-12-04). The cell is col = int((x + 384) x 2/3) (clamped
    0..511), same for the row. Its 4 corners are the mean ground of the 4 cells meeting there
    (GalileoSimulatorWater SimulatorWater::GetTerrainSurfaceHeightQuad, slot 59; rows / cols clamped by
    the skipped border), and the height is the plane of one of the cell's two triangles at (x, y): split
    along the low-low / high-high diagonal when col + row is odd, along the other one when even
    (0x10142930). Near the map edge (outer ~34 cells) it is blended towards the border: with
    f(t) = clamp((t - 0.033203125) x 30.1176, 0, 1) over u = (x + 384 - 0.75) / 768 and v likewise,
    w = (f(u) f(1-u) f(v) f(1-v))^2, h = max(g + (H - g) w, s + (H - s) w), g = BorderHardgroundSurfaceHeight,
    s = BorderWaterSurfaceHeight (0x10142730; P needed only there). Uses ground (component 0) only, no water."""
    g, sw = (float(P['BorderHardgroundSurfaceHeight']), float(P['BorderWaterSurfaceHeight'])) if P is not None else (0.0, 0.0)
    return _nb.ground_at(np.ascontiguousarray(T, np.float32), float(x), float(y), g, sw, P is not None)


def source_xy(s):
    """A source's world position: its own 'x' / 'y' (from the level file / save, or a live generator) or
    the centre of its cell (where a script move puts a generator, dustai 0x10012EE0)."""
    if 'x' in s and 'y' in s:
        return s['x'], s['y']
    return cell_centre(int(s['col'])), cell_centre(int(s['row']))


def update_bury(G, sources, P=None):
    """Set every source's 'activity' by the game's bury rule on G (the state before the step, as the game).
    The rule (dustai 0x10065DE0, read 2026-12-04), for sources that carry their height
    ('z') and height mode. h = ground_at(the source's world x, y): the ground interpolated over a triangle
    of its cell, not the cell's own value. Height mode 0 keeps a stored height that is lowered to h when h
    drops below it (and h > 0; 0x100563EC); mode 1 sits at h + the stored offset; mode 2 rides on h and is
    never buried. activity = 1 - clamp(h - z, 0, T) / T, T = bury threshold (5). Without 'z' the given
    'activity' (default 1) is used as is. The game works it out from the grid before the step that the
    amount follows (live logs 2026-11-22, 92-94 % of ticks exact at the springs' true positions; the rest
    lie between two neighbouring ticks' states). Water plays no part (it did in the model before 2026-12-04)."""
    todo = [s for s in sources if 'z' in s and s.get('height_mode', 2) != 2]
    for s in sources:
        if 'z' not in s:
            s['activity'] = s.get('activity', 1.0)
        elif s.get('height_mode', 2) == 2:
            s['activity'] = 1.0
    if not todo:
        return
    xy = np.array([source_xy(s) for s in todo], np.float64)
    zs = np.array([s['z'] for s in todo], np.float64)
    modes = np.array([s.get('height_mode', 2) for s in todo], np.int64)
    thr = np.array([s.get('bury_threshold', 5.0) for s in todo], np.float64)
    g, sw = (float(P['BorderHardgroundSurfaceHeight']), float(P['BorderWaterSurfaceHeight'])) if P is not None else (0.0, 0.0)
    act = _nb.bury(np.ascontiguousarray(G['T'], np.float32), xy[:, 0].copy(), xy[:, 1].copy(), zs, modes, thr,
                   g, sw, P is not None)
    for s, a, z, m in zip(todo, act, zs, modes):
        s['activity'] = float(a)
        if m == 0:
            s['z'] = float(z)


WATER_ENERGY = 8.0          # ParamF[46] WaterEnergy as the running game has it (galileo.fluid_params gives 0)
WATER_TEMPERATURE_MAX = 12.5


def fluid_modifier(G, ys, xs, rate, sediment=0.0, temperature=0.0, P=None):
    """kModifier_Fluid on the cells ys, xs, as GalileoSimulatorWater.dll does it (AddWater / RemoveWater
    / AddLava / RemoveLava, chosen by the sign of `rate` and temperature > 0; checked with
    galileo.modify on random grids). E = WaterEnergy (8), Tmax = WaterTemperatureMax (12.5).
      AddWater:    water cell: depth += rate, sediment = min(sediment + rate x fraction, old depth); dry cell: depth = rate (no
                   sediment); lava cell (depth d, temperature T0): T = T0 - E x rate / d, and if that is
                   <= Tmax the lava hardens (ground += d) and the cell becomes water of depth
                   d + max(0, E x rate - T0 x d) (as the DLL does: no division by E), sediment 0.
      RemoveWater: water cells: depth = max(depth - |rate|, 0); sediment = max(sediment - |rate| x the source's
                   sediment setting, 0) (a drain with sediment 0.1 also takes mud; checked against the DLL
                   2026-11-18); lava untouched.
      AddLava:     lava / dry cell: lava += rate, temperature = T; water cell (depth w): h = w x E / T
                   hardens from the new lava: if h <= rate: ground += h, lava = rate - h at T;
                   else ground += rate and the water loses rate x T / E (sediment kept); outflows of
                   every water cell hit become 0.
      RemoveLava:  lava cells: lava = max(lava - |rate|, 0); emptied cells become dry (temperature 0)."""
    E, Tmax = _energy_tmax(P)
    _nb.fluid_modifier(G['W'], G['sed'], G['T'], G['F'], np.asarray(ys), np.asarray(xs), np.float32(rate),
                       np.float32(sediment), np.float32(temperature), E, Tmax)


def _energy_tmax(P):
    f32 = np.float32
    return (f32(P['WaterEnergy'] if P is not None and P.get('WaterEnergy') else WATER_ENERGY),
            f32(P['WaterTemperatureMax'] if P is not None and P.get('WaterTemperatureMax') else WATER_TEMPERATURE_MAX))


def ground_modifier(G, ys, xs, amount, soft=False):
    """kModifier_HardGround / kModifier_SoftGround on the cells ys, xs (as the DLL; checked with
    galileo.modify): HardGround moves the ground surface by `amount` but the hard part (ground - soft)
    cannot go below 0; SoftGround adds `amount` to the soft layer and the surface, removing at most the
    soft layer there. Water, sediment / temperature and outflows are untouched."""
    f32 = np.float32
    T, So = G['T'], G['soft']
    a = f32(amount)
    if soft:
        s0 = So[ys, xs]
        d = np.maximum(a, -s0)
        So[ys, xs] = (s0 + d).astype(f32)
        T[ys, xs] = (T[ys, xs] + d).astype(f32)
    else:
        T[ys, xs] = np.maximum(T[ys, xs] + a, So[ys, xs]).astype(f32)


def apply_sources(G, sources, P=None, bury=True):
    """Apply springs, lava vents and drains (dicts with col, row, radius, rate per cell per tick,
    sediment fraction, temperature; optional height data for the bury rule) with the game's
    modifier rules (fluid_modifier) on each source's disc (dx^2 + dy^2 <= r^2).
    With bury=True every source's bury activity is first worked out on G as given (all before any is
    applied: the game's per-tick list already holds the final amounts); bury=False keeps the 'activity'
    set beforehand by update_bury on the state before the step, which is what the game reads (2026-12-04)."""
    if bury:
        update_bury(G, sources, P)
    on = [(s, s['rate'] * s['activity']) for s in sources]
    on = [(s, r) for s, r in on if r != 0]
    if not on:
        return
    cells = [s.get('_cells') or disc(s['col'], s['row'], s['radius']) for s, _ in on]
    starts = np.zeros(len(on) + 1, np.int64)
    np.cumsum([len(c[0]) for c in cells], out=starts[1:])
    ys = np.concatenate([c[0] for c in cells]).astype(np.int64, copy=False)
    xs = np.concatenate([c[1] for c in cells]).astype(np.int64, copy=False)
    f32 = np.float32
    rates = np.array([r for _, r in on], f32)
    seds = np.array([s.get('sediment', 0.0) for s, _ in on], f32)
    temps = np.array([s.get('temperature', 0.0) for s, _ in on], f32)
    E, Tmax = _energy_tmax(P)
    _nb.apply_sources(G['W'], G['sed'], G['T'], G['F'], ys, xs, starts, rates, seds, temps, E, Tmax)


def apply_modifiers(G, entries, P=None):
    """Apply the game's per-tick modifier list in its order: type 0 = fluid source (dict with 'amount'
    or 'rate'), type 1 = RepulseFluid (col, row, radius, amount, f5 = mode), 2 / 3 = HardGround /
    SoftGround (col, row, radius, amount), 4-7 = RemoveWater / AddWater / RemoveLava / AddLava (typed_fluid_args)."""
    for e in entries:
        t = e.get('type', 0)
        if t == 0:
            apply_sources(G, [dict(e, rate=e.get('amount', e.get('rate', 0)))] if 'amount' in e else [e], P)
        elif t == 1:
            repulse_fluid(G, e['col'], e['row'], e['radius'], e['amount'], e['f5'])
        elif t in (2, 3):                                   # HardGround, SoftGround
            ys, xs = disc(e['col'], e['row'], e['radius'])
            ground_modifier(G, ys, xs, e['amount'], soft=(t == 3))
        elif 4 <= t <= 7:                                   # RemoveWater, AddWater, RemoveLava, AddLava
            ys, xs = disc(e['col'], e['row'], e['radius'])
            fluid_modifier(G, ys, xs, *typed_fluid_args(e), P=P)


def fire_tree_entries(trees, dt=1 / 31):
    """Advance fire trees (dicts from live_generators.fire_trees: col, row, state, idle, active_time, size, rate,
    clock, next) by dt seconds and return this tick's per-tick-list entries, as dustai 0x10083540 does per frame:
    clock += dt; before `next`: idle; for `active_time` s from `next`: push RemoveWater (type 4) on the disc of
    radius `size` with amount -rate x dt; then set the 8 neighbouring cells' plants alight (0x10082DD0 ->
    0x10141550: sets 'burst' on the tree for this tick, see tree_fire_burst) and `next` = clock + idle. Only state 3 trees cycle.
    dt = 1/31: the game's amount is rate x frame time (0.166 in a 1/30 s frame) and its clock runs on the
    same frame time; the model's tick stands for 1/31 s like the level script."""
    out = []
    for t in trees:
        t['active'] = t['burst'] = False
        if t.get('state') != 3:
            continue
        t['clock'] += dt
        if t['next'] > t['clock']:
            continue
        if t['clock'] - t['next'] < t['active_time']:
            t['active'] = True
            out.append(dict(type=4, col=float(t['col']), row=float(t['row']), radius=float(t['size']), f3=0.0,
                            amount=-t['rate'] * dt, f5=0.0, sediment=0.0, temperature=0.0))
        else:
            t['burst'] = True                    # tree_fire_burst lights its 8 neighbours this tick
            t['next'] = t['clock'] + t['idle']
    return out


FIRE_TREE_SEED = dict(time_to_activate_seed=10.0, water_threshold_max=6.0, lava_threshold_max=0.0,
                      exclusion_village=15.0, exclusion_stone=4.0, exclusion_statue=7.0)
# Pyrix_0.ai (DustAi::Pyrix, the fire tree; read 2026-12-18): m_timeToActivateSeed 10, m_waterThresholdMin / Max
# 0 / 6, m_lavaThresholdMin / Max 0 / 0, m_heightThresholdMin / Max 0 / 255, m_groundType 0x10010001 (any ground;
# 0x10010002 = sand needed, 0x10010003 = bare rock needed, dustai 0x1007F02B / 0x1007F084), m_entityExclusion
# VILLAGE 15 / ROCK (knowledge stone) 4 / STATUE 7 world units (1.5 per cell).


FIRE_SEED_ROOTING = True
# On since 2026-12-24: what held seeds back was the bury rule (seed_step). Of the 15 fire-tree seeds in profile_01
# MAP_05 / 06 / 07, 4 float, 1 lies in water > 6 and 9 rest on sand thinner than the seed's size (3.79), so they can
# never bury; one (MAP_05 (269,335)) is buried and passes every test read (findings/water-lava-sim.md "Seeds").

# Seeds (state 1 of every DustTree), read 2026-12-24 (findings/water-lava-sim.md "Seeds: sinking, floating, rooting").
# Size the bury test measures against (slot +0xB8, 0x10062600: an engine-side record of the entity's current visual,
# +0x1C; not readable offline): from the saves, sand under a sunk seed / its buried ratio, 19 seeds, within 0.1 %.
SEED_BURY_SIZE = {'fire': 3.79, 'water': 3.0, 'bang': 1.0}
# m_seedPhysicParameters (Pyrix_0.ai, FiguierBarrique_0.ai, Bombarde_0.ai: the same for all three):
SEED_RADIUS = 1.0               # m_radius
SEED_FLUID_DRAG = 2.0           # m_fluidDragCoeff (squared in the floating state)
SEED_FLUID_FRICTION = 1.0       # m_fluidFrictionModifier
SEED_FLOAT_BURIED_MAX = 0.5     # m_stopRollingBuriedRatioThreshold: a seed buried deeper than this stays at rest
SEED_TIME_TO_ACTIVATE = 10.0    # m_timeToActivateSeed: sinking speed = 2 x radius / this (0.2 per second)


def seed_surfaces(G):
    """(rock top, fluid surface) grids the seed code samples: dustai 0x10142BF0 interpolates ground - sand
    (component 0 - component 1, per cell 0x10142610), 0x10142E30 ground + |fluid|; both with the same triangle
    interpolation as ground_at. Work out once per tick and pass to seed_step."""
    return ((G['T'] - G['soft']).astype(np.float32), (G['T'] + np.abs(G['W'])).astype(np.float32))


def seed_xy(t):
    """A seed's world position: its own 'x' / 'y' if it has them, else the centre of its cell."""
    if 'x' in t and 'y' in t:
        return float(t['x']), float(t['y'])
    return cell_centre(int(t['col'])), cell_centre(int(t['row']))


def seed_step(G, t, kind, dt, can_root, surfaces=None):
    """One frame of a tree seed (DustTree state 1) as dustai runs it (read 2026-12-24); returns True on the frame it
    roots. kind: 'fire' / 'water' / 'bang' (picks the bury size); can_root(): the seed state's other tests (cell test
    0x1007EE60, exclusion 0x10080430), checked at the seed's cell after it moved. surfaces: seed_surfaces(G).
    Per frame, in the game's order:
    1. Ground following (DustEntity update 0x100650A0 -> slot +0xB0 0x1007EC00 -> 0x10056340, height mode 0, set by
       the seed state's enter 0x10080730): the stored height h only ever drops to the ground under the seed
       (h = min(h, ground) when the ground is above 0), and z = max(h, rock top): a seed sinks through sand, never
       into rock. h starts at the ground where the seed appears (attach 0x10056690 -> 0x100564D0).
    2. Bury test (slot +0xD0, 0x10056170): depth = max(ground - z, 0), buried when depth > m_buryPercentage (1) x size,
       ratio = depth / size (tree +0x1E0, saved at +0x11C).
    3. Physics (0x10080EB0 -> 0x100DF320, a state machine on the seed's physics block; 'phys' = its state word):
       1 at rest (0x100DE3F0): stays at rest while ratio > 0.5; else floats (4) when the fluid surface is above z
       and the fluid at the point is deeper than the radius (water: density 25 / (4/3 pi) < 1000; lava: < 100000, so
       on lava too). The rolling (2) and moving (3) states are not modelled (a seed at rest never starts rolling by
       gravity alone: that needs a frame's speed > m_stopRollingSpeedThreshold 1); a seed landing is put at rest.
       4 floating (0x100DDF40): v += (drag^2 x flow - friction x sqrt|v| x v) x dt, flow = the cell's net stored
       outflow ((R - L) / 256, (U - D) / 256, 0x100293F0), position += v x dt (flat), back to rest when the fluid at
       its cell (before the move) is shallower than the radius (the game then keeps the speed; the model drops it).
    4. Seed state (0x10081060): at rest and can_root() (and no villager behaviour listing it, +0x190, not modelled):
       not buried -> h -= 2 x radius / m_timeToActivateSeed x dt (0.2 / s); buried -> roots (unless the player's
       cursor is over it: entity group 0x0B, 0x100C8430, not modelled).
    So a seed rests on sand at least `size` thick for size / 0.2 s (water 15, fire 19, explosive 5) before it roots,
    and one that rolls or drifts onto higher ground from a lower spot (a lake bed) is buried at once down to the rock."""
    T = G['T']
    rock, fsurf = surfaces if surfaces is not None else seed_surfaces(G)
    x, y = seed_xy(t)
    S = ground_at(T, x, y)
    R = ground_at(rock, x, y)
    h = t.get('bury_h')
    if h is None:                                   # loaded from a save: back from the saved ratio; new: the ground
        h = S - float(t.get('bury_ratio', 0.0)) * SEED_BURY_SIZE[kind]
    if h > S and S > 0:
        h = S
    z = max(h, R)
    size = SEED_BURY_SIZE[kind]
    depth = max(S - z, 0.0)
    ratio = depth / size
    buried = depth > size
    phys = int(t.get('phys', 1))
    if phys == 4:                                   # floating with the flow
        c, r = int(t['col']), int(t['row'])
        low = abs(float(G['W'][r, c])) < SEED_RADIUS
        F = G['F']
        fx = (float(F[1, r, c]) - float(F[0, r, c])) / 256.0
        fy = (float(F[2, r, c]) - float(F[3, r, c])) / 256.0
        vx, vy = float(t.get('vx', 0.0)), float(t.get('vy', 0.0))
        k = -SEED_FLUID_FRICTION * np.sqrt(max(np.sqrt(vx * vx + vy * vy), 1e-6))
        vx += (SEED_FLUID_DRAG ** 2 * fx + k * vx) * dt
        vy += (SEED_FLUID_DRAG ** 2 * fy + k * vy) * dt
        x = min(max(x + vx * dt, cell_centre(33)), cell_centre(478))
        y = min(max(y + vy * dt, cell_centre(33)), cell_centre(478))
        t.update(x=x, y=y, col=int(256 + 2 * x / 3), row=int(256 + 2 * y / 3), vx=vx, vy=vy)
        if low:
            phys, t['vx'], t['vy'] = 1, 0.0, 0.0
    elif phys != 1:                                 # rolling / moving / other: put at rest (not modelled)
        phys = 1
    elif ratio <= SEED_FLOAT_BURIED_MAX:
        F_s = ground_at(fsurf, x, y)
        if F_s > z and F_s - S > SEED_RADIUS:
            phys, t['vx'], t['vy'] = 4, 0.0, 0.0
    t.update(phys=phys, bury_h=h, bury_ratio=ratio, buried=buried)
    if phys != 1 or not can_root():
        return False
    if not buried:
        t['bury_h'] = h - 2 * SEED_RADIUS / SEED_TIME_TO_ACTIVATE * dt
        return False
    return True


def fire_tree_seed_step(G, trees, dt=1 / 31, totems=(), stones=(), surfaces=None):
    """Fire-tree seeds (state 1) as the seed state 0x10081060 runs them (seed_step: sinking into sand, floating,
    rooting once buried; findings/water-lava-sim.md "Seeds: sinking, floating, rooting"). The other tests: the cell
    test 0x1007EE60 (water <= 6, no lava; height and ground always pass for the fire tree) and no village / totem /
    knowledge stone within the exclusion distance (0x10080430: 15 / 7 / 4 world units). A rooted seed then grows
    (state 2, update 0x10080990, read 2026-12-24) for m_timeToGrowTree (10 s), its model scaled from 0.1 to 1
    (fire_tree_scale), and only then starts the burning cycle (state 3) with the 40 s idle first: the first burn
    comes 50 s after rooting. A growing tree hit by a blast ('hit', the danger flag +0x35C bit 2, acted on only by
    the adult update) goes off on its first adult frame (bang_tree_step). totems: DustView's totem dicts (col, row,
    built); stones: sav_sources.knowledge_stones dicts (col, row). In place; returns the ids that rooted."""
    rooted = []
    for t in trees:                              # growing (state 2): only a timer, no cell test (0x10080990)
        if t.get('state') == 2:
            t['clock'] = t.get('clock', 0.0) + dt
            if t['clock'] >= t.get('time_to_grow_tree', 10.0):
                t.update(state=3, clock=0.0, next=t.get('idle', 40.0), active=False, burst=False)
    if not FIRE_SEED_ROOTING or not any(t.get('state') == 1 for t in trees):
        return rooted
    W = G['W']
    surfaces = surfaces if surfaces is not None else seed_surfaces(G)
    for t in trees:
        if t.get('state') != 1:
            continue
        t['clock'] = t.get('clock', 0.0) + dt
        cfg = dict(FIRE_TREE_SEED, **{k: t[k] for k in FIRE_TREE_SEED if k in t})

        def can_root():
            if not _tree_cell_ok(W, dict(t, **cfg)):
                return False
            for o in totems:
                d = np.hypot(float(o['col']) - t['col'], float(o['row']) - t['row']) * WORLD_PER_CELL
                if d < cfg['exclusion_statue'] or (o.get('built') and d < cfg['exclusion_village']):
                    return False
            return all(np.hypot(float(o['col']) - t['col'], float(o['row']) - t['row']) * WORLD_PER_CELL
                       >= cfg['exclusion_stone'] for o in stones)
        if seed_step(G, t, 'fire', dt, can_root, surfaces):
            t.update(state=2, clock=0.0, active=False, burst=False)
            rooted.append(t.get('id'))
    return rooted


def fire_tree_scale(t):
    """Size of a fire tree's model relative to full size, as its visual component sets it (dustai 0x100CB010 on a
    state change, 0x100CB360 / 0x100D1D60 per frame; read 2026-12-24): growing (state 2) 0.1 + 0.9 x clock /
    m_timeToGrowTree; withering (state 4) set to 1 on entering, then -0.9 / m_timeToDegenerateTree per second, so
    1 -> 0.1 over 10 s before the tree is removed; seed and adult 1 (the seed is a separate, small model)."""
    st = t.get('state')
    if st == 2:
        return 0.1 + 0.9 * min(max(t.get('clock', 0.0) / t.get('time_to_grow_tree', 10.0), 0.0), 1.0)
    if st == 4:
        c = t.get('wither_clock', t.get('clock', 0.0))
        return max(1.0 - 0.9 * c / t.get('time_to_degenerate_tree', 10.0), 0.1)
    return 1.0


def fire_tree_wither_step(G, trees, dt=1 / 31, rng=None):
    """Fire trees wither like the other trees (read 2026-12-18): their cycle state 0x10083540 first runs the generic
    adult update 0x10080A50, whose cell test 0x1007EE60 fails on any lava or water deeper than 6 (Pyrix_0.ai
    m_waterThresholdMax 6, m_lavaThresholdMax 0); the tree then goes to state 4 (withering, +0x328) and after
    m_timeToDegenerateTree (10 s) is replaced by one seed (m_generateSeedsWhenDying 1) at 3-5 world units
    (m_diffusionRadiusMin / Max). Withering trees are kept with state 4 and do not cycle. In place."""
    rng = rng if rng is not None else np.random.default_rng()
    W, born, dead = G['W'], [], []
    for t in trees:
        st = t.get('state')
        if st == 3:
            cfg = dict(FIRE_TREE_SEED, **{k: t[k] for k in FIRE_TREE_SEED if k in t})
            if not _tree_cell_ok(W, dict(t, **cfg)):
                t.update(state=4, wither_clock=0.0, active=False, burst=False)
        elif st == 4:
            t['wither_clock'] = t.get('wither_clock', 0.0) + dt
            if t['wither_clock'] >= t.get('time_to_degenerate_tree', 10.0):
                dead.append(t)
                for s in _water_tree_seeds(dict(t, nb_seeds=1, nb_seeds_random=0, diffusion_radius_min=3.0,
                                                diffusion_radius_max=5.0), rng):
                    s.update(state=1, clock=0.0)
                    born.append(s)
    for t in dead:
        trees.remove(t)
    trees.extend(born)


WATER_TREE_BLOW_UP_TIME = 5.0   # s in the blow-up state (DustTree +0x288, read live 2026-11-27)


def _tree_burning(f):
    """dustai 0x10082FF0: a fire tree counts as danger while in state 3 with its clock past `next`."""
    return f.get('state') == 3 and f['clock'] > f['next']


def water_tree_step(G, trees, fire_trees=(), dt=1 / 31, rng=None, grid_danger=None):
    """One frame of every water tree (DustAi::Figuier; dicts from live_generators.water_trees or
    sav_sources.water_trees), decoded 2026-11-27 (findings/water-lava-sim.md "Water trees"). Absorption is applied
    to G in place (dustai writes it straight into the grid, 0x100DA3C0); returns this frame's pour entries
    (type 0 fluid modifiers, like a spring) for apply_modifiers.
    Absorbing state (0x10082720): danger (a burning fire tree within danger_radius, or grid_danger(G, t): the game's
    grid sensor, seen live to fire on burning plants and lava in a +-trunc(danger_radius x 2/3) = +-10 square;
    pass bang_fire_danger(c6, 'danger_radius')) -> pour rejection_speed x dt; else store += generation_speed x dt (capped at
    max_quantity), absorb, and switch to blow_up once store > quantity_to_blow_up. Blow-up state: pour
    blow_up_rejection_speed x dt for explosion_duration (5 s), then the tree is removed from `trees` and its seeds
    added (0x1007F4F0: nb_seeds + random 0..nb_seeds_random, each at a random angle and a random distance
    diffusion_radius_min..max world units = x 2/3 cells; seen live: one seed 2-3 cells away).
    Seed (state 1, 0x10081060): seed_step (sinks into sand at 0.2 / s, floats with the flow, roots once buried
    deeper than its size 3, i.e. after 15 s at rest on sand at least 3 thick) with the cell test 0x1007EE60 (no
    lava, |fluid| <= water_threshold_max 20; no exclusions for the water tree). Growing (state 2, 0x10080990):
    time_to_grow_tree (15 s), then absorbing with an empty store.
    Hit by an explosive tree's blast (t['hit'], set by bang_tree_step; +0x35C bit 2): only the absorbing state acts
    on it, through the generic adult update with m_explosionDelay 0, and the water tree's exploding state is its
    blow-up state (slot 61 -> +0x3C8), so a hit tree blows up like a full one: pours what it holds, then leaves its
    seed. A growing tree keeps the flag and blows up on its first absorbing frame; a withering one ignores it.
    Trees are mutated in place; rng (numpy Generator) picks the seed positions."""
    out = []
    W, sed = G['W'], G['sed']
    rng = rng if rng is not None else np.random.default_rng()
    born, dead = [], []
    surfaces = seed_surfaces(G) if any(t.get('state') == 'seed' for t in trees) else None
    for t in trees:
        t['poured'] = t['absorbed'] = 0.0
        st = t.get('state')
        if st == 'seed':
            t['clock'] = t.get('clock', 0.0) + dt
            if seed_step(G, t, 'water', dt, lambda: _water_tree_cell_ok(W, t), surfaces):
                t['state'], t['clock'] = 'growing', 0.0
            continue
        if st == 'growing':
            t['clock'] = t.get('clock', 0.0) + dt
            if t['clock'] >= t.get('time_to_grow_tree', 15.0):
                t['state'], t['stored'], t['danger'] = 'absorbing', 0.0, False
            continue
        if st == 'blow_up':
            t['blow_clock'] = t.get('blow_clock', 0.0) + dt
            out += _water_tree_pour(t, t['blow_up_rejection_speed'], dt)
            if t['blow_clock'] >= t.get('explosion_duration', WATER_TREE_BLOW_UP_TIME):
                dead.append(t)
                born += _water_tree_seeds(t, rng)
            continue
        if st == 'withering':                     # state 4 (+0x328): removed after time_to_degenerate_tree, leaving a
            t['clock'] = t.get('clock', 0.0) + dt   # seed (m_generateSeedsWhenDying 1)
            if t['clock'] >= t.get('time_to_degenerate_tree', 10.0):
                dead.append(t)
                born += _water_tree_seeds(dict(t, nb_seeds_random=0), rng)
            continue
        if st != 'absorbing':
            continue
        if t.get('hit'):                             # the generic adult update 0x10080A50 runs first in the absorbing
            t['state'], t['blow_clock'] = 'blow_up', 0.0   # state (0x1008272B): hit by a blast (+0x35C bit 2) with
            t['hit'] = False                         # m_explosionDelay 0 -> slot 61 = the blow-up state (+0x3C8), no
            # wither test; the rest of the absorbing update still runs this one frame (read 2026-12-24)
        elif not _water_tree_cell_ok(W, t):          # lava on the cell or water > 20 withers it (read 2026-12-18)
            t['state'], t['clock'] = 'withering', 0.0
            continue
        r2 = t['danger_radius'] ** 2
        t['danger'] = any(_tree_burning(f) and (f['col'] - t['col']) ** 2 + (f['row'] - t['row']) ** 2 <= r2
                          for f in fire_trees) or bool(grid_danger and grid_danger(G, t))
        if t['danger']:
            out += _water_tree_pour(t, t['rejection_speed'], dt)
            continue
        room = max(t['max_quantity'] - t['stored'], 0.0)
        t['stored'] += min(t['generation_speed'] * dt, room)
        t['absorbed'] = _water_tree_absorb(W, sed, t)
        t['stored'] += t['absorbed']
        if t['stored'] > t['quantity_to_blow_up'] and t['state'] != 'blow_up':
            t['state'], t['blow_clock'] = 'blow_up', 0.0
    for t in dead:
        trees.remove(t)
    trees.extend(born)
    return out


def _water_tree_cell_ok(W, t):
    """The rooting cell test (dustai 0x1007EE60) as it applies to water trees: no lava on the cell and |fluid| <=
    water_threshold_max (20); height limits 0..255 and ground type 'any' always pass."""
    f = float(W[int(t['row']), int(t['col'])])
    return f >= 0 and abs(f) <= t.get('water_threshold_max', 20.0)


def _water_tree_seeds(t, rng):
    """Seeds a blown-up tree leaves (dustai 0x1007F4F0 with argument 0): nb_seeds + random 0..nb_seeds_random, each
    at a random angle and distance diffusion_radius_min..max world units (2/3 cell per unit) from the tree."""
    n = int(t.get('nb_seeds', 1)) + int(rng.integers(0, int(t.get('nb_seeds_random', 0)) + 1))
    out = []
    for k in range(n):
        a = rng.uniform(0, 2 * np.pi)
        d = rng.uniform(t.get('diffusion_radius_min', 3.0), t.get('diffusion_radius_max', 4.0)) * 2 / 3
        px, py = seed_xy(t)
        x = min(max(px + d * 1.5 * np.cos(a), cell_centre(33)), cell_centre(478))
        y = min(max(py + d * 1.5 * np.sin(a), cell_centre(33)), cell_centre(478))
        s = {k2: v for k2, v in t.items() if k2 not in ('address', 'blow_clock', 'danger_cell', 'bits', 'state_clock',
                                                         'bury_h', 'bury_ratio', 'buried', 'phys', 'vx', 'vy')}
        s.update(id='%s.s%d' % (t['id'], k), x=x, y=y, col=int(256 + 2 * x / 3), row=int(256 + 2 * y / 3),
                 state='seed', clock=0.0, stored=0.0, danger=False, hit=False, poured=0.0, absorbed=0.0, phys=1,
                 vx=0.0, vy=0.0)                         # a new entity: no hit flag from its parent
        out.append(s)
    return out


def _water_tree_absorb(W, sed, t):
    """dustai 0x100DA3C0 for one tree, on W / sed in place; returns the amount credited to the tree."""
    R = float(t['absorption_radius'])
    r = int(R * 2 / 3)
    c0, r0 = int(t['col']), int(t['row'])
    rows = np.arange(max(r0 - r, 33), min(r0 + r, 478) + 1)
    cols = np.arange(max(c0 - r, 33), min(c0 + r, 478) + 1)
    if not len(rows) or not len(cols):
        return 0.0
    w = W[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    s = sed[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    d2 = ((rows[:, None] - r0) ** 2 + (cols[None, :] - c0) ** 2).astype(np.float32)
    weight = np.float32(1) - np.minimum(d2 * np.float32(1 / (R * R)), np.float32(1))
    cap = np.float32(t['absorption_speed'] / (2 * r) ** 2)
    wet = w > 0
    take = np.minimum(np.maximum(w - np.float32(t['absorption_cell_min']), 0), cap) * weight
    take = np.where(wet, take, np.float32(0)).astype(np.float32)
    frac = np.where(wet, take / np.where(wet, w, 1), 0).astype(np.float32)
    w -= take
    s *= np.float32(1) - frac
    return float(take.sum(dtype=np.float64)) * t['absorption_factor']


def _water_tree_pour(t, speed, dt):
    """dustai 0x10081930: pour min(speed x dt, store) as a type-0 fluid modifier of radius rejection_radius,
    spread as amount / (pi x trunc(2R/3)^2) per cell."""
    amount = min(speed * dt, t['stored'])
    t['stored'] -= amount
    t['poured'] = amount
    R = float(t['rejection_radius'])
    area = np.pi * int(R * 2 / 3) ** 2
    if amount <= 0 or area <= 0:
        return []
    return [dict(type=0, col=float(t['col']), row=float(t['row']), radius=R, f3=0.0, amount=amount / area,
                 f5=0.0, sediment=0.0, temperature=0.0)]


TREE_FIRE_BASE = 16 + 1    # value added to FireIgnition: [[[0x1017989C]+0x20]+0x5C] (16 on Map 6, constant) + 1


def tree_fire_burst(c6, c7, col, row, block):
    """A fire tree's burst at the end of its burning phase (dustai 0x10082DD0 -> 0x10141550), on the vegetation
    components c6 / c7 in place: each of the 8 neighbouring cells (inside cells 33..478) holding a plant of type t
    is queued as a vegetation edit (col, row, FireIgnition[t] + 17 = + m_randomGridRange 16 + 1, dustai 0x10141550), and the game applies that as fire flag set
    (component 6 bit 6) and fire time = that value (component 7 bits 16-31), seen live 2026-11-27 on Map 6 (type 1:
    57, then the normal fire step; types 2 / 6, FireIgnition 4800: 4817, burned at once). block = the 512-byte
    per-type vegetation table (vegsim.ganja_block; FireIgnition low bytes at +0x00, high bytes at +0x10).
    Returns the number of cells lit."""
    n = 0
    for dr in (-1, 0, 1):  # (the tree's own cell is kept bare separately: tree_cell_clear)
        for dc in (-1, 0, 1):
            c, r = int(col) + dc, int(row) + dr
            if (dc or dr) and 33 <= c < 479 and 33 <= r < 479:
                t = int(c6[r, c]) & 15
                if t:
                    v = (block[t] | block[0x10 + t] << 8) + TREE_FIRE_BASE
                    c6[r, c] = np.uint32(int(c6[r, c]) | 0x40)
                    c7[r, c] = np.uint32((int(c7[r, c]) & 0xFFFF) | (min(v, 0xFFFF) << 16))
                    n += 1
    return n


TREE_BARE_STATES = {'fire': (2, 3, 4, 5), 'water': ('growing', 'absorbing', 'withering'),
                    'bang': ('growing', 'adult', 'ending')}
# States whose per-frame update calls dustai 0x1007EBD0 (read 2026-12-24): growing 0x10080990, adult 0x10080A50 (run
# first by the fire tree's burning cycle 0x10083540 and the water tree's absorbing state 0x10082720), flowering
# 0x10080BC0 (until its time is up) and withering 0x10080C90. Seeds, exploding / blow-up states do not.


def tree_cells_kept_bare(fire_trees=(), water_trees=(), bang_trees=()):
    """(col, row) of every tree that keeps its own cell free of plants this frame (TREE_BARE_STATES)."""
    out = []
    for lst, kind in ((fire_trees, 'fire'), (water_trees, 'water'), (bang_trees, 'bang')):
        states = TREE_BARE_STATES[kind]
        out += [(int(t['col']), int(t['row'])) for t in lst if t.get('state') in states]
    return out


def tree_cell_clear(c6, c7, col, row):
    """A rooted tree keeps its own cell bare (read 2026-12-24): every frame dustai 0x1007EBD0 queues
    (col, row, 0) through 0x101416C0 (species id 0 -> plant type 0) on the cell-list manager's plant-type list
    (M+0x08, push 0x10140B50), and the manager's drain 0x100DC610 applies it as component 6 low byte := 0 (no plant,
    status / fire / burned bits cleared; random nibble and higher bits, e.g. the die bit 12, kept) and component 7
    := 0 (vegetation and fire time). On c6 / c7 in place."""
    c, r = int(col), int(row)
    if 0 <= r < c6.shape[0] and 0 <= c < c6.shape[1]:
        c6[r, c] = np.uint32(int(c6[r, c]) & 0xFFFFFF00)
        c7[r, c] = np.uint32(0)


# ---------------------------------------------------------------- game-side grid edits (findings/ground-writers.md)
def game_disc_cells(col, row, radius):
    """Cells of dustai's disc iterator (0x100C6E40 / 0x100C6ED0) in its order: rows row - r .. row + r, each from
    col - h to col + h with h = trunc(r x sin(acos(dy / r))) worked out in float (so e.g. r 5, dy 3 may give 3, not 4)."""
    import math
    f = np.float32
    r = int(radius)
    out = []
    for y in range(row - r, row + r + 1):
        if r > 0:
            x = f(f(y - row) / f(r))
            h = int(f(f(math.sin(float(f(math.acos(float(x)))))) * f(r)))
        else:
            h = 0
        out.extend((c, y) for c in range(col - h, col + h + 1))
    return out


def game_ring_cells(col, row, radius):
    """Cells of dustai's circle iterator (0x100C6AB0 / 0x100C6C70, Andres' digital circle; its middle test is
    d <= 2 (r - y) where the textbook has <), in its order, duplicates as the game gives them."""
    r = int(radius)
    x, y, d = 0, r, r - 1
    out = []
    while y >= x:
        out.append((col + x, row + y))
        if x != y:
            out.append((col + y, row + x))
        if x:
            out.append((col - x, row + y))
        if y != x:
            out.append((col - y, row + x))
        if y:
            out.append((col + x, row - y))
        if y and x and x != y:
            out.append((col + y, row - x))
        if x and y:
            out.append((col - x, row - y))
        if y and x and x != y:
            out.append((col - y, row - x))
        if d >= 2 * x:
            d, x = d - 2 * x - 1, x + 1
        elif d <= 2 * (r - y):
            d, y = d + 2 * y - 1, y - 1
        else:
            d, y, x = d + 2 * (y - x) - 2, y - 1, x + 1
    return out


# Village founding (dustai, read 2026-12-11 / 12-16; findings/vegetation-fire-layers.md "Where new plants come
# from"): the village update (0x10077F60) once, when the village gets its totem, queues HardGround -a then
# SoftGround +a on the per-tick modifier list (0x10072E90, a = m_minSoftGroundQauntityToVeget 0.5, disc radius
# m_threatDetectionRadiusFactor x m_influenceRadius = 1.5 x 19 = 28.5 cells: rock turned to sand), and from the
# same update on plants one ring of its disc per AI update (0x10076960): rings 0..trunc(1.5 x 19 x 2/3) = 19.
VILLAGE_INFLUENCE = 19.0          # m_influenceRadius live on Map 10 (Village_0.ai says 14; the saves fit 19)
VILLAGE_THREAT_FACTOR = 1.5       # m_threatDetectionRadiusFactor
VILLAGE_MIN_SAND = 0.5            # m_minSoftGroundQauntityToVeget
VILLAGE_PLANT_TYPE = 11           # first village-vegetation type in the statue's VegetToKnowledge list (always 11)
VILLAGE_LAST_RING = int(np.float32(VILLAGE_THREAT_FACTOR) * np.float32(VILLAGE_INFLUENCE) * np.float32(2 / 3))


def village_soften(G, col, row, P=None):
    """A village's founding ground edit (dustai 0x10072E90): HardGround -0.5 then SoftGround +0.5 on the disc
    of radius 1.5 x influence around its cell, as two per-tick modifier entries. In place."""
    r = VILLAGE_THREAT_FACTOR * VILLAGE_INFLUENCE
    apply_modifiers(G, [dict(type=2, col=col, row=row, radius=r, amount=-VILLAGE_MIN_SAND),
                        dict(type=3, col=col, row=row, radius=r, amount=VILLAGE_MIN_SAND)], P)


def village_plant_ring(c6, c7, soft, col, row, ring, ptype=VILLAGE_PLANT_TYPE, min_sand=VILLAGE_MIN_SAND):
    """One ring of a village's planting (dustai 0x10076960): every cell of the game's circle of radius `ring`
    (game_ring_cells) inside 33..478 that is not burned (component 6 bit 0x80), has sand >= min_sand and is
    not already `ptype` gets `ptype` the way the manager's drain writes a type entry (0x100DC610: whole low
    byte, so a seedling with fire / burned bits clear; both timers 0; random nibble kept). In place; returns
    the number of cells planted."""
    n = 0
    for c, r in game_ring_cells(int(col), int(row), ring):
        if not (33 <= c < 479 and 33 <= r < 479):
            continue
        v = int(c6[r, c])
        if v & 0x80 or (v & 15) == ptype or soft[r, c] < np.float32(min_sand):
            continue
        c6[r, c] = np.uint32((v & ~0xFF) | ptype)
        c7[r, c] = 0
        n += 1
    return n


def ring_edit(T, W, col, row, amount, radius, mode=0):
    """One ring request (manager list +0x128, dustai 0x100D77D0; pushed by Vestige ripples): on every ring cell
    inside 33..478, ground := max(ground, 0) + sign(amount) x |amount| (sign(0) = +1); mode 1 limits |amount| to
    the cell's fluid. Sand is not touched. In place."""
    f = np.float32
    a = abs(f(amount))
    s = f(1) if f(amount) >= 0 else f(-1)
    for c, r in game_ring_cells(int(col), int(row), radius):
        if 33 <= c < 479 and 33 <= r < 479:
            m = a
            if mode == 1 and a - W[r, c] >= 0:
                m = f(W[r, c])
            T[r, c] = max(f(T[r, c]), f(0)) + s * m


def apply_cell_edits(G, lists, extra=None):
    """Apply one frame's manager cell lists (live_generators.read_cell_lists) as the game's manager update does
    (dustai 0x100DC610): set values, list by list in this order, entries in push order: sand, ground, fluid,
    component 3 (twice), plant type, vegetation time, fire time; then the ring requests. G: dustsim state (T, soft,
    W, sed); extra: the 8-component uint32 grid for the plant lists (components 6 / 7), or None to skip them.
    Returns the number of entries applied."""
    n = 0
    for name, key in (('sand', 'soft'), ('ground', 'T'), ('fluid', 'W'), ('comp3', 'sed'), ('comp3b', 'sed')):
        a = G[key]
        for c, r, v in lists.get(name, ()):
            if c < 512 and r < 512:
                a[r, c] = v
                n += 1
    if extra is not None and len(extra) > 7:
        c6, c7 = extra[6], extra[7]
        for c, r, v in lists.get('plant', ()):         # whole low byte, both timers 0, fire bit off (0x100DC6xx)
            if c < 512 and r < 512:
                c6[r, c] = np.uint32(((int(c6[r, c]) & ~0xFF) | (v & 0xFF)) & ~0x40)
                c7[r, c] = 0
                n += 1
        for c, r, v in lists.get('vegtime', ()):
            if c < 512 and r < 512:
                c7[r, c] = np.uint32((int(c7[r, c]) & 0xFFFF0000) | (v & 0xFFFF))
                n += 1
        for c, r, v in lists.get('firetime', ()):       # 0x100D74B0: fire time, fire bit = (value != 0)
            if c < 512 and r < 512:
                c7[r, c] = np.uint32((int(c7[r, c]) & 0xFFFF) | ((v & 0xFFFF) << 16))
                c6[r, c] = np.uint32(int(c6[r, c]) | 0x40 if v else int(c6[r, c]) & ~0x40)
                n += 1
    for c, r, amount, radius, mode in lists.get('ring', ()):
        ring_edit(G['T'], G['W'], c, r, amount, radius, mode)
        n += 1
    return n


SMOOTH_FIFTH = np.float32(0.2)       # [0x101548C4]


def smooth_rock(T, soft, col, row, radius, weight):
    """The game's rock smoothing (manager list +0x168, dustai 0x100D79A0; the editor's Ctrl-smooth and calderas):
    over game_disc_cells, cells 34..477, rock = ground - sand:
        new = rock + (0.2 x (rock[row+1] + rock + rock[row-1] + rock[col-1] + rock[col+1]) - rock) x weight,
    0 if not above 0; ground := new + sand (sand kept). Written in place in the iterator's order, so later cells
    see earlier results (as the game). Float32 throughout."""
    f = np.float32
    w = f(weight)
    for c, r in game_disc_cells(int(col), int(row), radius):
        if not (34 <= c < 478 and 34 <= r < 478):
            continue
        rk = lambda y, x: f(T[y, x]) - f(soft[y, x])
        r0 = rk(r, c)
        s = rk(r + 1, c) + r0
        s = s + rk(r - 1, c)
        s = s + rk(r, c - 1)
        s = rk(r, c + 1) + s
        new = f(f(f(s * SMOOTH_FIFTH) - r0) * w) + r0
        if new <= 0:
            new = f(0)
        T[r, c] = new + f(soft[r, c])


def smooth_sand(T, soft, col, row, radius, weight):
    """The game's sand smoothing (manager list +0x178, dustai 0x100D7D50): only cells with sand > 0, cells 34..477;
    the ground surface g moves the same way, new = g + (0.2 x (5-cell plus sum) - g) x weight, and is written only
    where new > rock (sand := new - rock, ground := new): sand never goes below 0 and rock is not touched."""
    f = np.float32
    w = f(weight)
    for c, r in game_disc_cells(int(col), int(row), radius):
        if not (34 <= c < 478 and 34 <= r < 478) or not soft[r, c] > 0:
            continue
        g0 = f(T[r, c])
        rock = g0 - f(soft[r, c])
        s = f(T[r + 1, c]) + g0
        s = s + f(T[r - 1, c])
        s = s + f(T[r, c - 1])
        s = s + f(T[r, c + 1])
        new = f(f(f(s * SMOOTH_FIFTH) - g0) * w) + g0
        if new - rock > 0:
            soft[r, c] = new - rock
            T[r, c] = new


# ---------------------------------------------------------------- explosive trees (DustAi::BangTree)
def bang_tree_hole(T, col, row, hole_radius=30.0, hole_depth=20.0):
    """The crater an explosive tree blasts (dustai 0x1007D870, read 2026-11-27), on the ground surface T in place;
    returns the number of cells written. r = trunc(hole_radius x 2/3) (20 cells); every cell of the 2r x 2r square
    col - r .. col + r - 1, row - r .. row + r - 1 inside 33..478 gets, from the ground before the blast
    (c = the tree's cell, g = the cell; world distance d = 1.5 x cell distance):
        depth  = ((hole_radius - d) / hole_radius)^2 x hole_depth      (not clamped at d > hole_radius: the square's
                                                                        corners are dug too, up to ~3.4 deep)
        target = max(c - depth, 0)
        new    = g if target > g else max(target, g - depth), clamped to 0..255
    i.e. a bowl hanging from the tree's own ground height; no cell drops more than `depth`. The value is queued
    (0x10140E80 -> manager list +0x48) and written as the ground height (component 0) by 0x100DC897; the sand
    thickness (component 1) is left as it was, so the material is simply removed. Water depth is untouched."""
    f = np.float32
    R, D = f(hole_radius), f(hole_depth)
    inv = f(1) / R
    r = int(float(R) * (2 / 3))
    c0, r0 = int(col), int(row)
    cols = np.arange(c0 - r, c0 + r)
    rows = np.arange(r0 - r, r0 + r)
    cols = cols[(cols >= 33) & (cols < 479)]
    rows = rows[(rows >= 33) & (rows < 479)]
    if not len(cols) or not len(rows) or not (0 <= r0 < T.shape[0] and 0 <= c0 < T.shape[1]):
        return 0
    wx = lambda v: np.asarray(v, f) * f(1.5) + f(0.75) + f(-384)
    dx = (wx(c0) - wx(cols))[None, :]
    dy = (wx(r0) - wx(rows))[:, None]
    dist = np.sqrt(dx * dx + dy * dy).astype(f)
    depth = (((R - dist) * inv) ** 2 * D).astype(f)
    c = f(T[r0, c0])
    target = np.maximum(c - depth, f(0))
    g = T[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]
    new = np.where(target > g, g, np.maximum(target, g - depth))
    g[...] = np.clip(new, 0, 255).astype(f)
    return g.size


def bang_fire_danger(c6, radius_key='grid_perception_radius'):
    """grid_danger for bang_tree_step: True when a burning plant cell (vegetation component 6, fire flag bit 6; c6
    may be None) or a lava cell (fluid < 0, any depth) lies in the square of +-trunc(grid_perception_radius x 2/3)
    = +-6 cells around the tree. The game's grid sensor (kind 0x0F) was seen live to report burning plant cells
    (Waves) and lava cells down to 0.03 deep (Story 10, 2026-11-27), at offsets up to 6 cells on both axes at once
    (e.g. (+6, -6)), so a square, not a disc. The water tree's grid sensor is the same kind (radius_key
    'danger_radius': +-10 cells; seen live on Story 10 to fire on burning plants and lava, offsets up to (+10, +10))."""
    def danger(G, t):
        r = int(t.get(radius_key, 10.0) * 2 / 3)
        c0, r0 = int(t['col']), int(t['row'])
        y0, y1, x0, x1 = max(r0 - r, 0), min(r0 + r + 1, 512), max(c0 - r, 0), min(c0 + r + 1, 512)
        if (G['W'][y0:y1, x0:x1] < 0).any():
            return True
        return c6 is not None and bool(((c6[y0:y1, x0:x1] & 0x40) != 0).any())
    return danger


def _tree_cell_ok(W, t):
    """The rooting cell test (dustai 0x1007EE60): water cells need |fluid| <= water_threshold_max, lava cells
    |fluid| <= lava_threshold_max (both minimums 0); height 0..255 and ground type 'any' always pass."""
    v = float(W[int(t['row']), int(t['col'])])
    lim = t.get('lava_threshold_max', 0.0) if v < 0 else t.get('water_threshold_max', 20.0)
    return abs(v) <= lim and (v >= 0 or lim > 0)


def bang_tree_step(G, trees, fire_trees=(), water_trees=(), dt=1 / 31, rng=None, grid_danger=None):
    """One frame of every explosive tree (dicts from sav_sources.bang_trees / live_generators.bang_trees), decoded
    2026-11-27 (findings/water-lava-sim.md "Explosive trees"). Changes G['T'] in place (craters) and the tree lists
    (removals, seeds); returns the blasts of this frame as (col, row) tuples.
    Adult (state 3, the generic tree update 0x10080A50): danger = a burning fire tree within
    entities_perception_radius (20 world units; 0x1007DB10), or the tree was hit by another blast (+0x35C bit 2), or
    grid_danger(G, tree) (the game's grid sensor, kind 0x0F within grid_perception_radius: what it detects is NOT
    decoded; None = not modelled). While in danger the danger timer grows by dt (it is never reset); past
    explosion_delay (0.2 s) the tree switches to exploding. Entering the exploding state (0x10080590 -> 0x1007E090):
    one seed thrown (0x1007F4F0(1): ejection physics not modelled, the seed is placed 2-2.7 cells away like a
    water tree's seed), the crater (bang_tree_hole), and every entity within entities_perception_radius is hit
    (0x1007DC70): seeds are removed, rooted trees of any kind get the hit flag, which only the adult update acts on
    (growing trees go off once grown, withering ones never do). Fire / water trees have explosion_delay 0, so an
    adult goes at once: a fire tree throws a seed and is removed after 1 s; a water tree enters its own blow-up
    state (its exploding-state slot 61 returns +0x3C8: pours its store at 300 / s for 5 s, then scatters one seed,
    water_tree_step; read 2026-12-24). Other entity kinds would be removed too, not modelled. The exploding tree is removed
    after explosion_duration (1 s). Seeds: seed_step (sink into sand, float, root once buried deeper than their size
    1, i.e. 5 s at rest on sand at least 1 thick) with the cell test (water and lava <= 5; no exclusions); the
    thrown seed's flight is not modelled. They grow for time_to_grow_tree (10 s), then are adults with
    no life time (-1 in every save). State 'ending' (4) trees are kept as they are (not modelled)."""
    rng = rng if rng is not None else np.random.default_rng()
    T = G['T']
    blasts, born, gone, fire_born = [], [], [], []
    surfaces = seed_surfaces(G) if any(t.get('state') == 'seed' for t in trees) else None
    for t in trees:
        st = t.get('state')
        t['clock'] = t.get('clock', 0.0) + dt
        if st == 'seed':
            if seed_step(G, t, 'bang', dt, lambda: _tree_cell_ok(G['W'], t), surfaces):
                t['state'], t['clock'] = 'growing', 0.0
        elif st == 'growing':                     # a blast's hit flag stays: the tree goes off once grown (seen live)
            if t['clock'] >= t.get('time_to_grow_tree', 10.0):
                t.update(state='adult', clock=0.0, danger_timer=0.0, danger=False)
        elif st == 'exploding':
            if t['clock'] >= t.get('explosion_duration', 1.0):
                gone.append(t)
        elif st == 'ending':                      # withering (state 4): removed after time_to_degenerate_tree,
            if t['clock'] >= t.get('time_to_degenerate_tree', 10.0):   # leaving a seed (generate seeds when dying)
                gone.append(t)
                born += _water_tree_seeds(dict(t, nb_seeds_random=0), rng)
        elif st == 'adult':
            reach2 = (t['entities_perception_radius'] / 1.5) ** 2
            t['danger'] = bool(t.get('hit')) or any(
                _tree_burning(f) and (f['col'] - t['col']) ** 2 + (f['row'] - t['row']) ** 2 <= reach2
                for f in fire_trees) or bool(grid_danger and grid_danger(G, t))
            if t['danger']:
                t['danger_timer'] = t.get('danger_timer', 0.0) + dt
            if t.get('danger_timer', 0.0) > t['explosion_delay']:
                t['state'], t['clock'] = 'exploding', 0.0
                blasts.append(t)
            elif not _tree_cell_ok(G['W'], t):   # cell test fails (water / lava deeper than 5): withers
                t['state'], t['clock'] = 'ending', 0.0   # (0x10080A50 -> state 4 +0x328; seen live 2026-11-27)
    for t in blasts:                                   # the game runs each tree's blast inside its own update;
        bang_tree_hole(T, t['col'], t['row'], t['hole_radius'], t['hole_depth'])   # same-frame order = list order
        born += _water_tree_seeds(dict(t, nb_seeds_random=0), rng)
        reach2 = (t['entities_perception_radius'] / 1.5) ** 2
        for lst, kind in ((trees, 'bang'), (fire_trees, 'fire'), (water_trees, 'water')):
            for o in lst:
                if o is t or (o['col'] - t['col']) ** 2 + (o['row'] - t['row']) ** 2 > reach2:
                    continue
                if o.get('state') in ('seed', 1):
                    gone.append(o)
                elif kind == 'bang' or o.get('state') in (2, 4, 'growing', 'withering'):
                    o['hit'] = True                    # only the adult update acts on the flag (0x10080A50): a growing
                    # tree goes off once grown; a withering one (0x10080C90) never does and still leaves its seed
                elif kind == 'water':                  # its exploding-state slot 61 (0x10081540) is the blow-up state
                    if o.get('state') == 'absorbing':  # +0x3C8: pours its store at 300 / s for 5 s, then scatters its
                        o['state'], o['blow_clock'] = 'blow_up', 0.0   # seed (leave 0x10082840) in water_tree_step
                elif o.get('state') not in ('exploding',):
                    o['state'], o['explode_clock'] = 'exploding', 0.0   # delay 0: next frame, then removed
                    if kind == 'fire':                 # exploding state's enter 0x10080590 -> slot +0xD4
                        fire_born += _fire_tree_thrown_seed(o, rng)   # 0x1007F880: throws one seed (2026-12-24)
    for o in fire_trees:                               # hit while growing, now grown: the adult update sees the flag
        if o.get('hit') and o.get('state') == 3:
            o.update(state='exploding', explode_clock=0.0, hit=False, active=False)
            fire_born += _fire_tree_thrown_seed(o, rng)
    for o in list(fire_trees):
        if o.get('state') == 'exploding':
            o['explode_clock'] = o.get('explode_clock', 0.0) + dt
            if o['explode_clock'] >= o.get('explosion_duration', 1.0):
                fire_trees.remove(o)
    for o in gone:
        for lst in (trees, fire_trees, water_trees):
            if o in lst:
                lst.remove(o)
    if fire_born:
        fire_trees.extend(fire_born)
    for s in born:
        s.update(state='seed', clock=0.0, danger_timer=0.0, danger=False, hit=False)
    trees.extend(born)
    return [(t['col'], t['row']) for t in blasts]


def _fire_tree_thrown_seed(t, rng):
    """The one seed a fire tree throws when it enters the exploding state (dustai 0x1007F4F0(1): m_nbSeedsForEachPeriod
    1 + random 0, thrown at m_seedEjectionAngle 20 +- 10 degrees, strength 20 +- 20; Pyrix_0.ai). The flight is not
    modelled: the seed is placed 3-5 world units away like a withered tree's seed (m_diffusionRadiusMin / Max)."""
    out = _water_tree_seeds(dict(t, nb_seeds=1, nb_seeds_random=0, diffusion_radius_min=3.0,
                                 diffusion_radius_max=5.0), rng)
    for s in out:
        s.update(state=1, clock=0.0, hit=False)
        s.pop('explode_clock', None)
    return out


def typed_fluid_args(e):
    """(rate, sediment, temperature) for fluid_modifier from a list entry of type 4-7, which names the
    modifier directly instead of picking it by sign and temperature as type 0 does. Fire trees (Map 6) push
    type 4 = RemoveWater with amount -0.166, radius 10 (seen live 2026-11-27); 5-7 not seen yet, signs
    assumed the same as type 0's (the DLL's Remove* modifiers take a negative rate)."""
    t, a = e['type'], abs(float(e.get('amount', 0.0)))
    sed = float(e.get('sediment', 0.0))
    if t == 4:
        return -a, sed, 0.0
    if t == 5:
        return a, sed, 0.0
    if t == 6:
        return -a, 0.0, max(float(e.get('temperature', 0.0)), 1.0)
    return a, 0.0, max(float(e.get('temperature', 0.0)), 1.0)


def modifier_calls(G, sources=(), repulsors=(), bury=True, P=None):
    """The game's own modifier calls for springs / vents / drains and RepulseFluid entries, for
    galileo.Resident.modify: [(kind, center, param)] in the order apply_sources + repulse_fluid use.
    Param = (signed rate, +-1, sediment, temperature) for the fluid modifiers (checked 2026-11-21 against
    fluid_modifier on a random grid: identical but for last-bit lava temperatures), (amount, mode, sediment,
    0) for RepulseFluid. With bury=True sets each source's 'activity' (bury rule) on G as given, before
    any modifier runs (as apply_sources); bury=False keeps the activity set by update_bury before the step."""
    calls = []
    if bury:
        update_bury(G, sources, P)
    for s in sources:
        act = s.get('activity', 1.0)
        rate = float(s['rate'] * act)
        if rate == 0:
            continue
        temp = float(s.get('temperature', 0.0))
        kind = ('AddLava' if rate > 0 else 'RemoveLava') if temp > 0 else ('AddWater' if rate > 0 else 'RemoveWater')
        calls.append((kind, (s['col'], s['row'], s['radius'], 0.0),
                      (rate, 1.0 if rate > 0 else -1.0, float(s.get('sediment', 0.0)), temp)))
    for e in repulsors:
        calls.append(('RepulseFluid', (e['col'], e['row'], e['radius'], 0.0),
                      (e['amount'], e['f5'], float(e.get('sediment', 0.0)), 0.0)))
    return calls


# ---------------------------------------------------------------- village repels (findings/water-lava-sim.md
# "Village repel push, exact" and "Village threat check, decoded")
REPEL = {   # per song: base size (m_radius, level 0), m_scaleFactor; peak: +6 radius at 1 + 2.2 (water only)
    'water': dict(size=40.0, scale=0.2, peak=True),
    'lava': dict(size=35.0, scale=0.05, peak=False),
}
REPEL_DURATION = 10.0        # s, m_minimalApplicationTime (episode length measured live: exactly 310 ticks)
VILLAGE_RADIUS = 19.0        # Village +0x1C8 (live, all Map 10 villages)
THREAT_RADIUS_FACTOR = 1.5   # m_threatDetectionRadiusFactor (Village_0.ai)
THREAT_WATER = 2.0           # m_threatWaterHeightThreshold: water depth
THREAT_LAVA = 1.5            # m_threatLavaHeightThreshold: lava depth
THREAT_MEMORY = 3.0          # s: 2 pi / (2 pi rad/s) x 3 (dustai 0x1014B210); a threat counts this long after the last hit
SWEEP_RATE = 2 * np.pi       # rad/s: the sampling angle (Village +0x2A0) turns once per second
WORLD_PER_CELL = 1.5         # world units per grid cell (dustai 0x101400C0: cell = trunc((world + 384) x 2/3), live)
REF_RADIUS = 10              # model only: reference height = lowest ground within this many cells (the game uses
                             # the lowest of the village's buildings, +0x2B4; live 0-2.2 below this estimate)
REPEL_BAR_SECONDS = 1.992    # music bar: peak pushes on every bar, all villages in step; on the music's own clock
                             # (live 2026-12-01, 70 bars, tools/live_music.py): 60-63 game steps, every peak push
                             # 1 step after the music player's bar flag


class VillageRepels:
    """Village repels as the game runs them (dustai, decoded 2026-11-27; findings "Village threat check, decoded").
    Threat sampling per village every update (Village update 0x10075650 -> 0x10074520 water, 0x100747D0 lava / fire):
      - while no repel of that song runs: 4 points at angles A + i x 90 deg and distances R x (1 - i/4), i = 0..3,
        R = 1.5 x 19 = 28.5 world units = 19 cells (the points sweep circles of 19, 14.25, 9.5 and 4.75 cells);
      - while it runs: 1 point at angle A and distance = the repel's current size in world units (40-48 water,
        35-36.75 lava; / 1.5 for cells);
      - A turns 2 pi per second. Points outside cells 33..478 are skipped.
      Water hit: depth > 2 and water surface (ground + depth) above the village's reference height. Lava hit:
      lava depth > 1.5. Fire hit: a burning plant (grid component 6 bit 0x40; needs `fire`).
      A song's threat flag is on while its last hit is less than 3 s old (water song: water hits; lava song: lava
      or fire hits).
    A song starts when its flag is on (the village knows it) and runs 10 s; at the end it restarts while the flag is
    still on. While on: radius = size x 2/3 (water truncated), amount 1; the size jumps to size x (1 + scale) once
    per repel start (not per 10 s restart) at the first half bar and shrinks back in 1 s; water also pushes one tick of radius + 6 at amount 3.2
    on every bar. Bars are REPEL_BAR_SECONDS of model time long and start at model tick 0 unless sync_bar() gives
    the tick of a peak push read from the game (LiveGame.bar_peak; takeover and compare mode). Not modelled:
    the villager's walk before the first push, the exact reference height (the game uses the village's buildings)."""

    def __init__(self, rate=31.0):
        self.rate, self.state, self.threat = rate, {}, {}
        self.bar = REPEL_BAR_SECONDS * rate     # ticks per music bar
        self.bar0 = 0.0                          # a tick with a peak push (bar phase)
        self.forced = set()     # songs forced on regardless of threat ('water' / 'lava'): the script's RepelTrigger

    @staticmethod
    def _cell(col, row, ang, dist):
        # village at its cell centre; points in world units, converted to a cell by truncation as the game does
        c = int(np.floor(col + 0.5 + np.cos(ang) * dist / WORLD_PER_CELL))
        r = int(np.floor(row + 0.5 + np.sin(ang) * dist / WORLD_PER_CELL))
        return (c, r) if 33 <= c < 479 and 33 <= r < 479 else None

    @staticmethod
    def reference_height(G, col, row):
        T = G['T']
        r0, c0 = max(row - REF_RADIUS, 0), max(col - REF_RADIUS, 0)
        sub = T[r0:row + REF_RADIUS + 1, c0:col + REF_RADIUS + 1]
        yy, xx = np.ogrid[r0:r0 + sub.shape[0], c0:c0 + sub.shape[1]]
        return float(sub[(yy - row) ** 2 + (xx - col) ** 2 <= REF_RADIUS ** 2].min())

    def _hits(self, G, col, row, kind, ang, active_size, fire):
        W, T = G['W'], G['T']
        if active_size is None:
            R = THREAT_RADIUS_FACTOR * VILLAGE_RADIUS
            pts = [self._cell(col, row, ang + i * 0.5 * np.pi, R * (1 - 0.25 * i)) for i in range(4)]
        else:
            pts = [self._cell(col, row, ang, active_size)]
        ref = self.reference_height(G, col, row) if kind == 'water' else 0.0
        for pt in pts:
            if pt is None:
                continue
            c, r = pt
            w = float(W[r, c])
            if kind == 'water':
                if w > THREAT_WATER and float(T[r, c]) + w > ref:
                    return True
            elif -w > THREAT_LAVA or (fire is not None and int(fire[r, c]) & 0x40):
                return True
        return False

    def warnings(self, G, totems, tick, fire=None):
        """Each built village's current warning type, as Village 0x10072930 gives it (read 2026-12-18): the village
        keeps three threat records {type, flag, timer} at +0x27C / +0x288 / +0x294 = water 0 / lava 1 / fire 2, each
        on while its last hit is under 3 s old; the answer is the highest record that is on (fire over lava over
        water), else None (-1 in the game). Used by the script's CountVillageWarnings (Story 6 counts type 2).
        Sets t['warning'] on every built totem and returns {totem id: type}. The game samples every village; the
        point pattern follows the running song's size for water and lava / fire as in entries() (model: the idle
        sweep when that song is not running here)."""
        dt, ang = 1.0 / self.rate, SWEEP_RATE * tick / self.rate
        ages = self.__dict__.setdefault('warn_age', {})
        out = {}
        for t in totems:
            if not t.get('built'):
                t.pop('warning', None)
                continue
            tid, col, row = t.get('id'), int(t['col']), int(t['row'])
            cur = None
            for typ, kind in ((0, 'water'), (1, 'lava'), (2, 'fire')):
                song = 'water' if kind == 'water' else 'lava'
                st = self.state.get((tid, song))
                size = st['size'] if st is not None and tick < st['end'] else None
                if kind == 'fire':
                    hit = fire is not None and self._hits_fire(G, col, row, ang, size, fire)
                elif kind == 'lava':
                    hit = self._hits(G, col, row, 'lava', ang, size, None)
                else:
                    hit = self._hits(G, col, row, 'water', ang, size, None)
                age = 0.0 if hit else ages.get((tid, kind), 1e9) + dt
                ages[(tid, kind)] = age
                if age < THREAT_MEMORY:
                    cur = typ
            t['warning'] = cur
            out[tid] = cur
        return out

    def _hits_fire(self, G, col, row, ang, active_size, fire):
        if active_size is None:
            R = THREAT_RADIUS_FACTOR * VILLAGE_RADIUS
            pts = [self._cell(col, row, ang + i * 0.5 * np.pi, R * (1 - 0.25 * i)) for i in range(4)]
        else:
            pts = [self._cell(col, row, ang, active_size)]
        return any(pt is not None and int(fire[pt[1], pt[0]]) & 0x40 for pt in pts)

    def sync_bar(self, peak_tick):
        """Put the bars in phase with the game: `peak_tick` is a tick (in the units passed to entries) with a
        peak push."""
        self.bar0 = float(peak_tick)

    def _bar(self, t, shift=0.0):
        return int(np.floor((t - self.bar0) / self.bar - shift))

    def entries(self, G, reps, tick, fire=None):
        """This tick's RepulseFluid entries: entries with a 'totem' key are village songs and are gated by
        the rule above; others pass unchanged. fire: grid component 6 (uint32) for the lava song's fire test."""
        out, dt = [], 1.0 / self.rate
        ang = SWEEP_RATE * tick * dt
        for e in reps:
            tid = e.get('totem')
            if tid is None:
                out.append(e)
                continue
            kind = 'water' if e['f5'] < 0 else 'lava'
            key, cfg = (tid, kind), REPEL[kind]
            st = self.state.get(key)
            running = st is not None and tick < st['end']
            col, row = int(round(e['col'])), int(round(e['row']))
            hit = kind in self.forced or self._hits(G, col, row, kind, ang, st['size'] if running else None, fire)
            age = 0.0 if hit else self.threat.get(key, 1e9) + dt
            self.threat[key] = age
            if not running:
                if age >= THREAT_MEMORY:
                    self.state.pop(key, None)
                    continue
                jump = st['jump'] if st is not None else None   # a restart while still threatened keeps it: the size
                st = self.state[key] = dict(end=tick + REPEL_DURATION * self.rate, jump=jump, size=cfg['size'])
                                                    # jumps once per repel start, not per 10 s episode (live 2026-12-01)
            base = cfg['size']
            if st['jump'] is None and self._bar(tick, 0.5) != self._bar(tick - 1, 0.5):
                st['jump'] = tick                                   # first half bar of the episode
            size = base
            if st['jump'] is not None:
                size = max(base, base * (1 + cfg['scale']) - base * cfg['scale'] * (tick - st['jump'] + 1) / self.rate)
                # + 1: one frame of shrinking before the push (live: radius 31 on the jump tick, not trunc(48 x 2/3) = 32)
            st['size'] = size
            radius = float(int(size * 2 / 3)) if kind == 'water' else size * 2 / 3
            amount = 1.0
            if cfg['peak'] and self._bar(tick) != self._bar(tick - 1):
                radius, amount = float(int(size * 2 / 3) + 6), 3.2
            out.append(dict(e, radius=radius, amount=amount))
        return out


def tick(G, P, sources=(), repulsors=(), step_fn=None):
    """One full game tick as far as modelled: border ring reset, step(), sources, then RepulseFluid
    modifiers (village outposts; entries with col, row, radius, amount, f5). The 32-cell band
    outside the ring is kept unchanged. Not modelled: tides/waves, script changes, player powers.
    step_fn(G, P) replaces step() (e.g. the game's own DLL step; it must return fresh arrays). G is not changed."""
    update_bury(G, sources, P)                         # the game's AI reads the state before the step (2026-12-04)
    G = dict(G, T=G['T'].copy(), soft=G['soft'].copy(), W=G['W'].copy(), sed=G['sed'].copy())
    set_border_ring(G, P)                              # on copies: G may be the state a viewer is drawing (the reset ring
    out = (step_fn or step)(G, P)                      # showed up as a fake 35-unit ring difference in compare mode)
    out['plants'] = G.get('plants')                    # erosion-blocking plants: kept until the caller updates them
    restore_band(out, G)                               # fresh arrays: copy the old band into them
    apply_sources(out, sources, P, bury=False)
    for e in repulsors:
        repulse_fluid(out, e['col'], e['row'], e['radius'], e['amount'], e['f5'])
    return out


def restore_band(out, G):
    """Copy the fixed 32-cell band outside the processed area (everything outside rows / cols RING[0]..RING[1])
    of T, soft, W, sed and F from G into out, in place (the step writes new values there; the game never
    changes them). grid_gpu.restore_band is the GPU version."""
    a, b = RING
    band = ((slice(0, a), slice(None)), (slice(b + 1, None), slice(None)),
            (slice(a, b + 1), slice(0, a)), (slice(a, b + 1), slice(b + 1, None)))
    for k in ('T', 'soft', 'W', 'sed'):
        for sl in band:
            out[k][sl] = G[k][sl]
    for ys, xs in band:
        out['F'][:, ys, xs] = G['F'][:, ys, xs]


def repulse_fluid(G, col, row, radius, amount, mode, skip=SKIP):
    """kModifier_RepulseFluid (SimulatorModifierTemplate::RepulseFluid in GalileoSimulatorWater.dll):
    pushes fluid out of a disc by rewriting the stored outflows. Village outposts use it (mode -1 =
    water; mode > 0 = lava). For each cell of the chosen fluid (water mode: depth >= 0, so dry cells too) with d <= radius:
      s = 1 - d / radius
      outflows = old outflows * (1 - s) + 256 * amount * s * (outward unit vector split into L/R/U/D)
      if their sum exceeds the depth x 256, all four are scaled down to the depth; then rounded.
    Nothing else changes. Matched against the DLL with tools/simstep/modstep.exe (galileo.modify)."""
    f32 = np.float32
    W, F = G['W'], G['F']
    r0, r1 = max(int(row - radius - 1), skip), min(int(row + radius + 1), 511 - skip)
    c0, c1 = max(int(col - radius - 1), skip), min(int(col + radius + 1), 511 - skip)
    ys, xs = np.mgrid[r0:r1 + 1, c0:c1 + 1]
    dx, dy = (xs - f32(col)).astype(f32), (ys - f32(row)).astype(f32)
    d = np.sqrt(dx * dx + dy * dy).astype(f32)
    w = W[r0:r1 + 1, c0:c1 + 1]
    target = (w < 0) if mode > 0 else (w >= 0)          # water mode includes dry cells (their flows -> 0)
    inside = target & (d <= f32(radius))                # centre cell: old flows x 0, no push -> 0
    if not inside.any():
        return
    inv_r = f32(1) / f32(radius)                        # the DLL uses a refined rsqrt(r^2): last-bit
    s = (f32(1) - d * inv_r).astype(f32)                # differences can flip an exact .5 when rounding
    push = f32(256) * f32(amount) * s
    dd = np.where(d > 0, d, 1)
    comp = np.stack([np.maximum(-dx, 0), np.maximum(dx, 0), np.maximum(dy, 0), np.maximum(-dy, 0)]) / dd * push   # L R U D
    old = F[:, r0:r1 + 1, c0:c1 + 1].astype(f32)
    new = (old * (f32(1) - s) + comp).astype(f32)
    cap = np.abs(w) * f32(256)
    tot = new.sum(0)
    new = np.where(tot > cap, new * (cap / np.where(tot > 0, tot, 1)), new)
    region = F[:, r0:r1 + 1, c0:c1 + 1]
    region[:, inside] = np.rint(new[:, inside]).astype(region.dtype)


EDGE_LINE = (36, 476)      # the wave manager writes the line 36 cells in from each edge, cells 36..475


def edge_cells(side):
    """(ys, xs) of the 440 cells the wave manager walks on edge `side`, in buffer order i = 36..475
    (dustai 0x10111351..): 0 = column 36 (y = i), 1 = row 476 (x = i), 2 = column 476 (y = 512 - i),
    3 = row 36 (x = 512 - i)."""
    i = np.arange(36, 476)
    if side == 0:
        return i, np.full_like(i, 36)
    if side == 1:
        return np.full_like(i, 476), i
    if side == 2:
        return 512 - i, np.full_like(i, 476)
    return np.full_like(i, 36), 512 - i


def apply_edges(G, border_level, profiles):
    """Waves / tsunamis (dustai wave manager 0x10111250): for every edge with an active wave, set the fluid
    of its line cells to max(border level - ground, 0) + profile[i]. profiles: {side: 512 floats}."""
    W, T = G['W'], G['T']
    for side, prof in profiles.items():
        ys, xs = edge_cells(side)
        W[ys, xs] = (np.maximum(np.float32(border_level) - T[ys, xs], 0) + prof[36:476]).astype(np.float32)

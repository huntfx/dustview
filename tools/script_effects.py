"""Level-script effects that change the grid, besides FluidGenerator / Tide / Wave / Tsunami / TerraForming:
GlobalRain, Crack and RepelTrigger, as dustai runs them (decoded 2026-11-27, findings/script-effects.md).
CoastErosion and Season are listed in `make_effect` but change nothing in the fluid grid (see the findings).

Each object takes the effect dict from sav_sources.effect (+ the state dict G where needed) and is stepped once
per game frame (= one simulation tick) with `frame(dt, G)`; `done` turns True when the game would drop the action.

    eff = make_effect(e, G)             # None for effects without a grid change
    each tick, after the water step:    eff.frame(dt, G)

- GlobalRain: one AddWater entry per frame centred on cell (239, 239) with radius 473.05 (the whole map), rate
  WaterQuantity x dt per cell, sediment WaterSedimentQuantity x 0.01, temperature WaterTemperature clamped to 0..2040
  x 0.125 (0 on every level: water). It is an ordinary per-tick-list fluid entry (type 0, as springs), so
  `frame(dt)` returns it as a source dict for dustsim.apply_sources; pass G to apply it directly instead.
- Crack: a zig-zag trench dug into the ground over a few seconds (soft layer first, then rock, rock not below 0).
  The path and the per-cell depths use the game's random numbers, so the shape is the game's rule with our own
  random draws (not the same trench as in a given play-through).
- RepelTrigger: forces a village threat flag on every village while it runs (`forced` = {'water'} for song 0);
  the caller makes dustsim.VillageRepels treat that song as threatened (see `forced`).
"""
import math, random
import numpy as np

import dustsim

CELL = 1.5                    # world units per cell (dustai 0x10012EE0 / 0x100974F0)
ORIGIN = -384.0               # world coordinate of cell 0's lower edge
LIMIT = 255.0                 # ground / sand values are clamped to 0..255 when queued (0x10140E80, 0x101415E0)


def cell_to_world(c):
    return np.asarray(c, np.float64) * CELL + 0.75 + ORIGIN


def world_to_cell(w):
    """dustai 0x100974F0 / 0x101400C0: trunc((w + 384) x 2/3), clamped to 0..511."""
    return int(min(max(int((w - ORIGIN) * (2.0 / 3.0)), 0), 511))


# ---------------------------------------------------------------- GlobalRain
class GlobalRain:
    """dustai action GlobalRain (vtable 0x10160B28; fields +0x1C WaterQuantity, +0x20 WaterTemperature,
    +0x24 WaterSedimentQuantity; per-frame method 0x100A5890 -> 0x10140C30). Runs while its timer is below
    Duration (the base check 0x10096370, timer advanced by dt before the entry is pushed)."""
    COL = ROW = 239           # 0xEF, the centre the game passes
    RADIUS = 473.054443359375  # constant 0x10160B68

    def __init__(self, e):
        self.duration = float(e['duration'])
        self.quantity = float(e.get('water_quantity', 0.0))
        self.sediment = float(e.get('water_sediment_quantity', 0.0)) * 0.01          # 0x10154604
        self.temperature = min(max(float(e.get('water_temperature', 0.0)), 0.0), 2040.0) * 0.125
        self.timer = 0.0
        self.done = False

    def frame(self, dt, G=None, P=None):
        """One frame: returns this frame's source dict (or None once ended). With G, also applies it to G."""
        if self.done or not (self.timer >= 0 and (self.duration < 0 or self.timer < self.duration)):
            self.done = True
            return None
        self.timer += dt
        src = dict(col=self.COL, row=self.ROW, radius=self.RADIUS, rate=self.quantity * dt, sediment=self.sediment,
                   temperature=self.temperature, activity=1.0, kind='rain')
        if G is not None:
            ys, xs = dustsim.disc(self.COL, self.ROW, self.RADIUS)
            dustsim.fluid_modifier(G, ys, xs, src['rate'], self.sediment, self.temperature, P)
        return src


# ---------------------------------------------------------------- RepelTrigger
class RepelTrigger:
    """dustai action RepelTrigger (vtable 0x10160D20): start (0x100A69D0) sets Village +0x2E4 + 4 x song = 1 on every
    object of type 0x10800001, end (0x100A6B20) sets it back to 0. +0x2E4 / +0x2E8 / +0x2EC are the water / lava /
    fire threat overrides read by the threat check 0x100728B0 (findings/water-lava-sim.md "Threat flags"), so while it
    runs every village's song of that kind counts as threatened. Duration as GlobalRain (base check)."""
    KINDS = {0: 'water', 1: 'lava', 2: 'fire'}

    def __init__(self, e):
        self.duration = float(e['duration'])
        self.kind = self.KINDS.get(int(e.get('song', 0)), 'water')
        self.timer = 0.0
        self.done = False

    @property
    def forced(self):
        """Songs forced on now: {'water'} / {'lava'} ('fire' forces the lava song, as a fire hit does)."""
        if self.done:
            return set()
        return {'lava' if self.kind == 'fire' else self.kind}

    def frame(self, dt, G=None):
        if self.done or not (self.timer >= 0 and (self.duration < 0 or self.timer < self.duration)):
            self.done = True
            return
        self.timer += dt


# ---------------------------------------------------------------- Crack
TEMPLATE = dict(width=5.0, bottom_width=2.0, noise_width=2.0, depth=15.0, spreading_speed=0.3, deepening_speed=0.3,
                progression_speed=0.3, random_width=3.0, random_depth=5.0, random_spreading_speed=0.2,
                max_length=150.0, zigzag_amplitude=15.0, zigzag_min=9.0, zigzag_max=20.0)   # Crack_0.ai


def _line(c0, r0, c1, r1):
    """The game's cell line iterator (dustai 0x100C6F80 setup, 0x100C7040 step): Bresenham along the major axis
    (rows when |dr| >= |dc|, so ties go to rows), error starting at 2 dv - du, a minor step only while the error
    is > 0. It returns the start cell and every cell up to, but NOT including, the end cell (nothing when start
    == end)."""
    out = []
    steep = abs(r1 - r0) >= abs(c1 - c0)
    u0, v0, u1, v1 = (r0, c0, r1, c1) if steep else (c0, r0, c1, r1)
    du, dv = u1 - u0, v1 - v0
    su, sv = (1 if du >= 0 else -1), (1 if dv >= 0 else -1)
    du, dv = abs(du), abs(dv)
    err, u, v = 2 * dv - du, u0, v0
    while u != u1:
        out.append((v, u) if steep else (u, v))
        if err > 0:
            err += 2 * dv - 2 * du
            v += sv
        else:
            err += 2 * dv
        u += su
    return out


class Crack:
    """dustai action Crack (vtable 0x1015F968, start 0x100A3590 -> spawn 0x100A32E0) and the world object
    DustAi::Crack (vtable 0x10159AD0): init 0x10060F90 builds the dig points, update 0x1005F910 -> 0x1005F4B0 digs
    them once per frame. The action ends when the object reports done (+0x234 bit 0; check 0x100A3E00), not after
    its Duration.

    half_width: the object's +0x20C `defaultWidthBy2`, the template's width x 0.5 = 2.5: set together with the width
    when the object reads its template settings (vtable method 0x1005EDB0, store at 0x1005EF25); the spawn then
    overwrites only the width (+0x1C8) with the script's value and builds the points (0x10060F90) before posting
    event 3, whose handler (0x100615A0) sets +0x20C = script width x 0.5 too late for the points (they are rebuilt
    only when empty, event 4). rng: random.Random for the game's random draws (engine RNG, uniform assumed)."""

    def __init__(self, e, G, rng=None, half_width=None):
        self.rng = rng or random.Random(1)
        self.f = f = {k: float(e.get(k, TEMPLATE.get(k, 0.0))) for k in sav_fields()}
        self.col, self.row = int(e['col']), int(e['row'])
        self.half_width = TEMPLATE['width'] * 0.5 if half_width is None else float(half_width)
        T = G['T']
        a = math.radians(f['direction'])                                  # x 0.0174533 (0x10177EB8); cos -> x (col)
        self.dir = np.array([math.cos(a), math.sin(a)])
        self.origin = np.array([cell_to_world(self.col), cell_to_world(self.row), float(T[self.row, self.col])])
        self.progress = 0.0                                               # +0x204
        self.spread = 0.0                                                 # +0x208
        self.done = False
        self._build(T)

    # -- init (0x10060F90)
    def _path(self):
        """Zig-zag path from the origin to origin + length x dir (0x10060440): segments alternate sides; each
        segment's length is random in [max(offset, zigzag_min), zigzag_max] (offset = the last point's distance
        from the axis) and its angle off the axis random between asin(offset / len) (back to the axis) and
        asin((amplitude / 2 + offset) / len) (amplitude / 2 past it; 0 if that ratio is > 1). Stops when the end is
        within one segment. No zig-zag when |amplitude| <= 2.5, min > max or |max| <= 2.5 (0x101547A4)."""
        f, o, d = self.f, self.origin[:2], self.dir
        end = o + f['length'] * d
        pts = [o.copy()]
        amp, lo_len, hi_len = f['zigzag_amplitude'], f['zigzag_min'], f['zigzag_max']
        if abs(amp) <= 2.5 or lo_len > hi_len or abs(hi_len) <= 2.5:
            return pts + [end]
        perp = np.array([d[1], -d[0]])
        side = 1.0
        for _ in range(100000):
            p = pts[-1]
            lat = float(np.dot(p - o, perp))
            off = abs(lat)
            seg = self.rng.uniform(max(off, lo_len), hi_len)
            if seg <= 0 or np.hypot(*(end - p)) <= seg:
                break
            if off > seg:                                                 # 0x10060862: straight on, length = offset
                a1 = a2 = 0.0
                seg = off
            else:
                x = (amp * 0.5 + off) / seg
                a1 = 0.0 if x > 1 else max(math.asin(x), 0.0)
                a2 = math.asin(off / seg)
            ang = self.rng.uniform(min(a1, a2), max(a1, a2))
            side = -math.copysign(1.0, lat) if off > 1e-6 else side      # head for the other side of the axis
            pts.append(p + seg * (math.cos(ang) * d + side * math.sin(ang) * perp))
            if off <= 1e-6:
                side = -side
        return pts + [end]

    def _build(self, T):
        f, rng = self.f, self.rng
        o = self.origin
        end = np.array([*(o[:2] + f['length'] * self.dir), o[2]])
        perp = np.array([self.dir[1], -self.dir[0]])
        hb = f['bottom_width'] * 0.5
        pts = []                                                          # (col, row, distanceToCrack, depthMax)
        path = self._path()
        for a, b in zip(path[:-1], path[1:]):
            for c, r in _line(world_to_cell(a[0]), world_to_cell(a[1]), world_to_cell(b[0]), world_to_cell(b[1])):
                cw = np.array([cell_to_world(c), cell_to_world(r), float(T[r, c])])
                d0, d1 = np.linalg.norm(cw - o), np.linalg.norm(cw - end)
                t = min(d0, d1) / ((d0 + d1) * 0.5) if d0 + d1 > 0 else 0.0
                depth = (f['depth'] + f['random_depth']) * t
                w = rng.uniform(0.0, f['random_width']) + self.half_width * t
                reach = f['noise_width'] + w
                for sgn in (1.0, -1.0):                                   # 0x10060A10, both sides
                    sc = world_to_cell(cw[0] + sgn * perp[0] * reach)
                    sr = world_to_cell(cw[1] + sgn * perp[1] * reach)
                    for c2, r2 in _line(c, r, sc, sr)[1:]:   # 0x10060A10 skips the centre; the iterator never gives the end
                        dd = math.sqrt((cell_to_world(c2) - cw[0]) ** 2 + (cell_to_world(r2) - cw[1]) ** 2
                                       + (float(T[r2, c2]) - cw[2]) ** 2)
                        noise = rng.uniform(0.0, f['random_depth'])
                        if dd < hb:
                            v = depth + noise
                        elif dd < w:
                            v = noise + depth * (1.0 - (dd - hb) / (w - hb))
                        else:
                            v = noise
                        pts.append((c2, r2, dd, v))
                pts.append((c, r, 0.0, depth))
        a = np.array(pts, np.float64).reshape(-1, 4)
        self.pc, self.pr = a[:, 0].astype(np.int64), a[:, 1].astype(np.int64)
        self.pdist, self.pmax = a[:, 2], a[:, 3]
        self.pdug = np.zeros(len(a))
        self.inside = (self.pc >= 33) & (self.pc < 479) & (self.pr >= 33) & (self.pr < 479)
        self.wx, self.wy = cell_to_world(self.pc), cell_to_world(self.pr)

    # -- update (0x1005F4B0, called with depth factor 1.0; speeds are per frame, dt is not used)
    def frame(self, dt, G):
        if self.done:
            return 0
        f = self.f
        self.progress += f['progression_speed']
        self.spread += f['spreading_speed'] + self.rng.uniform(0.0, f['random_spreading_speed'])
        T, S = G['T'], G['soft']
        o = self.origin
        g = T[self.pr, self.pc].astype(np.float64)
        dist = np.sqrt((self.wx - o[0]) ** 2 + (self.wy - o[1]) ** 2 + (g - o[2]) ** 2)
        reached = (self.progress > dist) & (self.spread > self.pdist)
        dig = reached & self.inside & (self.pmax > self.pdug)
        not_done = (~reached).any() or dig.any()
        if dig.any():
            idx = np.nonzero(dig)[0]
            dd = np.minimum(self.pmax[idx] - self.pdug[idx], f['deepening_speed'])
            self.pdug[idx] += dd
            r, c = self.pr[idx], self.pc[idx]
            soft = S[r, c].astype(np.float64)
            ground = T[r, c].astype(np.float64)
            hard = ground - soft
            sand_only = soft > dd
            new_soft = np.where(sand_only, soft - dd, 0.0)
            new_hard = np.where(sand_only, hard, hard - np.minimum(dd - soft, hard))
            new_soft = np.clip(new_soft, 0, LIMIT)
            new_ground = np.clip(new_hard + new_soft, 0, LIMIT)
            # the game queues the writes and applies them later, so every point reads the grid as it was at the
            # start of the frame and the last write to a cell wins (points repeat where segments / sides overlap)
            key = r * 512 + c
            _, last = np.unique(key[::-1], return_index=True)
            keep = len(key) - 1 - last
            S[r[keep], c[keep]] = new_soft[keep].astype(np.float32)
            T[r[keep], c[keep]] = new_ground[keep].astype(np.float32)
        if not not_done:
            self.done = True
        return int(dig.sum())


def sav_fields():
    import sav_sources
    return sav_sources.CRACK_FIELDS


# ---------------------------------------------------------------- factory
NO_GRID_CHANGE = {
    'CoastErosion': 'switches the world object\'s coast-erosion flag on at start and off at end; with Duration 0 '
                    '(Story 1, the only use) both happen in the same script update, so erosion never runs',
    'Season': 'changes vegetation parameters (VegetationInterface season index); no fluid-grid change',
}


def make_effect(e, G=None, rng=None, crack_half_width=None):
    """Object for a grid-changing effect, or None (also for CoastErosion / Season, see NO_GRID_CHANGE)."""
    name = e['name']
    if name == 'GlobalRain':
        return GlobalRain(e)
    if name == 'RepelTrigger':
        return RepelTrigger(e)
    if name in ('Crack', 'RandomCrack') and G is not None and 'col' in e:
        return Crack(e, G, rng=rng, half_width=crack_half_width)
    return None


def main():
    """Run Story 13's first crack on the level file and report how much ground it removes."""
    import os, sys, sav, sav_sources as ss
    sys.stdout.reconfigure(encoding='utf-8')
    level = sys.argv[1] if len(sys.argv) > 1 else 'ALPHA_Map13_Origin'
    _, u = sav.read_sav(os.path.join(ss.INSTALL, 'DUST', 'DustSave', 'Ingame', level + '.sav'))
    lay = lambda k: np.frombuffer(u[0x80 + k * 0x100000:0x80 + (k + 1) * 0x100000], np.float32).reshape(512, 512).copy()
    G = dict(T=lay(0), soft=lay(1), W=lay(2), sed=lay(3))
    effects = []

    def walk(lst):
        for r in lst['rules']:
            for x in r['effects']:
                walk(x) if x['name'] == 'Sequence' else effects.append(x)
    walk(ss.find_root(u))
    for i, e in enumerate(x for x in effects if x['name'] == 'Crack'):
        T0 = G['T'].copy()
        cr = Crack(e, G, rng=random.Random(i))
        n = 0
        while not cr.done and n < 3000:
            cr.frame(1 / 30, G)
            n += 1
        d = T0 - G['T']
        print('crack %d at (%d,%d) dir %g len %g: %d points, done after %d frames (%.1f s), %d cells lowered, max %.1f, '
              'volume %.0f' % (i, e['col'], e['row'], e['direction'], e['length'], len(cr.pc), n, n / 30,
                               (d > 0).sum(), d.max(), d.sum()))


if __name__ == '__main__':
    main()

"""From Dust volcanoes (dustai DustAi::Volcano), decoded 2026-11-27 from dustai.win32.f.dll; rules and
evidence in findings/volcanoes.md.

A volcano is a FluidGenerator subclass (class vtable 0x1015C1B0, update 0x100796E0). Each frame:
  1. the generator base update (0x100667F0) emits lava like any lava vent, with the rate (+0x1F8,
     m_quantityPerFrame, fluid per cell per tick) and temperature (+0x1F0, editor units = 8 x simulator)
     the volcano set on the PREVIOUS frame, over its disc (size = diameter in cells);
  2. a pending phase from the script (VolcanoChangePhase -> +0x2C0) is switched to (state timer reset);
  3. the phase handler runs (0x10079590 dispatch):
     1 eruptive  (0x100785B0): rate = EruptiveQuantity(t / D1) x quantity factor, temperature =
                 trunc(EruptiveTemperature(t / D1) x temperature factor); after D1 -> 2
     2 sleeping  (0x10078190): rate 0; after D2 -> 3
     3 warning   (0x10078AD0): rate 0 for a fixed 10 s (0x1015C18C; the "pre-explosion 10 s" sound);
                 then current height h = max(0, ground at the vent - base) and -> 4
     4 explosive (0x10078B40): explosions every rand(7, 12) s, each throwing rand(10..15) bombs a few per
                 frame; while bombs are left, a crater brush (hard relative subtract, brush slot 2
                 Dust_Brush_Cratere1, strength 1, diameter trunc(crater radius factor x R(h) x 4/3) cells)
                 is queued every frame as long as the vent's ground is above base + h - crater depth
                 factor x D(h); once all are thrown, an ash brush (soft relative add, slot 2, diameter
                 trunc(80 x 4/3) = 106 cells, strength 0.01) every frame until 2 s before the next explosion;
                 rate / temperature from the Explosive curves (quantity curve is 0: no lava); after D4 with
                 no bombs left -> 1.
  base = the vent's ground minus the stored current height when the level loads (0x10078A20).
Phase durations / factors come from the volcano's save entry (sav_sources.volcanoes) and the script's
VolcanoChange* effects (apply_effect). Curves: Wor_BD00993D.lin.bf *Phase*.crv and
Cra(t)erXFromVolcanoHeight.crv, evaluated with terraform.Curve (x and y stored as fractions of their ranges).

Bombs (findings/volcanoes.md "Bombs"): thrown at 0x10078810 with the exact launch rule (elevation 60-90 deg,
speed 45-60 world units / s, random heading), flown with gravity -20 and air drag 0.2 x v (0x100DE3F0), and
their first touch of the ground recorded in `v.impacts` (this frame) / `v.bombs` (in flight). They change
nothing on the grid: no dustai code of the bomb or its physics writes the grid or the modifier list.
Not modelled: bounces / rolling / the split into 2-4 children (no grid effect either), the engine's
8-brushes-per-frame cap (0x101417A0), the random generator's exact sequence.

API:
    vols = volcanoes_from_level(u)                 # u = unpacked .sav (sav.read_sav(path)[1])
    v.apply_effect(effect_dict)                    # a VolcanoChange* effect from sav_sources.effect
    sources, brushes = v.frame(dt, G)              # G['T'] (ground) / G['soft']; applies the brushes to G
                                                   # with terraform.apply_brush unless apply=False
Command line (phase timeline driven by the level script, static ground):
    python volcano.py ALPHA_Map9_TheGreatCaldeira [seconds=600] [--villages "0:0,60:1"]
"""
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sav, sav_sources as ss
import terraform

FRAME = terraform.FRAME
WARNING_DURATION = 10.0        # state 3 length, dustai 0x1015C18C
# The crater stop check sees the vent's ground one frame late (live, Story 9, 2026-12-01: the game always digs once more
# after the ground passes base + h - depth, e.g. 76.48 below the 76.89 line -> 75.49; Story 4's bursts were one frame
# longer than the model's too). Where the stale height comes from in the game (engine height query) was not traced.
STALE_CRATER_CHECK = True
WORLD_TO_DIAMETER = 4 / 3      # 0x1015C2A0: world-unit radius -> brush diameter in cells (1 cell = 1.5 units)
WORLD_PER_CELL = 1.5           # cell = 256 + world x 2/3 (sav_sources.statues)
# Bombs: launch settings from Volcano_0.ai (m_bombGenerationAngleMin/Max, SpeedMin/Max; volcano +0x268..+0x274),
# flight constants from the physics flight state 0x100DE3F0 (gravity 0x101632F4 x up axis, drag -1 x
# m_airFrictionModifier from VolcanoBomb_0.ai), spawn 2.0 above the vent (0x101567D4).
BOMB = dict(angle_min=60.0, angle_max=90.0, speed_min=45.0, speed_max=60.0, gravity=-20.0, air_friction=0.2,
            spawn_height=2.0, max_flight=20.0)


class Bomb:
    """One volcano bomb in flight (world units: x / y = (cell - 256) x 1.5, z = grid height units, assumed)."""
    def __init__(self, col, row, z, rng):
        import math
        speed = rng.uniform(BOMB['speed_min'], BOMB['speed_max'])          # draw order as 0x10078810
        angle = math.radians(rng.uniform(BOMB['angle_min'], BOMB['angle_max']))
        head = rng.uniform(0.0, 2 * math.pi)
        self.x, self.y = (col + 0.5 - 256) * WORLD_PER_CELL, (row + 0.5 - 256) * WORLD_PER_CELL
        self.z = z + BOMB['spawn_height']
        h = math.cos(angle) * speed
        self.vx, self.vy, self.vz = math.cos(head) * h, math.sin(head) * h, math.sin(angle) * speed
        self.age = 0.0
        self.landed = None

    def cell(self):
        return int(256 + self.x / WORLD_PER_CELL), int(256 + self.y / WORLD_PER_CELL)

    def step(self, dt, T=None):
        """Advance one frame (explicit Euler; the engine's integrator was not read). Returns the (col, row)
        it touched ground at, else None."""
        k = BOMB['air_friction']
        self.vx -= k * self.vx * dt
        self.vy -= k * self.vy * dt
        self.vz += (BOMB['gravity'] - k * self.vz) * dt
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.z += self.vz * dt
        self.age += dt
        c, r = self.cell()
        if not (0 <= c < 512 and 0 <= r < 512):
            self.landed = (min(max(c, 0), 511), min(max(r, 0), 511))
        elif T is not None and self.vz < 0 and self.z <= float(T[r, c]):
            self.landed = (c, r)
        elif self.age > BOMB['max_flight']:
            self.landed = (c, r)
        return self.landed


# Class settings not stored per volcano (Wor_BD00993D.lin.bf Volcano_0.ai)
TEMPLATE = dict(time_between_explosion_min=7.0, time_between_explosion_max=12.0, explosive_quiet_time=2.0,
                ashes_brush=2, crater_brush=2)
CURVE_FILES = dict(eruptive_quantity='EruptivePhaseLavaQuantity.crv',
                   eruptive_temperature='EruptivePhaseLavaTemperature.crv',
                   explosive_quantity='ExplosivePhaseLavaQuantity.crv',
                   explosive_temperature='ExplosivePhaseLavaTemperature.crv',
                   crater_radius='CraterRadiusFromVolcanoHeight.crv',
                   crater_depth='CreaterDepthFromVolcanoHeight.crv')
STATE_NAMES = ss.VOLCANO_STATES
_curves = {}


class _VCurve:
    """terraform.Curve with x given in the curve's own units (stored x are fractions of the x range, like y;
    inferred: the height curves have x range 128)."""
    def __init__(self, name):
        self.c = terraform.Curve(terraform._entry(name))

    def __call__(self, x):
        return self.c(x / self.c.x_range)


def curve(key):
    if key not in _curves:
        _curves[key] = _VCurve(CURVE_FILES[key])
    return _curves[key]


class Volcano:
    def __init__(self, v, ground=None, seed=1):
        self.v = dict(v)
        self.id, self.index = v['id'], v['index']
        self.col, self.row = v['col'], v['row']
        self.size = v['size']
        self.mode = v['mode']
        self.state, self.timer, self.pending = v['state'], v['state_timer'], 0
        self.tbe, self.bombs_left, self.bomb_timer = v['time_between_explosions'], v['bombs_left'], v['bomb_timer']
        self.durations = {1: v['eruptive_duration'], 2: v['sleeping_duration'], 4: v['explosive_duration']}
        self.quantity_factor, self.temperature_factor = v['quantity_factor'], v['temperature_factor']
        self.crater_depth_factor, self.crater_radius_factor = v['crater_depth_factor'], v['crater_radius_factor']
        self.height = v['current_height']
        self.bombs_min, self.bombs_max = v['bombs_min'], v['bombs_max']
        self.ash_radius, self.ash_strength = v['ashes_radius'], v['ashes_strength']
        self.rate, self.temp_editor = v['rate'], v['temperature_editor']
        if self.state in (2, 3) or self.temp_editor == 0:
            # level files store the class default rate (0.667) with temperature 0; the sleeping / warning
            # handlers zero the rate, and the generator's first frame starts faded out (inferred), so no water
            self.rate = 0.0
        self.base = None if ground is None else float(ground[self.row, self.col]) - self.height
        self.rng = random.Random(seed)
        self.bombs_thrown = 0
        self.bombs = []                     # Bomb objects in flight
        self.impacts = []                   # (col, row) where bombs touched ground this frame
        self.bomb_rng = random.Random(seed + 7919)   # own draws: the phase timing stays as before
        self.prev_vent = None               # the vent's ground at the start of the previous frame (STALE_CRATER_CHECK)
        self.log = []                       # (state timer clock, text) of phase changes, for tools

    # ------------------------------------------------------------ script effects
    def apply_effect(self, e):
        """VolcanoChange* effect (sav_sources.effect fields). dustai: Phase -> pending state +0x2C0 (taken at
        the volcano's next update); PhaseDuration phase 1 -> eruptive (+0x22C), 2 -> sleeping (+0x240),
        3 and 4 -> explosive (+0x254) (jump table 0x100AA2BC); Quantity -> +0x224, Temperature -> +0x228,
        CraterDepth -> +0x2AC, CraterRadius -> +0x2B0."""
        n = e['name']
        if n == 'VolcanoChangePhase':
            self.pending = e['phase']
        elif n == 'VolcanoChangePhaseDuration':
            p = e['phase']
            if p in (1, 2):
                self.durations[p] = e['phase_duration']
            elif p in (3, 4):
                self.durations[4] = e['phase_duration']
        elif n == 'VolcanoChangeQuantity':
            self.quantity_factor = e['value']
        elif n == 'VolcanoChangeTemperature':
            self.temperature_factor = e['value']
        elif n == 'VolcanoChangeCraterDepth':
            self.crater_depth_factor = e['value']
        elif n == 'VolcanoChangeCraterRadius':
            self.crater_radius_factor = e['value']
        else:
            return False
        return True

    # ------------------------------------------------------------ per frame
    def source(self):
        """The lava source the generator emits this frame (None when the rate is 0)."""
        if self.mode not in (1, 2) or self.rate == 0:
            return None
        return dict(col=self.col, row=self.row, radius=self.size / 2, rate=self.rate, sediment=0.0,
                    temperature=self.temp_editor / 8, z=self.v['height'], height_mode=2, bury_threshold=5.0,
                    index=-1000 - self.index, volcano=self.id)

    def _set(self, state):
        self.log.append((self.state, state))
        self.state, self.timer = state, 0.0

    def _lava(self, qkey, tkey, d):
        x = self.timer / d if d > 0 else 1.0
        self.temp_editor = int(curve(tkey)(x) * self.temperature_factor)
        self.rate = curve(qkey)(x) * self.quantity_factor

    def frame(self, dt=FRAME, G=None, apply=True):
        """One game frame. Returns (sources, brushes): the lava source dicts emitted this frame (from the
        previous frame's settings, as the game) and terraform.BrushCall objects for the crater / ash brushes
        queued this frame. With G given and apply=True the brushes are applied to G in place
        (terraform.apply_brush: approximate; pass apply=False and run them through the game's brush job for
        exact results). G is also read for the vent's ground height (crater stop rule, current height)."""
        src = self.source()
        sources = [src] if src else []
        brushes = []
        T = G['T'] if G is not None else None
        vent_now = float(T[self.row, self.col]) if T is not None else None
        vent_check = self.prev_vent if (STALE_CRATER_CHECK and self.prev_vent is not None) else vent_now
        self.prev_vent = vent_now
        if self.base is None and T is not None:
            self.base = float(T[self.row, self.col]) - self.height
        if self.pending and self.pending != self.state:
            self._set(self.pending)
        self.pending = 0
        s = self.state
        if s == 1:
            if self.timer > self.durations[1]:
                self._set(2)
            else:
                self._lava('eruptive_quantity', 'eruptive_temperature', self.durations[1])
                self.timer += dt
        elif s == 2:
            if self.timer > self.durations[2]:
                self._set(3)
            else:
                self.rate = 0.0
                self.timer += dt
        elif s == 3:
            if self.timer > WARNING_DURATION:
                if T is not None and self.base is not None:
                    self.height = max(0.0, float(T[self.row, self.col]) - self.base)
                self._set(4)
            else:
                self.rate = 0.0
                self.timer += dt
        elif s == 4:
            if self.timer > self.durations[4] and self.bombs_left == 0:
                self._set(1)
            else:
                self.bomb_timer += dt
                if self.bomb_timer > self.tbe:
                    self.tbe = self.rng.uniform(TEMPLATE['time_between_explosion_min'], TEMPLATE['time_between_explosion_max'])
                    self.bombs_left = self.rng.randint(self.bombs_min, self.bombs_max)
                    self.bomb_timer = 0.0
                if self.bombs_left == 0:
                    if max(self.tbe - TEMPLATE['explosive_quiet_time'], 0.0) > self.bomb_timer:
                        brushes.append(terraform.BrushCall(TEMPLATE['ashes_brush'], self.col, self.row,
                                                           int(self.ash_radius * WORLD_TO_DIAMETER), 5, 1.0, 0.0,
                                                           self.ash_strength))
                else:
                    n = min(self.rng.randint(0, 1), self.bombs_left)     # rand(0, 2) per frame (range end inferred)
                    self.bombs_left -= n
                    self.bombs_thrown += n
                    z = float(T[self.row, self.col]) if T is not None else 0.0
                    self.bombs += [Bomb(self.col, self.row, z, self.bomb_rng) for _ in range(n)]
                    h = self.height
                    depth = curve('crater_depth')(h)
                    radius = curve('crater_radius')(h)
                    base = self.base if self.base is not None else 0.0
                    target = base + h - self.crater_depth_factor * depth
                    ground = vent_check if vent_check is not None else target + 1.0
                    if ground > target:
                        brushes.append(terraform.BrushCall(TEMPLATE['crater_brush'], self.col, self.row,
                                                           int(self.crater_radius_factor * radius * WORLD_TO_DIAMETER),
                                                           2, 1.0, 0.0, 1.0))
                self._lava('explosive_quantity', 'explosive_temperature', self.durations[4])
                self.timer += dt
        self.impacts = []
        for b in self.bombs:                            # bombs in flight (no grid effect)
            hit = b.step(dt, T)
            if hit is not None:
                self.impacts.append(hit)
        self.bombs = [b for b in self.bombs if b.landed is None]
        if apply and G is not None:
            for b in brushes:
                terraform.apply_brush(G, b)
        return sources, brushes


def volcanoes_from_level(u, ground=None, seed=1):
    """Volcano objects for an unpacked .sav (level file or player save). ground: the T layer (512 x 512) to
    fix each volcano's base height now; otherwise it is taken from the first frame's G."""
    return [Volcano(v, ground, seed + k) for k, v in enumerate(ss.volcanoes(u))]


# ---------------------------------------------------------------- command line
def main():
    import numpy as np
    import level_schedule
    sys.stdout.reconfigure(encoding='utf-8')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    level, secs = args[0], float(args[1]) if len(args) > 1 else 600
    vil = level_schedule.parse_villages(sys.argv[sys.argv.index('--villages') + 1]) if '--villages' in sys.argv else None
    path = level if level.lower().endswith('.sav') else os.path.join(level_schedule.INGAME, level + '.sav')
    _, u = sav.read_sav(path)
    T = np.frombuffer(u[0x80:0x80 + 0x100000], np.float32).reshape(512, 512).copy()
    G = dict(T=T)
    vols = volcanoes_from_level(u, T)
    by_id = {v.id: v for v in vols}
    if not vols:
        print('no volcanoes')
        return
    for v in vols:
        print('volcano %s at col %d row %d, disc diameter %d, ground %.1f, %s %.1fs; durations eruptive %g / sleeping '
              '%g / explosive %g s, factors quantity %g temperature %g crater depth %g radius %g' % (
                  v.id, v.col, v.row, v.size, T[v.row, v.col], STATE_NAMES.get(v.state), v.timer, v.durations[1],
                  v.durations[2], v.durations[4], v.quantity_factor, v.temperature_factor, v.crater_depth_factor,
                  v.crater_radius_factor))
    events = []

    class Sched(level_schedule.LevelSchedule):
        def _start_effect(self, e, ground):
            v = by_id.get(e.get('target'))
            if e['name'].startswith('VolcanoChange') and v is not None:
                v.apply_effect(e)
                events.append((self.time, '%s %s %s' % (v.id, e['name'], e.get('phase', e.get('value', '')) if 'phase_duration' not in e
                                                        else '%d -> %gs' % (e['phase'], e['phase_duration']))))
                return
            super()._start_effect(e, ground)

    sch = Sched(path, villages=vil)
    stats = {v.id: None for v in vols}
    for k in range(int(secs / FRAME)):
        sch.tick(FRAME)
        for v in vols:
            before = v.state
            srcs, br = v.frame(FRAME, G, apply=False)
            st = stats[v.id]
            if v.state != before or st is None:
                if st is not None:
                    events.append((st['t0'], '%s %s for %.1fs: peak lava rate %.3f / cell / tick, peak temperature '
                                   '%g (simulator units), %d crater + %d ash brush frames%s' % (
                                       v.id, STATE_NAMES.get(before), sch.time - st['t0'], st['rate'], st['temp'], st['crater'],
                                       st['ash'], (' (crater diameter %d)' % st['csize']) if st['crater'] else '')))
                stats[v.id] = st = dict(t0=sch.time, rate=0.0, temp=0.0, crater=0, ash=0, csize=0)
            for s in srcs:
                st['rate'] = max(st['rate'], s['rate'])
                st['temp'] = max(st['temp'], s['temperature'])
            for b in br:
                if b.effect == 2:
                    st['crater'] += 1
                    st['csize'] = b.size
                else:
                    st['ash'] += 1
    for t, text in sorted(events):
        print('%7.1fs  %s' % (t, text))


if __name__ == '__main__':
    main()

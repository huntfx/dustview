"""DustView: live viewer for From Dust's simulation grid (read-only), first version.

Shows the running game's terrain, water and lava as a top-down map, refreshed several times a second,
with the level's springs / lava vents / drains drawn on top and a readout of the cell under the mouse.
The data source is pluggable (`Source.read()` returns a Frame): `LiveGame` reads the game's memory;
`ModelSource` runs the Python re-implementation (dustsim.tick: border ring, step, springs / vents /
drains) in a background thread, either taking over the live game's current state (key M) or starting
from a map file (--model MAP). The game's DLL can be added the same way, and a comparison mode can then
diff two sources.

Run with the project venv while a level is loaded:
  .venv/Scripts/python tools/dustview.py [--scale 2] [--no-flip] [--rotate N] [--model MAP]
(or dustview.bat with the same options). The map is shown flipped vertically by default (row 0 at the
bottom), which matches the game according to play; --no-flip shows grid row 0 at the top.
--model MAP runs the Python model from a map's .sav (e.g. ALPHA_Map11_Void) driven by its level script
(tools/level_schedule.py: sources switching on/off/moving, the tide); --villages "0:0,200:1,900:3" gives
the village counts the script checks. Waves and tsunamis drive the edge lines (wave table); TerraForming events
raise / lower the ground with the game's brushes (tools/terraform.py; Model tab Terraforming: Game = the game's
brush job in the helper, Model = approximate Python copy). No game needed.

Control panel (right; tools/dustview_panel.py): source status with Live game / Continue in model, then
tabs Map (pick a level, then start it fresh or load one of its saves from any profile, or open a .sav), Model (pause, step,
speed, villages), Script (the level script's running / upcoming events and preview graphs; tools/dustview_script.py) and View (views, overlays, flip / rotate, zoom, screenshot). Without a running game the
viewer opens empty. The keys below do the same; the panel follows them.

Views (panel only): natural, height, water depth, lava temperature, sediment, flow speed, unexplained
  changes, engine texture (a dropdown of the engine's map-sized textures: the per-frame water upload,
  WaterParams with / without the edge fade, UV drag, edge masks, the level's colmap, grid layers incl. the
  raw vegetation / fire components; tools/engine_textures.py).
  Unexplained changes (live only): a background thread takes two consecutive game states, runs the
    game's own step (DLL via the simstep helper; Python if that fails) plus the known sources on the
    first and subtracts the result from the game's second state. What is left was done outside the
    simulation (creatures, volcanoes, waves, powers, script changes, unknown sources). Cyan = fluid
    gained, orange = fluid lost, yellow = ground raised, magenta = ground lowered; fades with a 1.5 s
    half-life. A few cells are always left (rounding, the small-vent timing).
  M  switch to the Python model, starting from the state on screen (sources as last found)
  C  compare: run the model alongside the live game, tick for tick, with the game's own per-tick list
     (again: re-sync the model to the game); G cycles game -> model -> differences (view 'model vs game':
     model minus game (cyan / orange fluid more / less, yellow /
     magenta ground higher / lower)
  L  switch to the live game (found afresh)    Space  pause / resume the model    N  one model tick
  T  model speed: 1x the game's 31 ticks/s (default), 2x, 4x, as fast as possible (the level script's
     clock runs per tick, so tides and events speed up with it). The model step is compiled with numba
     (tools/dustsim_nb.py, bit-identical to dustsim.step_numpy): a tick takes ~7-11 ms.
     Model tab Water / lava / sand: GPU runs the same step as CUDA kernels (tools/dustsim_gpu.py; NVIDIA
     card, `pip install "numba-cuda[cu12]"` into the venv, else greyed out; not bit-exact, not faster yet
     because the grid is copied to the card and back every tick). Start option --fluid off|game|model|gpu.
     Vegetation / fire: GPU likewise (tools/ganja_gpu.py, bit-identical to the CPU step). --plants off|game|model|gpu.
  Click a totem (model mode) to build / remove its village. Building one does the game's founding edits:
     rock turned to sand within 28.5 cells, then village ground (plant type 11) planted ring by ring out to
     19 cells, which the plant step spreads as cover (VILLAGE_PLANTING). Villages count for the level script;
     repulsion comes from the village's learned songs (repel water: radius 26, repel lava: 23.33), not
     from the totem; a village keeps the songs it has in the save / live game. Totems: gold = village. A level started with
     --model or from the panel has no villages (as shipped); --progress auto|PATH takes them from a save.
     Live: songs come from the song objects (the per-tick list has a song only while fluid is near it).
  O  overlays on/off: cyan spring, orange lava vent, violet water drain, dark red lava drain, grey = buried
     below 95% strength (labels show the amount applied per cell per tick, with % when reduced), white = RepulseFluid (village outposts: mode -1 pushes water, +1 lava; modelled)
  O  (toggle)          V  flip vertically     R  rotate 90 degrees
  F  game textures on/off (natural view; View tab "Game textures"): the flow texture (the game's water
     rendering rules and constants as logged from the running game, tools/flowtex.py: ripple + foam
     textures dragged along the net outflow, foam = blurred 2 x |velocity|), the game's sand / rock
     textures and its grass layer for plants. Off: DustView's own plain colours.
     View tab "Layers" (natural view): water, lava, plants, sand (off: the rock underneath, water keeps its
     surface), rock (off: flattened to 0, so sand / water / lava show at their own thickness).
  D  terrain-change markers on/off (live only): terrain that changes in dry areas between frames,
     i.e. not caused by the simulation (moving dips, scripted terrain, powers). Magenta = lowered,
     yellow = raised; markers fade over 8 s; every spot is also logged to data/live/terrain_events_*.log
  Edit tab (model mode): tools View (left-drag pans, click a totem: village on / off, wheel zooms), Sphere (the
     game's own pick-up / drop, tools/sphere.py: left holds pick-up, right holds drop, middle drops everything;
     material, amounts, discs, mouse strength ramp and carried plants as in the game's code; the cursor draws
     the sphere as a ball with the game's water / lava / sand texture, growing as it fills, no outline circle;
     the ball stays inside the level's cursor limit, or the simulated area where a level has none) and
     water, sand, rock, lava: left button adds, middle smooths, right removes, wheel (or [ / ]) brush size,
     Ctrl + left-drag pans, Ctrl + wheel zooms. Adding / removing uses the game's own modifiers
     (Add/RemoveWater, Add/RemoveLava at the brush's heat, SoftGround, HardGround); smoothing moves each cell
     towards its 5 x 5 mean (smooth_edit); the fixed border band is not edited.
     Source tools spring, water drain, lava vent, lava drain: left click places one (rate per cell per tick,
     radius, sediment from the panel; vents at the lava heat), right click removes the nearest source (placed
     or the level's own, ringed white), middle click switches it off / on, wheel = its radius. They run in the
     same modifier pass as the level's sources (Model tab Sources: Game or Model); placed ones have no stored
     height, so they are never buried. Removed / switched-off level sources stay so while the script runs.
  S  save a screenshot to data/live/    Esc quit
Mouse wheel: zoom (1x-8x) about the cursor (brush size with an edit tool; Ctrl + wheel zooms). Middle-drag
pans (except with an edit tool, where it smooths).
Mouse: hover for the cell's values (col/row, ground, soft ground, water or lava, sediment/temperature).

Reading the game: the simulator object (ISimulatorWater) is found by its parameter array
(live_check.find_sim). The frame counter (+0x92C) increments when a step starts; while step m runs,
buffer (m-1)&1 (pointers at +0x950) holds the complete result of step m-1 and is only read, until
step m+1 starts writing it. So: read the counter, read that buffer, and keep it only if the counter is
unchanged afterwards (always true while the game is paused).
Grid component layout: 0 ground surface (includes soft ground), 1 soft ground, 2 fluid (negative =
lava), 3 sediment (water) or temperature (lava, internal units), 4/5 flux pairs (u16, 1/256 units).
"""
import argparse, math, os, struct, sys, threading, time
# numba's OpenMP workers wait passively: the model thread and the redraw both run parallel kernels, and
# spinning workers of one starved the other (redraw 94 -> 63 ms at 1x with the model running, 2026-11-26)
os.environ.setdefault('OMP_WAIT_POLICY', 'PASSIVE')
import tkinter as tk
import numpy as np
from PIL import Image, ImageChops, ImageTk, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, galileo, live_check, live_generators, dustsim, sphere  # noqa: E402
from live_sources import regions  # noqa: E402
try:
    import viewfast                     # compiled redraw helpers (numba)
except ImportError:
    viewfast = None

N = 512
GRID_BYTES = 8 * N * N * 4
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------- data
class Frame:
    """One simulation state. Arrays are (512, 512), indexed [row, col]."""
    def __init__(self, tick, grid, params=None, sources=(), source_name=''):
        f = lambda c: grid[c].view(np.float32)
        self.grid = grid
        self.tick = tick
        self.ground = f(0)              # surface height including soft ground
        self.soft = f(1)                # soft ground thickness
        if viewfast is not None:        # water, lava, sediment, temperature, flux in one compiled pass
            self.water, self.lava, self.sediment, self.temperature, self.flux = viewfast.frame_fields(
                np.ascontiguousarray(grid, np.uint32))
        else:
            fluid = f(2)
            self.water = np.maximum(fluid, 0)
            self.lava = np.maximum(-fluid, 0)
            extra = f(3)
            self.sediment = np.where(fluid > 0, extra, 0)
            self.temperature = np.where(fluid < 0, extra, 0)
            lr, ud = grid[4], grid[5]
            self.flux = np.stack([lr & 0xFFFF, lr >> 16, ud & 0xFFFF, ud >> 16]).astype(np.float32) / 256
        self.params = params
        self.terrain_events = []        # (row, col, cells, total change) for terrain changed outside the sim
        self.sources = list(sources)    # dicts with col, row, radius, rate, sediment, temperature
        self.source_name = source_name


def state_to_grid(G, like=None):
    """dustsim state dict -> (8, 512, 512) uint32 grid (components 6/7 copied from `like`)."""
    grid = np.zeros((8, N, N), np.uint32) if like is None else like.copy()
    if viewfast is not None:
        a = lambda k: np.ascontiguousarray(G[k], np.float32)
        viewfast.pack_grid(a('T'), a('soft'), a('W'), a('sed'), np.ascontiguousarray(G['F'], np.int32), grid)
        return grid
    for c, k in enumerate(('T', 'soft', 'W', 'sed')):
        grid[c] = np.asarray(G[k], np.float32).view(np.uint32)
    F = G['F'].astype(np.uint32)
    grid[4] = F[0] | (F[1] << 16)
    grid[5] = F[2] | (F[3] << 16)
    return grid


# Fluid repulsion at villages comes from the village's knowledge, not from the totem: a "repel water"
# object (entity 0x20400009 ENTITY_KNOWLEDGE_I) adds RepulseFluid mode -1 with radius trunc(40 x 2/3) = 26,
# a "repel lava" object (0x2040000A ENTITY_KNOWLEDGE_J) mode +1 with radius 35 x 2/3 = 23.33 (dustai
# 0x10134AC0 / 0x10135210). The object exists only while fluid threatens the village (logged live: it
# appears when water arrives, with a pulse, and is gone once the water is diverted), so saves and the live
# song scan only show the ones active at that moment. Assumed: every village repels water (seen on every
# village of Maps 3 and 10; possibly not on Map 2, not checked further); repel lava is per village. Totem
# dicts carry built, water, lava (radius, 0 = none).
# The model switches each song on only while its village is threatened (dustsim.VillageRepels, decoded from
# dustai 2026-11-27: sweeping 4-point threat sampler out to 28.5 cells, 3 s memory, 10 s episodes, pulses);
# VILLAGE_REPEL_RULE = False applies every known song every tick as before.
SONG_RADIUS = {'water': 26.0, 'lava': 35 * 2 / 3}
VILLAGE_REPEL_RULE = True    # model: songs only while threatened (dustsim.VillageRepels); False = every tick
SONG_MODE = {'water': -1, 'lava': +1}
# Founding a village in the model (Totem click / placed totem) does what the game does once when a village
# gets its totem (dustsim.village_soften / village_plant_ring, dustai 0x10072E90 / 0x10076960): rock turned to
# sand within 28.5 cells, then type 11 (village ground, spread by the plant step as type 1) planted ring by
# ring out to 19 cells, one ring per model tick (the game: one per AI update). Villages already built in a
# save or the live game have planted already and are left alone. False = founding changes no cells.
VILLAGE_PLANTING = True
# A village takes the song of every knowledge stone within m_influenceRadius 14 units (Village_0.ai; 1 cell =
# 1.5 units) of it when it is set up, and the stone goes (dustai 0x10073E70, village event 4; findings/villages-
# villagers-creatures.md). The model does this when a village is founded (Totem click / placed totem), with the
# village at its totem. Stones elsewhere need villagers sent by the player (CopyRockToRock), not modelled.
STONE_PICKUP_RADIUS = 14.0 / 1.5
def with_knowledge(totems, level=None):
    """Give every totem the repel-water knowledge (assumption: all villages repel water; the exact rule
    is in the game code, not read yet). Lava repel stays as found. Returns the totems (changed in place)."""
    for t in totems:
        if not t.get('water'):
            t['water'] = SONG_RADIUS['water']
    return totems


def totem_repulsors(totems, extra=()):
    """RepulseFluid entries for the built totems' songs, plus `extra` entries that belong to no totem."""
    out = [dict(e) for e in extra]
    for t in totems:
        if not t.get('built'):
            continue
        for kind in ('water', 'lava'):
            if t.get(kind):
                out.append(dict(type=1, col=t['col'], row=t['row'], radius=t[kind], amount=1.0,
                                f5=SONG_MODE[kind], totem=t['id']))
    return out


def songs_from_modifiers(totems, entries, reach=8, mark_built=False):
    """Give each totem the repel songs seen in a live modifier list (type-1 entries within `reach` cells
    of it). mark_built: a totem with a song has a village (the song objects only exist for villages).
    Returns the type-1 entries that belong to no totem."""
    left = []
    for t in totems:
        t.setdefault('water', 0.0)
        t.setdefault('lava', 0.0)
    for e in entries:
        if e.get('type') != 1:
            continue
        near = [t for t in totems if (e['col'] - t['col']) ** 2 + (e['row'] - t['row']) ** 2 <= reach ** 2]
        if not near:
            left.append(e)
            continue
        t = min(near, key=lambda t: (e['col'] - t['col']) ** 2 + (e['row'] - t['row']) ** 2)
        t['water' if e['f5'] < 0 else 'lava'] = e['radius']
        if mark_built:
            t['built'] = True
    return left


_LEVEL_TOTEMS = None


def live_repulsors(src):
    """A live game's RepulseFluid entries: the village song objects, every repel entry seen in the per-tick
    list since connecting (LiveGame.seen_repulsors), and the list's other type-1 entries, without
    duplicates. The game lists a repel only while fluid is near it (seen in play: a village repels water
    only while water touches it), so the current list alone makes repels blink in and out; and the song
    reader does not find every repel (Map 10: only p0's lava song, while p1 repels water in the list)."""
    cands = [dict(s) for s in (getattr(src, 'songs', None) or [])]
    cands += [dict(e) for e in (getattr(src, 'seen_repulsors', None) or {}).values()]
    cands += [dict(e) for e in (getattr(src, 'other_modifiers', None) or [])]
    same = lambda a, b: (abs(a['col'] - b['col']) < 1.5 and abs(a['row'] - b['row']) < 1.5
                         and (a['f5'] < 0) == (b['f5'] < 0))
    out = []
    for e in cands:
        if 4 <= e.get('type', 0) <= 7:                  # RemoveWater etc. (fire trees): drawn as trees
            continue
        if e.get('type') == 1 and any(o.get('type') == 1 and same(o, e) for o in out):
            continue
        out.append(e)
    return out


def volcano_state_name(state):
    import sav_sources
    return sav_sources.VOLCANO_STATES.get(state, str(state))


def level_number(src):
    """Story level number of what a source shows (or None): from a model's map name (ALPHA_Map8_...),
    by matching its totems' handle IDs with the level files' totems (data/level_scripts), or else the
    level its terrain matched (`src.terrain_level`, set by App._update_terrain_level: needed for live
    levels without totems, e.g. Story 1)."""
    import re
    m = re.search(r'Map(\d+)_', getattr(src, 'label', '') or '')
    if m:
        return int(m.group(1))
    n = _level_by_totems(getattr(src, 'totems', None))
    return n if n is not None else getattr(src, 'terrain_level', None)


_LEVEL_HARD, _LEVEL_HARD_LOADING = None, False


def _load_level_hard():
    global _LEVEL_HARD
    import compare_sim, re, sav
    out = []
    for f in sorted(os.listdir(compare_sim.SAVES)):
        m = re.match(r'ALPHA_Map(\d+)_.*\.sav$', f, re.I)
        if not m:
            continue
        _, u = sav.read_sav(os.path.join(compare_sim.SAVES, f))
        g = np.frombuffer(sav.float_layer(u, 0), np.float32).reshape(N, N)
        s = np.frombuffer(sav.float_layer(u, 2), np.float32).reshape(N, N)
        out.append((int(m.group(1)), (g - s)[::4, ::4].copy()))
    _LEVEL_HARD = out


def level_by_terrain(fr, min_score=0.5):
    """Story level number whose shipped hard ground (ground - soft, every 4th cell) matches the frame's in
    the most cells (|difference| < 0.01), or None (no frame, below min_score, or the level files are still
    loading in the background: ~15 files, done once). Play changes soft ground, water and lava but rarely
    hard ground (a player's save matches its level in ~97 % of cells)."""
    global _LEVEL_HARD_LOADING
    if fr is None or getattr(fr, 'ground', None) is None or getattr(fr, 'soft', None) is None:
        return None
    if _LEVEL_HARD is None:
        if not _LEVEL_HARD_LOADING:
            _LEVEL_HARD_LOADING = True
            threading.Thread(target=_load_level_hard, daemon=True).start()
        return None
    hard = (np.asarray(fr.ground, np.float32) - np.asarray(fr.soft, np.float32))[::4, ::4]
    best, score = None, 0.0
    for n, h in _LEVEL_HARD:
        sc = float((np.abs(hard - h) < 0.01).mean())
        if sc > score:
            best, score = n, sc
    return best if score >= min_score else None


def _level_by_totems(tots):
    import re
    if not tots:
        return None
    global _LEVEL_TOTEMS
    if _LEVEL_TOTEMS is None:
        _LEVEL_TOTEMS = {}
        d = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'level_scripts')
        for fn in os.listdir(d):
            mm = re.match(r'ALPHA_Map(\d+)_', fn)
            if not mm:
                continue
            txt = open(os.path.join(d, fn), encoding='utf-8').read()
            key = frozenset(re.findall(r'#\d+\s+col\s+\d+\s+row\s+\d+ \| power \d+ \| id ([0-9A-F]+)', txt))   # totem IDs (totems can move)
            if key:
                _LEVEL_TOTEMS[key] = int(mm.group(1))
    return _LEVEL_TOTEMS.get(frozenset(str(t.get('id', '')).upper() for t in tots))


def totem_label(t):
    songs = '+'.join(k for k in ('water', 'lava') if t.get(k))
    return 'totem p%d%s%s' % (t.get('power', -1), ' village' if t.get('built') else '',
                              (' repels ' + songs) if t.get('built') and songs else '')


class Source:
    name = 'source'

    def read(self):
        """Return the newest Frame, or None if nothing new is available."""
        raise NotImplementedError

    def status(self):
        return ''


class LiveGame(Source):
    """The running game's simulation grid, read from its memory (read-only)."""
    name = 'live game'

    def __init__(self):
        self.p = memscan.Proc()
        self.base = live_check.find_sim(self.p)
        self.last_tick = None
        self.tick_times = []
        self.sources = []
        self.source_note = 'looking for sources...'
        self.paused = False
        self.running = True
        threading.Thread(target=self._source_loop, daemon=True).start()
        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._list_loop, daemon=True).start()

    def stop(self):
        self.running = False

    def _counter(self):
        return struct.unpack('<I', self.p.read(self.base + 0x92C, 4))[0]

    ROW = (N // 16) * 8 * 16 * 4                  # bytes per grid row in the game's packed layout
    PROBE_ROWS = (40, 136, 232, 328, 424, 472)

    def _capture_loop(self):
        """Reads each new grid right when the tick counter moves (measured 2026-11-18 on Map 4: at that
        moment buffer (m - 1) & 1 is complete, sources included; the game's next step starts overwriting it
        before the counter moves again, from ~4 ms later, usually ~25-60 ms). The display loop used to read
        at a random point in the tick and sometimes got a half-written next step (a spring's +amount
        missing, one-frame flicker). After the read a few rows are read again: if they changed, the next
        step had started during the read and the frame is dropped."""
        last, last_base, t_old = None, None, 0.0
        while self.running:
            try:
                base = self.base
                if base != last_base:
                    last, last_base = None, base
                m = struct.unpack('<I', self.p.read(base + 0x92C, 4))[0]
                now = time.perf_counter()
                if m == last:
                    t_old = now                          # last time the old value was seen
                    time.sleep(0.0005)
                    continue
                late = last is not None and now - t_old > 0.002   # change noticed late (other threads busy):
                last = m                                 # the buffer may already be overwritten, skip it
                if late and getattr(self, '_captured', None) is not None:
                    self.cap_late = getattr(self, 'cap_late', 0) + 1
                    continue
                bufs = struct.unpack('<2I', self.p.read(base + 0x950, 8))
                addr = bufs[(m - 1) & 1]
                R = self.ROW
                before = [self.p.read(addr + y * R, R) for y in self.PROBE_ROWS]
                raw = self.p.read(addr, GRID_BYTES)
                params = np.frombuffer(self.p.read(base + 0x20, 224), np.float32).copy()
                ok = raw is not None and len(raw) == GRID_BYTES and self._counter() == m
                if ok:                                   # sample rows the same before, in and after the read
                    ok = all(self.p.read(addr + y * R, R) == raw[y * R:(y + 1) * R] == b0
                             for y, b0 in zip(self.PROBE_ROWS, before))
                if ok:
                    self._captured = (m, raw, params)
                else:
                    self.cap_dropped = getattr(self, 'cap_dropped', 0) + 1
            except Exception:
                time.sleep(0.05)

    def read(self):
        cap = getattr(self, '_captured', None)
        if cap is None:
            return None
        m, raw, params = cap
        if self.last_tick is not None and m < self.last_tick - 30:   # tick counter went back: a map (re)loaded
            self._relook = True                  # (by more than a stray read: those dropped the script log, findings)
            self.source_note = 'map loaded: looking for the source list...'
        elif self.last_tick is not None and m < self.last_tick:   # a stray older capture: skip it
            return None
        if m == self.last_tick:
            self.paused = bool(self.tick_times) and time.time() - self.tick_times[-1][1] > 0.5   # no new tick for 0.5 s
            return None
        self.last_tick = m
        self.paused = False
        now = time.time()
        self.tick_times = [(t, s) for t, s in self.tick_times if now - s < 3] + [(m, now)]
        self.refresh_sources()
        fr = Frame(m - 1, galileo.unpack(raw), params, self.sources, self.name)
        self._terrain_events(fr)
        return fr

    def _terrain_events(self, fr):
        """Terrain changes in dry areas since the previous frame. The simulation only changes terrain where
        fluid is (erosion, deposit, lava hardening) or next to it (lateral erosion, slumping into water),
        so a change where a cell and its 8 neighbours were dry in both frames comes from outside it."""
        fluid = (fr.water + fr.lava) > 1e-3
        prev = getattr(self, '_prev', None)
        self._prev = (fr.ground.copy(), fluid)
        if prev is None:
            return
        ground0, fluid0 = prev
        wet = fluid | fluid0
        near = wet.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                near |= dustsim.shift(wet, dy, dx)
        dg = fr.ground - ground0
        mask = (np.abs(dg) > 0.004) & ~near
        mask[:33] = mask[479:] = False
        mask[:, :33] = mask[:, 479:] = False
        if mask.sum() > 5000:                       # level change / load: ignore
            return
        for ys, xs in regions(mask):
            fr.terrain_events.append((float(ys.mean()), float(xs.mean()), len(ys), float(dg[ys, xs].sum())))
        if fr.terrain_events:
            if not hasattr(self, '_elog'):
                self._elog = open(os.path.join(HERE, 'data', 'live', time.strftime('terrain_events_%Y%m%d_%H%M%S.log')), 'w', encoding='utf-8')
                self._elog.write('tick row col cells total_change (terrain changed in dry areas, outside the simulation)\n')
            for r, c, n, tot in fr.terrain_events:
                self._elog.write('%d %.1f %.1f %d %+.4f\n' % (fr.tick, r, c, n, tot))
            self._elog.flush()

    def enable_explain(self):
        """Start the background check for changes the simulation does not explain (view 7)."""
        if getattr(self, '_explain_on', False):
            return
        self._explain_on = True
        self.explained = None
        self.explain_note = 'unexplained: starting'
        threading.Thread(target=self._explain_loop, daemon=True).start()

    def _explain_loop(self):
        times = []
        while self.running:
            try:
                cap = live_check.capture_pair(self.p, self.base)
            except SystemExit:
                self.explain_note = 'unexplained: game paused'
                time.sleep(0.5)
                continue
            except Exception as e:
                self.explain_note = 'unexplained: %s' % e
                time.sleep(1)
                continue
            if not cap:
                continue
            n, A, B, prm = cap
            applied = list(getattr(self, 'entries', []))    # read right after the pair: same list as that tick
            GA, GB = dustsim.from_grid(A), dustsim.from_grid(B)
            if (np.abs(GA['W'] - GB['W']) > 1e-3).sum() > 100000:
                continue                                    # mistimed read
            Pa = np.frombuffer(prm[:224], np.float32).copy()
            try:
                X = dustsim.from_grid(galileo.run(A, Pa, steps=1, skip_border=2, param_i=np.frombuffer(prm[0xE0:0x100], np.int32),
                                                  param_u8=prm[0x100:0x130], ganja=prm[0x130:0x330]))
                how = 'DLL'
            except Exception:
                X = dustsim.tick(GA, {k: float(v) for k, v in zip(galileo.PARAM_NAMES, Pa)}, [])
                how = 'python'
            dustsim.apply_modifiers(X, applied)
            # A torn read (a buffer copied while the game was writing it) shows as thousands of outflow
            # mismatches; normally ~300 (the village repulsion etc.), so skip such pairs.
            torn = int((GB['F'] != X['F']).any(0).sum())
            if torn > 3000:
                self.rejected = getattr(self, 'rejected', 0) + 1
                continue
            dT = GB['T'] - X['T']
            dF = np.abs(GB['W']) - np.abs(X['W'])
            for a in (dT, dF):
                a[:33] = a[479:] = 0
                a[:, :33] = a[:, 479:] = 0
                a[np.abs(a) < 1e-3] = 0
            now = time.time()
            times = [t for t in times if now - t < 3] + [now]
            cells = int(((dT != 0) | (dF != 0)).sum())
            self.explained = dict(tick=n, dT=dT, dF=dF, time=now, cells=cells, how=how)
            self.explain_note = 'unexplained: tick %d checked by %s, %d cells, %.1f checks/s, %d torn reads skipped' % (
                n, how, cells, len(times) / max(times[-1] - times[0], 1e-6) if len(times) > 1 else 0, getattr(self, 'rejected', 0))

    def ticks_per_second(self):
        if len(self.tick_times) < 2:
            return 0.0
        (t0, s0), (t1, s1) = self.tick_times[0], self.tick_times[-1]
        return (t1 - t0) / max(s1 - s0, 1e-6)

    def _source_loop(self):
        """Every second until found, then every ~10 s (and at once after a map loads: tick counter going back):
        find the simulator's per-tick modifier list and cache the generator objects'
        addresses. The list itself is read every frame (refresh_sources), so script switches, burying,
        fade-in and Jellify show up at once."""
        delta = None
        while self.running:
            try:
                self._check_sim()
                if getattr(self, 'vec', None) is None:           # remembered address: no scan needed
                    self.vec = live_generators.known_modifier_list(self.p)
                    if self.vec is not None:
                        self.refresh_sources(paused_check=True)
                delta = live_generators.dustai_delta(self.p) if delta is None else delta
                try:                                     # the manager whose cell lists _list_loop catches
                    self.cell_mgr = live_generators.cell_manager(self.p, delta, getattr(self, 'vec', None))
                except Exception:
                    pass
                if getattr(self, 'script_reader', None) is None:
                    import live_script, live_music
                    self.music_reader = live_music.BarReader(self.p, delta)
                    self.script_reader = live_script.Reader(self.p, delta)
                try:                                     # volcanoes first: compare mode waits for this scan (a crater
                    self.volcano_addrs = live_generators.volcanoes(self.p, delta)   # dug before it stays a difference)
                    self._volcano_delta = delta
                except Exception:
                    pass
                self.volcanoes_scanned = True            # read every tick by _poll_script (compare mode)
                gens = live_generators.generators(self.p, delta)
                self.gen_addrs = [int(g['address'], 16) for g in gens]
                self.gens_running = sum(1 for g in gens if g['mode'] in (1, 2) and g['activity'] > 0)
                self.gens_scanned = True                 # (none running: the source list cannot be found)
                try:
                    self.totems = live_generators.totems(self.p, delta)
                except Exception:
                    pass
                try:                                     # fire trees (Map 6): objects, their cycle and state
                    self.fire_trees = live_generators.fire_trees(self.p, delta)
                except Exception:
                    pass
                try:                                     # water trees (DustAi::Figuier): objects, state, store
                    self.water_trees = live_generators.water_trees(self.p, delta)
                except Exception:
                    pass
                try:                                     # explosive trees (DustAi::BangTree): state, danger
                    self.bang_trees = live_generators.bang_trees(self.p, delta)
                except Exception:
                    pass
                if getattr(self, 'vec', None) is None:
                    self.source_note = 'looking for the source list...'
                    self.vec = live_generators.known_modifier_list(self.p)        # remembered address first
                    if self.vec is None:
                        self.vec = live_generators.find_modifier_list(self.p, gens)
                        if self.vec is not None:
                            live_generators.remember_modifier_list(self.vec)
                try:                                     # village songs, readable without the modifier list
                    self.songs = live_generators.songs(self.p, delta)
                except Exception:
                    self.songs = []
                if self.vec is None:
                    self.source_note = 'source list not found yet (needs a running, unburied source)'
                    self.other_modifiers = [dict(s) for s in self.songs]   # repulsions from the song objects
                else:
                    self.refresh_sources(paused_check=True)
            except Exception as e:                       # game closed, level changing, ...
                self.source_note = 'sources: %s' % e
            for _ in range(10 if getattr(self, 'vec', None) is not None else 1):   # retry every second until found
                if getattr(self, '_relook', False):      # a new map loaded: search again at once
                    break
                time.sleep(1)
            if getattr(self, '_relook', False):
                self._relook = False
                self.vec, self.sources, self.gen_addrs, self._latest_entries = None, [], [], None
                self.gens_scanned = False                # the new level's generators are not scanned yet
                self.script_log = {}                     # nor its script snapshots
                self.volcano_addrs, self.volcanoes_scanned = [], False   # nor its volcanoes
                self.__dict__.pop('seen_repulsors', None)   # the old level's repels
                self.__dict__.pop('cell_log', None)          # and its cell lists
                self._last_count = None

    def _list_loop(self):
        """The game fills the per-tick modifier list during a tick and empties it afterwards, so a read at a
        random moment often finds it empty (sources then took 10+ s to appear). Check every 2 ms and keep
        the last non-empty list with its time (also covers a paused game: the last tick's list stays)."""
        while self.running:
            vec = getattr(self, 'vec', None)
            if vec is not None:
                try:
                    n = struct.unpack('<I', self.p.read(vec + 4, 4))[0]
                    if 0 < n <= 4096:
                        m0 = self._counter()
                        es = live_generators.read_modifier_list(self.p, vec, 0.002)
                        if es:
                            self._latest_entries = (time.time(), es)
                            if self._counter() == m0:      # whole read within one tick: keep its list by tick
                                self._log_list(m0, es)
                except Exception:
                    pass
            mgr = getattr(self, 'cell_mgr', None)
            if mgr:
                try:
                    m0 = self._counter()
                    cl = live_generators.read_cell_lists(self.p, mgr)
                    if cl and self._counter() == m0:
                        self._log_cells(m0, cl)
                except Exception:
                    pass
            self._poll_script()
            time.sleep(0.002)

    def _log_cells(self, m, cl):
        """The manager's cell lists at tick counter m (findings/ground-writers.md: worm digs, craters, planting,
        burning cells, Vestige rings). Filled during the frame and emptied by the same update as the per-tick
        list, so caught the same way; per list the longest catch of a tick is kept. For compare mode (cells_at)."""
        log = self.__dict__.setdefault('cell_log', {})
        if log and m < max(log):                     # counter went back: new level
            log.clear()
        old = log.setdefault(m, {})
        for k, es in cl.items():
            if len(es) > len(old.get(k, ())):
                old[k] = es
        if len(log) > self.SCRIPT_KEEP:
            for k in sorted(log)[:len(log) - self.SCRIPT_KEEP]:
                del log[k]

    def cells_at(self, tick):
        """The manager's cell lists caught at exactly `tick` ({} if none: most ticks have none)."""
        return (getattr(self, 'cell_log', None) or {}).get(tick, {})

    SCRIPT_KEEP = 1200                           # ticks of running-action snapshots kept (~40 s)

    def _log_list(self, m, es):
        """The whole modifier list the game held at tick counter m (all types), for compare mode (entries_at /
        repel_at). _list_loop catches each tick's list many times (every 2 ms); a catch made while the game is still
        filling the list is shorter (springs at its end missing), so the longest catch per tick is kept
        (2026-12-11; before, only repels were kept, from the first catch). short_catches counts catches shorter
        than the one already kept for their tick."""
        log = self.__dict__.setdefault('list_log', {})
        if log and m < max(log):                     # counter went back: new level
            log.clear()
        old = log.get(m)
        if old is not None and len(es) <= len(old):
            if len(es) < len(old):
                self.short_catches = getattr(self, 'short_catches', 0) + 1
            return
        if old is not None:
            self.short_catches = getattr(self, 'short_catches', 0) + 1   # the one kept before was the short one
        log[m] = [dict(e) for e in es]
        self.list_catches = getattr(self, 'list_catches', 0) + (old is None)
        had_peak = old is not None and any(e.get('type') == 1 and e.get('amount', 1) > 1.5 for e in old)
        peaks = [e for e in log[m] if e.get('type') == 1 and e.get('amount', 1) > 1.5]
        if peaks and not had_peak:                   # for the beat indicator (App.draw_beat)
            ev = self.__dict__.setdefault('peak_events', [])
            ev.append((time.time(), m, peaks))
            del ev[:-20]
        if len(log) > self.SCRIPT_KEEP:
            for k in sorted(log)[:len(log) - self.SCRIPT_KEEP]:
                del log[k]

    def entries_at(self, tick, reach=3):
        """The whole list the game held at `tick`: (entries, k) with k = the tick they come from (k == tick: exact),
        the latest logged tick up to `reach` before it otherwise; (None, None) if nothing is logged there."""
        log = getattr(self, 'list_log', None) or {}
        for k in range(tick, tick - reach - 1, -1):
            es = log.get(k)
            if es is not None:
                return es, k
        return None, None

    def repel_at(self, tick, reach=3):
        """The repel entries the game listed at `tick` (exact: True), else those of the latest logged tick up to
        `reach` before it with one-tick peak pushes (amount > 1) turned back into normal ones (exact: False);
        (None, False) if nothing is logged."""
        es, k = self.entries_at(tick, reach)
        if es is None:
            return None, False
        es = [e for e in es if e.get('type') == 1]
        if k == tick:
            return es, True
        return [dict(e, radius=e['radius'] - 6, amount=1.0) if e.get('amount', 1) > 1.5 and e['f5'] < 0
                else e for e in es], False

    def _poll_script(self):
        """Once per game tick: the level script's running actions (live_script; TerraForming, waves,
        tsunamis, tide), kept by tick in self.script_log for compare mode."""
        r = getattr(self, 'script_reader', None)
        if r is None:
            return
        try:
            m = self._counter()
            last = getattr(self, '_script_tick', None)
            if m == last:
                return
            if last is not None and m < last - 30:       # the counter went back (map loaded / reloaded): the old
                self.script_log = {}                     # level's snapshots must not be matched to the new ticks
            elif last is not None and m < last:          # a stray read: ignore it (clearing on any step back wiped the
                return                                   # log and left compare mode without waves, findings)
            acts = r.running()
            for a in getattr(self, 'volcano_addrs', None) or []:   # each volcano's state this tick, as an action
                v = live_generators.volcano_at(self.p, a, self._volcano_delta)   # named 'Volcano' (timer = its
                if v is not None:                                  # phase timer, so script_at moves it on too)
                    acts.append(dict(v, name='Volcano', timer=v['state_timer'], duration=-1.0))
            self._script_tick = m
            self._poll_bar(m)
            log = self.__dict__.setdefault('script_log', {})
            log[m] = acts
            if len(log) > self.SCRIPT_KEEP:
                for k in sorted(log)[:len(log) - self.SCRIPT_KEEP]:
                    del log[k]
        except Exception:
            pass

    bar_peak = None                              # game tick of the latest (or next) village peak push, from the music bar

    def _poll_bar(self, m):
        """The music bar's position at game tick m (live_music.BarReader): the peak push is listed at
        m - pos + 2. Kept as bar_peak for the model's village repels (takeover, compare mode)."""
        mr = getattr(self, 'music_reader', None)
        if mr is None:
            return
        try:
            pos = mr.pos()
        except Exception:
            return
        last, self._bar_pos = getattr(self, '_bar_pos', None), pos
        if not 0 < pos < 200:                          # 0 = paused / no music
            return
        # pos counts frames, not steps: it falls 1-5 behind the tick counter within a bar (live 2026-12-01), so
        # only the reading at the wrap is exact. The game listed its peak push at the wrap tick (+-1: 25 pushes).
        if last is not None and pos < last:
            self.bar_peak = m - pos + 1
        elif self.bar_peak is None:                    # first reading: rough until the next wrap
            self.bar_peak = m - pos + 1

    _live_sch = None                             # (root rule IDs, LevelSchedule or None) for the Script tab
    script_note = ''

    def script_schedule(self, border_level=None):
        """The level script as the game runs it, for the Script tab: a LevelSchedule of the matching level
        file with the game's level time, rule-list clocks, rule states and running actions laid on
        (live_script.apply_live; read on the calling thread, ~2 ms), and the tide's state for the tide graph. None while the level file is being
        found (background thread, first time ~3 s) or if there is none; script_note says why."""
        r = getattr(self, 'script_reader', None)
        if r is None:
            self.script_note = 'connecting to the game...'
            return None
        try:
            s = r.script()
        except Exception:
            s = None
        if not s or not s['rules']:
            self.script_note = 'no level script running in the game (menu or loading?)'
            return None
        ids = tuple(x['id'] for x in s['rules'])
        cur = self._live_sch
        if cur is None or cur[0] != ids:
            if not getattr(self, '_sch_loading', False):
                self._sch_loading = True
                threading.Thread(target=self._load_live_schedule, args=(s, ids), daemon=True).start()
            self.script_note = 'finding the level file for the running script...'
            return None
        sch = cur[1]
        if sch is None:
            self.script_note = "no level file has this script's rules (%d top-level rules)" % len(ids)
            return None
        try:
            running, others = r.running(), r.others()
        except Exception:
            running, others = [], []
        try:
            tide = r.tide()
        except Exception:
            tide = None
        import live_script
        if not live_script.apply_live(sch, s, running, others, border_level, tide):
            self.script_note = 'the running script differs from %s: rule states may be wrong' % sch.label
        else:
            self.script_note = ''
        return sch

    def _load_live_schedule(self, s, ids):
        try:
            import live_script, level_schedule
            name = live_script.level_for(s)
            sch = level_schedule.LevelSchedule(name) if name else None
            if sch is not None:
                sch.label = name
        except Exception:
            sch = None
        try:                                       # the level's fluid manager (tide), new object per level
            self.script_reader.find_fluid_manager()
        except Exception:
            pass
        self._live_sch = (ids, sch)
        self._sch_loading = False

    def script_at(self, tick, reach=8):
        """The running actions at game tick `tick` (that tick's snapshot, else the latest one up to `reach`
        ticks earlier with the timers moved on by 1/31 s per tick); None if there is none."""
        log = getattr(self, 'script_log', None)
        if not log:
            return None
        for k in range(tick, tick - reach - 1, -1):
            acts = log.get(k)
            if acts is not None:
                if k == tick:
                    return acts
                return [dict(a, timer=a['timer'] + (tick - k) / 31.0) for a in acts]
        return None

    def _check_sim(self):
        """After a level change the game may use a new simulator object: when no tick has arrived for 3 s
        (paused, loading or a new level), look for it again and switch to it if it moved."""
        last = self.tick_times[-1][1] if self.tick_times else getattr(self, '_t_start', None)
        if last is None:
            self._t_start = time.time()
            return
        if time.time() - last < 3 or time.time() - getattr(self, '_sim_checked', 0) < 3:
            return
        self._sim_checked = time.time()
        try:
            base = live_check.find_sim(self.p)
        except SystemExit:
            return
        if base != self.base:
            self.base, self.last_tick, self.tick_times = base, None, []
            self._relook = True
            self.sim_changes = getattr(self, 'sim_changes', 0) + 1
            self.source_note = 'new level: looking for the source list...'

    def refresh_sources(self, settle=0.01, paused_check=False):
        """Read the modifier list now; pair each fluid entry with a generator object for its nominal rate,
        stored height and height mode (needed by the Python model's bury rule). Generators with identical
        settings are told apart by the effective amount (rate x activity x fade-in), then by stored height
        vs the ground at the entry's cell."""
        vec = getattr(self, 'vec', None)
        if vec is None:
            return
        lat = getattr(self, '_latest_entries', None)
        if lat is not None and (time.time() - lat[0] < 0.5 or self.paused):
            entries = lat[1]                             # caught by _list_loop
        else:
            entries = live_generators.read_modifier_list(self.p, vec, settle)
        from_buffer = False
        if entries:
            self._last_count = len(entries)              # the real list length, seen while the game ran
        elif paused_check:                               # paused game: the list is emptied after each tick
            m = self._counter()
            time.sleep(0.05)
            if self._counter() == m:                     # no tick in 50 ms: paused, so the buffer holds the last tick's list
                entries = live_generators.read_modifier_list(self.p, vec, 0, last_tick=True)
                if getattr(self, '_last_count', None):
                    entries = entries[:self._last_count]
                else:                                    # length unknown: older, longer lists leave stale entries behind
                    from_buffer = True                   # (seen: 4,080 on Story 10), so keep only generator-backed ones
        if not entries:
            return
        gens = [g for g in (live_generators.read_generator(self.p, a) for a in getattr(self, 'gen_addrs', [])) if g and g['mode'] != 0]
        ground = self._prev[0] if getattr(self, '_prev', None) is not None else None
        sig = lambda d: (round(d['radius'], 2), round(d['sediment'], 3), round(d['temperature'], 1))
        free, out, other = list(gens), [], []
        for e in entries:
            if e['type'] != 0:
                if not from_buffer:
                    other.append(e)
                continue
            src = dict(col=e['col'], row=e['row'], radius=e['radius'], rate=e['amount'], amount=e['amount'],
                       sediment=e['sediment'], temperature=e['temperature'])
            cands = [g for g in free if sig(g) == sig(e)]
            if cands:
                gz = float(ground[int(e['row']), int(e['col'])]) if ground is not None else 0.0
                eff = lambda g: g['rate'] * g['activity'] * (g['fade'] / g['fade_length'] if g['fade_length'] else 1)
                g = min(cands, key=lambda g: (round(abs(eff(g) - e['amount']), 3), abs(g['stored_z'] - gz)))
                free.remove(g)
                src.update(rate=g['rate'], activity=g['activity'], buried=g['activity'] < 1, height_mode=g['height_mode'],
                           z=g['stored_z'], bury_threshold=g['bury_threshold'])
            elif from_buffer:
                continue                                 # no generator left for it: stale
            out.append(src)
        if from_buffer:
            other = [dict(s) for s in getattr(self, 'songs', [])]   # repels from the song objects instead
            if not out:
                return
        self.sources, self.other_modifiers, self.entries = out, other, entries
        seen = self.__dict__.setdefault('seen_repulsors', {})   # repels stay known once seen (live_repulsors)
        for e in other:
            if e.get('type') == 1:
                seen[(round(e['col']), round(e['row']), e['f5'] < 0)] = dict(e)
        self.source_note = '%d sources, %d other modifiers (live list)' % (len(out), len(other))

    def applied_sources(self):
        """The fluid entries as the game applies them this tick (effective amounts, no bury rule needed)."""
        return [dict(col=s['col'], row=s['row'], radius=s['radius'], rate=s['amount'], sediment=s['sediment'],
                     temperature=s['temperature']) for s in self.sources]

    def status(self):
        state = 'paused' if self.paused else '%.0f ticks/s' % self.ticks_per_second()
        extra = (' | ' + self.explain_note) if getattr(self, '_explain_on', False) else ''
        return '%s | %s | %s%s' % (self.name, state, self.source_note, extra)


class NoSource(Source):
    """Nothing loaded yet (no game running): pick a map in the control panel."""
    name = 'nothing loaded'

    def __init__(self, note=''):
        self.note = note

    def read(self):
        return None

    def status(self):
        return 'nothing loaded%s: start a level or a save from the panel' % (' (%s)' % self.note if self.note else '')


class ModelSource(Source):
    """The Python model (dustsim.tick) stepping in a background thread as fast as it can."""
    name = 'python model'

    def __init__(self, grid, params, sources, tick=0, label='', repulsors=(), schedule=None, totems=None,
                 fire_trees=None, water_trees=None, bang_trees=None, animals=None, stones=None):
        import creatures
        self.stones = [dict(t) for t in stones] if stones else []   # knowledge stones (sav_sources.knowledge_stones)
        self.creatures = creatures.Creatures(animals or (), seed=1)   # worms + planters (CREATURE_STEP)
        self.wanderers = creatures.Wanderers(seed=2)   # villages' wanderers, who paint type 5 (CREATURE_STEP)
        import villages as villages_mod
        self.villages = villages_mod.Villages(seed=3)  # huts and village destruction (VILLAGE_STEP)
        self.fire_trees = [dict(t) for t in fire_trees] if fire_trees else []   # dustsim.fire_tree_entries
        self.water_trees = [dict(t) for t in water_trees] if water_trees else []   # dustsim.water_tree_step
        self.bang_trees = [dict(t) for t in bang_trees] if bang_trees else []   # dustsim.bang_tree_step
        self.blasts = []                         # (col, row, wall time) of recent explosions, for the overlay
        self.P = {n: float(v) for n, v in zip(galileo.PARAM_NAMES, np.asarray(params, np.float32))}
        self.params = np.asarray(params, np.float32)
        self.sources = [dict(s) for s in sources]
        self.other_modifiers = [dict(e) for e in repulsors if e.get('type') == 1]
        for i, s in enumerate(self.sources):
            s['_cells'] = dustsim.disc(s['col'], s['row'], s['radius'])
            if schedule is None:                 # a level script's sources are keyed by generator index
                s['_key'] = ('S', i)
        self.static_sources = self.sources       # without a level script: the fixed list (e.g. from the takeover)
        self.level_sources = self.sources        # the level's sources of the last tick (before removals)
        self.user_sources = []                   # placed on the Edit tab (Spring / Drain / Lava vent / Lava drain)
        self.removed, self.muted = set(), set()  # keys of level sources removed / switched off on the Edit tab
        self.off_sources = []                    # sources switched off (drawn grey)
        self._user_n = 0
        self.G = dustsim.from_grid(grid)
        self.extra = grid                       # components 6/7 (vegetation, fire) are carried along
        self.tick = tick
        self.g_tick = tick                       # the tick self.G shows (behind self.tick while the grid is on the GPU)
        self._resident = None                    # resident_gpu.ResidentGrid while both GPU steps run (model thread)
        self._res_counts = None                  # (tick, plant count, burning cells) from the GPU copy
        self._published_at = 0.0
        self.label = label
        self.running = True
        self.paused = False
        self.published = None
        self.times = []
        self.lock = threading.Lock()
        self.pending, self.edits = [], 0         # queued edits (functions on the state dict), edits applied
        self.schedule = schedule                 # level_schedule.LevelSchedule: script-driven sources + tide
        self.totems = [dict(t) for t in totems] if totems else []
        self.plantings = []                      # villages founded here, still planting: [col, row, next ring]
        self.loose_repulsors = list(self.other_modifiers)   # repulsors that belong to no totem: kept as they are
        if self.totems:                          # villages + their songs define the repulsors and the village count
            self.loose_repulsors = songs_from_modifiers(self.totems, self.other_modifiers, mark_built=True)
            with_knowledge(self.totems, level_number(self))
            self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)
        if schedule is not None:
            schedule.villages = lambda t: sum(1 for x in self.totems if x.get('built'))
            schedule.totems = lambda: self.totems    # statue conditions (script_conditions)
            schedule.fire = self._any_fire           # NoFireOnMap
            schedule.vegetation = self._plant_count  # CheckVegetationNumberOnce (worm / planter / villager rules)
            schedule.path_clear = self._path_clear   # PathIsClear (approximate villager walk)
        for t in self.totems:                    # villages standing when the model starts: huts already built
            if t.get('built'):
                self.villages.found_complete(t)
        threading.Thread(target=self._loop, daemon=True).start()

    GAME_RATE = 31.0                             # the game's ticks per second
    SPEEDS = (1, 2, 4, 0)                        # key T cycles; 0 = as fast as possible
    speed = 1
    step_req = 0                                 # ticks to run while paused (key N / Step button)

    def _loop(self):
        self._model_thread = threading.get_ident()
        try:
            self._run_loop()
        finally:
            if self._resident is not None:
                self._resident.close()
                self._resident = None
            if self.helper is not None:
                self.helper.close()
                self.helper, self._helper_image, self._helper_holds = None, None, None

    def _run_loop(self):
        due = time.perf_counter()
        while self.running:
            self._apply_edits()
            self._sync_resident()                    # grid onto / off the GPU as the Model tab's choices change
            if self.paused and not self.step_req:
                time.sleep(0.01); due = time.perf_counter(); continue
            speed = self.speed                       # read once: the UI thread can change it meanwhile
            if self.paused:                          # single step while paused (no pacing)
                self.step_req -= 1
            elif speed:                              # pace to speed x the game's rate
                now = time.perf_counter()
                if due - now > 0:
                    time.sleep(due - now)
                due = max(due, time.perf_counter() - 0.25) + 1 / (self.GAME_RATE * speed)
            sch = self.schedule
            level = self.static_sources
            waves = WAVE_STEP == 'model'
            if sch is not None:
                sch.tick(1 / 31, ground=self._cur()[0]['T'])
                if getattr(sch, 'repel_power_given', 0) != self.__dict__.get('_repel_given', 0):
                    self._give_repel_power()         # Story 13's GiveRepelPower: both songs on every totem
                level = sch.sources()                # fresh dicts: 'activity' (burial) is set by the tick,
                if waves:                            # so publish them only after it
                    self.P['BorderWaterSurfaceHeight'] = sch.border_level   # tide (kept as it was while off)
            if self.sea_level is not None:           # Fun tab: custom sea level wins over the level / tide
                self.P['BorderWaterSurfaceHeight'] = self.sea_level
            srcs, off = self._compose(level)         # minus removed / switched-off ones, plus placed ones
            G_before = self.G                        # the vegetation step reads this (game job order, below)
            R = self._resident                       # grid kept on the GPU (resident_gpu): G is its host copy
            G = self._fluid_tick(srcs)
            if self.fire_trees and (self._burst_queue or any(t.get('burst') for t in self.fire_trees)):
                self._tree_bursts()                  # fire trees ending their burning phase light their neighbours
            if sch is not None and sch.brush_calls and TERRAFORM_STEP != 'off':
                self._terraform(G, sch.brush_calls)
            if sch is not None and sch.cracks and TERRAFORM_STEP != 'off':
                if sch.apply_grid(G):                # script cracks (ground written directly, as the game)
                    self._helper_holds = None        # the helper's copy of the ground is now stale
            if sch is not None:
                if SOURCE_STEP != 'off':
                    sch.write_back(srcs)
                if waves and sch.profiles:
                    dustsim.apply_edges(G, self.P['BorderWaterSurfaceHeight'], sch.profiles)
            # the game queues its water jobs and the vegetation job side by side, both reading the grid from
            # before the step (GalileoSimulatorWater.dll UpdateSimulatorAndDisplay; findings/vegetation-fire-layers.md
            # "Job order"): so the plants see the ground / water of G_before, not this tick's
            extra = self._vegetation_resident(R) if R is not None else self._vegetation_tick(G_before)
            if self.plantings:                   # villages founded in the model plant their disc ring by ring
                extra = self._village_planting(G, extra)
            if CREATURE_STEP != 'off':           # worms and planters: arrivals from the script, then one AI update
                extra = self._creature_step(G, extra)
            if VILLAGE_STEP != 'off' and self.totems:
                self._village_step(G, extra)
            if extra is not None:                # rooted trees keep their own cell free of plants (the game's
                bare = dustsim.tree_cells_kept_bare(self.fire_trees, self.water_trees, self.bang_trees)  # (col, row,
                if bare:                         # 0) edit every frame, dustsim.tree_cell_clear; after the plant
                    if extra is self.extra:      # step, as live reads show those cells bare)
                        extra = extra.copy()
                    for c, r in bare:
                        dustsim.tree_cell_clear(extra[6], extra[7], c, r)
            if R is not None:
                R.finish()                           # creature digs / painted plants up; next becomes this
            with self.lock:
                self.tick, self.sources = self.tick + 1, srcs
                if R is None:
                    self.G, self.g_tick = G, self.tick
                    if extra is not None:
                        self.extra = extra
                self.level_sources, self.off_sources = level, off
                now = time.time()
                self.times = [t for t in self.times if now - t < 3] + [now]
            if R is not None and (self.paused or time.perf_counter() - self._published_at >= RESIDENT_PUBLISH):
                self._publish_resident()             # fresh copies for the window, at most ~40 a second

    def edit(self, fn):
        """Queue fn(G) (in-place change of the state dict); the model thread applies it before its next
        tick, or within ~10 ms while paused."""
        with self.lock:
            self.pending.append(fn)

    # ---- sources placed / removed / switched off on the Edit tab (UI thread; the model thread picks the
    # change up at its next tick through _compose, and the overlay shows it at once, also while paused)
    @staticmethod
    def source_key(s):
        return s.get('_key') or ('L', s.get('index'))   # placed / fixed list: own key; level script: generator index

    def _compose(self, level):
        """This tick's active sources and the switched-off ones: the level's (minus removed ones) + placed ones."""
        on, off = [], []
        removed, muted = self.removed, self.muted
        for s in level:
            k = self.source_key(s)
            if k not in removed:
                (off if k in muted else on).append(s)
        for u in self.user_sources:
            (off if u.get('off') else on).append(u)
        return on, off

    def _sources_changed(self):
        with self.lock:
            self.sources, self.off_sources = self._compose(self.level_sources)
            self.edits += 1                      # republish the frame (overlay) while paused

    def add_source(self, col, row, radius, rate, sediment=0.0, temperature=0.0):
        """Place a spring (rate > 0), water drain (< 0), lava vent / lava drain (temperature > 0). Placed
        sources have no stored height, so the bury rule leaves them at full strength."""
        self._user_n += 1
        s = dict(col=int(col), row=int(row), radius=float(radius), rate=float(rate), sediment=float(sediment),
                 temperature=float(temperature), _key=('U', self._user_n), placed=True)
        s['_cells'] = dustsim.disc(s['col'], s['row'], s['radius'])
        self.user_sources = self.user_sources + [s]   # a new list: the model thread may be iterating the old one
        self._sources_changed()
        return s

    def nearest_source(self, row, col, reach=4.0):
        """The source (active or switched off) whose centre is nearest (row, col), within its radius + reach."""
        best, bd = None, None
        for s in list(self.sources) + list(self.off_sources):
            if s.get('kind') == 'rain':                # map-wide script rain: not a source to pick
                continue
            d = ((s['row'] - row) ** 2 + (s['col'] - col) ** 2) ** 0.5
            if d <= s['radius'] + reach and (bd is None or d < bd):
                best, bd = s, d
        return best

    def remove_source(self, s):
        k = self.source_key(s)
        if k[0] == 'U':
            self.user_sources = [u for u in self.user_sources if u['_key'] != k]
        else:
            self.removed = self.removed | {k}
        self._sources_changed()

    def toggle_source(self, s):
        """Switch a source off / on again (returns True if it is now on)."""
        k = self.source_key(s)
        if k[0] == 'U':
            s['off'] = not s.get('off')
            on = not s['off']
        else:
            on = k in self.muted
            self.muted = (self.muted - {k}) if on else (self.muted | {k})
        self._sources_changed()
        return on

    def clear_placed(self):
        """Remove every placed source and bring back the level's removed / switched-off ones."""
        self.user_sources, self.removed, self.muted = [], set(), set()
        self._sources_changed()

    # ---- Fun tab (not the game's behaviour; just for playing with the model)
    sea_level = None                             # custom border sea level, None = the level's own (incl. tide)
    _sea_saved = None

    def set_sea_level(self, level):
        """Hold the border sea level at `level` (replaces the tide and the level's own value every tick), or
        give it back to the level (None). The fixed 32-cell outer band is refilled to the new level too: the
        simulation never touches it, so it would otherwise keep showing the old sea."""
        key = 'BorderWaterSurfaceHeight'
        if level is not None and self.sea_level is None:
            self._sea_saved = self.P[key]
        if level is None:
            if self.sea_level is None:
                return
            back = self.schedule.border_level if self.schedule is not None else self._sea_saved
            self.sea_level = None
            self.P[key] = float(back)
        else:
            self.sea_level = float(level)
            self.P[key] = self.sea_level
        lvl = self.P[key]
        self.edit(lambda G: fill_outer_band(G, lvl))

    def level_sea_level(self):
        """The sea level the level itself would have now (script / tide), ignoring a custom one."""
        if self.schedule is not None:
            return self.schedule.border_level
        return self._sea_saved if self.sea_level is not None else self.P['BorderWaterSurfaceHeight']

    def remove_all_water(self):
        """Empty every water cell on the map (lava, ground and sources left alone)."""
        self.edit(remove_water)

    def remove_all_lava(self):
        self.edit(remove_lava)

    def remove_all_sand(self):
        self.edit(remove_sand)

    def swap_water_lava(self):
        self.edit(swap_water_lava)

    def pour_from_level(self, name, done=None):
        """Another level's water and lava (as its level file starts) onto this map's ground. The file is read
        in a thread (about a second); done(msg) is called from it when the edit is queued."""
        def run():
            import compare_sim
            try:
                _, _, W2, C32, _ = compare_sim.load_sav_grids(os.path.join(compare_sim.SAVES, name + '.sav'))
            except Exception as e:
                if done:
                    done('could not read %s: %s' % (name, e))
                return
            self.edit(lambda G: pour_other_map(G, W2, C32))
            if done:
                done("%s's water and lava poured onto this map" % name)
        threading.Thread(target=run, daemon=True).start()

    def remove_all_plants(self):
        self.edit_plants(remove_plants)

    def _plant_table(self):
        import vegsim
        name = getattr(self, 'level_name', '') or ''
        vc = self._veg_consts                    # the plant step's cached table (0.5 s to build the first time)
        return vc[1] if vc is not None and vc[0] == name else vegsim.ganja_block(vegsim.level_set(name))

    def ignite_all(self):
        block = self._plant_table()
        self.edit_plants(lambda ex, G: ignite_plants(ex, block))

    def grow_all(self):
        block = self._plant_table()
        self.edit_plants(lambda ex, G: grow_plants(ex, G, block))

    def edit_plants(self, fn):
        """Queue fn(extra, G) (in-place change of grid components 6 / 7, vegetation and fire; G = the state
        dict after this round's other edits, read only), applied with the other edits."""
        with self.lock:
            self.pending_plants = getattr(self, 'pending_plants', []) + [fn]

    def edit_grid_and_plants(self, fn):
        """Queue fn(G, extra) changing the grid and the plant layers together in place (the player sphere);
        extra is None when the map has no plant layers."""
        with self.lock:
            self.pending_both = getattr(self, 'pending_both', []) + [fn]

    helper = None                              # galileo.Resident running the game's own steps (job 0 water / lava,
    helper_failed = False                        # job 4 vegetation / fire, the modifiers); one helper process
    mods_failed = False                          # the helper could not run modifiers (e.g. an old simstep.exe)
    _helper_consts = _helper_image = _helper_holds = None   # _helper_holds: state dict the helper's grid equals

    def _fluid_tick(self, srcs):
        """Water / lava / sand step, then the modifier pass (springs, vents, drains, village repels), each as
        chosen on the Model tab (FLUID_STEP, SOURCE_STEP). Returns a new state dict."""
        fluid, mods, reps = FLUID_STEP, SOURCE_STEP, self.other_modifiers
        if VILLAGE_REPEL_RULE:                   # villages repel only while threatened (10 s episodes, pulses)
            vr = self.__dict__.setdefault('village_repels', dustsim.VillageRepels(self.GAME_RATE))
            vr.forced = self.schedule.forced_songs() if self.schedule is not None else set()
            G0, ex = self._cur()                 # grid component 6: burning plants for the lava song
            reps = vr.entries(G0, reps, self.tick, ex[6] if ex is not None and len(ex) > 6 else None)
            vr.warnings(G0, self.totems, self.tick, ex[6] if ex is not None and len(ex) > 6 else None)
                                                 # t['warning'] for the script's CountVillageWarnings (Story 6)
        self.last_repels = (self.tick + 1, reps)     # for the beat indicator (App.draw_beat)
        peaks = [e for e in reps if e.get('amount', 1) > 1.5]
        if peaks:
            ev = self.__dict__.setdefault('peak_events', [])
            ev.append((time.time(), self.tick + 1, peaks))
            del ev[:-20]
        R = self._resident
        dustsim.update_bury(self._cur()[0], srcs, self.P)   # bury rule on the state before the step, as the game (2026-12-04)
        if R is not None:                        # the grid stays on the GPU: G is its host copy (always the same
            G = R.step(self.P)                   # dict, so the helper's "holds this state" test cannot be trusted)
            self._helper_holds = None
        elif fluid == 'off':                     # fresh arrays: published frames keep the old ones
            G = {k: (v.copy() if v is not None else None) for k, v in self.G.items()}
        else:
            ex = getattr(self, 'extra', None)    # plants as they are now: types 9 / 10 block erosion and slumping
            G = dustsim.tick(dict(self.G, plants=ex[6] if ex is not None and len(ex) > 6 else None), self.P, (), (),
                             step_fn=self._game_step if fluid == 'game' and not self.helper_failed else fluid_step_fn(fluid))
        if mods == 'game' and not (self.mods_failed or self.helper_failed):
            self._game_modifiers(G, srcs, reps)
        elif mods != 'off':
            dustsim.apply_sources(G, srcs, self.P, bury=False)
            for e in reps:
                dustsim.repulse_fluid(G, e['col'], e['row'], e['radius'], e['amount'], e['f5'])
        ex_now = self._cur()[1]                  # this tick's plants (before the plant step)
        if self.fire_trees:                      # fire trees: RemoveWater while active (after the sources, as the
            dustsim.fire_tree_wither_step(G, self.fire_trees, 1 / self.GAME_RATE)   # water > 6 / lava: wither -> seed
            dustsim.fire_tree_seed_step(G, self.fire_trees, 1 / self.GAME_RATE, self.totems,   # seeds sink, float,
                                        self.stones)                                        # root (seed_step)
            trees = dustsim.fire_tree_entries(self.fire_trees, 1 / self.GAME_RATE)   # game's list orders them)
            if mods != 'off' and trees:
                dustsim.apply_modifiers(G, trees, self.P)
                self._helper_holds = None        # G changed after the helper's copy
        if self.water_trees and mods != 'off':   # water trees: absorption straight into the grid, pours as springs
            ex = ex_now                          # burning plants / lava near a tree: danger (grid sensor)
            pours = dustsim.water_tree_step(G, self.water_trees, self.fire_trees, 1 / self.GAME_RATE,
                                            grid_danger=dustsim.bang_fire_danger(
                                                ex[6] if ex is not None and len(ex) > 6 else None, 'danger_radius'))
            if pours:
                dustsim.apply_modifiers(G, pours, self.P)
            self._helper_holds = None
        if self.bang_trees and mods != 'off':    # explosive trees: craters written straight into the ground
            ex = ex_now                          # plants: burning cells near a tree set it off (grid sensor)
            fire = dustsim.bang_fire_danger(ex[6] if ex is not None and len(ex) > 6 else None)   # + lava cells
            b = dustsim.bang_tree_step(G, self.bang_trees, self.fire_trees, self.water_trees, 1 / self.GAME_RATE,
                                       grid_danger=fire)
            if b:
                now = time.time()
                self.blasts = [x for x in self.blasts if now - x[2] < 3] + [(c, r, now) for c, r in b]
                self._helper_holds = None
        return G

    def _game_modifiers(self, G, srcs, reps):
        """The game's own modifier code (GalileoSimulatorWater.dll) for this tick's sources and repels,
        applied to G in place through the helper. Falls back to the Python copies (and stays there)."""
        calls = dustsim.modifier_calls(G, srcs, reps, bury=False)
        if not calls:
            return
        try:
            R = self._helper()
            if self._helper_holds is not G:      # the game step just left exactly this state in the helper
                R.put(state_to_grid(G), range(6))
            Pa = np.array([self.P[n] for n in galileo.PARAM_NAMES], np.float32)
            if not Pa[46]:                       # WaterEnergy: the default parameters have 0, the game 8
                Pa[46] = dustsim.WATER_ENERGY
            R.modify(calls, Pa)
            got = dustsim.from_grid(R.get(range(6), out=np.zeros((8, N, N), np.uint32)))
            for k in ('T', 'soft', 'W', 'sed', 'F'):     # in place: G may be the GPU grid's host copy
                G[k][...] = got[k]
            self._helper_holds = G
        except Exception as e:
            print('game modifiers not available, using the model:', e, flush=True)
            self.mods_failed = True
            self._helper_holds = None
            dustsim.apply_sources(G, srcs, self.P, bury=False)
            for e in reps:
                dustsim.repulse_fluid(G, e['col'], e['row'], e['radius'], e['amount'], e['f5'])

    brush_failed = False                         # the helper could not run the brush job (e.g. an old simstep.exe)

    def _terraform(self, G, calls):
        """This tick's TerraForming brushes (level script, tools/terraform.py) on G in place: the game's own
        brush job through the helper (Game), or the approximate Python copy (Model, and the fallback)."""
        import terraform
        if TERRAFORM_STEP == 'game' and not (self.helper_failed or self.brush_failed):
            try:
                R = self._helper()
                if self._helper_holds is not G:
                    R.put(state_to_grid(G), range(6))
                for c in calls:
                    R.brush(*c.dll_args())
                got = R.get((0, 1))
                G['T'][...], G['soft'][...] = got[0].view(np.float32), got[1].view(np.float32)   # in place (GPU host copy)
                self._helper_holds = G               # the helper's grid is G again
                return
            except Exception as e:
                print('game terrain brush not available, using the model:', e, flush=True)
                self.brush_failed = True
        for c in calls:
            terraform.apply_brush(G, c)

    def _helper(self):
        """The resident simstep helper with the current parameters (self.P changes during a level: tide /
        border level), started on first use."""
        if self._helper_consts is None:
            import vegsim
            vset = vegsim.level_set(getattr(self, 'level_name', '') or '')
            self._helper_consts = dict(param_i=vegsim.param_i(), param_u8=vegsim.param_u8(), ganja=vegsim.ganja_block(vset))
            self._helper_vset = vset
        img = galileo.param_image(np.array([self.P[n] for n in galileo.PARAM_NAMES], np.float32), 2, **self._helper_consts)
        if self.helper is None:
            self.helper = galileo.Resident(img)
            print('game step helper running (species set %d)' % self._helper_vset, flush=True)
        elif img != self._helper_image:
            self.helper.set_params(img)          # the helper copies the parameters at every run
        self._helper_image = img
        return self.helper

    def _game_step(self, G, P):
        """The game's own water / lava / sand step (DLL job 0) as a step_fn for dustsim.tick. Falls back to
        dustsim.step (and stays there) if the helper cannot run."""
        try:
            R = self._helper()
            grid = state_to_grid(G, getattr(self, 'extra', None))   # components 0-5 packed as the game stores them,
            R.put(grid, range(7))                # + the plants (component 6: erosion blocking, ParamU8 16-31)
            R.run(0, 1)
            out = self._helper_holds = dustsim.from_grid(R.get(range(6), out=grid))
            return out                           # dustsim.tick only copies the unchanged border band into it
        except Exception as e:
            self._helper_holds = None
            print('game water step not available, using the model:', e, flush=True)
            self.helper_failed = True
            return dustsim.step(G, P)

    def step_modes(self):
        fluid = FLUID_STEP if not (FLUID_STEP == 'game' and self.helper_failed) else 'model (game step failed)'
        mods = SOURCE_STEP if not (SOURCE_STEP == 'game' and (self.helper_failed or self.mods_failed)) else 'model (game modifiers failed)'
        plants = VEGETATION_STEP if not (VEGETATION_STEP == 'game' and self.helper_failed) else 'off (game step failed)'
        terra = TERRAFORM_STEP if not (TERRAFORM_STEP == 'game' and (self.helper_failed or self.brush_failed)) else 'model (game brush failed)'
        lab = lambda v: STEP_LABELS.get(v, v)
        return 'water/lava/sand: %s, sources/repels: %s, waves: %s, terraforming: %s, plants: %s, worms: %s, villages: %s%s' % (
            lab(fluid), lab(mods), lab(WAVE_STEP), lab(terra), lab(plants), lab(CREATURE_STEP), lab(VILLAGE_STEP),
            ' (grid kept on the GPU)' if getattr(self, '_resident', None) is not None else '')

    def _vegetation_tick(self, G):
        """One step of the game's own vegetation / fire job on the state before this tick's water step (ground,
        sand, water from G, which callers pass as that state, as the game's job order has it; plants from self.extra); returns a new grid holding only the new components 6 / 7 (0-5 are zero:
        state_to_grid fills them from G, nothing else reads them; copying the whole 8-layer grid cost ~3 ms
        per tick), or None if
        vegetation is off or the helper is not available. Parameters: vegsim (species set per level:
        vegsim.level_set; ParamI and the propagate table partly guessed, findings/vegetation-fire-layers.md)."""
        if VEGETATION_STEP in ('model', 'gpu'):
            return self._vegetation_model(G)
        if VEGETATION_STEP != 'game' or self.helper_failed:
            return None
        try:
            R, ex = self._helper(), self.extra
            R.put({0: G['T'].view(np.uint32), 1: G['soft'].view(np.uint32), 2: G['W'].view(np.uint32),
                   3: G['sed'].view(np.uint32), 6: ex[6], 7: ex[7]}, (0, 1, 2, 3, 6, 7))
            self._helper_holds = None
            R.run(4, 1)
            # a fresh array each tick (frames already published keep the old one); np.zeros is lazily
            # zeroed by the OS, so only the two layers written cost anything
            return R.get((6, 7), out=np.zeros((8, N, N), np.uint32))
        except Exception as e:
            print('vegetation step off:', e, flush=True)
            self.helper_failed = True
            return None

    _burst_queue = ()                            # [(ticks left, col, row)]: fire-tree bursts waiting to be applied
    BURST_DELAY = 2                              # the game lights the cells 2 ticks after the tree's burst (edit list)

    def _tree_bursts(self):
        """Fire trees whose burning phase ended set their 8 neighbours alight (dustsim.tree_fire_burst), BURST_DELAY
        ticks later as in the game (checked live 2026-11-27: model = game exactly with the delay, fire times +2
        without it), in copies of the vegetation layers (published frames keep the old ones), before the fire step."""
        import vegsim
        q = [(k - 1, c, r) for k, c, r in self._burst_queue]
        q += [(self.BURST_DELAY - 1, t['col'], t['row']) for t in self.fire_trees if t.get('burst')]
        due = [(c, r) for k, c, r in q if k < 0]
        self._burst_queue = [x for x in q if x[0] >= 0]
        if not due:
            return
        block = vegsim.ganja_block(vegsim.level_set(getattr(self, 'level_name', '') or ''))
        if self._resident is not None:           # the GPU grid's host copy: this tick's plants, edited in place
            H = self._resident.M_extra
            for c, r in due:
                dustsim.tree_fire_burst(H[6], H[7], c, r, block)
            return
        ex = self.extra.copy()
        for c, r in due:
            dustsim.tree_fire_burst(ex[6], ex[7], c, r, block)
        with self.lock:
            self.extra = ex

    _veg_consts = None                           # (level name, ganja block, propagate table) for the model step

    def _vegetation_model(self, G):
        """One step of ganja_step (the Python / numba re-implementation of the game's vegetation / fire
        step; exact against the DLL, findings/vegetation-fire-layers.md) on the state before the water step. Returns a grid
        holding the new components 6 / 7, like _vegetation_tick."""
        import ganja_step, vegsim
        name = getattr(self, 'level_name', '') or ''
        if self._veg_consts is None or self._veg_consts[0] != name:
            self._veg_consts = (name, vegsim.ganja_block(vegsim.level_set(name)), vegsim.propagate_table())
        _, block, prop = self._veg_consts
        ex = self.extra
        if VEGETATION_STEP == 'gpu':             # the same step as CUDA kernels, bit-identical (tools/ganja_gpu.py)
            import ganja_gpu
            c6, c7 = ganja_gpu.step_arrays(ex[6], ex[7], G['T'], G['soft'], G['W'], block, prop)
        else:
            c6, c7 = ganja_step.step_arrays(ex[6], ex[7], G['T'], G['soft'], G['W'], block, prop)
        out = np.zeros((8, N, N), np.uint32)     # lazily zeroed: only layers 6 / 7 are written
        out[6], out[7] = c6, c7
        return out

    def _vegetation_resident(self, R):
        """The plant step on the GPU grid (resident_gpu.ResidentGrid.plants: this tick's fluid up, the step on the
        state from before the water step, new plants down); returns the host copy's 8-component grid (plants in
        6 / 7), which the rest of the tick edits in place."""
        import vegsim
        name = getattr(self, 'level_name', '') or ''
        if self._veg_consts is None or self._veg_consts[0] != name:
            self._veg_consts = (name, vegsim.ganja_block(vegsim.level_set(name)), vegsim.propagate_table())
        _, block, prop = self._veg_consts
        return R.plants(block, prop, on=VEGETATION_STEP == 'gpu')

    # ---- the grid kept on the GPU (GPU phase 2, tools/resident_gpu.py; docs/dustview-performance.md)
    def _resident_wanted(self):
        return RESIDENT_GPU and FLUID_STEP == 'gpu' and VEGETATION_STEP in ('gpu', 'off') and not gpu_status()

    def _sync_resident(self):
        """Put the grid onto the GPU when both GPU steps (or GPU water, plants off) are chosen, and take it back
        when not (model thread; also while paused)."""
        want = self._resident_wanted()
        if want and self._resident is None:
            import resident_gpu
            R = resident_gpu.ResidentGrid(N)
            R.load(self.G, self.extra)
            self._resident, self._res_counts = R, None
            print('grid kept on the GPU', flush=True)
        elif not want and self._resident is not None:
            self._publish_resident()             # self.G / self.extra = the GPU grid's latest state
            self._resident.close()
            self._resident, self._res_counts = None, None
            print('grid back on the CPU', flush=True)

    def _publish_resident(self):
        G, extra = self._resident.publish()
        with self.lock:
            self.G, self.extra, self.g_tick = G, extra, self.tick
        self._published_at = time.perf_counter()

    def _cur(self):
        """(state dict, 8-component grid with the plants) the model thread works on: the GPU grid's host copy
        while the grid is on the GPU, else self.G / self.extra."""
        R = self._resident
        return (R.M, R.M_extra) if R is not None else (self.G, self.extra)

    def _resident_counts(self):
        """(plant count, burning cells) from the GPU grid (grid_gpu.vegetation_counts), worked out once per tick
        in the model thread; other threads get the last one (None before the first)."""
        R, c = self._resident, self._res_counts
        if R is None:
            return None
        if threading.get_ident() == getattr(self, '_model_thread', None) and (c is None or c[0] != self.tick):
            n, f = R.counts()
            c = self._res_counts = (self.tick, n, f)
        return c[1:] if c is not None else None

    def _apply_edits(self):
        with self.lock:
            todo, self.pending = self.pending, []
            plant_todo, self.pending_plants = getattr(self, 'pending_plants', []), []
            both_todo, self.pending_both = getattr(self, 'pending_both', []), []
        if not todo and not plant_todo and not both_todo:
            return
        R = self._resident
        if R is not None:                        # edits work on the published state: bring it up to date first
            self._publish_resident()
        G = self.G
        if todo or both_todo:
            G = {k: (v.copy() if v is not None else None) for k, v in self.G.items()}   # a copy: read() may be converting the old state
            for fn in todo:
                fn(G)
        ex = self.extra
        has_plants = ex is not None and len(ex) > 7
        if (plant_todo or both_todo) and has_plants:
            ex = ex.copy()                       # published frames keep the old layers
            for fn in plant_todo:
                fn(ex, G)
        for fn in both_todo:
            fn(G, ex if has_plants else None)
        with self.lock:
            self.G, self.extra, self.edits = G, ex, self.edits + 1
        if R is not None:                        # and back onto the GPU
            R.load(G, ex)
            self._res_counts = None

    def ticks_per_second(self):
        times = self.times
        return (len(times) - 1) / max(times[-1] - times[0], 1e-6) if len(times) > 1 else 0.0

    def read(self):
        with self.lock:
            if self.published == (self.g_tick, self.edits):
                return None
            self.published, G, t = (self.g_tick, self.edits), self.G, self.g_tick
        return Frame(t, state_to_grid(G, self.extra), self.params, self.sources, self.name)

    def status(self):
        rate = self.ticks_per_second()
        actual = rate / self.GAME_RATE
        if not self.speed:
            what = 'as fast as possible = %.1fx game speed' % actual
        elif rate and actual < self.speed * 0.9:     # the CPU cannot keep up with the speed asked for
            what = '%.1fx game speed, %dx asked: CPU-bound' % (actual, self.speed)
        else:
            what = '%dx game speed' % self.speed
        state = 'paused' if self.paused else '%.1f ticks/s (%s, T: speed)' % (rate, what)
        extra = ''
        if self.schedule is not None:
            sch = self.schedule
            last = sch.events[-1] if sch.events else None
            extra = ' | level time %.0fs, border %s%s%s' % (sch.time, ('%.2f' % sch.border_level) if self.sea_level is None else ('%.2f (custom)' % self.sea_level),' | raining' if sch.rain_sources else '', (' | last script event at %.0fs: %s' % (last[0], last[1][:70])) if last else '')
        note = getattr(self, 'progress_note', '')
        vil = (' | villages %d/%d%s (click a totem: village on/off)' % (sum(1 for t in self.totems if t.get('built')), len(self.totems),
                                                               (', from ' + note) if note else '')) if self.totems else ''
        if self.totems and VILLAGE_STEP != 'off':
            hs = self.villages.huts()
            up = sum(1 for h in hs if h['state'] == 'standing')
            vil += ', huts %d standing / %d' % (up, len(hs))
            if self.villages.destroyed:
                d = self.villages.destroyed[-1]
                vil += ' | last village destroyed at %.0fs (%d, %d): %s (%d so far)' % (d[0], d[1], d[2], d[3], len(self.villages.destroyed))
        placed = len(self.user_sources)
        edited = ' (%d placed, %d off, %d removed)' % (placed, len(self.off_sources), len(self.removed)) if (
            placed or self.off_sources or self.removed) else ''
        worms = ''
        if self.creatures.animals or self.schedule is not None:
            d, pl = self.creatures.counts()
            wn = self.wanderers
            rg, fl = self.creatures.modes()
            worms = ' | worms %d, planters %d%s, plant cover %d, wanderers %d%s%s' % (
                d, pl, (' (raging %d, fleeing %d)' % (rg, fl)) if (rg or fl) else '', self._plant_count(),
                len(wn.walkers()), (' (%d lost to worms)' % wn.lost) if wn.lost else '',
                (' (planting type 5, %d discs)' % wn.discs) if (self.schedule is not None and self.schedule.villagers_plant) else '')
        return '%s%s | %s | %s | %d sources%s, %d repulsors%s%s%s' % (self.name, ' (%s)' % self.label if self.label else '', state,
                                                                self.step_modes(), len(self.sources), edited, len(self.other_modifiers), vil, worms, extra)

    def stop(self):
        self.running = False                     # the model thread closes the vegetation helper on its way out

    def adopt_totems(self, totems):
        """Totems that arrived after the takeover (the live totem search finished later)."""
        self.totems = [dict(t) for t in totems]
        self.loose_repulsors = songs_from_modifiers(self.totems, self.loose_repulsors, mark_built=True)
        with_knowledge(self.totems, level_number(self))
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)
        if self.schedule is not None:
            self.schedule.villages = lambda t: sum(1 for x in self.totems if x.get('built'))
            self.schedule.totems = lambda: self.totems

    def _any_fire(self):
        """True if any plant burns (grid component 6 bit 0x40, as dustsim.VillageRepels' fire test); None
        without plant layers. The level script asks several times a tick; the plants change once a tick
        (self.extra is replaced), so the answer is kept until they do."""
        c = self._resident_counts()
        if c is not None:
            return c[1] > 0
        ex = self.extra
        if ex is None or len(ex) <= 6:
            return None
        if self.__dict__.get('_fire_of') is not ex:
            self._fire = bool((np.asarray(ex[6]).view(np.uint32) & 0x40).any())
            self._fire_of = ex
        return self._fire

    def _give_repel_power(self):
        """The level script's GiveRepelPower (dustai 0x100A55D0): every statue learns repel water and repel lava.
        Songs here are radii (SONG_RADIUS); the repulsors follow the totems' built flag as usual."""
        self._repel_given = self.schedule.repel_power_given
        for t in self.totems:
            t['water'] = t.get('water') or SONG_RADIUS['water']
            t['lava'] = t.get('lava') or SONG_RADIUS['lava']
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)

    def add_totem(self, col, row):
        """Place a totem with a village (Edit tab, Totem tool; for Story 13, where the player makes the
        statues: its script asks for villages on StatueId 0-3, numbered in the order they were made in the one
        save checked, findings/script-conditions.md). Takes the lowest free StatueId; repels water like every
        village here (with_knowledge). Returns the totem, or None when 4 already exist."""
        used = {x.get('statue_id', x.get('power')) for x in self.totems}
        free = [i for i in range(4) if i not in used]
        if not free:
            return None
        t = dict(index=-1 - len(self.totems), id='placed%d' % free[0], col=int(col), row=int(row), statue_id=free[0],
                 power=free[0], built=True, water=SONG_RADIUS['water'], lava=0.0, placed=True)
        self.totems = self.totems + [t]          # a new list: the panel and the script see it at once
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)
        self.found_village(t)
        return t

    def remove_totem(self, t):
        self.totems = [x for x in self.totems if x is not t]
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)

    def toggle_totem(self, t):
        """Build / remove the village at totem t. Its songs (from the save or the live game) are kept and
        only act while the village exists."""
        t['built'] = not t.get('built')
        if t['built']:
            self.found_village(t)
            with_knowledge([t], level_number(self))   # a destroyed village dropped its songs as stones (VILLAGE_STEP);
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)   # keep the water assumption

    def found_village(self, t):
        """The game's one-off founding edits for the village at totem t (VILLAGE_PLANTING): the rock -> sand
        modifiers now (before the next tick), then its planting, one ring per tick from the next tick on.
        Removing a village leaves its plants; building it again plants again, as a new founding."""
        self.pick_up_stones(t)
        if not VILLAGE_PLANTING:
            return
        col, row = int(t['col']), int(t['row'])
        P = self.P
        self.edit(lambda G: dustsim.village_soften(G, col, row, P))
        with self.lock:
            self.plantings = [p for p in self.plantings if (p[0], p[1]) != (col, row)] + [[col, row, 0]]

    def pick_up_stones(self, t):
        """The game's stone pick-up when a village is set up (dustai 0x10073E70): every knowledge stone within
        STONE_PICKUP_RADIUS cells of the totem teaches its song and is removed. Returns the songs taught."""
        got = []
        keep = []
        for s in self.stones:
            if s.get('song') and math.hypot(s['col'] - t['col'], s['row'] - t['row']) <= STONE_PICKUP_RADIUS:
                if not t.get(s['song']):
                    t[s['song']] = SONG_RADIUS[s['song']]
                got.append(s['song'])
            else:
                keep.append(s)
        if got:
            self.stones = keep
            self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)
        return got

    def _path_clear(self, start, end):
        """PathIsClear for the level script: script_conditions.villager_path_clear on the model grid, worked
        out at most once a second per (start, end) (the script asks every tick while it waits)."""
        import script_conditions
        cache = self.__dict__.setdefault('_path_cache', {})
        key = (tuple(start or ()), tuple(end or ()))
        hit = cache.get(key)
        if hit is not None and self.tick - hit[0] < 31:
            return hit[1]
        v = script_conditions.villager_path_clear(self._cur()[0], start, end)
        cache[key] = (self.tick, v)
        return v

    def _plant_count(self, t=None):
        """The level script's plant cover: type 1 + type 13 cells (creatures.plant_count), kept until the plant
        layers change (the script asks several times a tick)."""
        c = self._resident_counts()
        if c is not None:
            return c[0]
        ex = self.extra
        if ex is None or len(ex) <= 6:
            return 0
        if self.__dict__.get('_count_of') is not ex:
            import creatures
            self._count = creatures.plant_count(ex[6])
            self._count_of = ex
        return self._count

    def _creature_step(self, G, extra):
        """Animals the level script has spawned since the last tick join, then one AI update of every worm /
        planter (creatures.Creatures.step): digs into this tick's ground / sand (G) and plant layers (`extra`,
        or a copy of the current ones when the plant step is off). Returns the plant layers to publish."""
        import creatures
        cr = self.creatures
        sch = self.schedule
        if sch is not None and sch.animal_spawns:
            todo, sch.animal_spawns = sch.animal_spawns, []
            for sp in todo:
                cr.add(creatures.spawn(sp['kind'], sp['col'], sp['row'], sp['count'], cr.rng))
        villages = [(t['col'], t['row']) for t in self.totems if t.get('built')]
        wn = self.wanderers
        if not cr.animals and not villages and not wn.by_village:
            return extra
        if extra is None and self.extra is not None and len(self.extra) > 7:
            extra = self.extra.copy()            # published frames keep the old layers
        has = extra is not None and len(extra) > 7
        if cr.animals and cr.step(G, extra[6] if has else None, extra[7] if has else None, villagers=wn.walkers()):
            self._helper_holds = None            # the helper's copy of the ground is now stale
        planting = sch is not None and sch.villagers_plant   # script's SpecieHumanMustModifyVegetation
        wn.step(villages, G, extra[6] if has else None, extra[7] if has else None, planting)
        return extra

    def _village_step(self, G, extra):
        """Huts of every built village, one frame (villages.Villages): new villages get their 7 huts, huts on
        flooded / lava / burning / undercut cells collapse, and a village that loses them (or whose own cell is hit
        while it is being built) is destroyed: unbuilt, songs dropped as knowledge stones near it."""
        import villages as villages_mod
        vs = self.villages
        vs.sync(self.totems)
        plants = extra[6] if extra is not None and len(extra) > 6 else (
            self.extra[6] if self.extra is not None and len(self.extra) > 6 else None)
        lost = vs.step(1 / 31, G, plants)
        if not lost:
            return
        for t, why in lost:
            t['built'] = False
            self.stones = self.stones + villages_mod.song_stones(t, vs.rng)
            t['water'], t['lava'] = 0.0, 0.0
            when = self.schedule.time if self.schedule is not None and hasattr(self.schedule, 'time') else self.tick / 31
            if why == 'lost its huts':
                lost_to = sorted({h.get('why') for h in vs.last_lost.get(id(t), [])} - {None})
                why += ' (%s)' % ', '.join(lost_to) if lost_to else ''
            vs.destroyed.append((when, t['col'], t['row'], why))
            print('village at (%d, %d) destroyed: %s (tick %d)' % (t['col'], t['row'], why, self.tick), flush=True)
        self.other_modifiers = totem_repulsors(self.totems, self.loose_repulsors)

    def _village_planting(self, G, extra):
        """One ring of every village still planting (dustsim.village_plant_ring), on this tick's sand (G) and
        plant layers (`extra` from the plant step, or a copy of the current ones when that step is off)."""
        if extra is None:
            if self.extra is None or len(self.extra) < 8:
                return None
            extra = self.extra.copy()            # published frames keep the old layers
        with self.lock:
            todo = list(self.plantings)
        for p in todo:
            dustsim.village_plant_ring(extra[6], extra[7], G['soft'], p[0], p[1], p[2])
            p[2] += 1
        with self.lock:
            self.plantings = [p for p in self.plantings if p[2] <= dustsim.VILLAGE_LAST_RING]
        return extra


class CompareSource(Source):
    """The live game plus a copy of it in the Python model, run in lockstep: whenever the game advances N
    ticks the model advances N ticks too, with the game's own per-tick list (fluid sources at the amounts
    the game applied, RepulseFluid entries as listed, and its HardGround / SoftGround entries: ground the
    player's powers add or remove, so those edits appear in the model at the same tick), so what drifts
    apart is the simulation, not DustView's source / bury / village rules or the player's edits. Not fed
    in: tides / waves / weather, scripted terrain (TerraForming), changes made outside the per-tick list,
    vegetation and fire (these show up as differences). read() returns the game's frame or the
    model's (show = 'game' / 'model'), each with .other = the other one; resync() copies the game into
    the model again. Anything not defined here (sources, totems, songs, ...) comes from the live reader."""
    name = 'model vs game'
    MAX_GAP = 600                                  # ticks behind (~20 s) before the model is re-synced instead

    def __init__(self, live, frame):
        self.live = live
        self.params = np.asarray(frame.params, np.float32)
        self.P = {n: float(v) for n, v in zip(galileo.PARAM_NAMES, self.params)}
        self.lock = threading.Lock()
        self.show = 'game'
        self.running = True
        self.game = frame
        self.game_params, self._params_obj = frame.params, None
        self.sim_changes = getattr(live, 'sim_changes', 0)
        self._sync_to(frame)
        threading.Thread(target=self._loop, daemon=True).start()

    def __getattr__(self, k):                     # sources, totems, songs, seen_repulsors, ... of the live reader
        if k == 'live':
            raise AttributeError(k)
        return getattr(self.live, k)

    def _sync_to(self, fr):
        self.released = False if getattr(self, '_new_level', False) else getattr(self, 'released', False)
        self._new_level = False
        with self.lock:
            self.G, self.extra = dustsim.from_grid(fr.grid), fr.grid
            self.model_tick, self.target, self.synced_at = fr.tick, fr.tick, fr.tick
            self.model_fr, self.published, self.pair, self._prev_diff = None, None, None, None
            self.gen = getattr(self, 'gen', 0) + 1
            self.note = 'in step since game tick %d' % fr.tick

    def resync(self):
        self._sync_to(self.game)

    SCRIPT_OFFSET = -1                             # the running actions of the game tick before: the game applies a brush
                                                   # one tick after its action's timer (live, Story 1: TerraForming spots
                                                   # median 0.38 at -1, 0.78 at 0, 0.65 at +1; edge water 0.54 / 0.71 / 0.84)
    helper = None
    brush_failed = False
    script_note = ''

    def _script_effects(self, G, tick):
        """The level script's TerraForming brushes and edge waves the game is running at `tick` (read from the
        game: LiveGame.script_at), applied to G in place: brushes through the game's own brush job (helper;
        the Python copy if that fails), waves as the model's edge profiles. Volcanoes are simulated by the
        model (_volcano_frame) from the game's volcano state at that tick."""
        acts = self.live.script_at(tick) if hasattr(self.live, 'script_at') else None
        last = getattr(self, '_last_acts', None)
        if acts is not None:
            self._last_acts = (tick, acts)
        elif last is not None and 0 < tick - last[0] <= 90:
            # no snapshot for this tick (the reader misses some): keep the last running actions, timers moved on.
            # Skipping them left the wave edge without waves for those ticks, which drained the whole sea edge
            # (Story 3: 7 missed ticks -> the whole-map desync, 2026-12-01)
            acts = [dict(a, timer=a['timer'] + (tick - last[0]) / 31.0) for a in last[1]]
            self.script_gaps = getattr(self, 'script_gaps', 0) + 1
        else:
            self.script_note = 'script: no running-action snapshot for this tick'
            return
        import terraform, level_schedule
        calls, profiles, vsrcs, vents = [], {}, [], []
        cache = self.__dict__.setdefault('_tf_cache', {})
        for a in acts:
            if a['name'] == 'TerraForming':
                key = (a['address'], a['col'], a['row'], a['op'], a['start_size'], a['end_size'], a['curve'])
                tf = cache.get(key)
                if tf is None:
                    if len(cache) > 64:
                        cache.clear()
                    tf = cache[key] = terraform.Terraform(dict(a))
                c = tf.call_at(a['timer'])
                if c is not None:
                    calls.append(c)
            elif a['name'] == 'Volcano':                    # (from the snapshot one tick earlier, below)
                pass
            elif a['name'] in ('Wave', 'Tsunami') and a.get('direction') in level_schedule.SIDE:
                cyc = a['name'] == 'Wave'
                dur = a['cycle_duration'] if cyc else a['duration']
                if dur and dur > 0 and a['timer'] >= 0:
                    t = a['timer'] % dur if (cyc and a.get('cycle')) else a['timer']
                    if not cyc:                         # the game writes the tsunami's line with its timer of one
                        t -= 1 / 31.0                   # more tick back than the waves' (live Map 3, 2026-12-11)
                    if 0 <= t < dur:
                        level_schedule.add_wave_profile(profiles, level_schedule.SIDE[a['direction']], a['amplitude'], t, dur,
                                                        None if cyc else level_schedule.tsunami_table())
        vacts = self.live.script_at(tick + self.VOLCANO_OFFSET) or []
        for a in vacts:
            if a['name'] == 'Volcano':
                vsrc, vcalls = self._volcano_frame(G, a)
                calls += vcalls
                vsrcs += vsrc
                vents.append((a['col'], a['row']))
        if calls:
            done = False
            if not self.brush_failed:
                try:
                    if self.helper is None:
                        self.helper = galileo.Resident(galileo.param_image(self.params, 2))
                    R = self.helper
                    R.put({0: G['T'].view(np.uint32), 1: G['soft'].view(np.uint32)}, (0, 1))
                    for c in calls:
                        R.brush(*c.dll_args())
                    got = R.get((0, 1))
                    G['T'], G['soft'] = got[0].view(np.float32).copy(), got[1].view(np.float32).copy()
                    done = True
                except Exception as e:
                    print('compare: game brush not available, using the Python copy:', e, flush=True)
                    self.brush_failed = True
            if not done:
                for c in calls:
                    terraform.apply_brush(G, c)
        if profiles:
            dustsim.apply_edges(G, self.P['BorderWaterSurfaceHeight'], profiles)
        if vsrcs:                                     # the volcano's lava (the game's own entry is left out in _loop)
            dustsim.apply_sources(G, vsrcs, self.P)
        self._vents = vents
        vol = [a for a in vacts if a['name'] == 'Volcano']
        self.script_note = 'script from the game: %d terraforming, %d waves / tsunamis running%s' % (
            sum(1 for a in acts if a['name'] == 'TerraForming'), sum(1 for a in acts if a['name'] in ('Wave', 'Tsunami')),
            ''.join(', volcano %s %s %.0fs (model: %s)' % (a['id'], volcano_state_name(a['state']), a['timer'],
                                                         self._volcano_note.get(a['address'], '-')) for a in vol))

    _volcano_note = {}
    VOLCANO_OFFSET = -1                            # volcanoes: the snapshot one tick before the script's (live, Story 9,
                                                   # 2026-12-01: with the script's offset every crater frame came one
                                                   # tick before the game's, same depth and the same final height)

    def _volcano_frame(self, G, a):
        """One frame of a volcano by the model's rules (tools/volcano.py), started from the game's volcano state
        `a` (a 'Volcano' snapshot from LiveGame.script_at: phase, phase timer, durations and factors set by the
        script, and the game's dice: time to the next explosion, bombs left, bomb timer). The model works out
        the crater / ash brushes against its own ground (crater stop rule: base + height - depth) and the
        lava (rate / temperature the game set on the frame before, as the generator emits them). Returns
        (sources, brush calls)."""
        import volcano
        v = volcano.Volcano(dict(a, state_timer=a['timer']), seed=int(a['timer'] * 31) + 1)
        v.base, v.pending = a['base'], a['pending']
        v.rate, v.temp_editor = a['rate'], a['temperature_editor']    # the constructor zeroes these for level files
        prev = self.__dict__.setdefault('_prev_vent', {})             # the crater check's one-frame-late ground
        v.prev_vent = prev.get(a['address'])                           # (volcano.STALE_CRATER_CHECK)
        srcs, calls = v.frame(volcano.FRAME, G, apply=False)
        prev[a['address']] = v.prev_vent
        if self._volcano_note is CompareSource._volcano_note:
            self._volcano_note = {}
        self._volcano_note[a['address']] = ('crater' if any(c.effect == 2 for c in calls) else
                                            'ash' if calls else 'lava %.2f' % srcs[0]['rate'] if srcs else 'quiet')
        return srcs, calls

    released = False

    def _hold(self):
        """Keep the model on the game: the game's per-tick list (sources, repels, ground edits) is not found
        yet and a spring / vent is running, so ticks without the list would differ for that reason alone. The
        list is found through a running, unburied source, so with none running (Story 1 has no springs) it
        cannot be found: then the model runs without it. Once released the model is never held again (a
        hold copies the game into the model every frame, which hides all differences)."""
        live = self.live
        if getattr(live, 'script_reader', None) is None and hasattr(live, 'script_at'):
            first = self.__dict__.setdefault('_no_reader_since', time.time())
            if time.time() - first < 15:                  # the script reader is set up in the live reader's first
                return True                               # rounds: wait for it (not forever: 15 s)
        if hasattr(live, 'script_at') and not getattr(live, 'volcanoes_scanned', False):
            first = self.__dict__.setdefault('_no_volcanoes_since', time.time())
            if time.time() - first < 20:                  # the volcano scan (~2 s) runs in the live reader's rounds: a
                return True                               # crater dug before it would stay a difference
        else:
            self.__dict__.pop('_no_volcanoes_since', None)
        if getattr(live, 'script_reader', None) is not None:
            log = getattr(live, 'script_log', None)
            if not log or self.model_tick + 1 + self.SCRIPT_OFFSET < min(log):
                return True                           # no script snapshot for the model's next tick: it would miss
                                                      # running brushes (read() re-syncs it to the game meanwhile)
        if self.released or getattr(live, 'vec', None) is not None:
            self.released = True
            return False
        if getattr(live, 'gens_scanned', False) and not getattr(live, 'gens_running', 0):
            self.released = True
            return False
        return True

    # The Model tab's Water / lava / sand and Vegetation / fire choices apply here too (2026-12-01): Game = the game's own
    # DLL step through the helper (no drift from the model's rounding, so only effects outside the step show as
    # differences), Model = DustView's re-implementation. Disabled: water falls back to the model step (compare mode needs
    # a step); vegetation keeps the plants from the last sync (the earlier behaviour). Changing a choice re-syncs.
    # The helper and step code are model mode's (they use self.P, self.extra, self.helper, level_name).
    helper_failed = False
    _helper_consts = _helper_image = _helper_holds = None
    _veg_consts = None
    _helper = ModelSource._helper
    _game_step = ModelSource._game_step
    _vegetation_tick = ModelSource._vegetation_tick
    _vegetation_model = ModelSource._vegetation_model

    @property
    def level_name(self):
        """The level file's name for the live story level (vegsim's species set per level), or ''."""
        n = level_number(self.live)
        if n is None:
            return ''
        import re
        return next((x for x in level_names() if re.match(r'ALPHA_Map%d_' % n, x) and 'Demo' not in x), '')

    def steps(self):
        """(water / lava / sand, vegetation) as compare mode runs them: 'game' / 'model' / 'off'."""
        fluid = 'game' if FLUID_STEP == 'game' and not self.helper_failed else 'gpu' if FLUID_STEP == 'gpu' else 'model'
        plants = 'off' if VEGETATION_STEP == 'off' or (VEGETATION_STEP == 'game' and self.helper_failed) else VEGETATION_STEP
        return fluid, plants

    REPEL_OFFSET = 0                               # game list tick used for model tick t + 1: t + 1 + this (the game listed
                                                   # its peak push at the tick its music bar wrapped, live 2026-12-01)

    def _village_repels(self, G):
        """Village repels for the model's next tick when the game's per-tick list is not available (levels with
        no spring / vent running, e.g. Story 1): dustsim.VillageRepels on the live totems' songs (as ModelSource
        builds them), with the music bar re-synced to the game's every tick (LiveGame.bar_peak)."""
        live = self.live
        vr = self.__dict__.setdefault('village_repels', dustsim.VillageRepels(ModelSource.GAME_RATE))
        peak = getattr(live, 'bar_peak', None)
        if peak is not None:
            vr.sync_bar(peak - 1)                     # entries(tick) makes the state of tick + 1
        tot = getattr(live, 'totems', None) or []
        if getattr(self, '_songs_of', None) is not tot:   # the live reader makes a new list when it rescans
            totems = [dict(t) for t in tot]
            loose = songs_from_modifiers(totems, live_repulsors(live), mark_built=True)
            with_knowledge(totems, level_number(live))
            self._songs, self._songs_of = totem_repulsors(totems, loose), tot
        ex = self.extra
        return vr.entries(G, self._songs, self.model_tick, ex[6] if ex is not None and len(ex) > 6 else None)

    def _loop(self):
        while self.running:
            with self.lock:
                G, behind, gen = self.G, self.target - self.model_tick, self.gen
            if behind <= 0:
                time.sleep(0.003)
                continue
            if behind > self.MAX_GAP:                 # fell far behind (or the game jumped): start again from the game
                self._sync_to(self.game)
                self.note = 'model was %d ticks behind: re-synced at game tick %d' % (behind, self.game.tick)
                continue
            live = self.live
            if self._hold():                              # source list not found yet: no model ticks (see read)
                time.sleep(0.01)
                continue
            if self._params_obj is not self.game_params:   # the game's current parameters (tide / border level, ...)
                self._params_obj = self.game_params
                self.P = {n: float(v) for n, v in zip(galileo.PARAM_NAMES, np.asarray(self.game_params, np.float32))}
            srcs, ground = self._tick_list(live, self.model_tick + 1 + self.REPEL_OFFSET)   # the game's list of that tick
            vents = getattr(self, '_vents', None)
            if vents:                                 # volcano lava comes from the model's volcano (_volcano_frame)
                srcs = [s for s in srcs if not (s.get('temperature', 0) > 0 and any(
                    abs(s['col'] - c) <= 1.5 and abs(s['row'] - r) <= 1.5 for c, r in vents))]
            reps = None
            if getattr(live, 'vec', None) is not None and hasattr(live, 'repel_at'):
                reps, exact = live.repel_at(self.model_tick + 1 + self.REPEL_OFFSET, reach=60)   # the game's list
                self.repel_hits = getattr(self, 'repel_hits', 0) + (1 if exact else 0)
                self.repel_misses = getattr(self, 'repel_misses', 0) + (0 if exact else 1)
                if reps is None:                      # list found but nothing logged near this tick: no repels rather
                    reps = []                         # than the model's own rule (it repelled villages the game did not)
            if reps is None and VILLAGE_REPEL_RULE:
                reps = self._village_repels(G)        # no per-tick list: the model's village rule, game's bar
            elif reps is None:
                reps = [e for e in (getattr(live, 'other_modifiers', None) or []) if e.get('type') == 1]
            self.last_repels = (self.model_tick + 1, reps)
            peaks = [e for e in reps if e.get('amount', 1) > 1.5]
            if peaks:                                 # for the beat indicator (App.draw_beat)
                ev = self.__dict__.setdefault('peak_events', [])
                ev.append((time.time(), self.model_tick + 1, peaks))
                del ev[:-20]
            # plants blocking erosion / slumping (types 9 / 10): the model's own when it runs vegetation, else the game's now
            gg = self.extra if VEGETATION_STEP != 'off' else self.game.grid
            fluid = self.steps()[0]                   # the Model tab's choice: the game's DLL step or the model's
            G_before = G                              # the vegetation step reads this (game job order, ModelSource._loop)
            G = dustsim.tick(dict(G, plants=gg[6] if gg is not None and len(gg) > 6 else None), self.P, srcs, reps,
                             step_fn=self._game_step if fluid == 'game' else fluid_step_fn(fluid))
            if ground:                                # HardGround / SoftGround (e.g. a power adding sand), RemoveWater (fire trees)
                dustsim.apply_modifiers(G, ground, self.P)
            self._script_effects(G, self.model_tick + 1 + self.SCRIPT_OFFSET)
            extra = self._vegetation_tick(G_before) if VEGETATION_STEP != 'off' else None   # the Model tab's choice
            # the game's own cell edits of that tick (worms, explosive-tree craters, planting, plant power, burning
            # cells, released trees, Vestige rings; findings/ground-writers.md), after the step as the per-tick list;
            # plant lists only when the model runs vegetation (else the plants come from the game anyway)
            cells = live.cells_at(self.model_tick + 1 + self.REPEL_OFFSET) if hasattr(live, 'cells_at') else {}
            if cells:
                self.cell_edits = getattr(self, 'cell_edits', 0) + dustsim.apply_cell_edits(G, cells, extra)
            with self.lock:
                if self.gen == gen:                   # not re-synced meanwhile
                    self.G, self.model_tick = G, self.model_tick + 1
                    if extra is not None:
                        self.extra = extra

    def read(self):
        fr = self.live.read()
        changed = False
        if fr is not None and np.array_equal(fr.grid[2], self.game.grid[2]) and np.array_equal(fr.grid[0], self.game.grid[0]):
            # the tick counter moved but the grid did not (seen on Map 4: the counter kept running with the
            # whole map frozen, e.g. in the game's menu): treat it as paused, don't run the model
            self.frozen = getattr(self, 'frozen', 0) + 1
            fr = None
        elif fr is not None:
            self.frozen = 0
        if fr is not None:
            sim_changed = getattr(self.live, 'sim_changes', 0) != self.sim_changes
            if fr.tick < self.game.tick or sim_changed:   # the game went back or a new level loaded: start again
                self.sim_changes = getattr(self.live, 'sim_changes', 0)
                self.game = fr
                self._new_level = True                    # wait for the new level's source list again
                self._sync_to(fr)
                self.note = 'new level / map reload: re-synced at game tick %d' % fr.tick
            self.game, self.game_params, changed = fr, fr.params, True
            self.recent = [g for g in getattr(self, 'recent', []) if g.tick < fr.tick][-8:] + [fr]
            if self._hold():                              # no sources yet: keep the model on the game
                self._sync_to(fr)
                self.note = 'waiting for the source list (model held on the game until then, so no differences)'
            elif self.note.startswith('waiting'):
                self.note = ('source list found: in step since game tick %d' % self.synced_at
                             if getattr(self.live, 'vec', None) is not None else
                             'no springs / vents in this level: model runs without the source list since game tick %d '
                             '(villages repel by the model rule, in time with the game music; power edits are not '
                             'copied: they show as differences)' % self.synced_at)
            with self.lock:
                self.target = fr.tick
        with self.lock:
            key = self.model_tick
            if key != self.published:
                self.published, G, t = key, self.G, self.model_tick
                self.model_fr = Frame(t, state_to_grid(G, self.extra), self.params, self.live.sources, 'python model')
                changed = True
        # show the game frame of the model's tick (the model usually runs a tick behind the newest game
        # frame: pairing different ticks made every moving wave look like a difference)
        model = self.model_fr
        match = next((g for g in getattr(self, 'recent', []) if model is not None and g.tick == model.tick), None)
        if match is not None:
            if getattr(self, 'pair', None) is None or self.pair[1] is not model:
                self._diff(match, model)
            self.pair = (match, model)
        elif getattr(self, 'pair', None) is None or self.pair[0].tick > self.game.tick:
            self.pair = (self.game, model if model is not None else self.game)
        if not changed and getattr(self, '_shown', None) == (self.show, id(self.pair[0])):
            return None
        self._shown = (self.show, id(self.pair[0]))
        game, model = self.pair
        game.other, model.other = model, game
        game.role, model.role = 'game', 'model'
        return model if self.show == 'model' else game

    def _diff(self, game, model):
        """model - game for fluid (water + lava) and ground, kept only where the previous pair differed the
        same way too (by the smaller amount): one-frame blips (a game frame now and then a tick off) drop out."""
        dF = (model.water + model.lava) - (game.water + game.lava)
        dT = model.ground - game.ground
        prev, self._prev_diff = getattr(self, '_prev_diff', None), (dF, dT)
        if prev is not None:
            keep = lambda a, b: np.where(np.sign(a) == np.sign(b), np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0)
            dF, dT = keep(dF, prev[0]), keep(dT, prev[1])
        game.diff = model.diff = (dF.astype(np.float32), dT.astype(np.float32))

    SPRING_HOLD = 3                                # ticks a spring missing from the list keeps its last amount

    def _tick_list(self, live, tick):
        """Springs / vents / drains (type 0, as applied_sources gives them) and the one-tick entries (types 2-7) the game
        listed at `tick`, from the reader's per-tick log (LiveGame.entries_at; 2026-12-11). Before, both came from the
        latest list caught, whatever tick it belonged to: a model catching up several ticks used one list for all of
        them, and a list caught half-filled dropped springs from the model (a 5-tick gap in one Story 3 spring gives
        a ~1,000-cell blob downstream; findings/water-lava-sim.md TODO). Here:
        - no tick logged near it: springs from the nearest earlier logged tick (up to 60 back), no one-tick entries;
        - a spring seen in the last SPRING_HOLD ticks but missing now keeps its last amount (a misread lasts one
          tick, a real switch-off lasts); a longer gap drops it;
        - nothing logged at all (list not found yet / reader without the log): the latest list, as before.
        Counters for the status line: list_exact / list_near / list_none, springs_held."""
        es, k = live.entries_at(tick, reach=60) if hasattr(live, 'entries_at') else (None, None)
        if es is None:
            self.list_none = getattr(self, 'list_none', 0) + 1
            ground = [e for e in (getattr(live, 'entries', None) or []) if 2 <= e.get('type', 0) <= 7]
            return live.applied_sources(), ground
        if k == tick:
            self.list_exact = getattr(self, 'list_exact', 0) + 1
            ground = [e for e in es if 2 <= e.get('type', 0) <= 7]
        else:
            self.list_near = getattr(self, 'list_near', 0) + 1
            ground = []
        srcs = [dict(col=e['col'], row=e['row'], radius=e['radius'], rate=e['amount'], sediment=e['sediment'],
                     temperature=e['temperature']) for e in es if e.get('type') == 0]
        key = lambda d: (round(d['col'], 2), round(d['row'], 2), round(d['radius'], 2), round(d['sediment'], 3),
                         round(d['temperature'], 1))
        seen = self.__dict__.setdefault('_springs_seen', {})   # key -> (source dict, tick last listed)
        if seen and tick < max(t for _, t in seen.values()):   # re-sync / new level: start the memory again
            seen.clear()
        here = {key(d) for d in srcs}
        for d in srcs:
            seen[key(d)] = (d, tick)
        for kk, (d, t) in list(seen.items()):
            if kk in here:
                continue
            if tick - t <= self.SPRING_HOLD:
                srcs.append(dict(d))
                self.springs_held = getattr(self, 'springs_held', 0) + 1
            else:
                del seen[kk]
        return srcs, ground

    def list_note(self):
        """Status-line text: how the model's ticks got the game's list."""
        ex, near, none = (getattr(self, n, 0) for n in ('list_exact', 'list_near', 'list_none'))
        if not (ex or near or none):
            return ''
        live = self.live
        return (' | game list: %d of %d ticks exact, %d nearest, %d latest; springs held over a gap %d; '
                'short catches %d of %d ticks' % (ex, ex + near + none, near, none, getattr(self, 'springs_held', 0),
                                                  getattr(live, 'short_catches', 0), getattr(live, 'list_catches', 0))
                + ('; game cell edits applied %d (%d ticks caught)' % (getattr(self, 'cell_edits', 0),
                                                                     len(getattr(live, 'cell_log', None) or {}))
                   if getattr(live, 'cell_mgr', None) else ''))

    def status(self):
        lag = self.game.tick - self.model_tick
        pair = getattr(self, 'pair', None)
        stale = pair is not None and pair[1] is not None and self.game.tick - pair[1].tick > 10
        frozen = ' | game grid not changing (paused / menu?): model held' if getattr(self, 'frozen', 0) > 3 else ''
        fluid, plants = self.steps()
        return 'model vs game (G: game / model / differences) | steps: water/lava/sand %s, plants %s | game tick %d, model tick %d%s%s | %s | %s | %s' % (
            fluid, {'off': 'not run (plants from the sync)'}.get(plants, plants),
            self.game.tick, self.model_tick, ((' (%d behind%s)' % (lag, ': the differences shown are from tick %d, the model is not '
                                              'keeping up' % pair[1].tick if stale else '')) if lag else ''), frozen, self.note,
            self.script_note or 'script: -', self.live.status()) + (
            ' | repels from the game list: %d of %d ticks exact' % (self.repel_hits, self.repel_hits + self.repel_misses)
            if getattr(self, 'repel_hits', None) is not None else '') + self.list_note()

    def stop(self):                                 # the live reader stays (App.live)
        self.running = False
        if self.helper is not None:
            try:
                self.helper.close()
            except Exception:
                pass


def render_compare(fr):
    """'model vs game': the game's natural view dimmed, with model minus game coloured like the
    unexplained-changes view: cyan = more fluid (water + lava) in the model, orange = less, yellow = model
    ground higher, magenta = lower (log scale, 0.01 .. ~3 units)."""
    other = getattr(fr, 'other', None)
    if other is None:
        return render(fr, 'natural')
    game, model = (fr, other) if getattr(fr, 'role', 'game') == 'game' else (other, fr)
    col = render(game, 'natural').astype(np.float32).mean(-1, keepdims=True).repeat(3, -1) * 0.4
    fm, fg = model.water + model.lava, game.water + game.lava
    dF = fm - fg
    dT = model.ground - game.ground
    if getattr(fr, 'diff', None) is not None:      # compare mode: steady differences only (CompareSource._diff)
        dF, dT = fr.diff
    # fluid: ignore the open sea's small wave noise (the game moves the sea, the model does not): only
    # differences above 0.05 and above 3 % of the local depth count
    floor = np.maximum(0.05, 0.03 * np.maximum(fm, fg))
    dF = np.sign(dF) * np.maximum(np.abs(dF) - floor, 0)
    for d, colour, lo in ((np.maximum(dF, 0), (0, 220, 255), 1e-2), (np.maximum(-dF, 0), (255, 140, 0), 1e-2),
                          (np.maximum(dT, 0), (255, 240, 0), 1e-2), (np.maximum(-dT, 0), (255, 0, 255), 1e-2)):
        a = np.clip(np.log10(np.maximum(d, lo) / lo) / 2.5, 0, 1)[..., None]
        col += (np.array(colour, np.float32) - col) * a
    return np.clip(col, 0, 255).astype(np.uint8)


def level_names():
    """Level files in the game's DustSave/Ingame folder (story maps first, then the challenge maps)."""
    import compare_sim, re
    names = [f[:-4] for f in os.listdir(compare_sim.SAVES) if f.lower().endswith('.sav')]
    import level_names as ln
    def key(n):                                  # story order, then challenges in the game's order
        m = re.match(r'ALPHA_Map(\d+)_', n)
        return (0, int(m.group(1)), n) if m else (1, ln.CHALLENGE.get(n, (99,))[0], n)
    return sorted(names, key=key)


def profile_names():
    """Player name per profile folder: Documents/Dust/profiles/profile_NN.xml has <PlayerData name="...">."""
    import glob, re, sav_sources
    out = {}
    for x in glob.glob(os.path.join(os.path.dirname(sav_sources.PROGRESS_DIR), 'profiles', 'profile_*.xml')):
        try:
            m = re.search(r'<PlayerData\s+name="([^"]*)"', open(x, encoding='utf-8', errors='replace').read())
        except OSError:
            continue
        if m:
            out[os.path.splitext(os.path.basename(x))[0]] = m.group(1)
    return out


def player_saves():
    """The player's progress saves, all profiles (Documents/Dust/DustSave/profile_*/ingame/MAP_nn.SAV,
    nn = story map - 1), newest first: dicts with path, level (level file name, by number; the Map2/Map3
    demo files get none), profile (folder), player (name from the profile, or the folder), time (mtime)
    and label."""
    import glob, re, sav_sources
    names = level_names()
    who = profile_names()
    out = []
    for p in glob.glob(os.path.join(sav_sources.PROGRESS_DIR, 'profile_*', 'ingame', 'MAP_*.SAV')):
        m = re.match(r'MAP_(\d+)\.SAV$', os.path.basename(p), re.I)
        lvl = [n for n in names if m and n.startswith('ALPHA_Map%d_' % (int(m.group(1)) + 1)) and 'Demo' not in n]
        prof = os.path.basename(os.path.dirname(os.path.dirname(p)))
        t = os.path.getmtime(p)
        player = who.get(prof, prof)
        out.append(dict(path=p, level=lvl[0] if lvl else None, profile=prof, player=player, time=t,
                        label='%s  %s  (%s)' % (player, time.strftime('%Y-%m-%d %H:%M', time.localtime(t)),
                                                os.path.basename(p)[:-4])))
    return sorted(out, key=lambda d: -d['time'])


def level_for_save(path):
    """The level file a player's save belongs to (its script, sources and border): MAP_nn = story map
    nn+1; where several level files have that number (the Map2/Map3 demos share totem IDs and border
    with the real levels) or the file is not named MAP_nn, the one whose hard ground (ground - soft)
    matches the save in the most cells (play changes soft ground, water and lava, rarely hard ground:
    MAP_02 matches Map3_Vallee in 97% of cells, Map3_Demo in 77%)."""
    import re, compare_sim
    names = level_names()
    m = re.match(r'MAP_(\d+)\.SAV$', os.path.basename(path), re.I)
    cands = [n for n in names if n.startswith('ALPHA_Map%d_' % (int(m.group(1)) + 1))] if m else names
    if len(cands) == 1:
        return cands[0]
    T, So = compare_sim.load_sav_grids(path)[:2]
    score = {}
    for n in cands:
        T2, So2 = compare_sim.load_map(n)[:2]
        score[n] = float((np.abs((T - So) - (T2 - So2)) < 0.01).mean())
    best = max(score, key=score.get) if score else None
    if best is None or score[best] < 0.5:
        raise ValueError('no level file matches %s (hard ground differs from every level)' % os.path.basename(path))
    return best


def progress_save_for(name):
    """The player's newest save of story level `name` (MAP_nn.SAV, nn = map number - 1, checked with
    level_for_save so the Map2/Map3 demo files get none). Totem positions are not used: totems can move
    in play (Map 6's did), so sav_sources.find_progress_save's position match misses those saves."""
    import re
    m = re.match(r'ALPHA_Map(\d+)_', name)
    if not m:
        return None
    want = 'MAP_%02d.SAV' % (int(m.group(1)) - 1)
    hits = [d['path'] for d in player_saves() if os.path.basename(d['path']).upper() == want and level_for_save(d['path']) == name]
    return max(hits, key=os.path.getmtime) if hits else None


def model_from_save(path, villages=None):
    """ModelSource starting from a player's save: its grids (terrain, water, lava as saved) and its
    villages and songs, with the sources and script of the level it belongs to. The level script continues
    from the save's script state (level clock, sequences, fired rules, running effects:
    level_schedule.LevelSchedule.resume_from); the sources it had switched on are replayed from the script."""
    return model_from_map(level_for_save(path), villages, progress=path, grid_path=path)


def model_from_map(name, villages=None, progress='none', grid_path=None):
    """ModelSource for a map's .sav: its start grids, border values and the generators that are on at
    the start (mode 1 or 2). Parameters are the game's normal set (galileo.fluid_params).
    progress: 'auto' = take which totems have a village and which villages know a repel song from the
    player's progress save of this level (found by totem positions), a path = that save, 'none' = no
    villages. Only villages and songs are taken from it; the grid comes from the level file, or from
    grid_path (a player's save) if given."""
    import compare_sim, sav, sav_sources
    T, So, W, C3, border = compare_sim.load_sav_grids(grid_path or os.path.join(compare_sim.SAVES, name + '.sav'))
    grid = np.zeros((8, N, N), np.uint32)
    for c, a in enumerate((T, So, W, C3)):
        grid[c] = a.astype(np.float32).view(np.uint32)
    _, u = sav.read_sav(os.path.join(compare_sim.SAVES, name + '.sav'))
    c6, c7 = sav.vegetation_components(sav.read_sav(grid_path)[1] if grid_path else u)   # plants (docs/sav-format.md)
    if c6 is not None:
        grid[6], grid[7] = c6, c7
    import level_schedule
    sch = level_schedule.LevelSchedule(name, villages=villages, border_level=border[0])
    resumed = None
    if grid_path:                                # a player's save: continue its script where it was
        try:
            resumed = sch.resume_from(grid_path, ground=T.astype(np.float32))
        except Exception as e:
            print('script state not read from the save (script starts at 0 s):', e, flush=True)
            sch = level_schedule.LevelSchedule(name, villages=villages, border_level=border[0])
    st = sav_sources.statues(sav.read_sav(grid_path)[1] if grid_path else u)   # a save: totems where they are now
    tot = {t['index']: dict(id=t['id'], col=t['col'], row=t['row'], power=t['power'], built=False, water=0.0, lava=0.0)
           for t in st}
    note = ''
    path = (progress_save_for(name) or sav_sources.find_progress_save(st)) if progress == 'auto' else \
        (None if progress in (None, 'none') else progress)
    if path:
        _, pu = sav.read_sav(path)
        for i, d in sav_sources.progress_totems(pu).items():
            if i in tot:
                tot[i].update(d)
        note = '%s (%s)' % (os.path.basename(path), time.strftime('%Y-%m-%d', time.localtime(os.path.getmtime(path))))
        print('villages and songs from', path, flush=True)
    label = name + ((' from %s (script %s)' % (os.path.basename(grid_path), 'resumed at %.0f s' % resumed
                                               if resumed is not None else 'restarted')) if grid_path else '')
    tu = sav.read_sav(grid_path)[1] if grid_path else u
    trees = sav_sources.fire_trees(tu)                    # Map 6: player-planted fire trees
    import creatures, random
    animals = creatures.from_save(sav_sources.animals(tu), random.Random(1)) if grid_path else []   # worms / planters
    ms = ModelSource(grid, galileo.fluid_params(border=border), sch.sources(), 0, label, schedule=sch,
                     totems=list(tot.values()), fire_trees=trees, water_trees=sav_sources.water_trees(tu),
                     bang_trees=sav_sources.bang_trees(tu), animals=animals,
                     stones=sav_sources.knowledge_stones(tu))
    ms.progress_note = note
    ms.level_name = name
    if villages is not None:                     # an explicit --villages schedule overrides the totem count
        sch.villages = villages
    return ms


# ---------------------------------------------------------------- editing (model mode)
TOOLS = ('inspect', 'sphere', 'water', 'lava', 'sand', 'rock', 'spring', 'drain', 'vent', 'lava drain')   # 'inspect' = View
# 'sphere': the player's sphere by the game's rules (tools/sphere.py): left holds pick-up, right holds drop,
# middle drops everything at once; what it holds is kept between strokes (App.sphere).
EDIT_TOOLS = ('water', 'lava', 'sand', 'rock')
# Source tools (Edit tab): left click places, right click removes the nearest source (placed or the level's),
# middle click switches it off / on. sign: +1 adds fluid, -1 drains; lava: uses the lava heat setting.
EMITTER_TOOLS = {'spring': (+1, False), 'drain': (-1, False), 'vent': (+1, True), 'lava drain': (-1, True)}
EMITTER_RATE = 0.66        # per cell per tick: the shipped springs (Map 2 / 5 / 9 generators; the Map 9 vent has 1.04)
EMITTER_RADIUS = 2.5       # the shipped springs (Map 9's vent: 1.5)
EMITTER_RADIUS_MIN, EMITTER_RADIUS_MAX = 0.5, 20.0
TOOL_COLOURS = {'sphere': (255, 255, 255), 'water': (120, 200, 255), 'lava': (255, 120, 40), 'sand': (240, 210, 140), 'rock': (200, 200, 200),
                'spring': (120, 230, 255), 'drain': (170, 90, 255), 'vent': (255, 140, 30), 'lava drain': (200, 40, 60)}
CONTROL = 0x0004                                 # Tk event.state bit for the Control key
LAVA_TEMPERATURE = 255.0                         # internal units, as the level files' lava vents (new vents)
# Lava brush temperatures seen in the game (simulator units; the panel shows x 8), measured live 2026-12-01
# (findings/water-lava-sim.md "Player lava"): Breath of lava places 37.5, a handful dropped by hand is
# always 15.0 whatever its heat when picked up, a lava vent's fresh lava is 255.
LAVA_BRUSH_TEMPERATURES = (('breath', 'Breath of lava (300)', 37.5), ('dropped', 'Dropped by hand (120)', 15.0),
                           ('vent', 'Lava vent, fresh (2040)', 255.0))
LAVA_BRUSH_DEFAULT = 37.5                        # the brush stands in for the lava power
BRUSH_MIN, BRUSH_MAX = 1, 40
# Model mode, chosen on the Model tab. Water, lava and sand are one step in the game, so they share one choice.
FLUID_STEP = 'model'          # the step: 'off' (no flow), 'game' (the game's own DLL step via the simstep
                              # helper), 'model' (dustsim, our re-implementation, compiled for the CPU), 'gpu' (the
                              # same rules as CUDA kernels, tools/dustsim_gpu.py; not bit-exact, needs numba-cuda)
SOURCE_STEP = 'model'         # the modifier pass (springs, vents, drains, village repels): 'off' | 'game' (the
                              # game's modifier code in the same helper) | 'model' (dustsim's copies)
WAVE_STEP = 'model'           # waves and tide at the map edge from the level script: 'off' | 'model'
TERRAFORM_STEP = 'game'       # the level script's TerraForming brushes: 'off' | 'game' (the game's brush job in
                              # the helper, exact) | 'model' (terraform.apply_brush, approximate sampling)
VEGETATION_STEP = 'model'     # 'off' | 'game' (the game's own vegetation / fire step via the helper) | 'model'
                              # (ganja_step / ganja_step_nb, our re-implementation, exact against the DLL) | 'gpu'
                              # (the same as CUDA kernels, tools/ganja_gpu.py, bit-identical to 'model')
RESIDENT_GPU = os.environ.get('DUSTVIEW_RESIDENT', '1') != '0'   # with GPU water + GPU (or no) plants: keep the grid
                              # on the GPU between ticks (tools/resident_gpu.py); DUSTVIEW_RESIDENT=0 = phase 1
                              # (each GPU step copies the grid up and back every tick)
RESIDENT_PUBLISH = 1 / 40     # seconds between fresh copies of the GPU grid for the window
CREATURE_STEP = 'model'       # worms (destroyers) and planters: 'off' | 'model' (tools/creatures.py: the script's
                              # SpawnAnimal once the plant count is reached, animals from saves / the live game,
                              # walking, digging / planting, breeding under the cap of 10, death; walk approximate;
                              # plus each built village's wanderers, who paint type 5: creatures.Wanderers)
VILLAGE_STEP = 'model'        # huts and village destruction: 'off' | 'model' (tools/villages.py, read from dustai
                              # 2026-12-19: 7 huts per village, each lost to water > 2 / lava / a burning plant /
                              # a ground step > 10 at its cell; the village goes when fewer than 3 stand, or while
                              # being built when its own cell is hit; its songs drop as knowledge stones)
STEP_LABELS = {'off': 'disabled', 'game': 'game', 'model': 'model', 'gpu': 'model on the GPU'}


def gpu_status():
    """'' if the GPU water step can run, else why not (numba-cuda missing, no CUDA GPU)."""
    try:
        import dustsim_gpu
    except Exception as e:
        return 'dustsim_gpu failed to load: %s' % e
    return '' if dustsim_gpu.available() else dustsim_gpu.why()


def fluid_step_fn(fluid):
    """step_fn for dustsim.tick for the Model tab's water step choice: dustsim_gpu.step for 'gpu', else None
    (dustsim.step, the CPU model). No fallback: the panel only offers GPU when gpu_status() is ''."""
    if fluid != 'gpu':
        return None
    import dustsim_gpu
    return dustsim_gpu.step


def remove_water(G):
    """Fun tab: empty every water cell (lava = negative W, left alone), with its mud and stored outflows."""
    w = G['W'] > 0
    G['W'][w] = 0
    G['sed'][w] = 0
    G['F'][:, w] = 0


def remove_lava(G):
    """Fun tab: empty every lava cell (negative W; sed holds its temperature)."""
    w = G['W'] < 0
    G['W'][w] = 0
    G['sed'][w] = 0
    G['F'][:, w] = 0


def remove_sand(G):
    """Fun tab: take away all soft ground inside the simulated area (the fixed outer band keeps its own),
    leaving the rock under it; water depths are kept, so the water surface drops with the ground."""
    S = dustsim.SKIP
    T, so = G['T'][S:-S, S:-S], G['soft'][S:-S, S:-S]
    T -= so
    so[:] = 0


def swap_water_lava(G):
    """Fun tab: water becomes lava of the same depth at a fresh vent's heat, lava becomes clean water (inside
    the simulated area; the sea at the edge stays water). The stored outflows (momentum) are kept; the next
    step caps them by the new fluid's own limits (lava's flux mask and yield threshold)."""
    S = dustsim.SKIP
    W, sed, F = G['W'][S:-S, S:-S], G['sed'][S:-S, S:-S], G['F'][:, S:-S, S:-S]
    water, lava = W > 1e-3, W < 0
    W[water | lava] = -W[water | lava]
    film = (W > 0) & (W <= 1e-3)                  # thin films: just gone
    W[film] = 0
    sed[film] = 0
    F[:, film] = 0
    sed[water] = LAVA_TEMPERATURE
    sed[lava] = 0


def pour_other_map(G, W2, sed2):
    """Fun tab: another map's water and lava (depths, mud / lava heat) put onto this map's ground, inside the
    simulated area; stored outflows cleared. Where this map's ground is higher than the other's, its water now
    stands that much higher and floods. Recreates on purpose the map-switch bug of 2026-12-13 (two model
    threads sharing the GPU buffers, docs/dustview-performance.md "GPU steps and switching maps")."""
    S = dustsim.SKIP
    i = (slice(S, -S), slice(S, -S))
    G['W'][i] = np.asarray(W2, np.float32)[i]
    G['sed'][i] = np.asarray(sed2, np.float32)[i]
    G['F'][(slice(None),) + i] = 0


COVER_TYPES = range(1, 9)       # ground-cover plants (1-4 spread, 5-8 their later forms); 9 / 10 trees, 11-14 village


def grow_plants(ex, G, block):
    """Fun tab: cover the map. Every bare (type 0, not burning) cell inside 33..478 with enough sand
    (sand x 128 > SoftGroundQuantityMin 10) and no lava gets the most common cover plant on the map that can
    live in its water depth (LifeWaterMin <= round(depth x 128) < LifeWaterMax, the step's viability rule;
    types 1-4 when the map has none), fully grown and flowering: vegetation time spread over the flowering
    window by the cell's random nibble, display bits as a grown plant (static, index 1, TimeAnim a 255; the
    step recomputes them). block = vegsim.ganja_block (per-type table, findings/vegetation-fire-layers.md)."""
    blk = np.frombuffer(bytes(block), np.uint8).astype(np.int64)
    tab = lambda off: blk[off:off + 16] | (blk[off + 0x10:off + 0x20] << 8)
    life_min, life_max = tab(0x100), tab(0x120)
    rand, evolve, adult, fl_start, fl_stop = tab(0x40), tab(0x60), tab(0x80), tab(0xC0), tab(0xE0)
    a, b = 33, 479
    c6, c7 = ex[6][a:b, a:b], ex[7][a:b, a:b]
    W, soft = G['W'][a:b, a:b], G['soft'][a:b, a:b]
    types = (c6 & 15).astype(np.int64)
    counts = np.bincount(types.ravel(), minlength=16)
    order = sorted((t for t in COVER_TYPES if counts[t]), key=lambda t: -counts[t]) or [1, 2, 3, 4]
    w = np.where(W > 0, np.round(W * 128), 0)
    free = (types == 0) & ((c6 & 0x40) == 0) & (W >= 0) & (np.round(soft * 128) > 10)
    new = np.zeros(types.shape, np.int64)
    for t in order:
        fits = free & (new == 0) & (w >= life_min[t]) & (w < life_max[t])
        new[fits] = t
    cells = new != 0
    t = new[cells]
    r = ((c6[cells] >> 8) & 15).astype(np.int64)
    re = rand[t] + r + evolve[t]                         # end of youth
    start = fl_start[t]
    span = np.maximum(np.minimum(fl_stop[t], adult[t]) - start - 1, 0)
    vt = re + start + (span * r) // 16                   # inside the flowering window, staggered per cell
    c6[cells] = (t | 0x30 | (r << 8) | (1 << 13) | (1 << 14) | (255 << 16)).astype(np.uint32)
    c7[cells] = np.minimum(vt, 0xFFFF).astype(np.uint32)
    return int(cells.sum())


def remove_plants(ex, G=None):
    """Fun tab: every cell bare ground (component 6: type 0, status 1 = 0x10, its random nibble kept;
    component 7 timers 0), as a cell is after a fire has passed; nothing grows back without a plant nearby."""
    ex[6] = (ex[6] & np.uint32(0x0F00)) | np.uint32(0x10)
    ex[7] = 0


def ignite_plants(ex, block, G=None):
    """Fun tab: set every plant inside cells 33..478 burning, the way a fire tree's burst lights its neighbours
    (dustsim.tree_fire_burst): fire bit + fire time = FireIgnition[type] + 17. block = vegsim.ganja_block."""
    c6, c7 = ex[6][33:479, 33:479], ex[7][33:479, 33:479]
    t = (c6 & 15).astype(np.int64)
    lit = (t != 0) & ((c6 & 0x40) == 0)
    blk = np.frombuffer(bytes(block), np.uint8).astype(np.int64)
    v = np.minimum(blk[t] | (blk[0x10 + t] << 8), 0xFFFF - dustsim.TREE_FIRE_BASE) + dustsim.TREE_FIRE_BASE
    c6[lit] |= np.uint32(0x40)
    c7[lit] = (c7[lit] & np.uint32(0xFFFF)) | (v[lit].astype(np.uint32) << np.uint32(16))


def fill_outer_band(G, level):
    """Fun tab: set the water of the fixed outer band (rows / cols 0-31 and 480-511, never stepped) to the
    sea level `level`, so a custom sea level also shows there. Lava cells there are left alone."""
    band = np.ones(G['W'].shape, bool)
    band[dustsim.SKIP:-dustsim.SKIP, dustsim.SKIP:-dustsim.SKIP] = False
    band &= G['W'] >= 0
    G['W'][band] = np.maximum(np.float32(level) - G['T'][band], 0)
    G['sed'][band] = 0
    G['F'][:, band] = 0


def brush_edit(tool, col, row, radius, amount, P, temperature=LAVA_TEMPERATURE):
    """An edit for ModelSource.edit: the game's own modifiers on a disc (dustsim.fluid_modifier =
    Add/RemoveWater and Add/RemoveLava, dustsim.ground_modifier = SoftGround / HardGround), amount per cell
    (negative removes). Cells in the fixed border band (dustsim.SKIP) are left alone."""
    ys, xs = dustsim.disc(col, row, radius)
    lo, hi = dustsim.RING[0] + 1, dustsim.RING[1] - 1
    keep = (ys >= lo) & (ys <= hi) & (xs >= lo) & (xs <= hi)
    ys, xs = ys[keep], xs[keep]

    def fn(G):
        if not len(ys):
            return
        if tool == 'water':
            dustsim.fluid_modifier(G, ys, xs, amount, 0.0, 0.0, P)
        elif tool == 'lava':
            dustsim.fluid_modifier(G, ys, xs, amount, 0.0, temperature, P)
        elif tool in ('sand', 'rock'):
            dustsim.ground_modifier(G, ys, xs, amount, soft=(tool == 'sand'))
    return fn


SMOOTH_HALF_LIFE = 2.0     # s x strength: the smoothing brush moves a cell halfway to its local average in
                           # SMOOTH_HALF_LIFE / strength seconds (0.2 s at the default strength 10; chosen)
SMOOTH_REACH = 2           # cells: the local average is over a (2 x 2 + 1)^2 = 5 x 5 square (chosen)


def _box_mean(a, k, weight=None):
    """Mean of a over a (2k+1)^2 square around each cell (edges clamped); with weight, the weighted mean
    (cells of weight 0 left out; 0 where no cell counts)."""
    w = np.ones_like(a) if weight is None else weight
    ap, wp = np.pad(a * w, k, mode='edge'), np.pad(w, k, mode='edge')
    s, n = np.zeros_like(a), np.zeros_like(a)
    h, wd = a.shape
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            s += ap[dy:dy + h, dx:dx + wd]
            n += wp[dy:dy + h, dx:dx + wd]
    return np.where(n > 0, s / np.maximum(n, 1e-9), 0)


def smooth_edit(tool, col, row, radius, dt, strength=10.0, game_rule=True):
    """An edit for ModelSource.edit: the smoothing brush (middle button).
    game_rule (rock / sand, default since 2026-12-12): the game's own editor smoothing (dustsim.smooth_rock /
    smooth_sand, exact copies of dustai 0x100D79A0 / 0x100D7D50: 5-cell plus, the game's disc, written in place;
    findings/ground-writers.md), once per call with weight 1 - 0.5^(dt x strength / SMOOTH_HALF_LIFE) (the game's
    own per-frame weight is an editor setting, not read). Otherwise, and for water / lava: every cell in the disc moves
    towards the mean of the 5 x 5 square around it, height += (mean - height) x weight (the game's own
    terrain smoothing formula as SkoFix describes it, dustai 0x1004E0E0; its radius and weight are not known,
    so SMOOTH_REACH / SMOOTH_HALF_LIFE are chosen), weight = 1 - 0.5^(dt x strength / SMOOTH_HALF_LIFE).
      rock:  the rock surface (ground - sand), sand thickness kept;
      sand:  the ground surface, by adding / removing sand only (rock is never cut);
      water / lava: the fluid surface (ground + depth) of the cells holding that fluid, averaged over those
             cells only, so dry cells stay dry and water and lava do not mix. Sediment is capped at the new
             depth; lava keeps its temperature, emptied cells become dry.
    Cells in the fixed border band are left alone."""
    lo, hi = dustsim.RING[0] + 1, dustsim.RING[1] - 1
    k, r = SMOOTH_REACH, int(radius)
    y0, y1 = max(lo, row - r - k), min(hi, row + r + k) + 1
    x0, x1 = max(lo, col - r - k), min(hi, col + r + k) + 1
    if y0 >= y1 or x0 >= x1:
        return lambda G: None
    w = 1.0 - 0.5 ** (max(dt, 0.0) * max(strength, 0.0) / SMOOTH_HALF_LIFE)
    if game_rule and tool in ('rock', 'sand'):
        rule = dustsim.smooth_rock if tool == 'rock' else dustsim.smooth_sand
        return lambda G: rule(G['T'], G['soft'], col, row, r, w)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    inside = (yy - row) ** 2 + (xx - col) ** 2 <= radius * radius
    f32 = np.float32

    def fn(G):
        win = (slice(y0, y1), slice(x0, x1))
        T, So, W, Sd = (G[n][win].astype(np.float64) for n in ('T', 'soft', 'W', 'sed'))
        if tool == 'rock':
            hard = T - So
            new = np.maximum(hard + (_box_mean(hard, k) - hard) * w, 0)
            G['T'][win] = np.where(inside, new + So, T).astype(f32)
        elif tool == 'sand':
            d = np.maximum((_box_mean(T, k) - T) * w, -So)
            d = np.where(inside, d, 0)
            G['soft'][win] = (So + d).astype(f32)
            G['T'][win] = (T + d).astype(f32)
        elif tool in ('water', 'lava'):
            sign = 1.0 if tool == 'water' else -1.0
            depth = np.maximum(W * sign, 0)
            has = (depth > 0).astype(np.float64)
            level = T + depth
            new = np.maximum(depth + (_box_mean(level, k, has) - level) * w, 0)
            new = np.where(inside & (has > 0), new, depth)
            change = inside & (has > 0)
            G['W'][win] = np.where(change, new * sign, W).astype(f32)
            if tool == 'water':
                G['sed'][win] = np.where(change, np.minimum(Sd, new), Sd).astype(f32)
            else:
                G['sed'][win] = np.where(change & (new <= 0), 0, Sd).astype(f32)   # emptied: dry, no heat
    return fn


# ---------------------------------------------------------------- rendering
LIGHT = np.array([-0.6, -0.6, 0.55]) / np.linalg.norm([-0.6, -0.6, 0.55])
SUN_DEFAULT = (225.0, 32.64)    # LIGHT as (direction, height) in degrees: direction 0 = towards +col, 90 = towards +row


_LEVEL_SUN = {}


def level_sun(level):
    """The story level's sun as (direction, height) degrees, or None (Story 7 and the challenge maps have no
    world archive of their own): LGT_SunLight.obj in the level's Wor_<id>.lin.bf (the one holding NN.wor) stores
    the direction the light travels as 3 floats at byte 174 (again at 238); the sun is the opposite way. Equals
    the shaders' f4_sunDir as logged in play (Story 4, Story 10, the menu's DECOR_MENU.wor)."""
    if level not in _LEVEL_SUN:
        out = None
        try:
            import glob, struct, bf, flowtex
            for wor in glob.glob(os.path.join(os.path.dirname(flowtex.TEX_BF), 'Wor_*.lin.bf')):
                ix = bf.read_index(wor)
                if level and '%02d.wor' % level in [e['name'] for e in ix]:
                    d = bf.read_entry(wor, 'LGT_SunLight.obj')
                    if d is not None and len(d) >= 186:
                        x, y, z = (-c for c in struct.unpack_from('<3f', d, 174))
                        out = (float(np.degrees(np.arctan2(y, x)) % 360), float(np.degrees(np.arcsin(max(-1.0, min(1.0, z))))))
                    break
        except Exception:
            out = None
        _LEVEL_SUN[level] = out
    return _LEVEL_SUN[level]


def set_sun(direction, height):
    """Point the shading light (LIGHT, used by every natural / shaded view) at (direction, height) degrees."""
    global LIGHT
    a, e = np.radians(direction), np.radians(height)
    LIGHT = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
VIEWS = ('natural', 'height', 'water depth', 'lava temperature', 'sediment', 'flow speed', 'unexplained changes',
         'model vs game', 'engine texture')         # model vs game: needs the compare source (C)                      # engine texture: one of engine_textures.ENTRIES (App.texture)
FLOW_TEXTURES = ('wp_velocity', 'wp_foam', 'uv_drag')   # engine textures that need the running flow layer


def ramp_colours(x, stops):
    """Piecewise-linear colour map: stops = [(value, (r, g, b)), ...] in increasing value."""
    xs = np.array([s[0] for s in stops], np.float32)
    cs = np.array([s[1] for s in stops], np.float32)
    out = np.empty(x.shape + (3,), np.float32)
    for k in range(3):
        out[..., k] = np.interp(x, xs, cs[:, k])
    return out


def shade(height):
    gy, gx = np.gradient(height)
    L = LIGHT
    return np.clip((-gx * L[0] - gy * L[1] + L[2]) / np.sqrt(gx * gx + gy * gy + 1.0), 0, 1) * 0.75 + 0.25


LAVA_STOPS = [(0, (40, 25, 20)), (12.5, (90, 20, 10)), (40, (170, 30, 10)), (90, (225, 70, 10)), (150, (250, 120, 20)), (255, (255, 180, 50))]
# DustView's own lava colours by temperature (the game's lava shader is not decoded); 255 = a vent's fresh lava


_LAVA_XS = np.array([s[0] for s in LAVA_STOPS], np.float32)
_LAVA_CS = np.array([s[1] for s in LAVA_STOPS], np.float32)


def add_plants(fr, rgb):
    """Untextured natural view: plants (grid component 6) blended in, fading under water and lava
    (the textured view puts them under its water layer instead, flowtex.shade_textured)."""
    import flowtex, ganja
    if not flowtex.SHOW_VEGETATION or fr.grid is None or not fr.grid[6].any():
        return rgb
    pc, cov = ganja.colours(fr.grid[6])
    cov = cov * np.exp(-fr.water / 0.5) * (fr.lava <= 0)
    pc = pc * (shade(fr.ground) * 1.2)[..., None]
    out = rgb.astype(np.float32)
    out += (pc - out) * cov[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def render(fr, view):
    if view == 'natural' and viewfast is not None:
        out = np.empty((N, N, 3), np.uint8)
        viewfast.render_natural(fr.ground, fr.soft, fr.water, fr.lava, fr.sediment, fr.temperature,
                                LIGHT, _LAVA_XS, _LAVA_CS, out)
        return add_plants(fr, out)
    if view == 'natural':
        rock = np.array([118, 108, 98], np.float32); sand = np.array([214, 188, 138], np.float32)
        s = np.clip(fr.soft / 1.5, 0, 1)[..., None]
        col = (rock + (sand - rock) * s) * shade(fr.ground + fr.water + fr.lava)[..., None]
        d = fr.water
        t = np.exp(-d / 10.0)[..., None]
        wc = np.array([18, 52, 105], np.float32) * (1 - t) + np.array([70, 150, 185], np.float32) * t
        mud = np.clip(fr.sediment / (0.02 * d + 1e-6), 0, 1)[..., None] * 0.6
        wc += (np.array([150, 118, 80], np.float32) - wc) * mud
        a = (1 - np.exp(-d / 2.0))[..., None]
        col += (wc - col) * a
        lc = ramp_colours(fr.temperature, LAVA_STOPS)
        a = (1 - np.exp(-fr.lava / 0.5))[..., None]
        col += (lc - col) * a
        return add_plants(fr, np.clip(col, 0, 255).astype(np.uint8))
    elif view == 'height':
        h = fr.ground
        lo, hi = np.percentile(h, 1), np.percentile(h, 99.5)
        col = ramp_colours((h - lo) / (hi - lo + 1e-6), [(0, (20, 40, 90)), (0.3, (60, 130, 80)), (0.6, (190, 170, 110)), (1, (250, 250, 250))])
        col *= shade(h)[..., None]
    elif view == 'water depth':
        col = ramp_colours(np.log1p(fr.water), [(0, (25, 25, 25)), (0.05, (40, 60, 90)), (1, (40, 120, 200)), (3, (120, 220, 255)), (5, (255, 255, 255))])
    elif view == 'lava temperature':
        col = np.where((fr.lava > 0)[..., None], ramp_colours(fr.temperature, LAVA_STOPS), 30.0)
        col = np.broadcast_to(col, fr.lava.shape + (3,)).astype(np.float32) * shade(fr.ground)[..., None]
    elif view == 'sediment':
        conc = fr.sediment / np.maximum(fr.water, 1e-6)
        col = ramp_colours(np.where(fr.water > 0.01, conc, -1), [(-1, (25, 25, 25)), (0, (30, 60, 110)), (0.2, (120, 110, 80)), (0.5, (200, 150, 70)), (1, (255, 230, 150))])
    else:  # flow speed
        h = np.maximum(fr.water + fr.lava, 1e-3)
        v = fr.flux.sum(0) / np.sqrt(h)
        col = ramp_colours(np.where(h > 0.01, v, 0), [(0, (20, 20, 30)), (0.2, (40, 70, 140)), (0.6, (60, 200, 200)), (1.5, (250, 250, 120)), (4, (255, 255, 255))])
    return np.clip(col, 0, 255).astype(np.uint8)


UNEXPLAINED = (('f_up', (0, 220, 255)), ('f_down', (255, 140, 0)), ('t_up', (255, 240, 0)), ('t_down', (255, 0, 255)))


def render_unexplained(fr, acc):
    col = render(fr, 'natural').astype(np.float32).mean(-1, keepdims=True).repeat(3, -1) * 0.4
    if acc:
        for name, colour in UNEXPLAINED:
            a = np.clip(np.log10(np.maximum(acc[name], 1e-3) / 1e-3) / 2.5, 0, 1)[..., None]   # 0.001 .. ~0.3
            col += (np.array(colour, np.float32) - col) * a
    return np.clip(col, 0, 255).astype(np.uint8)


_TEXT_MASKS = {}


def draw_text(img, xy, text, colour):
    """ImageDraw.text(xy, text, fill=colour) with the rendered text cached per string (rendering the
    font is the slow part when many labels are drawn every frame)."""
    m = _TEXT_MASKS.get(text)
    if m is None:
        if len(_TEXT_MASKS) > 5000:
            _TEXT_MASKS.clear()
        probe = ImageDraw.Draw(Image.new('L', (1, 1)))
        l, t, r, b = probe.textbbox((0, 0), text)
        m = Image.new('L', (max(1, int(np.ceil(r))), max(1, int(np.ceil(b)))))
        ImageDraw.Draw(m).text((0, 0), text, fill=255)
        _TEXT_MASKS[text] = m
    x, y = int(np.floor(xy[0] + 0.5)), int(np.floor(xy[1] + 0.5))   # as Pillow places it (at exact
    img.paste(colour, (x, y, x + m.width, y + m.height), m)        # .5 positions it can be 1 px off)


# ---------------------------------------------------------------- the sphere tool's ball
# The game's sphere models and their textures (BinPC archives, found 2026-12-19): water SphereWater.vii /
# Base_Sphere_WaterBloB00.mta -> 08Water_NMASeq_D (a normal map: the colour comes from the shader, not read, so
# DustView's water blue lit through it), lava Base_Sphere_Lava00_Blob.mta -> 09LavaDXT5_D (red swirl, drawn as a
# glow), sand SphereSoftground.vii -> SoftGround.mat (softGround_NM + SmokeMapB_D; DustView uses the ground's
# own SoftGround_2_D coloured through RampeGround_D, as the terrain shader). Shading, size rule (cube root of the fill) and spin are DustView's.
SPHERE_TEXTURES = {sphere.WATER: '08Water_NMASeq_D', sphere.LAVA: '09LavaDXT5_D', sphere.SAND: 'SoftGround_2_D'}
SPHERE_SPIN = 0.05          # turns per second while idle (chosen); m_sphereAbsorbUSpeed 0.4 / ExpelUSpeed 0.55 while used
_SPHERE_TEX = {}


def _sphere_textures():
    """Load the three textures in the background on first use (the archive index takes a moment)."""
    if _SPHERE_TEX:
        return _SPHERE_TEX if 'ready' in _SPHERE_TEX else None
    _SPHERE_TEX['loading'] = True

    def load():
        try:
            import scenery, flowtex
            for mat, name in SPHERE_TEXTURES.items():
                if mat == sphere.SAND:                       # ground textures are coloured through RampeGround_D by
                    soft, _, ramp, _ = flowtex.load_ground_textures()   # their alpha (as the terrain shader)
                    a = soft[2]                              # the 256 px mip
                    idx = np.clip((a[..., 3] * 255).astype(int), 0, 255)
                    _SPHERE_TEX[mat] = np.ascontiguousarray(ramp[idx] / 255).astype(np.float32)
                    continue
                _SPHERE_TEX[mat] = scenery.texture(name)
        except Exception as e:
            print('sphere textures not loaded:', e, flush=True)
        _SPHERE_TEX['ready'] = True
    threading.Thread(target=load, daemon=True).start()
    return None


def sphere_ball(material, radius, phase):
    """An RGBA picture of the sphere: a lit ball of `radius` px textured with the material's game texture,
    rotated by `phase` turns. Empty sphere (material None): a faint glass ball."""
    n = max(2, int(np.ceil(radius)))
    yy, xx = np.mgrid[-n:n + 1, -n:n + 1].astype(np.float32) + 0.0
    x, y = xx / radius, yy / radius
    d2 = x * x + y * y
    alpha = np.clip((1.0 - np.sqrt(d2)) * radius + 0.5, 0, 1)            # anti-aliased edge
    z = np.sqrt(np.clip(1 - d2, 0, 1))
    L = np.array([-0.45, -0.55, 0.70], np.float32); L /= np.linalg.norm(L)
    tex = (_sphere_textures() or {}).get(material)
    if tex is not None:
        u = (np.arctan2(x, np.maximum(z, 1e-3)) / (2 * np.pi) + 0.5 + phase) % 1.0
        v = np.arccos(np.clip(y, -1, 1)) / np.pi
        h, w = tex.shape[:2]
        t = tex[np.minimum((v * h).astype(int), h - 1), np.minimum((u * w).astype(int), w - 1)]
    else:
        t = None
    nx, ny, nz = x, y, z
    if material == sphere.WATER and t is not None:                        # normal map: tilt the normal
        nx, ny = nx + (t[..., 0] * 2 - 1) * 0.6, ny + (t[..., 1] * 2 - 1) * 0.6
        ln = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        nx, ny, nz = nx / ln, ny / ln, nz / ln
    lam = np.clip(nx * L[0] + ny * L[1] + nz * L[2], 0, 1)
    spec = np.clip(2 * lam * nz - L[2], 0, 1) ** 24                       # highlight towards the viewer
    if material == sphere.WATER:
        base = np.array([0.20, 0.50, 0.85], np.float32)
        rgb = base * (0.35 + 0.75 * lam)[..., None] + 0.9 * spec[..., None]
        rim = (1 - z) ** 2
        rgb = rgb + rim[..., None] * np.array([0.3, 0.5, 0.6], np.float32)
    elif material == sphere.LAVA:
        glow = t * 2.2 if t is not None else np.array([0.8, 0.2, 0.05], np.float32) * np.ones_like(x)[..., None]
        rgb = glow + np.array([0.25, 0.04, 0.0], np.float32) * (0.4 + 0.6 * lam)[..., None] + 0.4 * spec[..., None]
    elif material == sphere.SAND:
        col = t if t is not None else np.array([0.82, 0.70, 0.45], np.float32) * np.ones_like(x)[..., None]
        rgb = col * (0.30 + 0.85 * lam)[..., None] + 0.15 * spec[..., None]
    else:                                                                  # empty: faint glass
        rgb = np.ones(x.shape + (3,), np.float32) * (0.6 + 0.4 * lam)[..., None] + spec[..., None]
        alpha = alpha * (0.25 + 0.5 * (1 - z) ** 2 + 0.6 * spec)
    out = np.dstack([np.clip(rgb, 0, 1) * 255, np.clip(alpha, 0, 1) * 255]).astype(np.uint8)
    return Image.fromarray(out, 'RGBA')


# ---------------------------------------------------------------- window
def _cores():
    """Logical cores numba may use (NUMBA_NUM_THREADS, by default the CPU's logical core count)."""
    try:
        import numba
        return numba.config.NUMBA_NUM_THREADS
    except Exception:
        return os.cpu_count() or 4


def thread_counts(fast):
    """numba workers for the drawing and reading threads, from the CPU's logical core count (n). The model
    thread keeps all n. At 1x the model keeps up with a quarter of the CPU, so the drawing gets 3/4 of the
    cores; at 2x / 4x / flat out (fast) the drawing gets n/4, leaving the rest to the model (Map 1 on 16
    cores, 4x: drawing on 12 -> model ~30 ticks/s, 25 frames/s; on 4 -> ~42 ticks/s, ~18 frames/s;
    docs/dustview-performance.md). DUSTVIEW_DRAW_THREADS / DUSTVIEW_READ_THREADS override."""
    n = _cores()
    draw = max(2, n // 4) if fast else max(2, n * 3 // 4)
    read = max(1, n // 4)
    return (int(os.environ.get('DUSTVIEW_DRAW_THREADS', draw)), int(os.environ.get('DUSTVIEW_READ_THREADS', read)))


def _numba_threads(count):
    """Cap numba's worker threads for the calling thread (numba.set_num_threads is per thread). With the OpenMP
    layer every thread that calls a parallel kernel gets its own team, so the model, drawing and reading threads
    together ran ~48 workers on 16 cores; docs/dustview-performance.md."""
    try:
        import numba
        numba.set_num_threads(max(1, min(int(count), numba.config.NUMBA_NUM_THREADS)))
    except Exception:
        pass


class FrameProfiler:
    """--profile LOG: time per stage of each frame of App.tick (main thread), how late a 5 ms probe timer on
    the main thread fires (= how long a click / key waits at most), and the real delay of mouse events
    (OS message time vs now). Writes a summary line per stage every few seconds. --profile-pan pans and zooms
    the view a little every frame, as a drag would, so the zoomed path is timed too."""

    def __init__(self, root, path, every=5.0, pan=False):
        self.root, self.f, self.every, self.pan = root, open(path, 'w', encoding='utf-8'), every, pan
        self.stages, self.ticks, self.late, self.input_lag = {}, [], [], []
        self.t0 = self.last_report = time.perf_counter()
        self.t, self.renders = {}, []
        self.probe_due = None
        self.f.write('DustView frame profile (ms; mean / 95th percentile / max over each window)\n')
        self.f.flush()
        self._probe()

    def _probe(self):
        now = time.perf_counter()
        if self.probe_due is not None:
            self.late.append((now - self.probe_due) * 1000)
        self.probe_due = now + 0.005
        self.root.after(5, self._probe)

    def event(self, e):
        try:
            import ctypes
            lag = (ctypes.windll.kernel32.GetTickCount() - e.time) & 0xFFFFFFFF
            if lag < 5000:
                self.input_lag.append(float(lag))
        except Exception:
            pass

    # stage clocks per thread: the Tk thread (App.tick) and the drawing thread (App._render_loop)
    def start(self):
        now = time.perf_counter()
        self.t[threading.get_ident()] = (now, now)

    def mark(self, stage):
        k = threading.get_ident()
        if k not in self.t:
            return
        now = time.perf_counter()
        self.stages.setdefault(stage, []).append((now - self.t[k][1]) * 1000)
        self.t[k] = (self.t[k][0], now)

    def end_render(self):
        t0 = self.t.pop(threading.get_ident(), (None,))[0]
        if t0 is not None:
            self.renders.append((time.perf_counter() - t0) * 1000)

    def end(self, app):
        now = time.perf_counter()
        t0 = self.t.pop(threading.get_ident(), (None,))[0]
        if t0 is not None:
            self.ticks.append((now - t0) * 1000)
        if self.pan and app.frame is not None:              # a steady drag: pan in a circle, zoomed 3x
            import math
            if app.zoom != 3.0:
                app.set_zoom(3.0)
            a = now - self.t0
            v = N / app.zoom
            app.view_x0, app.view_y0 = (N - v) / 2 * (1 + 0.8 * math.cos(a)), (N - v) / 2 * (1 + 0.8 * math.sin(a))
            app._clamp_view()
            app.dirty = True
        if now - self.last_report >= self.every:
            self.report(app, now - self.last_report)
            self.last_report = now

    @staticmethod
    def _stat(xs):
        if not xs:
            return '      -'
        a = np.sort(np.array(xs))
        return '%6.1f /%6.1f /%6.1f' % (a.mean(), a[int(0.95 * (len(a) - 1))], a[-1])

    def report(self, app, span):
        tps = getattr(app.src, 'ticks_per_second', None)
        try:
            tps = tps() if callable(tps) else tps
        except Exception:
            tps = None
        w = self.f.write
        w('\n--- t=%.0f s | %.1f frames/s on screen | model %s ticks/s | view %s, zoom %g, scale %d\n' % (
            time.perf_counter() - self.t0, len(app.fps) / max(app.fps[-1] - app.fps[0], 1e-6) if len(app.fps) > 1 else 0,
            '%.1f' % tps if tps is not None else '?', app.view, app.zoom, app.scale))
        n = max(len(self.ticks), 1)
        for k, xs in sorted(self.stages.items(), key=lambda kv: kv[0].startswith('draw:')):   # Tk thread first
            w('  %-20s %s  (%d times)\n' % (k, self._stat(xs), len(xs)))
        w('  %-20s %s  (%d ticks)\n' % ('whole tick (Tk)', self._stat(self.ticks), n))
        w('  %-20s %s  (%d frames, drawing thread)\n' % ('whole drawing', self._stat(self.renders), len(self.renders)))
        w('  %-20s %.0f %%\n' % ('Tk thread busy', 100 * sum(self.ticks) / 1000 / span))
        w('  %-20s %.0f %%\n' % ('drawing thread busy', 100 * sum(self.renders) / 1000 / span))
        w('  %-20s %s\n' % ('probe timer late', self._stat(self.late)))
        w('  %-20s %s\n' % ('mouse event delay', self._stat(self.input_lag)))
        self.f.flush()
        self.stages, self.ticks, self.late, self.input_lag, self.renders = {}, [], [], [], []


class App:
    INFO_LINES = {1: 12, 2: 7}                   # info text height per zoom (lines wrap at the map's width)

    def __init__(self, root, source, scale, flip, rotate):
        self.root, self.src, self.scale = root, source, scale
        self.live = source if isinstance(source, LiveGame) else None
        self.flip, self.rotate = flip, rotate % 4
        self.view, self.overlay = 'natural', True
        self.flow_on, self.flow, self.flow_drawn = True, None, 0.0
        self.flow_time, self.flow_clock = 0.0, time.time()   # flow texture time: runs with the simulation
        self.texture, self.tex_read = 'wp_foam_nofade', None   # engine texture view: entry, cell readout
        self.tool, self.brush_radius, self.brush_strength = 'sphere', 6, 10.0    # editing (model mode); starts on the Sphere tool
        self.sphere = sphere.Sphere(ramp=False)          # the sphere tool's contents (kept between strokes); no mouse
        # ramp by default (user's choice: feels better; the ramp is inferred and makes sand pick-up stall more)
        self.sphere_release = time.time()
        self.lava_temperature = LAVA_BRUSH_DEFAULT       # brush (simulator units)
        self.vent_temperature = LAVA_TEMPERATURE         # new lava vents
        self.emitter_rate, self.emitter_radius, self.emitter_sediment = EMITTER_RATE, EMITTER_RADIUS, 0.0
        self.slice_a = self.slice_b = None               # Slice tab: end points (row, col), the point being dragged,
        self.slice_drag, self.slice_win = None, None     # the slice window (tools/dustslice.py)
        self.slice_hover, self.slice_whole, self.slice_time, self.slice_range = None, False, 0.0, None
        self.zoom, self.view_x0, self.view_y0 = 1.0, 0.0, 0.0   # zoom and the top-left display cell shown
        self.smooth = True                               # interpolate when zoomed (False: crisp cells)
        self.ground_tex = True                           # natural view: the game's sand / rock textures
        self.post_grade = True                           # textured natural view: the game's bloom + colour curves (flowtex.post_grade)
        self.show_plants = True                          # natural view: plants / fire (flowtex.SHOW_VEGETATION)
        self.show_water = self.show_lava = True          # natural view layers (View tab "Layers"; App.view_frame)
        self.show_sand = self.show_rock = True
        self._layer_cache = None                         # ((frame id, layers off), filtered frame)
        self.show_limit = False                          # the game's cursor limit (tools/offmap.py), outside dimmed; off by default: the sphere stops at it
        self.show_scenery = True                         # the level's island / cliff meshes (tools/scenery.py)
        self._scenery = None
        self._limit_masks, self._limit_px = {}, None     # (level, flip, rotate) -> display mask; screen-size cache
        self.drag = None                                 # (x, y, view_x0, view_y0, moved) while panning
        self.painting, self.paint_time = None, None      # +1 add / -1 remove while a mouse button is held
        self.show_events, self.events = True, []        # (time, row, col, cells, total)
        self.acc, self.acc_time, self.acc_tick = {}, time.time(), None   # view 7 accumulators
        self.frame = None                                # newest Frame; set by the drawing thread (App._render_loop)
        import collections
        self._frame_lock = threading.Lock()              # App.src + App.frame change together
        self._fresh = collections.deque()                # new frames for tick()'s bookkeeping (terrain events)
        self.dirty = True
        self.mouse = None
        self.fps = []
        self.loading, self.loaded = None, None           # background load: label, result
        self.message = None                              # (time, text): shown in the info line for a while
        root.title('DustView')
        root.configure(bg='#202020')
        self.photo = ImageTk.PhotoImage(Image.new('RGB', (N * scale, N * scale)))
        self.canvas = tk.Label(root, bg='black', image=self.photo, borderwidth=0)
        self.canvas.grid(row=0, column=0, sticky='nw')
        self.info = tk.Label(root, anchor='nw', justify='left', font=('Consolas', 9), bg='#202020', fg='#e0e0e0',
                             wraplength=N * scale, height=self.INFO_LINES.get(scale, 6))   # fixed: no window resizing
        self.info.grid(row=1, column=0, sticky='new')
        root.rowconfigure(1, weight=1)                   # spare height (panel taller than the map) goes below the info
        import dustview_panel
        self.panel = dustview_panel.ControlPanel(root, self, sys.modules[__name__])   # this module, also when run as a script
        self.panel.frame.grid(row=0, column=1, rowspan=2, sticky='ns')
        root.bind('<Key>', self.on_key)
        self.canvas.bind('<Motion>', self.on_move)
        self.canvas.bind('<Leave>', lambda e: self.set_mouse(None))
        self.canvas.bind('<Button-1>', self.on_press)
        self.canvas.bind('<B1-Motion>', self.on_b1_motion)
        self.canvas.bind('<ButtonRelease-1>', self.on_release)
        self.canvas.bind('<Button-3>', lambda e: self.start_paint(e, -1))
        self.canvas.bind('<B3-Motion>', self.on_move)
        self.canvas.bind('<ButtonRelease-3>', lambda e: self.stop_paint())
        self.canvas.bind('<Button-2>', self.on_middle)
        self.canvas.bind('<B2-Motion>', self.on_b1_motion)
        self.canvas.bind('<ButtonRelease-2>', self.on_middle_release)
        root.bind('<MouseWheel>', self.on_wheel)        # Windows sends the wheel to the focused widget
        self._make_index()
        self.prof = None                                 # FrameProfiler with --profile
        self._render_req, self._rendered = threading.Event(), None   # drawing thread: request, finished image
        threading.Thread(target=self._render_loop, daemon=True).start()
        self._reader_thread = os.environ.get('DUSTVIEW_READER', 'thread') == 'thread'   # 'tk': read in tick() (for comparison)
        if self._reader_thread:
            threading.Thread(target=self._read_loop, daemon=True).start()
        self.tick()

    # orientation: display = flipud?(rot90(grid, k)); index maps translate display pixels to cells
    def orient(self, a):
        a = np.rot90(a, self.rotate)
        return a[::-1] if self.flip else a

    ZOOMS = (1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0)

    def px_per_cell(self):
        return self.scale * self.zoom

    def to_px(self, y, x):
        """Canvas pixel (x, y) of the centre of display cell (y, x)."""
        k = self.px_per_cell()
        return (x + 0.5 - self.view_x0) * k, (y + 0.5 - self.view_y0) * k

    def cell_at(self, ex, ey):
        """Display cell (y, x) under canvas pixel (ex, ey)."""
        k = self.px_per_cell()
        return (int(min(N - 1, max(0, self.view_y0 + ey / k))), int(min(N - 1, max(0, self.view_x0 + ex / k))))

    def display_to_grid(self, yd, xd):
        """Continuous display coordinates -> grid (row, col) coordinates (flip / rotation are quarter
        turns and mirrors, so this is exact and maps rectangles to rectangles)."""
        r0, c0 = self.idx_r[0, 0], self.idx_c[0, 0]
        dy = (self.idx_r[1, 0] - r0, self.idx_c[1, 0] - c0)
        dx = (self.idx_r[0, 1] - r0, self.idx_c[0, 1] - c0)
        return (r0 + 0.5 + dy[0] * (yd - 0.5) + dx[0] * (xd - 0.5),
                c0 + 0.5 + dy[1] * (yd - 0.5) + dx[1] * (xd - 0.5))

    def _clamp_view(self):
        v = N / self.zoom
        self.view_x0 = min(max(self.view_x0, 0.0), N - v)
        self.view_y0 = min(max(self.view_y0, 0.0), N - v)

    def set_zoom(self, zoom, ex=None, ey=None):
        """Zoom about canvas pixel (ex, ey) (default: the centre); the cell there stays put."""
        size = N * self.scale
        ex = size / 2 if ex is None else ex
        ey = size / 2 if ey is None else ey
        k = self.px_per_cell()
        cx, cy = self.view_x0 + ex / k, self.view_y0 + ey / k
        self.zoom = float(min(max(zoom, self.ZOOMS[0]), self.ZOOMS[-1]))
        k = self.px_per_cell()
        self.view_x0, self.view_y0 = cx - ex / k, cy - ey / k
        self._clamp_view()
        self.dirty = True

    def centre_on(self, row, col, radius=0):
        """Centre the view on grid cell (row, col) (zooming in to at least 2x) and ring it for a few seconds."""
        if self.zoom < 2:
            self.zoom = 2.0
        y, x = self.cell_to_disp[int(row), int(col)]
        v = N / self.zoom
        self.view_x0, self.view_y0 = x + 0.5 - v / 2, y + 0.5 - v / 2
        self._clamp_view()
        self.highlight = (int(row), int(col), float(radius), time.time())
        self.dirty = True

    highlight = None                             # (row, col, radius, time): ring drawn by draw() for 6 s

    def zoom_step(self, d, ex=None, ey=None):
        i = min(range(len(self.ZOOMS)), key=lambda j: abs(self.ZOOMS[j] - self.zoom))
        self.set_zoom(self.ZOOMS[min(max(i + d, 0), len(self.ZOOMS) - 1)], ex, ey)

    def on_wheel(self, e):
        if self.root.winfo_containing(e.x_root, e.y_root) is not self.canvas:
            return                                   # wheel over the panel (lists): not a zoom
        if self.tool in EDIT_TOOLS and not e.state & CONTROL:     # edit tools: wheel = brush size
            self.set_brush(radius=self.brush_radius + (1 if e.delta > 0 else -1))
            return
        if self.tool in EMITTER_TOOLS and not e.state & CONTROL:  # source tools: wheel = source radius
            self.set_emitter(radius=self.emitter_radius + (0.5 if e.delta > 0 else -0.5))
            return
        ex, ey = e.x_root - self.canvas.winfo_rootx(), e.y_root - self.canvas.winfo_rooty()
        self.zoom_step(1 if e.delta > 0 else -1, ex, ey)

    def start_drag(self, e):
        self.drag = (e.x, e.y, self.view_x0, self.view_y0, False)

    def on_drag(self, e):
        if self.drag is None:
            return
        x, y, x0, y0, moved = self.drag
        if abs(e.x - x) + abs(e.y - y) > 3:
            moved = True
        k = self.px_per_cell()
        self.view_x0, self.view_y0 = x0 - (e.x - x) / k, y0 - (e.y - y) / k
        self._clamp_view()
        self.drag = (x, y, x0, y0, moved)
        self.dirty = True
        self.on_move(e)

    def end_drag(self):
        """Returns True if the mouse moved (a pan, not a click)."""
        moved = self.drag is not None and self.drag[4]
        self.drag = None
        return moved

    def _make_index(self):
        r, c = np.mgrid[0:N, 0:N]
        self.idx_r, self.idx_c = self.orient(r), self.orient(c)
        self.pos = {}
        disp = np.stack([self.idx_r, self.idx_c], -1)
        self.cell_to_disp = np.empty((N, N, 2), np.int32)
        ys, xs = np.mgrid[0:N, 0:N]
        self.cell_to_disp[disp[..., 0], disp[..., 1]] = np.stack([ys, xs], -1)

    def current_sources(self):
        """The source's current list (a paused game keeps returning no new frames, so the frame's own copy
        can predate the background source search)."""
        srcs = getattr(self.src, 'sources', None)
        return list(srcs) if srcs is not None else (list(self.frame.sources) if self.frame is not None else [])

    # ---- actions (keys and the control panel both call these)
    def say(self, text):
        self.message = (time.time(), text)

    @property
    def game_tex(self):
        """Natural view drawn with the game's own textures: flow texture + sand / rock textures (+ grass layer)."""
        return bool(self.flow_on and self.ground_tex)

    @game_tex.setter
    def game_tex(self, on):
        self.flow_on = self.ground_tex = bool(on)
        self.dirty = True

    def view_frame(self, fr):
        """The frame as drawn in the natural view with some layers switched off (View tab "Layers"); the frame
        itself when all are on. Water / lava off: not drawn (their flow is dropped too). Sand off: the rock
        underneath (ground - soft), water deeper than 0.5 keeps its surface so it is deeper there. Rock off: the rock part
        flattened to 0, so the ground is just the sand thickness and water / lava sit on that. Cached per
        simulation frame so the renderers' per-frame caches (grass layer, lava fade) still hold."""
        off = (not self.show_water, not self.show_lava, not self.show_sand, not self.show_rock)
        if fr is None or not any(off) or self.view != 'natural':
            return fr
        key = (id(fr), off)
        if self._layer_cache is not None and self._layer_cache[0] == key:
            return self._layer_cache[1]
        import copy
        nw, nl, ns, nr = off
        f32 = np.float32
        ground, soft, water, lava = fr.ground, fr.soft, fr.water, fr.lava
        sed, temp, flux = fr.sediment, fr.temperature, fr.flux
        if ns:                                  # real water only: thin films on dry sand would turn into deep pools
            water = np.where(water > 0.5, water + soft, water)
            ground, soft = ground - soft, np.zeros_like(soft)
        if nr:
            ground = soft.copy()
        if nw:
            flux = np.where(fr.water > 0, f32(0), flux)
            water, sed = np.zeros_like(water), np.zeros_like(sed)
        if nl:
            flux = np.where(fr.lava > 0, f32(0), flux)
            lava, temp = np.zeros_like(lava), np.zeros_like(temp)
        v = copy.copy(fr)
        c = lambda a: np.ascontiguousarray(a, f32)
        v.ground, v.soft, v.water, v.lava = c(ground), c(soft), c(water), c(lava)
        v.sediment, v.temperature, v.flux = c(sed), c(temp), c(flux)
        self._layer_cache = (key, v)
        return v

    def set_layer(self, attr, on):
        """Switch a natural-view layer (show_water / show_lava / show_plants / show_sand / show_rock)."""
        setattr(self, attr, bool(on))
        if attr == 'show_plants':
            import flowtex
            flowtex.SHOW_VEGETATION = bool(on)
        if self.flow is not None:              # the textured view fades lava in / out on the simulation clock,
            self.flow._lmask = None            # which stops while paused: show the change at once
        self.dirty = True

    def is_model(self):
        return isinstance(self.src, ModelSource)

    def set_view(self, view):
        self.view = view
        if view == 'unexplained changes':
            if hasattr(self.src, 'enable_explain'):
                self.src.enable_explain()
            else:
                self.say('the unexplained-changes view needs the live game (it compares the game with its own step)')
        self.dirty = True

    def set_texture(self, key):
        """Show one of the engine's map-sized textures (engine_textures.ENTRIES)."""
        self.texture = key
        self.set_view('engine texture')

    def set_tool(self, tool):
        self.tool = tool
        if tool not in ('inspect', 'slice') and not self.is_model():
            self.say('painting works on the Python model: press M (Continue in model) or load a map first')
        self.dirty = True

    def set_brush(self, radius=None, strength=None, temperature=None):
        if temperature is not None:
            self.lava_temperature = float(min(255.0, max(12.5, temperature)))   # simulator units (shown x 8)
        if radius is not None:
            self.brush_radius = int(min(BRUSH_MAX, max(BRUSH_MIN, radius)))
        if strength is not None:
            self.brush_strength = float(strength)
        self.dirty = True

    def set_emitter(self, rate=None, radius=None, sediment=None, temperature=None):
        if temperature is not None:
            self.vent_temperature = float(min(255.0, max(12.5, temperature)))   # simulator units (shown x 8)
        if rate is not None:
            self.emitter_rate = float(min(5.0, max(0.01, rate)))
        if radius is not None:
            self.emitter_radius = float(min(EMITTER_RADIUS_MAX, max(EMITTER_RADIUS_MIN, radius)))
        if sediment is not None:
            self.emitter_sediment = float(min(1.0, max(0.0, sediment)))
        self.dirty = True

    def _model_cell(self, e):
        """(row, col) under the mouse event in model mode, else None (with a hint)."""
        if not self.is_model():
            self.say('placing sources works on the Python model: press M (Continue in model) or load a map first')
            return None
        y, x = self.cell_at(e.x, e.y)
        return int(self.idx_r[y, x]), int(self.idx_c[y, x])

    def place_emitter(self, e):
        cell = self._model_cell(e)
        if cell is None:
            return
        sign, lava = EMITTER_TOOLS[self.tool]
        s = self.src.add_source(cell[1], cell[0], self.emitter_radius, sign * self.emitter_rate,
                                self.emitter_sediment if not lava else 0.0, self.vent_temperature if lava else 0.0)
        self.say('placed %s at col %d, row %d: %+.2f per cell per tick, radius %g' % (
            self.tool, s['col'], s['row'], s['rate'], s['radius']))

    @staticmethod
    def _source_name(s):
        kind = ('lava vent' if s['temperature'] else 'spring') if s['rate'] > 0 else ('lava drain' if s['temperature'] else 'drain')
        return '%s%s at col %d, row %d' % ('placed ' if s.get('placed') else "level's ", kind, s['col'], s['row'])

    def remove_emitter(self, e):
        cell = self._model_cell(e)
        s = cell and self.src.nearest_source(*cell)
        if s is None:
            if cell:
                self.say('no source near the cursor')
            return
        self.src.remove_source(s)
        self.say('removed %s' % self._source_name(s))

    def toggle_emitter(self, e):
        cell = self._model_cell(e)
        s = cell and self.src.nearest_source(*cell)
        if s is None:
            if cell:
                self.say('no source near the cursor')
            return
        on = self.src.toggle_source(s)
        self.say('%s switched %s' % (self._source_name(s), 'on' if on else 'off'))

    def place_totem(self, e):
        cell = self._model_cell(e)
        if cell is None:
            return
        t = self.src.add_totem(cell[1], cell[0])
        if t is None:
            self.say('this level already has 4 totems (right-click removes the nearest one)')
        else:
            self.say('placed totem with a village at col %d, row %d (StatueId %d)' % (t['col'], t['row'], t['statue_id']))
        self.dirty = True

    def remove_totem(self, e):
        cell = self._model_cell(e)
        if cell is None or not self.src.totems:
            return
        r, c = cell
        t = min(self.src.totems, key=lambda t: (t['row'] - r) ** 2 + (t['col'] - c) ** 2)
        if (t['row'] - r) ** 2 + (t['col'] - c) ** 2 > 64:
            self.say('no totem within 8 cells')
            return
        self.src.remove_totem(t)
        self.say('removed totem at col %d, row %d' % (t['col'], t['row']))
        self.dirty = True

    def clear_placed(self):
        if self.is_model():
            self.src.clear_placed()
            self.say('placed sources removed, level sources restored')

    # ---- Fun tab (model mode)
    def set_sea_level(self, level):
        """Custom border sea level (None = back to the level's own / its tide)."""
        if self.is_model():
            self.src.set_sea_level(level)
            self.say('sea level %s' % ('back to the level\'s own' if level is None else 'held at %.1f' % level))

    def fun(self, action, message):
        """Fun tab buttons: ModelSource.<action>() (model mode only)."""
        if self.is_model():
            getattr(self.src, action)()
            self.say(message)

    def pour_from_level(self, name):
        """Fun tab: another level's water and lava onto this map's ground (model mode)."""
        if self.is_model() and name:
            self.say('reading %s...' % name)
            self.src.pour_from_level(name, done=self.say)

    def remove_all_water(self):
        self.fun('remove_all_water', 'all water removed (the sea flows back in from the edge unless the sea level is below the ground there)')

    def start_paint(self, e, sign):
        if self.tool == 'slice':                 # right button: point B
            self.set_slice_point('b', self.cell_at(e.x, e.y))
            return
        if self.tool in EMITTER_TOOLS:           # right button: remove the nearest source
            self.remove_emitter(e)
            return
        if self.tool == 'totem':                 # right button: remove the nearest totem
            if self.is_model():
                self.remove_totem(e)
            return
        if self.tool == 'inspect':
            return
        if not self.is_model():
            self.say('painting works on the Python model: press M (Continue in model) or load a map first')
            return
        self.on_move(e)
        self.painting, self.paint_time = sign, None
        self._sphere_first = self.tool == 'sphere'
        self.paint()

    def stop_paint(self):
        if self.painting is not None and self.tool == 'sphere':
            self.sphere_release = time.time()
            self.sphere.last = None              # the panel's "not picking up" note ends with the stroke
        self.painting = None
        self.slice_drag = None

    def paint(self):
        """Apply the brush at the mouse for the time since the last call (strength = amount per cell per
        second; the first call of a stroke applies one 30 fps frame's worth)."""
        if not self.painting or self.mouse is None or not self.is_model():
            return
        now = time.time()
        dt = self.FRAME if self.paint_time is None else min(now - self.paint_time, 0.1)
        self.paint_time = now
        r, c = self.idx_r[self.mouse], self.idx_c[self.mouse]
        if self.tool == 'sphere':
            self.sphere_frame(int(c), int(r), 'absorb' if self.painting > 0 else 'drop', dt)
            return
        if self.painting == 'smooth':
            self.src.edit(smooth_edit(self.tool, int(c), int(r), self.brush_radius, dt, self.brush_strength,
                                      getattr(self, 'game_smooth', True)))
            return
        self.src.edit(brush_edit(self.tool, int(c), int(r), self.brush_radius,
                                 self.painting * self.brush_strength * dt, self.src.P, self.lava_temperature))

    # ---- the sphere tool (game rules, tools/sphere.py)
    def sphere_frame(self, col, row, button, dt):
        """Queue one sphere frame of dt seconds at (col, row) (paint() calls this once per UI frame); the model
        thread runs it on the grid and plant layers."""
        sp, P = self.sphere, self.src.P
        if self._sphere_first:                   # a new stroke: the button values fell 0.1 per frame since release
            sp._input(None, time.time() - self.sphere_release)
            self._sphere_first = False
        self.src.edit_grid_and_plants(lambda G, ex: sp.frame(G, col, row, button, dt, ex, P))
        self.dirty = True

    _sphere_first = False

    def sphere_drop_all(self, e):
        if not self.is_model():
            self.say('the sphere works on the Python model: press M (Continue in model) or load a map first')
            return
        self.on_move(e)
        if self.mouse is None:
            return
        r, c = int(self.idx_r[self.mouse]), int(self.idx_c[self.mouse])
        sp, P = self.sphere, self.src.P
        self.src.edit_grid_and_plants(lambda G, ex: sp.frame(G, c, r, 'drop all', 1.0, ex, P))
        self.dirty = True

    def empty_sphere(self):
        self.sphere.empty()
        self.dirty = True

    SPHERE_COLOURS = {sphere.WATER: (90, 170, 255), sphere.LAVA: (255, 110, 30), sphere.SAND: (230, 195, 120)}

    _sphere_in_scene = False

    def _sphere_ball(self):
        """(ball RGBA image, left, top) of the sphere tool's ball at the mouse, or None: a lit ball textured with
        what the sphere holds (sphere_ball), its radius growing with the cube root of the fill (empty: a small
        glass ball), turning (faster while picking up / dropping)."""
        if self.tool != 'sphere' or self.mouse is None:
            return None
        sp = self.sphere
        y, x = self.mouse
        cx, cy = self.to_px(y, x)
        r = (self.sphere_radius() + 0.5) * self.px_per_cell()
        frac = min(1.0, float(sp.held) / max(sp.capacity(), 1e-6)) if sp.material is not None else 0.0
        R = max(4.0, r * (0.25 + 0.5 * frac ** (1 / 3)))
        now = time.time()
        speed = (0.4 if self.painting == 1 else 0.55) if self.painting is not None else SPHERE_SPIN
        self._sphere_phase = (getattr(self, '_sphere_phase', 0.0) + speed * min(now - getattr(self, '_sphere_t', now), 0.2)) % 1.0
        self._sphere_t = now
        self.dirty = True                        # keep the ball turning
        ball = sphere_ball(sp.material, R, self._sphere_phase)
        return ball, int(round(cx - ball.width / 2)), int(round(cy - ball.height / 2))

    def sphere_into(self, hi):
        """Blend the ball into the RGB array hi (textured view, before fog and colour grading). True if drawn."""
        b = self._sphere_ball()
        if b is None:
            return False
        ball, x0, y0 = b
        a = np.asarray(ball, np.float32)
        H, W = hi.shape[:2]
        ys, xs = max(0, -y0), max(0, -x0)
        ye, xe = min(a.shape[0], H - y0), min(a.shape[1], W - x0)
        if ye <= ys or xe <= xs:
            return True
        win = hi[y0 + ys:y0 + ye, x0 + xs:x0 + xe].astype(np.float32)
        src = a[ys:ye, xs:xe]
        al = src[..., 3:4] / 255
        hi[y0 + ys:y0 + ye, x0 + xs:x0 + xe] = (win * (1 - al) + src[..., :3] * al + 0.5).astype(np.uint8)
        return True

    def draw_sphere(self, img, dr, cx, cy, r):
        """The sphere tool's cursor on top of the finished picture: the ball (unless already drawn into the scene
        before grading, sphere_into) and the amount held. Returns the outline colour (material's, white empty)."""
        sp = self.sphere
        mat, held = sp.material, float(sp.held)
        colour = self.SPHERE_COLOURS.get(mat, (255, 255, 255))
        if not self._sphere_in_scene:
            b = self._sphere_ball()
            if b is not None:
                img.paste(b[0], (b[1], b[2]), b[0])
        if mat is not None and held > 0:
            draw_text(img, (cx + r + 4, cy - 6), '%s %.0f' % (sp.NAMES[mat], held), colour)
        return colour

    def sphere_radius(self):
        """The pick-up disc at full strength for what the sphere holds (water when empty), for the outline."""
        mat = self.sphere.material if self.sphere.material is not None else sphere.WATER
        return int(self.sphere.params[mat][0] * 2.0 / 3.0)

    # ---- slice (Slice tab): a side-on cross-section between two points, in its own window
    def set_slice_point(self, which, disp):
        """Put point A or B at display cell disp (stored as a grid (row, col)); dragging moves it."""
        cell = (int(self.idx_r[disp]), int(self.idx_c[disp]))
        setattr(self, 'slice_' + which, cell)
        self.slice_drag, self.slice_range, self._slice_key = which, None, None
        if self.slice_a is not None and self.slice_b is not None:
            self.open_slice()
        self.slice_time, self.dirty = 0.0, True

    def clear_slice(self):
        self.slice_a = self.slice_b = self.slice_hover = None
        if self.slice_win is not None:
            self.slice_win.close()
        self.dirty = True

    def swap_slice(self):
        self.slice_a, self.slice_b = self.slice_b, self.slice_a
        self.slice_time, self._slice_key, self.dirty = 0.0, None, True

    def set_slice_whole(self, whole):
        self.slice_whole, self.slice_range, self.slice_time = whole, None, 0.0

    def open_slice(self):
        if self.slice_a is None or self.slice_b is None:
            self.say('Slice: left-click the map for point A, right-click for point B')
            return
        if self.slice_win is None:
            import dustslice
            self.slice_win = dustslice.SliceWindow(self.root, self._slice_hovered, self._slice_closed, _LAVA_XS, _LAVA_CS)
            self.root.focus_force()              # keep the keys on the map
        self.slice_time, self._slice_key = 0.0, None

    def _slice_closed(self):
        self.slice_win, self.slice_hover = None, None
        self.dirty = True

    def _slice_hovered(self, cell):
        self.slice_hover, self.dirty = cell, True

    def update_slice(self):
        """Redraw the slice window from the current frame (at most ~10 times a second)."""
        win, fr = self.slice_win, self.frame
        if win is None or fr is None or self.slice_a is None or self.slice_b is None:
            return
        now = time.time()
        key = (id(fr), self.slice_a, self.slice_b, self.slice_whole)
        if now - self.slice_time < 0.1 or key == getattr(self, '_slice_key', None):
            return                               # nothing new (a point move resets slice_time, a frame changes key)
        self.slice_time, self._slice_key = now, key
        import dustslice
        p = dustslice.sample(fr, self.slice_a, self.slice_b)
        whole = None
        if self.slice_whole:
            whole = (float((fr.ground - fr.soft).min()), float((fr.ground + fr.water + fr.lava).max()))
        lo, hi = dustslice.height_range(p, whole)
        old = self.slice_range                   # steady scale: grow at once, shrink only when much too big
        if old is not None and lo >= old[0] and hi <= old[1] and (hi - lo) > 0.7 * (old[1] - old[0]):
            lo, hi = old
        self.slice_range = (lo, hi)
        win.update(p, lo, hi)

    def draw_slice(self, img):
        """Slice line A -> B on the map, and the column hovered in the slice window."""
        if self.slice_a is None and self.slice_b is None:
            return
        dr = ImageDraw.Draw(img)
        pts = {}
        for name, cell in (('A', self.slice_a), ('B', self.slice_b)):
            if cell is not None:
                pts[name] = self.to_px(*self.cell_to_disp[cell])
        if len(pts) == 2:
            dr.line([pts['A'], pts['B']], fill=(0, 0, 0), width=3)
            dr.line([pts['A'], pts['B']], fill=(255, 255, 255), width=1)
        for name, (x, y) in pts.items():
            dr.ellipse([x - 4, y - 4, x + 4, y + 4], fill=(255, 255, 255), outline=(0, 0, 0))
            draw_text(img, (x + 6, y - 14), name, (255, 255, 255))
        if self.slice_hover is not None:
            x, y = self.to_px(*self.cell_to_disp[self.slice_hover])
            r = max(3, self.px_per_cell())
            dr.rectangle([x - r, y - r, x + r, y + r], outline=(255, 255, 0), width=2)

    def set_sun(self, direction=None, height=None, from_level=False):
        """View tab: from_level = follow the level's own sun (level_sun; DustView's default where a level has
        none), else the given direction / height in degrees."""
        self.sun_from_level = from_level
        if not from_level:
            self.sun = (direction, height)
            set_sun(direction, height)
        self._apply_level_sun()
        self.dirty = True

    def _apply_level_sun(self):
        if getattr(self, 'sun_from_level', True):
            sun = level_sun(level_number(self.src)) or SUN_DEFAULT
            if sun != getattr(self, 'sun', None):
                self.sun = sun
                set_sun(*sun)
                self.dirty = True
            import flowtex                         # the level's cloud-shadow term too (its .rdp c65)
            cloud = flowtex.level_cloud(level_number(self.src))
            if cloud is not None and abs(cloud - flowtex.WATER_CLOUD) > 1e-6:
                flowtex.WATER_CLOUD = cloud
                self.dirty = True

    def set_water_look(self, override=..., cloud=None, tilt=None, fog=None):
        """View tab: water material override (None = the level's own, 0-4), cloud shadow (0..0.8,
        the game's average 0.58), camera tilt from vertical in degrees (view thickness = depth / cos(tilt)),
        fog (x the level's own, flowtex.FOG_SCALE)."""
        import flowtex
        if override is not ...:
            flowtex.WATER_OVERRIDE = override
        if cloud is not None:
            flowtex.WATER_CLOUD = float(cloud)
        if fog is not None:
            flowtex.FOG_SCALE = float(fog)
        if tilt is not None:
            flowtex.WATER_VIEW_K = float(1 / np.cos(np.radians(min(max(tilt, 0.0), 85.0))))
        self.dirty = True

    def set_flip(self, flip):
        self.flip = flip; self._make_index(); self.dirty = True

    def rotate_view(self):
        self.rotate = (self.rotate + 1) % 4; self._make_index(); self.dirty = True

    def set_scale(self, scale):
        if scale != self.scale:
            self.scale = scale
            self.info.configure(wraplength=N * scale, height=self.INFO_LINES.get(scale, 6))
            self._clamp_view()
            self.dirty = True

    def toggle_pause(self):
        if self.is_model():
            self.src.paused = not self.src.paused

    def set_speed(self, speed):
        if self.is_model():
            self.src.speed = speed

    def step_model(self, n=1):
        """One tick (or n) of the paused model."""
        if self.is_model():
            self.src.paused = True
            self.src.step_req += n

    def model_fast(self):
        """True while the model is asked to run faster than the game (2x, 4x, as fast as possible)."""
        src = self.src
        return isinstance(src, ModelSource) and src.speed != 1 and not getattr(src, 'paused', False)

    def flow_rate(self):
        """How fast the flow texture's clock runs: 0 while the game or the model is paused (the game's
        own water texture stops too), the model's measured speed (capped at the speed asked for, so the texture
        does not run ahead when the CPU cannot keep up), 1 for the live game."""
        src = self.src
        if self.frame is None or getattr(src, 'paused', False):
            return 0.0
        if isinstance(src, ModelSource):
            actual = src.ticks_per_second() / ModelSource.GAME_RATE   # the rate reached, not the one asked
            return min(float(src.speed), actual) if src.speed and actual else (float(src.speed) or actual)
        return 1.0 if isinstance(src, (LiveGame, CompareSource)) else 0.0

    def take_over(self):
        """M: continue in the Python model from the live state on screen."""
        if self.frame is not None and isinstance(self.src, LiveGame):
            self.pending_takeover = time.time()          # switch now if ready, else as soon as it is (tick)
            self.try_takeover()

    def compare(self):
        """C: run the model alongside the live game, tick for tick (CompareSource); again: re-sync the model."""
        if isinstance(self.src, CompareSource):
            self.src.resync()
            self.say('model re-synced to the game')
        elif self.frame is not None and isinstance(self.src, LiveGame):
            self.set_source(CompareSource(self.src, self.frame))
            if self.view not in ('natural', 'model vs game'):
                self.set_view('natural')
            self.say('comparing: G switches between game and model, view "model vs game" shows the differences')
        else:
            self.say('compare needs the live game (L)')

    def compare_mode(self):
        """What compare mode shows: 'game', 'model' or 'differences' (the model vs game view)."""
        if not isinstance(self.src, CompareSource):
            return None
        return 'differences' if self.view == 'model vs game' else self.src.show

    def step_changed(self, attr):
        """A Model tab simulation choice changed: compare mode follows the water and vegetation choices, so it
        re-syncs to the game to start the comparison clean."""
        if attr in ('FLUID_STEP', 'VEGETATION_STEP') and isinstance(self.src, CompareSource):
            self.src.resync()
            fluid, plants = self.src.steps()
            self.say('compare mode re-synced: water / lava / sand by the %s step, plants %s' % (
                fluid, 'not run' if plants == 'off' else 'by the %s step' % plants))
        self.dirty = True

    def toggle_compare_show(self):
        """G (compare mode): game -> model -> differences -> game. Both keep running throughout."""
        mode = self.compare_mode()
        if mode is None:
            return
        if mode == 'game':
            self.src.show = 'model'
        elif mode == 'model':
            self._view_before_diff = self.view
            self.src.show = 'game'
            self.set_view('model vs game')
        else:
            self.set_view(getattr(self, '_view_before_diff', 'natural') or 'natural')
            self.src.show = 'game'
        self.dirty = True

    def load(self, label, make):
        """Build a new source in the background (reading a map or finding the game can take seconds) and
        switch to it when ready (tick)."""
        if self.loading:
            self.say('still loading %s' % self.loading)
            return
        self.loading = label

        def run():
            try:
                res = make()
            except BaseException as e:               # SystemExit from the memory reader included
                res = e
            self.loaded = res
        threading.Thread(target=run, daemon=True).start()

    def load_level(self, name, progress='none'):
        self.load(name, lambda: model_from_map(name, progress=progress))

    def load_save(self, path):
        self.load(os.path.basename(path), lambda: model_from_save(path))

    def connect_live(self):
        """L: read the running game (found afresh: the level may have changed)."""
        self.load('the live game', LiveGame)

    def set_source(self, new):
        old = self.src
        if old is not new and isinstance(old, (ModelSource, CompareSource)):
            old.stop()
        if isinstance(new, LiveGame):
            if self.live is not None and self.live is not new:
                self.live.stop()
            self.live = new
        with self._frame_lock:                   # the drawing thread must not set a frame of the old source now
            self.src = new
            self.frame = None
            self._fresh.clear()
        self.events, self.acc, self.acc_tick = [], {}, None
        self.pending_takeover = None
        if self.view == 'model vs game' and not isinstance(new, CompareSource):
            # the differences view needs compare mode: without it render_compare falls back to the plain natural
            # colours (looked like game textures switched off after loading a level from the differences view)
            self.view = getattr(self, '_view_before_diff', 'natural') or 'natural'
            if self.view == 'model vs game':
                self.view = 'natural'
        if self.view == 'unexplained changes' and hasattr(new, 'enable_explain'):
            new.enable_explain()
        self.dirty = True

    def toggle_totem(self, t):
        if self.is_model():
            self.src.toggle_totem(t)
            self.dirty = True

    def on_key(self, e):
        if e.widget.winfo_class() in ('TCombobox', 'Entry', 'TEntry', 'Listbox'):
            return                                       # typing into a panel field
        k = e.keysym.lower()
        if k == 'bracketleft':
            self.set_brush(radius=self.brush_radius - 1)
        elif k == 'bracketright':
            self.set_brush(radius=self.brush_radius + 1)
        elif k == 'o':
            self.overlay = not self.overlay
        elif k == 'f':
            self.game_tex = not self.game_tex
        elif k == 'd':
            self.show_events = not self.show_events
        elif k == 'v':
            self.set_flip(not self.flip)
        elif k == 'r':
            self.rotate_view()
        elif k == 's':
            self.screenshot()
        elif k == 'm':
            self.take_over()
        elif k == 'c':
            self.compare()
        elif k == 'g':
            self.toggle_compare_show()
        elif k == 'l':
            self.connect_live()
        elif k == 'space':
            self.toggle_pause()
        elif k == 'n':
            self.step_model()
        elif k == 't' and self.is_model():
            sp = ModelSource.SPEEDS
            self.src.speed = sp[(sp.index(self.src.speed) + 1) % len(sp)]
        elif k == 'escape':
            self.root.destroy(); return
        self.dirty = True

    def takeover_ready(self):
        """Live sources found and the totem search done (or 20 s waited)."""
        src = self.src
        srcs_ready = bool(self.current_sources()) or 'looking' not in getattr(src, 'source_note', '')
        totems_ready = getattr(src, 'totems', None) is not None and getattr(src, 'songs', None) is not None
        return (srcs_ready and totems_ready) or time.time() - self.pending_takeover > 20

    def try_takeover(self):
        """M: copy the live state into a ModelSource (with sources, repulsors and totems)."""
        if self.frame is None or isinstance(self.src, ModelSource):
            self.pending_takeover = None
            return
        if not self.takeover_ready():
            self.say('waiting for the live sources / totems; switching to the model once ready...')
            return
        self.pending_takeover = None
        fr = self.frame
        trees = getattr(self.src, 'fire_trees', None)
        if getattr(self.src, 'p', None) is not None:     # fresh: their phase moves every frame
            try:
                trees = live_generators.fire_trees(self.src.p)
            except Exception:
                pass
        wtrees = getattr(self.src, 'water_trees', None)
        if getattr(self.src, 'p', None) is not None:     # fresh: stores change every frame
            try:
                wtrees = live_generators.water_trees(self.src.p)
            except Exception:
                pass
        btrees = getattr(self.src, 'bang_trees', None)
        if getattr(self.src, 'p', None) is not None:     # fresh: danger timers change every frame
            try:
                btrees = live_generators.bang_trees(self.src.p)
            except Exception:
                pass
        animals = []                                     # worms / planters where they are now
        if getattr(self.src, 'p', None) is not None:
            try:
                import creatures, random
                animals = creatures.from_live(live_generators.creatures(self.src.p), random.Random(1))
            except Exception as e:
                print('live worms not read:', e, flush=True)
        peak = getattr(self.src, 'bar_peak', None)       # the game's music bar (LiveGame._poll_bar)
        self.src = ModelSource(fr.grid, fr.params, self.current_sources(), fr.tick, 'from live tick %d' % fr.tick,
                               live_repulsors(self.src), totems=getattr(self.src, 'totems', None), fire_trees=trees,
                               water_trees=wtrees, bang_trees=btrees, animals=animals)
        if peak is not None:                     # village peak pushes in phase with the game's music bar
            vr = self.src.__dict__.setdefault('village_repels', dustsim.VillageRepels(self.src.GAME_RATE))
            vr.sync_bar(peak - 1)                # entries(tick) makes the state of tick + 1
        self.dirty = True

    def on_move(self, e):
        if self.prof is not None:
            self.prof.event(e)
        self.set_mouse(self.cell_at(e.x, e.y))
        if self.tool == 'slice' and self.slice_drag:
            self.set_slice_point(self.slice_drag, self.mouse)
        if self.tool != 'inspect':
            self.dirty = True                    # move the brush outline

    # Mouse: View (inspect) tool: left-drag pans, a left click toggles a totem's village, wheel zooms.
    # Edit tools: left adds, middle smooths, right removes, wheel = brush size; Ctrl + left-drag pans,
    # Ctrl + wheel zooms. Slice tab: left / right place points A / B. Middle-drag pans with the other tools.
    def on_press(self, e):
        """Left button."""
        if self.tool == 'slice':                 # left button: point A
            self.set_slice_point('a', self.cell_at(e.x, e.y))
        elif (self.tool in EDIT_TOOLS or self.tool == 'sphere') and not e.state & CONTROL:
            self.start_paint(e, +1)
        elif self.tool in EMITTER_TOOLS and not e.state & CONTROL:
            self.place_emitter(e)
        elif self.tool == 'totem' and not e.state & CONTROL and self.is_model():
            self.place_totem(e)
        else:
            self.start_drag(e)

    def on_b1_motion(self, e):
        if self.drag is not None:
            self.on_drag(e)
        else:
            self.on_move(e)

    def on_release(self, e):
        if self.drag is not None:
            if not self.end_drag() and self.tool == 'inspect':
                self.on_click(e)                 # a click, not a pan
        else:
            self.stop_paint()

    def on_middle(self, e):
        if self.tool == 'sphere':
            self.sphere_drop_all(e)
        elif self.tool in EDIT_TOOLS:
            self.start_paint(e, 'smooth')
        elif self.tool in EMITTER_TOOLS:
            self.toggle_emitter(e)
        elif self.tool == 'totem':               # middle button: village on / off
            self.on_click(e)
        else:
            self.start_drag(e)

    def on_middle_release(self, e):
        if self.drag is not None:
            self.end_drag()
        else:
            self.stop_paint()

    def on_click(self, e):
        """View tool, model mode: clicking within 8 cells of a totem builds / removes its village (songs
        unchanged)."""
        if not isinstance(self.src, ModelSource):
            if getattr(self.src, 'totems', None):
                self.say('totems can be toggled in model mode: press M (or "Continue in model") first')
            return
        if not self.src.totems:
            return
        y, x = self.cell_at(e.x, e.y)
        r, c = self.idx_r[y, x], self.idx_c[y, x]
        best = min(self.src.totems, key=lambda t: (t['row'] - r) ** 2 + (t['col'] - c) ** 2)
        if (best['row'] - r) ** 2 + (best['col'] - c) ** 2 <= 64:
            self.toggle_totem(best)

    def set_mouse(self, m):
        if m is not None and self.tool == 'sphere':
            m = self.sphere_bound(m)
        self.mouse = m
        self.update_info()

    def sphere_bound(self, m):
        """The sphere tool's cursor kept inside the map: the nearest cell the game's cursor can reach on this
        level (the yellow cursor limit, cursor_limit_mask), or inside the simulated area (the fixed border band
        excluded) where the level has no limit data. m and the result are display cells (y, x)."""
        y, x = m
        mask = self.cursor_limit_mask()
        if mask is None:
            lo, hi = dustsim.RING[0] + 1, dustsim.RING[1] - 1      # same range in every orientation
            return (min(hi, max(lo, y)), min(hi, max(lo, x)))
        if mask[y, x]:
            return m
        cache = getattr(self, '_sphere_reach', None)
        if cache is None or cache[0] is not mask:
            cache = self._sphere_reach = (mask, np.argwhere(mask))
        pts = cache[1]
        if not len(pts):
            return m
        i = int(np.argmin((pts[:, 0] - y) ** 2 + (pts[:, 1] - x) ** 2))
        return (int(pts[i, 0]), int(pts[i, 1]))

    def screenshot(self):
        if getattr(self, 'last_image', None) is not None:
            p = os.path.join(HERE, 'data', 'live', time.strftime('view_%Y%m%d_%H%M%S.png'))
            self.last_image.save(p)
            print('saved', p)

    def _update_terrain_level(self):
        """Live sources: every 3 s, if neither the label nor the totems identify the level (Story 1 has no
        totems), match the live terrain against the level files (level_by_terrain); follows level changes."""
        if self.is_model() or self.frame is None:
            return
        now = time.time()
        if now - getattr(self, '_terrain_check', 0.0) < 3.0:
            return
        self._terrain_check = now
        src = self.src
        src.terrain_level = None
        if level_number(src) is None:
            src.terrain_level = level_by_terrain(self.frame)
            if src.terrain_level is None and _LEVEL_HARD is None:
                self._terrain_check = now - 2.5            # level files still loading: try again soon

    def cursor_limit_mask(self):
        """(N, N) bool in display orientation: cells the game's cursor can reach on this level (tools/offmap.py:
        the level's DustAi::OffmapCollider), or None (level unknown, e.g. challenge maps, or no limit data)."""
        lvl = level_number(self.src)
        if lvl is None:
            return None
        key = (lvl, self.flip, self.rotate)
        if key not in self._limit_masks:
            m = None
            try:
                import offmap
                lim = offmap.limits('%02d' % lvl)
                if lim is not None:
                    m = np.ascontiguousarray(self.orient(offmap.reachable(lim)))
            except (KeyError, OSError, ValueError):       # no world archive for this level (story 7)
                m = None
            self._limit_masks[key] = m
        return self._limit_masks[key]

    def draw_scenery(self, img, fr):
        """img: (size, size, 3) uint8 of the visible window in display orientation, drawn on in place and
        returned. The level's scenery meshes standing on the grid (islands, cliffs; tools/scenery.py), hidden where the
        floor or lava is higher and seen through water above them. Built from the game files on first use per
        level (a few seconds, background thread); until then nothing is drawn."""
        if self._scenery is None:
            import scenery
            self._scenery = scenery.Scenery(on_ready=self._scenery_ready)
        return self._scenery.draw(img, level_number(self.src), LIGHT, self.orient, fr.ground, fr.lava, fr.water,
                                  self.view_x0, self.view_y0, self.px_per_cell())

    def _scenery_ready(self):
        self.dirty = True
        self._render_req.set()

    def draw_cursor_limit(self, img):
        """Dim what the game's cursor cannot reach and outline the limit in yellow, on the screen-sized image
        of the visible window. The screen-sized mask is cached per level / orientation / zoom / pan."""
        m = self.cursor_limit_mask()
        if m is None:
            return img
        size, v = img.size[0], N / self.zoom
        x0, y0 = self.view_x0, self.view_y0
        key = (id(m), size, x0, y0, v)
        if self._limit_px is None or self._limit_px[0] != key:
            px = Image.fromarray((m * 255).astype(np.uint8)).resize((size, size), Image.NEAREST,
                                                                     box=(x0, y0, x0 + v, y0 + v))
            a = np.asarray(px) > 127
            p = np.pad(a, 1, mode='edge')                  # no wrap-around at the window edge
            edge = a & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
            if size >= 768:                               # 2 px line on big canvases
                edge = edge | np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
            fac = px.point(lambda c: 255 if c > 127 else 141)          # x 0.55 outside, via multiply
            ys, xs = np.nonzero(edge)
            self._limit_px = (key, Image.merge('RGB', (fac, fac, fac)), list(zip(xs.tolist(), ys.tolist())))
        _, fac, edge = self._limit_px                      # PIL (C) only: the numpy version took ~30 ms at 1024 px
        img = ImageChops.multiply(img, fac)
        ImageDraw.Draw(img).point(edge, fill=(255, 220, 40))
        return img

    def _read_once(self):
        """Ask the source for a new frame (Source.read); if there is one, make it App.frame and ask the drawing
        thread for a redraw."""
        src = self.src
        t0 = time.perf_counter()
        try:
            fr = src.read()
        except Exception as e:
            fr = None
            self.say('read failed: %s' % e)
        if fr is not None:
            with self._frame_lock:
                if src is self.src:              # not replaced meanwhile (App.set_source)
                    self.frame = fr
                    self._fresh.append(fr)
                    self._render_req.set()
            if self.prof is not None:
                self.prof.stages.setdefault('read frame', []).append((time.perf_counter() - t0) * 1000)

    def _read_loop(self):
        """Frame-reading thread (DUSTVIEW_READER=thread): App._read_once every 3 ms."""
        _numba_threads(thread_counts(False)[1])
        while True:
            self._read_once()
            time.sleep(0.003)

    def _render_loop(self):
        """Background drawing thread: builds the map image whenever tick() asks (App._render_req) and leaves it
        in App._rendered for the Tk thread to show. Requests made while a frame is being drawn merge into one,
        so it always draws the newest state. The heavy parts are numba kernels that release the GIL
        (nogil=True) and PIL calls, so the Tk thread stays free for input meanwhile."""
        import traceback
        threads = None
        while True:
            self._render_req.wait()
            self._render_req.clear()
            if self.frame is None:
                continue
            want = thread_counts(self.model_fast())[0]   # fewer cores while the model runs faster than 1x
            if want != threads:
                _numba_threads(want)
                threads = want
            if self.prof is not None:
                self.prof.start()
            try:
                img = self.render_image()
            except Exception as e:               # e.g. scale / view changed mid-frame: the next request redraws
                self.say('draw failed: %s' % e)
                traceback.print_exc()
                self.dirty = True
                continue
            if self.prof is not None:
                self.prof.end_render()
            self._rendered = img

    def render_image(self):
        """The map image for the current frame and view (PIL RGB, canvas size); runs in the drawing thread."""
        fr = self.view_frame(self.frame)
        self.mark('draw: layers')
        self._update_terrain_level()
        flow_tex = self.view == 'engine texture' and self.texture in FLOW_TEXTURES
        if (self.view == 'natural' or flow_tex) and (self.flow is None or self.flow.s != self.scale):
            import flowtex
            self.flow = flowtex.FlowLayer(N, self.scale)
        if self.flow is not None:
            self.flow.set_level(level_number(self.src))
        self._apply_level_sun()
        if self.view == 'engine texture':
            import engine_textures
            if flow_tex:
                self.flow.update(fr.water, fr.flux, self.flow_time, fr.lava)
                self.flow_drawn = time.time()
            rgb, self.tex_read = engine_textures.image(self.texture, fr, self.flow if flow_tex else None, level_number(self.src))
        elif self.view == 'natural' and self.ground_tex:
            rgb = None                                   # drawn per pixel below
        else:
            rgb = (render_unexplained(fr, self.acc) if self.view == 'unexplained changes' else
                   render_compare(fr) if self.view == 'model vs game' else render(fr, self.view))
        self.mark('draw: render')
        size, v = N * self.scale, N / self.zoom          # canvas pixels; visible cells across
        x0, y0 = self.view_x0, self.view_y0
        if self.view == 'natural' and self.ground_tex:
            (ra, ca), (rb, cb) = self.display_to_grid(y0, x0), self.display_to_grid(y0 + v, x0 + v)
            hi = self.flow.shade_textured(fr, self.flow_time, min(ra, rb), min(ca, cb), self.px_per_cell(), size,
                                          LIGHT, _LAVA_XS, _LAVA_CS, water_tex=self.flow_on)
            import flowtex
            sch = getattr(self.src, 'schedule', None)            # model mode: the script's RenderParam switches
            rparams = tuple(getattr(sch, 'render', None) or (0,))  # (live / compare: entry 0)
            hi = np.ascontiguousarray(self.orient(hi))
            if self.show_scenery:                    # before fog / grading, so the meshes get them too
                hi = self.draw_scenery(hi, fr)
                self.mark('draw: scenery')
            self._sphere_in_scene = self.sphere_into(hi)   # the sphere tool's ball too (fog, curves, bloom)
            hi = flowtex.apply_fog(hi, self.flow.level, rparams)  # the level's fog, evenly (flowtex.FOG_VIEW_DIST)
            if self.post_grade:                      # the game's final composite: bloom + colour curves
                hi = flowtex.post_grade(hi, self.flow.level, rparams)   # the level's curves
            img = Image.fromarray(np.ascontiguousarray(hi), 'RGB')
            self.flow_drawn = time.time()
        elif self.flow_on and self.view == 'natural':
            self._sphere_in_scene = False
            if self.zoom == 1:
                hi = self.flow.shade(rgb, fr.water, fr.flux, self.flow_time, fr.lava, sediment=fr.sediment)
            else:                                # render just the visible window at screen resolution
                (ra, ca), (rb, cb) = self.display_to_grid(y0, x0), self.display_to_grid(y0 + v, x0 + v)
                hi = self.flow.shade_window(rgb, fr.water, fr.flux, self.flow_time, min(ra, rb), min(ca, cb),
                                            self.px_per_cell(), size, fr.lava)
            img = Image.fromarray(np.ascontiguousarray(self.orient(hi)), 'RGB')
            self.flow_drawn = time.time()
        else:
            self._sphere_in_scene = False
            img = Image.fromarray(np.ascontiguousarray(self.orient(rgb)), 'RGB')
            if self.scale != 1 or self.zoom != 1:
                smooth = self.smooth and self.zoom != 1
                img = img.resize((size, size), Image.BILINEAR if smooth else Image.NEAREST, box=(x0, y0, x0 + v, y0 + v))
        self.mark('draw: shade/scale')
        if self.show_scenery and self.view == 'natural' and not self.ground_tex:
            img = Image.fromarray(self.draw_scenery(np.array(img), fr), 'RGB')
            self.mark('draw: scenery')
        if self.show_limit:
            img = self.draw_cursor_limit(img)
        self.mark('draw: cursor limit')
        k = self.px_per_cell()
        sources = self.current_sources()
        off = list(getattr(self.src, 'off_sources', ())) if self.is_model() else []
        if self.overlay and (sources or off):
            marks = []
            for s in off:                              # switched off on the Edit tab
                y, x = self.cell_to_disp[int(s['row']), int(s['col'])]
                cx, cy, r = *self.to_px(y, x), max(3, (s['radius'] + 1.5) * k)
                marks.append((cx, cy, r, (110, 110, 110), ('*' if s.get('placed') else '') + 'off'))
            for s in sources:
                if s.get('kind') == 'rain':        # the script's GlobalRain covers the whole map: status line only
                    continue
                y, x = self.cell_to_disp[int(s['row']), int(s['col'])]
                cx, cy, r = *self.to_px(y, x), max(3, (s['radius'] + 1.5) * k)
                if s['rate'] < 0:          # drains: dark red = lava drain, violet = water drain
                    colour = (200, 40, 60) if s['temperature'] else (170, 90, 255)
                else:                      # orange = lava vent, cyan = spring
                    colour = (255, 140, 30) if s['temperature'] else (120, 230, 255)
                act = s.get('activity', 1.0)
                if act < 0.95:                         # noticeably buried: grey
                    colour = (150, 150, 150)
                amount = s.get('amount', s['rate'] * act)
                label = ('*' if s.get('placed') else '') + '%+.2f' % amount + (' (%d%%)' % round(act * 100) if act < 0.99 else '')
                marks.append((cx, cy, r, colour, label))
            dr = ImageDraw.Draw(img)
            for cx, cy, r, colour, label in marks:
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=2)
                draw_text(img, (cx + r + 2, cy - 6), label, colour)
        if self.show_events and self.events:
            dr = ImageDraw.Draw(img)
            now = time.time()
            for t, row, col, n, tot in self.events:
                y, x = self.cell_to_disp[int(round(row)), int(round(col))]
                cx, cy = self.to_px(y, x)
                f = max(0.25, 1 - (now - t) / 8)
                colour = tuple(int(v * f) for v in ((255, 0, 255) if tot < 0 else (255, 230, 0)))
                r = 4 * self.scale + n ** 0.5 * self.scale
                dr.line([cx - r, cy, cx + r, cy], fill=colour, width=2)
                dr.line([cx, cy - r, cx, cy + r], fill=colour, width=2)
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=1)
        tots = getattr(self.src, 'totems', None) if self.overlay else None
        if tots and not isinstance(self.src, ModelSource):      # live: songs from the game's modifier list
            tots = [dict(t) for t in tots]
            songs_from_modifiers(tots, live_repulsors(self.src))   # adds water / lava in place
            with_knowledge(tots, level_number(self.src))
        if tots:
            dr = ImageDraw.Draw(img)
            for t in tots:
                y, x = self.cell_to_disp[int(t['row']), int(t['col'])]
                cx, cy, r = *self.to_px(y, x), 4 * self.scale
                colour = (255, 205, 60) if t.get('built') else (150, 150, 150)
                dr.rectangle([cx - r, cy - r, cx + r, cy + r], outline=colour, width=2)
                dr.text((cx + r + 2, cy + 2), totem_label(t), fill=colour)
        trees = getattr(self.src, 'fire_trees', None) if self.overlay else None
        if trees:                                # fire trees: red while removing water (disc), dark red idle, grey state 1;
            dr = ImageDraw.Draw(img)             # growing / withering drawn at the game's model size (fire_tree_scale)
            if not self.is_model():              # live: active = in this tick's list (the objects are read every few s)
                on = {(int(e['col']), int(e['row'])) for e in (getattr(self.src, 'entries', None) or []) if e.get('type') == 4}
                trees = [dict(t, active=(t['col'], t['row']) in on) for t in trees]
            for t in list(trees):
                y, x = self.cell_to_disp[int(t['row']), int(t['col'])]
                cx, cy = self.to_px(y, x)
                colour = (255, 70, 40) if t.get('active') else ((170, 40, 30) if t.get('state') in (2, 3, 4)
                                                                 else (130, 130, 130))
                r = max(1.0, 3 * self.scale * dustsim.fire_tree_scale(t))
                dr.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], outline=colour)
                if t.get('active'):
                    rr = t['size'] * k
                    dr.ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=colour, width=1)
        wtrees = getattr(self.src, 'water_trees', None) if self.overlay else None
        if wtrees:                               # water trees: blue circle, filled by the store (of quantity_to_blow_up);
            dr = ImageDraw.Draw(img)             # orange outline = danger (pouring), white = blowing up, grey = seed / spent
            for t in list(wtrees):
                y, x = self.cell_to_disp[int(t['row']), int(t['col'])]
                cx, cy = self.to_px(y, x)
                r = 3 * self.scale
                st = t.get('state')
                colour = ((130, 130, 130) if st not in ('absorbing', 'blow_up') else (255, 255, 255) if st == 'blow_up'
                          else (255, 150, 40) if t.get('danger') else (60, 150, 255))
                full = max(0.0, min(1.0, t.get('stored', 0.0) / max(t.get('quantity_to_blow_up', 2000.0), 1.0)))
                if full > 0:
                    rf = max(1.0, r * full)
                    dr.ellipse([cx - rf, cy - rf, cx + rf, cy + rf], fill=(60, 150, 255))
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=1)
                if st == 'absorbing' and not t.get('danger'):
                    rr = t['absorption_radius'] * 2 / 3 * k
                    dr.rectangle([cx - rr, cy - rr, cx + rr, cy + rr], outline=(60, 150, 255), width=1)
        btrees = getattr(self.src, 'bang_trees', None) if self.overlay else None
        if btrees:                               # explosive trees: diamond; yellow adult, orange = in danger (fuse
            dr = ImageDraw.Draw(img)             # burning), white = exploding, grey = seed / growing / other
            for t in list(btrees):
                y, x = self.cell_to_disp[int(t['row']), int(t['col'])]
                cx, cy = self.to_px(y, x)
                r = 3 * self.scale
                st = t.get('state')
                colour = ((255, 255, 255) if st == 'exploding' else (255, 120, 0) if st == 'adult' and t.get('danger')
                          else (230, 200, 40) if st == 'adult' else (130, 130, 130))
                dr.polygon([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], outline=colour)
        crs = getattr(self.src, 'creatures', None) if self.overlay else None
        if crs is not None and crs.animals:      # worms: pink dot, planters: green dot, dying: grey, raging: orange,
                                                 # fleeing: yellow
            dr = ImageDraw.Draw(img)
            r = max(2.0, 1.5 * self.scale)
            for a in list(crs.animals):
                col, row = int(a['x']), int(a['y'])
                if not (0 <= col < N and 0 <= row < N):
                    continue
                y, x = self.cell_to_disp[row, col]
                cx, cy = self.to_px(y, x)
                colour = (140, 140, 140) if a['dying'] is not None else (255, 150, 30) if a.get('mode') == 'rage' else (
                    (250, 235, 80) if a.get('mode') == 'flee' else
                    (235, 120, 170) if a['kind'] == 'destroyer' else (90, 220, 90))
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=colour, outline=(40, 20, 30))
        vls = getattr(self.src, 'villages', None) if self.overlay and VILLAGE_STEP != 'off' else None
        if vls is not None and vls.by_totem:     # huts (villages.py): brown square standing, outlined = waiting /
            dr = ImageDraw.Draw(img)             # being built, red = collapsing
            r = max(2.0, 1.5 * self.scale)
            for h in vls.huts():
                y, x = self.cell_to_disp[int(h['row']), int(h['col'])]
                cx, cy = self.to_px(y, x)
                st = h['state']
                if st == 'standing':
                    dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(150, 95, 45), outline=(50, 30, 15))
                elif st == 'collapsing':
                    dr.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(220, 40, 30), outline=(60, 10, 10))
                else:
                    dr.rectangle([cx - r, cy - r, cx + r, cy + r], outline=(150, 95, 45))
        wns = getattr(self.src, 'wanderers', None) if self.overlay else None
        if wns is not None and wns.by_village:   # villages' wanderers (the villagers who paint type 5): white dot
            dr = ImageDraw.Draw(img)
            r = max(1.5, 1.0 * self.scale)
            for w in wns.walkers():
                col, row = int(w['x']), int(w['y'])
                if not (0 <= col < N and 0 <= row < N):
                    continue
                y, x = self.cell_to_disp[row, col]
                cx, cy = self.to_px(y, x)
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(250, 250, 240), outline=(60, 50, 30))
        now = time.time()
        for c, rw, t0 in getattr(self.src, 'blasts', []) if self.overlay else []:   # craters of the last 3 s
            if now - t0 < 3:
                y, x = self.cell_to_disp[int(rw), int(c)]
                cx, cy, rr = *self.to_px(y, x), 20 * k
                ImageDraw.Draw(img).ellipse([cx - rr, cy - rr, cx + rr, cy + rr], outline=(255, 120, 0), width=2)
        others = (getattr(self.src, 'other_modifiers', []) if self.is_model() else live_repulsors(self.src)) if self.overlay else []
        if others:
            dr = ImageDraw.Draw(img)
            for e in others:
                y, x = self.cell_to_disp[int(e['row']), int(e['col'])]
                cx, cy, r = *self.to_px(y, x), e['radius'] * k
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(235, 235, 235), width=1)
                dr.text((cx + r + 2, cy - 6), 'mod %+g/%+g' % (e['amount'], e['f5']), fill=(235, 235, 235))
        if self.overlay:
            self.draw_beat(img, k)
        self.draw_slice(img)
        if self.highlight is not None:           # Script tab: the event double-clicked
            hr, hc, hrad, ht = self.highlight
            if time.time() - ht > 6:
                self.highlight = None
            else:
                y, x = self.cell_to_disp[hr, hc]
                cx, cy, r = *self.to_px(y, x), max(6, (hrad + 0.5) * k)
                d = ImageDraw.Draw(img)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(255, 230, 0), width=2)
                d.line([cx - 5, cy, cx + 5, cy], fill=(255, 230, 0), width=2)
                d.line([cx, cy - 5, cx, cy + 5], fill=(255, 230, 0), width=2)
        if self.tool not in ('inspect', 'slice') and self.mouse is not None:
            y, x = self.mouse
            emitter = self.tool in EMITTER_TOOLS
            rad = self.emitter_radius if emitter else self.sphere_radius() if self.tool == 'sphere' else self.brush_radius
            cx, cy, r = *self.to_px(y, x), (rad + 0.5) * k
            dr = ImageDraw.Draw(img)
            colour = TOOL_COLOURS.get(self.tool, (255, 255, 255))
            if self.tool == 'sphere':
                self.draw_sphere(img, dr, cx, cy, r)     # the ball alone, no outline circle
            else:
                dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=1)
            if emitter and self.is_model():          # the source a right / middle click would remove / switch
                s = self.src.nearest_source(int(self.idx_r[y, x]), int(self.idx_c[y, x]))
                if s is not None:
                    sy, sx = self.cell_to_disp[int(s['row']), int(s['col'])]
                    scx, scy, sr = *self.to_px(sy, sx), max(3, (s['radius'] + 1.5) * k) + 3
                    dr.ellipse([scx - sr, scy - sr, scx + sr, scy + sr], outline=(255, 255, 255), width=1)
        self.mark('draw: overlays')
        return img

    def show(self, img):
        """Put a drawn image on screen (Tk thread)."""
        self.last_image = img
        ph = getattr(self, 'photo', None)
        if ph is not None and (ph.width(), ph.height()) == img.size:
            ph.paste(img)                        # reuse the Tk image (cheaper than a new one each frame)
        else:
            self.photo = ImageTk.PhotoImage(img)
            self.canvas.configure(image=self.photo)

    BEAT_FLASH = 0.3                             # s a bar start / peak push stays lit (one tick is too short to see)

    def draw_beat(self, img, k):
        """Music-bar indicator (top left): the game's bar (live reader, LiveGame.bar_peak) and the model's
        (dustsim.VillageRepels), each a bar filling over one music bar and lit at its start; plus a ring on every
        village peak push (radius + 6 at amount 3.2) of the last BEAT_FLASH s: cyan = the game's list (drawn 3 px
        larger), yellow = the model's. Pushes last one tick, so both sides record them as they happen (peak_events)."""
        src = self.src
        live = src if isinstance(src, LiveGame) else getattr(src, 'live', None) if isinstance(src, CompareSource) else None
        rows = []
        shown = getattr(getattr(self, 'frame', None), 'tick', None)   # compare mode: game and model at the tick on screen
        if live is not None and getattr(live, 'bar_peak', None) is not None:
            t = shown if isinstance(src, CompareSource) and shown is not None else getattr(live, '_script_tick', None)
            if t is not None:
                rows.append(('game', ((t - live.bar_peak) % (dustsim.REPEL_BAR_SECONDS * 31)) /
                             (dustsim.REPEL_BAR_SECONDS * 31)))
        vr = src.__dict__.get('village_repels') if hasattr(src, '__dict__') else None
        mt = shown if isinstance(src, CompareSource) else getattr(src, 'tick', None)
        if vr is not None and mt is not None:
            rows.append(('model', ((mt - 1 - vr.bar0) % vr.bar) / vr.bar))
        now = time.time()
        dr = ImageDraw.Draw(img)
        own = src.__dict__.get('peak_events', []) if hasattr(src, '__dict__') else []
        for who, evs, colour, grow in (('game', getattr(live, 'peak_events', []) if live is not None else [],
                                        (0, 230, 255), 3), ('model', own if not isinstance(src, LiveGame) else [],
                                        (255, 230, 0), 0)):
            for t0, _, peaks in list(evs):
                if now - t0 >= self.BEAT_FLASH:
                    continue
                for e in peaks:              # the game's ring 3 px larger, so both show when they coincide
                    y, x = self.cell_to_disp[int(e['row']), int(e['col'])]
                    cx, cy, r = *self.to_px(y, x), e['radius'] * k + grow
                    dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=colour, width=3)
        if not rows:
            return
        x0, y0, w = 6, 6, 90
        dr.rectangle([x0 - 3, y0 - 3, x0 + 48 + w + 3, y0 + 14 * len(rows) + 1], fill=(0, 0, 0))
        for i, (who, ph) in enumerate(rows):
            y = y0 + 14 * i
            lit = ph * dustsim.REPEL_BAR_SECONDS < self.BEAT_FLASH
            colour = (0, 230, 255) if who == 'game' else (255, 230, 0)
            dr.text((x0, y), '%s %s' % ('*' if lit else ' ', who), fill=colour if lit else (200, 200, 200))
            dr.rectangle([x0 + 48, y + 2, x0 + 48 + w, y + 10], outline=(120, 120, 120))
            dr.rectangle([x0 + 48, y + 2, x0 + 48 + int(w * ph), y + 10], fill=colour)

    def update_info(self):
        fr = self.frame
        lines = ['%s | view: %s' % (self.src.status(), self.view)]
        if self.loading:
            lines.append('loading %s ...' % self.loading)
        if self.message and time.time() - self.message[0] < 6:
            lines.append(self.message[1])
        if fr is not None:
            fps = len(self.fps) / max(self.fps[-1] - self.fps[0], 1e-6) if len(self.fps) > 1 else 0
            border = fr.params[31] if fr.params is not None else float('nan')
            recent = [e for e in self.events if time.time() - e[0] < 8]
            if self.view == 'engine texture':
                import engine_textures
                lines.append('engine texture: %s' % engine_textures.LABELS.get(self.texture, self.texture))
            lines.append('tick %d | viewer %.1f fps | border water level %.2f | water %.0f, lava %.0f in total | terrain changes outside the sim (8 s): %d lowered, %d raised (D)' % (
                fr.tick, fps, border, fr.water.sum(), fr.lava.sum(), sum(e[4] < 0 for e in recent), sum(e[4] > 0 for e in recent)))
            if self.mouse is not None:
                r, c = self.idx_r[self.mouse], self.idx_c[self.mouse]
                if fr.lava[r, c] > 0:
                    fluid = 'lava %.2f at %.0f' % (fr.lava[r, c], fr.temperature[r, c] * 8)   # temperature shown x 8
                elif fr.water[r, c] > 0:
                    fluid = 'water %.2f, sediment %.3f' % (fr.water[r, c], fr.sediment[r, c])
                else:
                    fluid = 'dry'
                lines.append('col %d row %d | ground %.2f (soft %.2f, hard %.2f) | %s | outflow L %.2f R %.2f U %.2f D %.2f' % (
                    c, r, fr.ground[r, c], fr.soft[r, c], fr.ground[r, c] - fr.soft[r, c], fluid, *fr.flux[:, r, c]))
                if self.view == 'engine texture' and self.tex_read is not None:
                    lines.append('texture here: ' + self.tex_read(r, c))
                oth = getattr(fr, 'other', None)
                if isinstance(self.src, CompareSource) and oth is not None:
                    g, m = (fr, oth) if getattr(fr, 'role', '') == 'game' else (oth, fr)
                    lines.append('model - game here: water %+.3f, lava %+.3f, ground %+.3f' % (
                        m.water[r, c] - g.water[r, c], m.lava[r, c] - g.lava[r, c], m.ground[r, c] - g.ground[r, c]))
                ex = getattr(self.src, 'explained', None)
                if self.view == 'unexplained changes' and ex is not None:
                    lines.append('unexplained at this cell (tick %d): ground %+.4f, fluid %+.4f' % (ex['tick'], ex['dT'][r, c], ex['dF'][r, c]))
        text = '\n'.join(lines)
        if text != self.info.cget('text'):
            self.info.configure(text=text)

    FRAME = 1 / 30                               # target redraw interval (the model ticks 31 times a second)

    def mark(self, stage):
        if self.prof is not None:
            self.prof.mark(stage)

    def tick(self):
        t_start = time.perf_counter()
        if self.prof is not None:
            self.prof.start()
        res, self.loaded = self.loaded, None
        if res is not None:                      # a background load finished
            label, self.loading = self.loading, None
            if isinstance(res, BaseException):
                self.say('could not load %s: %s' % (label, res))
            else:
                self.set_source(res)
                self.say('loaded %s' % label)
        if getattr(self, 'pending_takeover', None):
            self.try_takeover()
        self.paint()
        self.mark('load/paint')
        src = self.src
        if isinstance(src, ModelSource) and not src.totems and src.label.startswith('from live') \
                and self.live is not None and getattr(self.live, 'totems', None):
            src.adopt_totems(self.live.totems)
            self.dirty = True
        if not self._reader_thread:
            self._read_once()
            self.mark('read frame (Tk)')
        while self._fresh:                       # new frames: terrain-change markers
            fr = self._fresh.popleft()
            now = time.time()
            self.events = [e for e in self.events if now - e[0] < 8] + [(now,) + e for e in fr.terrain_events]
        ex = getattr(self.src, 'explained', None)
        if self.view == 'unexplained changes':
            now = time.time()
            decay = 0.5 ** ((now - self.acc_time) / 1.5)
            self.acc_time = now
            new = ex if ex is not None and ex['tick'] != self.acc_tick else None
            if new is not None:
                self.acc_tick = new['tick']
            parts = {'f_up': lambda e: np.maximum(e['dF'], 0), 'f_down': lambda e: np.maximum(-e['dF'], 0),
                     't_up': lambda e: np.maximum(e['dT'], 0), 't_down': lambda e: np.maximum(-e['dT'], 0)}
            for k, f in parts.items():
                cur = self.acc.get(k, np.zeros((N, N), np.float32)) * decay
                self.acc[k] = np.maximum(cur, f(new)) if new is not None else cur
            self.dirty = self.dirty or new is not None or any(a.max() > 1e-3 for a in self.acc.values())
        now = time.time()
        rate = self.flow_rate()
        self.flow_time += min(now - self.flow_clock, 0.25) * rate
        self.flow_clock = now
        if rate and ((self.flow_on and self.view == 'natural') or (self.view == 'engine texture' and self.texture in FLOW_TEXTURES))                 and now - self.flow_drawn > self.FRAME * 0.9:
            self.dirty = True                    # keep the flow texture moving (not while paused)
        sig = tuple(id(getattr(self.src, k, None)) for k in ('sources', 'totems', 'other_modifiers'))
        if sig != getattr(self, '_drawn_sources', None):
            self._drawn_sources = sig
            self.dirty = True
        if self.highlight is not None:           # the Script tab's ring: redraw until it expires
            self.dirty = True
        self.mark('bookkeeping')
        img, self._rendered = self._rendered, None
        if img is not None:                      # the drawing thread finished a frame
            self.show(img)
            now = time.time()
            self.fps = [t for t in self.fps if now - t < 2] + [now]
            self.mark('Tk paste')
        if self.frame is not None and self.dirty:
            self.dirty = False
            self._render_req.set()               # drawn in App._render_loop
        self.update_slice()
        self.mark('slice')
        now = time.perf_counter()
        if now - getattr(self, '_text_time', 0.0) >= 0.1:   # panel + info text ~10 times a second (3-4 ms of Tk time)
            self._text_time = now
            self.panel.sync()
            self.mark('panel sync')
            self.update_info()
            self.mark('info text')
        if self.prof is not None:
            self.prof.end(self)
        spent = time.perf_counter() - t_start      # next frame FRAME after this one started
        self.root.after(max(1, int(1000 * (self.FRAME - spent))), self.tick)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--scale', type=int, default=2)
    ap.add_argument('--no-flip', dest='flip', action='store_false',
                    help='do not flip vertically (default: flipped, row 0 at the bottom, as in the game)')
    ap.add_argument('--rotate', type=int, default=0, help='rotate by N x 90 degrees')
    ap.add_argument('--model', metavar='MAP', help='run the Python model from this map file instead of reading the game')
    ap.add_argument('--villages', metavar='T:N,...', help='with --model: villages built over time for the level script, e.g. "0:0,200:1,900:3"')
    ap.add_argument('--progress', default='none', metavar='none|auto|PATH',
                    help="with --model: which totems have villages / repel songs: none (default, the level as shipped), from the player's save of this level (auto), or a given save")
    ap.add_argument('--profile', metavar='LOG', help='write per-stage frame timings to LOG every 5 s (FrameProfiler)')
    ap.add_argument('--profile-pan', action='store_true', help='with --profile: keep panning a 3x zoomed view, as a drag would')
    ap.add_argument('--fluid', choices=('off', 'game', 'model', 'gpu'),
                    help="water / lava / sand step at start (Model tab): model = CPU, gpu = CUDA (dustsim_gpu)")
    ap.add_argument('--plants', choices=('off', 'game', 'model', 'gpu'),
                    help="vegetation / fire step at start (Model tab): model = CPU, gpu = CUDA (ganja_gpu)")
    ap.add_argument('--village-damage', choices=('off', 'model'),
                    help="huts and village destruction (VILLAGE_STEP; default 'model')")
    ap.add_argument('--worms', choices=('off', 'model'),
                    help='worms / planters at start (Model tab): model = tools/creatures.py')
    ap.add_argument('--speed', type=int, choices=(0, 1, 2, 4), help='with --model: start at this model speed (0 = as fast as possible)')
    ap.add_argument('--quit-after', type=float, metavar='S', help='close the window after S seconds (for timing runs)')
    a = ap.parse_args()
    if a.fluid:
        if a.fluid == 'gpu' and gpu_status():
            sys.exit('--fluid gpu: ' + gpu_status())
        global FLUID_STEP
        FLUID_STEP = a.fluid
    if a.plants:
        if a.plants == 'gpu' and gpu_status():
            sys.exit('--plants gpu: ' + gpu_status())
        global VEGETATION_STEP
        VEGETATION_STEP = a.plants
    if a.worms:
        global CREATURE_STEP
        CREATURE_STEP = a.worms
    if a.village_damage:
        global VILLAGE_STEP
        VILLAGE_STEP = a.village_damage
    root = tk.Tk()
    import level_schedule
    vil = level_schedule.parse_villages(a.villages) if a.villages else None
    if a.model:
        src = model_from_map(a.model, vil, a.progress)
        if a.speed is not None:
            src.speed = a.speed
    else:
        try:
            src = LiveGame()
        except SystemExit as e:                  # no game / no level: start empty, load from the panel
            src = NoSource(str(e))
    app = App(root, src, a.scale, a.flip, a.rotate)
    if a.profile:
        app.prof = FrameProfiler(root, a.profile, pan=a.profile_pan)
    if a.quit_after:
        root.after(int(a.quit_after * 1000), root.destroy)
    root.mainloop()


if __name__ == '__main__':
    main()

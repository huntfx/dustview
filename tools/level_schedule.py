"""Run a From Dust level's script over time: which springs / lava vents / drains are on, with what
settings, and the tide's border sea level, tick by tick. Uses the decoded rules (findings/water-lava-sim.md,
"Where per-map sources and their timing are defined" and "Tides, waves and tsunamis").

What is modelled:
- rule lists (the level's top list and every Sequence, with their own clocks and looping); a rule arms
  once its clock passes Start, fires when all its conditions hold while clock < Start + Duration
  (Duration < 0: no deadline), once per run of its list;
- conditions: CreatedVillagesCount (`villages` over time), Population / PopulationUnder (`population`:
  number of humans), CheckVegetationNumberOnce (`vegetation`: cells covered by the counted species),
  RandomTime (random wait MinTime..MaxTime, seeded); every other condition (statue/village specific,
  knowledge, cinematics, ...) is False unless given in `conditions` (name -> function(t) or bool);
- effects: FluidGenerator (Type 1 changes generator #index, Type 0 spawns a new one; switches it on
  with the settings, moves it if a cell is given; after Duration >= 0 seconds switches it off), Tide
  (the border sea level cycle), Wave and Tsunami (edge profiles from the wave table, applied to the grid
  with dustsim.apply_edges), TerraForming (terrain brushes over time, tools/terraform.py: `brush_calls`
  each tick), Sequence, VolcanoChange* (tools/volcano.py: each volcano's phase cycle, its lava as a source,
  crater / ash brushes added to `brush_calls`), Cinematic (counted as ended after its Duration, for the
  CinematicEnd condition); everything else is logged as an event only;
- statue / player-action conditions through tools/script_conditions.py (`totems`, `flags`);
- generators: mode 0 off, 1/2 on, 3 sphere-power only (off here); a generator switched on fades in over
  100 ticks; stored height and height mode are carried for the bury rule (dustsim.bury_activity); a
  script move of a height-mode-0 generator resets its stored height to the ground there (if `ground`
  is passed to tick()).

Usage as a module:
    sch = LevelSchedule('ALPHA_Map10_FireAndWater', villages=lambda t: 1 if t > 120 else 0)
    for each tick: sch.tick(dt=1/31, ground=G['T']); sources = sch.sources(); border = sch.border_level
Command line (prints a timeline of state changes):
    python level_schedule.py ALPHA_Map11_Void [seconds=600] [--villages "0:0,200:1,900:3"]
"""
import os, random, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sav, sav_sources as ss

INGAME = os.path.join(ss.INSTALL, 'DUST', 'DustSave', 'Ingame')
TYPETEST = {'<=': lambda a, b: a <= b, '<': lambda a, b: a < b, '==': lambda a, b: a == b,
            '>': lambda a, b: a > b, '>=': lambda a, b: a >= b}
FADE_TICKS = 100
VOLCANO_STATES = {1: 'eruptive (lava)', 2: 'sleeping', 3: 'warning (10 s)', 4: 'explosive (crater, bombs, ash)'}
SIDE = {2: 0, 4: 1, 6: 2, 8: 3}                          # effect Direction -> wave manager edge (dustai jump tables)
_WAVE_TABLE = None


_TABLES = {}


def _table(name):
    """A 32 x 512 edge-profile table from Wor_BD00993D.lin.bf (cached in data/waves/): value = grey / 255,
    rows = animation frames in the TGA's stored order (stored bottom-up, so frame 0 is the image's bottom row)."""
    if name not in _TABLES:
        import numpy as np
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'waves', name)
        if not os.path.exists(p):
            import bf
            arc = os.path.join(ss.INSTALL, 'BinPC', 'Wor_BD00993D.lin.bf')
            e = [x for x in bf.read_index(arc) if x['name'] == name][0]
            os.makedirs(os.path.dirname(p), exist_ok=True)
            open(p, 'wb').write(open(arc, 'rb').read()[e['offset']:e['offset'] + e['size']])
        b = open(p, 'rb').read()
        px = np.frombuffer(b[18:18 + 512 * 32 * 4], np.uint8).reshape(32, 512, 4)[:, :, 2]
        _TABLES[name] = px.astype(np.float32) / np.float32(255)
    return _TABLES[name]


def wave_table():
    """Table of the Wave effect (wave_A.tga, TemplateID 0). Checked against the running game on Story 1
    (2026-11-27, compare mode with the game's running waves): stored order gives edge-water differences of
    median 0.58 / max 1.05, the image's top row first (used until then) median 9.1."""
    return _table('wave_A.tga')


def tsunami_table():
    """Table of the Tsunami effect: tsutsu.tga, not wave_A (the tsunami object looks its texture up in its own
    template list, dustai 0x1010C690 +0x438). Its frames ramp from 0.17 to 0.70 (frame 7) and fade to 0.01, so
    a tsunami builds up over ~9 s and dies away by its end. Checked live 2026-12-11 on Map 3 (column 476,
    amplitude 75, 40 s, every tick logged with tools/live_tsunami.py): the game's edge line minus sea level and
    waves matches amplitude x this table (same indexing as waves: frame = t / duration x 32, column j + 33) to a
    median 0.21 units per tick; wave_A was off by a median 17.8."""
    return _table('tsutsu.tga')


def add_wave_profile(profiles, side, amp, t, dur, tab=None):
    """Add one wave / tsunami at time t of its duration dur to profiles {side: 512 floats} (dustai
    0x10110E40 / 0x10110B40): phase = t / dur x 32, frame = min(int(phase), 30), buffer[j] += A x
    lerp(row f, row f+1, phase - f)[j + 33] for j < 446."""
    import numpy as np
    tab = wave_table() if tab is None else tab
    ph = t / dur * 32
    f = min(int(ph), 30)
    fr = np.float32(ph - f)
    row = tab[f, 33:479] + (tab[f + 1, 33:479] - tab[f, 33:479]) * fr
    buf = profiles.setdefault(side, np.zeros(512, np.float32))
    buf[:446] += np.float32(amp) * row


class Generator:
    def __init__(self, g):
        self.index = g['index']
        self.cls = g.get('cls')
        self.col, self.row = g['col'], g['row']
        self.size, self.rate = g['size'], g['rate']
        self.temperature, self.sediment = g['temperature'], g['sediment']
        self.mode = g['mode']
        self.z = g.get('height', 0.0)
        self.height_mode = g.get('height_mode', 2)
        w = g.get('world')                       # exact world position: the bury rule measures the ground there
        self.xy = (w[0], w[1]) if w else None    # (dustsim.ground_at); None = the cell centre
        self.fade = FADE_TICKS if self.mode in (1, 2) else 0

    def on(self):
        return self.mode in (1, 2)

    def as_source(self):
        f = min(1.0, self.fade / FADE_TICKS)
        return dict(col=self.col, row=self.row, radius=self.size / 2, rate=self.rate * f, sediment=self.sediment,
                    temperature=self.temperature, z=self.z, height_mode=self.height_mode, bury_threshold=5.0,
                    index=self.index, **({'x': self.xy[0], 'y': self.xy[1]} if self.xy else {}))


class RuleList:
    def __init__(self, data, playing=False):
        self.data = data
        self.duration, self.loops = data['duration'], bool(data['loops'])
        self.t = 0.0
        self.playing = playing
        self.rules = [dict(r=r, state=0, conds=None) for r in data['rules']]

    def restart(self):
        self.t = 0.0
        self.playing = True
        for x in self.rules:
            x['state'], x['conds'] = 0, None


class LevelSchedule:
    def __init__(self, level, villages=None, conditions=None, seed=1, border_level=None, population=None, vegetation=None):
        path = level if level.lower().endswith('.sav') else os.path.join(INGAME, level + '.sav')
        _, u = sav.read_sav(path)
        self.gens = {g['index']: Generator(g) for g in ss.generators(u)}
        self.spawned = []                                 # generators spawned by Type-0 effects
        self.root = RuleList(ss.find_root(u), playing=True)
        self.villages = villages or (lambda t: 0)
        self.population = population or (lambda t: 0)      # number of humans (dustai counts type 0x10080001)
        self.vegetation = vegetation or (lambda t: 0)      # cells covered by the counted plant species
        self.conditions = conditions or {}
        self.totems = lambda: []                          # statues as DustView keeps them (script_conditions)
        self.flags = set()                                # player actions: 'RitualCalled', 'IsMigrationDoorOpen', 'Knowledge:<id>'
        self.cinematics_ended = set()                     # CinematicIDs whose Cinematic effect has run its Duration
        self.cinematics = []                              # running cinematics: [id, seconds left]
        self.fire = lambda: None                          # True if anything burns (NoFireOnMap); None = unknown
        self.path_clear = None                            # f((col, row), (col, row)) -> bool for PathIsClear; None = unknown
        self.rng = random.Random(seed)
        self.time = 0.0
        self.active = []                                  # running effects: dict(effect, timer, target)
        self.events = []                                  # (time, text)
        import numpy as np                                # the level file's border sea level (ground + water at (5, 5))
        lay = lambda k: np.frombuffer(u[0x80 + k * 0x100000:0x80 + (k + 1) * 0x100000], np.float32).reshape(512, 512)
        self.level_border = float(lay(0)[5, 5] + lay(1)[5, 5])
        self.border_level = self.level_border if border_level is None else border_level
        self.tide = None
        self.waves = []                                   # active Wave / Tsunami objects
        self.profiles = {}                                # this tick's edge profiles {side: 512 floats}
        self.terraforms = []                              # running TerraForming effects (terraform.Terraform)
        self.brush_calls = []                             # this tick's terrain brushes (terraform.BrushCall)
        self.frame_clock = 0.0                            # the game's frame clock (brushes run per frame = per tick)
        self.lists = [self.root]
        import volcano                                    # volcanoes (tools/volcano.py, findings/volcanoes.md)
        self.volcanoes = volcano.volcanoes_from_level(u, lay(0), seed=seed)
        self.volcano_sources = []                         # this frame's lava from the volcanoes
        self.rains, self.rain_sources = [], []            # GlobalRain effects (tools/script_effects.py), this tick's rain
        self.cracks = []                                  # running Crack effects: ground writes, apply_grid(G) after the step
        self.repel_triggers = []                          # running RepelTrigger effects (forced_songs)
        self.render = [0]                                 # RenderParam: NN.mdf entries switched on, oldest first
        self.render_timed = []                            # [index, seconds left] of RenderParam effects with a Duration
        self.repel_power_given = 0                        # GiveRepelPower effects run (the model gives every totem both songs)
        self.animal_spawns = []                           # SpawnAnimal effects not yet taken by the model:
                                                          # dict(kind, col, row, count) (tools/creatures.py)
        self.villagers_plant = False                      # SpecieHumanMustModifyVegetation has fired: villages'
                                                          # wanderers paint type 5 (creatures.Wanderers)

    # ---------------------------------------------------------------- conditions
    def _cond_start(self, c):
        st = dict(c=c, t=0.0, done=False)
        if c['name'] == 'RandomTime':
            lo, hi = c.get('min_time', 0.0), c.get('max_time', 0.0)
            st['wait'] = self.rng.uniform(lo, hi) if hi > lo else lo
        return st

    def _cond_true(self, st, dt, t):
        c = st['c']
        name = c['name']
        if name == 'CreatedVillagesCount':
            return TYPETEST.get(c.get('test'), lambda a, b: False)(self.villages(t), c.get('villages', 0))
        if name == 'RandomTime':
            st['t'] += dt
            return st['t'] > st['wait']
        if name == 'CheckVegetationNumberOnce' and 'cells' in c:
            return self.vegetation(t) >= c['cells']
        if name == 'Population' and 'population' in c:
            return self.population(t) >= c['population']
        if name == 'PopulationUnder' and 'population' in c:
            return self.population(t) < c['population']
        if name in self.conditions:
            v = self.conditions[name]
            return bool(v(t) if callable(v) else v)
        import script_conditions
        state = dict(totems=self.totems(), villages=self.villages(t), population=self.population(t),
                     vegetation=self.vegetation(t), fire=self.fire(), flags=self.flags,
                     cinematics_ended=self.cinematics_ended, path_clear=self.path_clear)
        return bool(script_conditions.evaluate(c, state, st.setdefault('mem', {}), dt))

    # ---------------------------------------------------------------- effects
    def _log(self, text):
        self.events.append((self.time, text))

    def _target(self, e):
        if e.get('type') == 0:                            # spawn a new generator
            g = Generator(dict(index=-1 - len(self.spawned), col=e['col'] or 0, row=e['row'] or 0, size=e['size'],
                               rate=0.0, temperature=0.0, sediment=0.0, mode=0, height_mode=2))
            self.spawned.append(g)
            return g
        cls, idx = ss.handle_index(e['target'])
        return self.gens.get(idx)

    def _start_effect(self, e, ground):
        name = e['name']
        if name == 'Sequence':
            lst = RuleList(e)
            lst.restart()
            self.lists.append(lst)
            self._log('Sequence starts (%s)' % ('loops every %gs' % e['duration'] if e['loops'] else 'once'))
            return
        if name == 'FluidGenerator':
            g = self._target(e)
            if g is None:
                self._log('FluidGenerator target %s not in the level' % e['target'])
                return
            was_on = g.on()
            g.mode = 1
            g.temperature, g.sediment, g.rate, g.size = e['temperature'], e['sediment'], e['rate'], e['size']
            if e['col'] is not None and e['row'] is not None and 33 <= e['col'] < 479 and 33 <= e['row'] < 479:
                g.col, g.row = e['col'], e['row']
                g.xy = None                      # a script move puts it on the cell centre (dustai 0x10012EE0)
                if g.height_mode == 0 and ground is not None:
                    g.z = float(ground[g.row, g.col])
            if not was_on:
                g.fade = 0
            self._log('generator #%d ON at (%d,%d): rate %g radius %g %s%s' % (
                g.index, g.col, g.row, g.rate, g.size / 2, ('lava %g' % g.temperature) if g.temperature else 'water',
                '' if e['duration'] < 0 else ', off after %gs' % e['duration']))
            if e['duration'] >= 0:
                self.active.append(dict(e=e, timer=0.0, gen=g))
            return
        if name == 'Tide':
            h0 = self.border_level if self.border_level is not None else 0.0
            self.tide = dict(h0=h0, amp=e['amplitude'], high=e['high_duration'], low=e['low_duration'],
                             trans=e['transition_duration'], state=1, timer=0.0,
                             speed=-e['amplitude'] / e['transition_duration'])
            self._log('Tide starts: -%g over %gs, low %gs, rise %gs, high %gs' % (e['amplitude'], e['transition_duration'], e['low_duration'],
                                                                                  e['transition_duration'], e['high_duration']))
            return
        if name == 'Wave' and e.get('direction') in SIDE:
            self.waves.append(dict(kind='wave', side=SIDE[e['direction']], amp=e['amplitude'], dur=e['cycle_duration'],
                                   cycle=e['cycle'], t=0.0, life=e['duration'], age=0.0))
            self._log(ss.describe_effect(e, []))
            return
        if name in ('Tsunami', 'RandomTsunami') and e.get('direction') in SIDE:
            # the game has ONE tsunami object (wave manager +8, dustai 0x101110A0 / 0x10111110): a new Tsunami
            # restarts it with its own settings, and the End of any Tsunami action stops it (0x100A8800), so a
            # replaced tsunami's end also cuts the new one short
            old = [w for w in self.waves if w['kind'] == 'tsunami']
            stop = min([w.get('stop', w['dur']) - w['t'] for w in old] + [e['duration']])
            self.waves = [w for w in self.waves if w['kind'] != 'tsunami']
            self.waves.append(dict(kind='tsunami', side=SIDE[e['direction']], amp=e['amplitude'], dur=e['duration'],
                                   t=0.0, stop=stop))
            self._log(ss.describe_effect(e, []))
            return
        if name == 'TerraForming':
            import terraform
            tf = terraform.Terraform(e)
            self.terraforms.append(tf)
            f = tf.f
            self._log('TerraForming at col %d row %d: brush %d %s %s, size %d -> %d over %gs, curve %d' % (
                f['col'], f['row'], f['brush'], 'absolute' if f['mode'] else 'relative', 'add' if f['op'] else 'subtract',
                f['start_size'], f['end_size'], f['duration'], f['curve']))
            return
        if name.startswith('VolcanoChange'):
            v = next((v for v in self.volcanoes if v.id == e.get('target')), None)
            if v is None:
                self._log('%s: volcano %s not in the level' % (name, e.get('target')))
                return
            v.apply_effect(e)
            self._log('volcano %s: %s %s' % (v.id, name[13:], ('phase %d -> %gs' % (e['phase'], e['phase_duration']))
                                             if 'phase_duration' in e else e.get('phase', e.get('value', ''))))
            return
        if name in ('GlobalRain', 'Crack', 'RepelTrigger'):
            import script_effects
            if name == 'Crack' and ground is None:
                self._log('Crack (needs the ground: not simulated without a grid)')
                return
            obj = script_effects.make_effect(e, None if ground is None else dict(T=ground), self.rng)
            if obj is None:
                self._log('%s (not simulated)' % ss.describe_effect(e, []))
                return
            {'GlobalRain': self.rains, 'Crack': self.cracks, 'RepelTrigger': self.repel_triggers}[name].append(obj)
            if name == 'GlobalRain':
                self._log('GlobalRain: %g water per cell per second, sediment %g, for %gs' % (obj.quantity, obj.sediment, obj.duration))
            elif name == 'Crack':
                self._log('Crack at col %s row %s' % (e.get('col'), e.get('row')))
            else:
                self._log('RepelTrigger: %s song of every village forced on for %gs' % (obj.kind, obj.duration))
            return
        if name == 'RenderParam' and 'index' in e:
            self._render_param(e['index'], e['on'], e.get('duration', -1.0))
            return
        if name == 'SpecieHumanMustModifyVegetation':     # sets the villager species' flag for good (dustai
            self.villagers_plant = True                   # 0x100A76C0); 1 -> 5 within radius 9 on every level
            self._log('SpecieHumanMustModifyVegetation: villagers now turn type 1 into type 5 (modelled as wanderers)')
            return
        if name == 'GiveRepelPower':                      # every statue (0x10200007) learns repel water 0x10400009 and
            self.repel_power_given += 1                   # repel lava 0x1040000A (dustai 0x100A55D0); Story 13
            self._log('GiveRepelPower: every totem now knows both repel songs')
            return
        if name == 'SpawnAnimal' and 'species' in e:      # NbAnimals at one cell centre (dustai 0x100A75D0)
            import creatures
            kind = creatures.SPAWN_KIND.get(e['species'])
            if kind is not None:
                self.animal_spawns.append(dict(kind=kind, col=e['col'], row=e['row'], count=e['count']))
            self._log(ss.describe_effect(e, []))
            return
        if name == 'Cinematic':                           # no cinematics here: count it as ended after its Duration
            import script_conditions
            cid = script_conditions.cinematic_id(e)
            length = script_conditions.CINEMATIC_LENGTHS.get(cid, max(e.get('duration', 0.0), 0.0))
            if cid is not None:
                self.cinematics.append([cid, length])
            self._log('Cinematic %s (counted as ended after %gs%s)' % (
                cid, length, '' if cid in script_conditions.CINEMATIC_LENGTHS else ", the effect's Duration: length not measured"))
            return
        self._log('%s (not simulated)' % ss.describe_effect(e, []))

    def _render_param(self, index, on, duration=-1.0, elapsed=0.0):
        """RenderParam: switch entry `index` of the level's render-settings list (NN.mdf) on or off; with a
        Duration >= 0 an 'on' lasts that long. The newest entry switched on wins (its curves / fog; an entry
        without curves keeps the ones below it: flowtex.post_curves_for)."""
        self.render = [i for i in self.render if i != index]
        self.render_timed = [t for t in self.render_timed if t[0] != index]
        if on:
            self.render.append(index)
            if duration >= 0:
                self.render_timed.append([index, duration - elapsed])
        self._log('render settings entry %d %s%s' % (index, 'on' if on else 'off',
                                                      ' for %gs' % duration if on and duration >= 0 else ''))

    def _tick_render(self, dt):
        for t in self.render_timed:
            t[1] -= dt
        for t in [t for t in self.render_timed if t[1] <= 0]:
            self.render_timed.remove(t)
            self.render = [i for i in self.render if i != t[0]]
            self._log('render settings entry %d off (effect ended)' % t[0])

    def _tick_effects(self, dt):
        self._tick_render(dt)
        keep = []
        for a in self.active:
            a['timer'] += dt
            if a['timer'] >= a['e']['duration']:
                a['gen'].mode = 0
                self._log('generator #%d OFF (effect ended)' % a['gen'].index)
            else:
                keep.append(a)
        self.active = keep

    def _tick_tide(self, dt):
        td = self.tide
        if td is None:
            return
        lvl = self.border_level
        if td['state'] == 1:
            lvl += td['speed'] * dt
            low = max(0.0, td['h0'] - td['amp'])
            if low > lvl:
                lvl, td['state'], td['timer'] = low, 2, 0.0
        elif td['state'] == 2:
            td['timer'] += dt
            if td['timer'] > td['low']:
                td['timer'], td['speed'], td['state'] = 0.0, td['amp'] / td['trans'], 3
        elif td['state'] == 3:
            lvl += td['speed'] * dt
            if lvl > td['h0']:
                lvl, td['state'], td['timer'] = td['h0'], 4, 0.0
        elif td['state'] == 4:
            td['timer'] += dt
            if td['timer'] > td['high']:
                td['timer'], td['speed'], td['state'] = 0.0, -td['amp'] / td['trans'], 1
        self.border_level = max(lvl, 0.0)

    # ---------------------------------------------------------------- main loop
    def _tick_list(self, lst, dt, ground):
        if not lst.playing:
            return
        # The level's top list never ends: Story 9 and every challenge map store Duration 0 there (the
        # others -1) and their scripts still run in play.
        if lst is not self.root and lst.duration >= 0 and lst.t >= lst.duration:
            if lst.loops:
                lst.restart()
            else:
                lst.playing = False
                return
        t = lst.t
        for x in lst.rules:
            r = x['r']
            if x['state'] == 0:
                if t > r['start']:
                    x['state'] = 1
                    x['conds'] = [self._cond_start(c) for c in r['conditions']]
            elif x['state'] == 1:
                if t < r['start'] + r['duration'] or r['duration'] < 0:
                    if all(self._cond_true(st, dt, self.time) for st in x['conds']):
                        x['state'] = 3
                        for e in r['effects']:
                            self._start_effect(e, ground)
                else:
                    x['state'] = 2
        lst.t += dt

    def tick(self, dt=1 / 31, ground=None):
        for lst in list(self.lists):
            self._tick_list(lst, dt, ground)
        self.lists = [l for l in self.lists if l.playing or l is self.root]
        self._tick_effects(dt)
        for c in self.cinematics:
            c[1] -= dt
            if c[1] <= 0:
                self.cinematics_ended.add(c[0])
        self.cinematics = [c for c in self.cinematics if c[1] > 0]
        self._tick_tide(dt)
        self._tick_waves(dt)
        self._tick_terraforms(dt, ground)
        self.rain_sources = []
        for k, r in enumerate(self.rains):
            src = r.frame(dt)
            if src is not None:
                self.rain_sources.append(dict(src, z=0.0, height_mode=2, bury_threshold=5.0, index=-2000 - k))
        self.rains = [r for r in self.rains if not r.done]
        for r in self.repel_triggers:
            r.frame(dt)
        self.repel_triggers = [r for r in self.repel_triggers if not r.done]
        for g in list(self.gens.values()) + self.spawned:
            if g.on() and g.fade < FADE_TICKS:
                g.fade += 1
        self.time += dt

    def _tick_terraforms(self, dt, ground=None):
        """This tick's brush calls: one per running TerraForming effect for every game frame in the tick (the
        brushes run per frame; the game steps the simulation once per frame, so at dt = terraform.FRAME this
        is one call per effect per tick)."""
        import terraform
        self.brush_calls = []
        self.frame_clock += dt
        while self.frame_clock >= terraform.FRAME - 1e-9:    # (1e-9: no frame lost to rounding at dt = FRAME)
            self.frame_clock -= terraform.FRAME
            for tf in self.terraforms:
                c = tf.frame(terraform.FRAME)
                if c is not None:
                    self.brush_calls.append(c)
            self.terraforms = [tf for tf in self.terraforms if not tf.done]
            vs = []                                       # volcanoes: lava source + crater / ash brushes per frame
            for v in self.volcanoes:
                before = v.state
                srcs, brushes = v.frame(terraform.FRAME, None if ground is None else dict(T=ground), apply=False)
                vs += srcs
                self.brush_calls += brushes
                if v.state != before:
                    self._log('volcano %s: %s' % (v.id, VOLCANO_STATES.get(v.state, v.state)))
            self.volcano_sources = vs

    # ---------------------------------------------------------------- resuming a player's save
    def resume_from(self, save, ground=None):
        """Continue the script from a player's save (path or unpacked bytes) instead of from 0 s. The save
        holds the script with its runtime fields (level files have them empty): the level clock (root
        _Timer), each Sequence's clock and playing flag, each rule's _State (0 waiting, 1 armed, 2 expired,
        3 fired) and _VerificationTime (game time it fired), and each effect's _Timer (>= 0 while it runs).
        Restored: clocks, playing flags, rule states, running TerraForming effects (part-way), running Waves /
        Tsunamis, the Tide (fast-forwarded from its start). FluidGenerator effects are replayed in firing order
        (the save has no generator list: a timed effect that has ended leaves its generator off, a running
        one has it on). Returns the level time."""
        import terraform
        u = sav.read_sav(save)[1] if isinstance(save, str) else save
        sroot = ss.find_root(u)
        if sroot is None:
            raise ValueError('no script in the save')
        fired = []                                     # (verification time, effect) of fired rules' effects
        self.lists = [self.root]

        def load(lst, sdata):
            lst.t = max(sdata['timer'], 0.0)
            lst.playing = bool(sdata['playing']) or lst is self.root
            if len(lst.rules) != len(sdata['rules']):
                raise ValueError("the save's script does not match the level's")
            for x, sr in zip(lst.rules, sdata['rules']):
                x['state'] = sr['state'] if sr['state'] in (0, 1, 2, 3) else 0
                x['conds'] = [self._cond_start(c) for c in x['r']['conditions']] if x['state'] == 1 else None
                if x['state'] != 3:
                    continue
                for e in sr['effects']:
                    fired.append((sr['verification_time'], e))
                    if e['name'] == 'Sequence' and e['playing']:
                        sub = RuleList(e, playing=True)
                        load(sub, e)
                        self.lists.append(sub)
        load(self.root, sroot)
        self.time = max(sroot['timer'], 0.0)
        import volcano                                 # the save holds each volcano's phase, timers and factors
        saved = volcano.volcanoes_from_level(u, ground)
        if saved:
            self.volcanoes = saved
        running = lambda e: e.get('timer', -1) >= 0 and (e.get('duration', -1) < 0 or e['timer'] < e['duration'])
        for vt, e in sorted(fired, key=lambda x: x[0]):
            name, timer = e['name'], e.get('timer', -1)
            if name == 'Cinematic':                    # played before the save: counts as ended
                import script_conditions
                cid = script_conditions.cinematic_id(e)
                if cid is not None:
                    self.cinematics_ended.add(cid)
                continue
            if name == 'SpecieHumanMustModifyVegetation':   # a flag on the villager species, kept once set
                self.villagers_plant = True
                continue
            if name == 'GiveRepelPower':               # given before the save (the save's totems hold the songs too)
                self.repel_power_given += 1
                continue
            if name == 'RenderParam' and 'index' in e:
                if e.get('duration', -1) < 0:          # permanent switches: replay in firing order
                    self._render_param(e['index'], e['on'])
                elif running(e):
                    self._render_param(e['index'], e['on'], e['duration'], timer)
                continue
            if name == 'FluidGenerator':
                g = self._target(e)
                if g is None:
                    continue
                if running(e):
                    self._start_effect(e, ground)
                    if self.active and self.active[-1]['e'] is e:
                        self.active[-1]['timer'] = timer
                    g.fade = FADE_TICKS
                elif e['duration'] >= 0:
                    g.mode = 0
            elif not running(e):
                continue
            elif name == 'TerraForming':
                tf = terraform.Terraform(e)
                tf.elapsed = timer
                self.terraforms.append(tf)
            elif name in ('Wave', 'Tsunami', 'RandomTsunami'):
                self._start_effect(e, ground)
                w = self.waves[-1] if self.waves else None
                if w is not None:
                    w['age'] = timer
                    w['t'] = timer % w['dur'] if (w['kind'] == 'wave' and w['cycle']) else timer
            elif name == 'Tide':
                self.border_level = self.level_border     # the tide cycles about the level's own sea level
                self._start_effect(e, ground)
                for _ in range(int(timer * 31)):
                    self._tick_tide(1 / 31)
        self._log('script resumed from the save at %.0f s (%d sequences running, %d terraforming effects running)'
                  % (self.time, len(self.lists) - 1, len(self.terraforms)))
        return self.time

    def write_back(self, sources):
        """Copy what the model changed (stored height lowered by erosion) back into the generators."""
        by = {g.index: g for g in list(self.gens.values()) + self.spawned}
        for s in sources:
            g = by.get(s.get('index'))
            if g is not None and 'z' in s:
                g.z = s['z']

    def _tick_waves(self, dt):
        """Advance waves / tsunamis and build this tick's edge profiles (dustai 0x10110E40 / 0x10110B40):
        phase = t / duration x 32, frame = min(int(phase), 30), buffer[j] += A x lerp(row f, row f+1,
        phase - f)[j + 33] for j < 446; waves loop (t -= duration when Cycle), tsunamis play once."""
        import numpy as np
        self.profiles = {}
        if not self.waves:
            return
        tab, ttab = wave_table(), tsunami_table()
        keep = []
        for w in self.waves:
            if w['kind'] == 'wave':
                if w['life'] >= 0 and w['age'] >= w['life']:
                    continue
                w['age'] += dt
                if w['t'] >= w['dur']:
                    if not w['cycle']:
                        continue
                    w['t'] -= w['cycle'] * w['dur']
            elif w['t'] >= min(w['dur'], w.get('stop', w['dur'])):
                self._log('tsunami on edge %d ended' % w['side'])
                continue
            add_wave_profile(self.profiles, w['side'], w['amp'], w['t'], w['dur'], tab if w['kind'] == 'wave' else ttab)
            w['t'] += dt
            keep.append(w)
        self.waves = keep

    def sources(self):
        return [g.as_source() for g in list(self.gens.values()) + self.spawned if g.on() and g.rate != 0] +             [dict(s) for s in self.volcano_sources] + [dict(s) for s in self.rain_sources]

    def forced_songs(self):
        """Village songs a running RepelTrigger forces on ({'water'} / {'lava'}; dustsim.VillageRepels.forced)."""
        out = set()
        for r in self.repel_triggers:
            out |= r.forced
        return out

    def apply_grid(self, G):
        """Ground writes of running Crack effects on G in place (after the water step, like the brushes).
        Returns True if anything changed."""
        changed = False
        for c in self.cracks:
            changed = bool(c.frame(1 / 31, G)) or changed
        self.cracks = [c for c in self.cracks if not c.done]
        return changed


def parse_villages(spec):
    pts = sorted((float(a), int(b)) for a, b in (p.split(':') for p in spec.split(',')))
    return lambda t: max([v for s, v in pts if s <= t] or [0])


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    level, secs = args[0], float(args[1]) if len(args) > 1 else 600
    vil = parse_villages(sys.argv[sys.argv.index('--villages') + 1]) if '--villages' in sys.argv else (lambda t: 0)
    sch = LevelSchedule(level, villages=vil)
    n = int(secs * 31)
    last_tide = None
    for k in range(n):
        sch.tick()
        if sch.tide is not None and sch.tide['state'] != last_tide:
            last_tide = sch.tide['state']
            sch._log('tide state %d, border level %.2f' % (last_tide, sch.border_level))
    for t, text in sch.events:
        print('%7.1fs  %s' % (t, text))
    print('at %gs: %d sources on' % (secs, len(sch.sources())))
    for s in sch.sources():
        print('   #%d (%d,%d) rate %+.3f radius %g %s' % (s['index'], s['col'], s['row'], s['rate'], s['radius'], 'lava %g' % s['temperature'] if s['temperature'] else 'water'))


if __name__ == '__main__':
    main()

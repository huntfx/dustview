"""Read the level script's running effects from the running game (read-only).

DustManager [0x1017989C + delta] -> +0x28 sequence manager -> +0x18 array of running script actions,
+0x1C count (delta = dustai's relocation, live_generators.dustai_delta). Each action: vtable, +0x08 class
name, +0x0C Duration, +0x10 _Timer (seconds it has run); class fields from each action's serializer
(vtable slot 10): see findings/water-lava-sim.md "Reading running script effects from the live game".
Used by DustView's compare mode to give the model the same TerraForming brushes and edge waves as the game.
Reader.script() reads the whole level script as the game runs it (level time, every rule list's clock, each
rule's state and firing time); level_for() finds its level file and apply_live() lays the state onto a
level_schedule.LevelSchedule for DustView's Script tab (live game and compare mode).

Usage: python live_script.py          (prints the running actions once a second)
       python live_script.py script   (prints the whole script with rule states once)
       python live_script.py tide     (prints the tide's state once a second)
"""
import os, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import live_generators

DUSTMANAGER = 0x1017989C
VTABLES = {0x10160EB8: 'TerraForming', 0x1015F468: 'Wave', 0x10160FD0: 'Tsunami', 0x1015F288: 'Tide'}
# DustAi::SpecieFluid (the fluid manager, holds the tide): vtables at +0 and +4, written by its constructor
# 0x100F97D0 (more at +0x14, +0x24, +0x28); slot 12 of the first is the save function 0x100FB520.
FLUID_MANAGER_VTABLES = (0x10165240, 0x10165234)


class Reader:
    def __init__(self, p, delta=None):
        self.p = p
        self.delta = live_generators.dustai_delta(p) if delta is None else delta
        self.vt = {v + self.delta: n for v, n in VTABLES.items()}

    def _u(self, a):
        return struct.unpack('<I', self.p.read(a, 4))[0]

    def running(self):
        """The running actions this moment: dicts with name, address, duration, timer and the class fields
        (TerraForming in terraform.effect_fields' names, Wave / Tsunami / Tide in sav_sources.effect's)."""
        p = self.p
        G = self._u(DUSTMANAGER + self.delta)
        seq = self._u(G + 0x28)
        arr, n = struct.unpack('<2I', p.read(seq + 0x18, 8))
        if not 0 <= n <= 256:
            return []
        ptrs = struct.unpack('<%dI' % n, p.read(arr, 4 * n)) if n else ()
        out = []
        for a in ptrs:
            raw = p.read(a, 0x58)
            if not raw or len(raw) < 0x58:
                continue
            name = self.vt.get(struct.unpack_from('<I', raw, 0)[0])
            if name is None:
                continue
            dur, timer = struct.unpack_from('<2f', raw, 0x0C)
            d = dict(name=name, address=a, duration=dur, timer=timer)
            u = lambda o: struct.unpack_from('<I', raw, o)[0]
            f = lambda o: struct.unpack_from('<f', raw, o)[0]
            if name == 'TerraForming':
                d.update(col=u(0x1C), row=u(0x20), soft=u(0x24), brush=u(0x28), start_size=u(0x30), end_size=u(0x34),
                         angle=f(0x3C), mode=u(0x48), op=u(0x4C), curve=u(0x54))
            elif name == 'Wave':
                d.update(template=u(0x1C), amplitude=f(0x20), direction=u(0x24), cycle=u(0x28), cycle_duration=f(0x2C))
            elif name == 'Tsunami':
                d.update(template=u(0x1C), amplitude=f(0x20), direction=u(0x24), village_protection=u(0x28))
            elif name == 'Tide':
                d.update(amplitude=f(0x1C), high_duration=f(0x20), low_duration=f(0x24), transition_duration=f(0x28))
            out.append(d)
        return out


    def others(self):
        """The running actions of every other class (FluidGenerator, Cinematic, Tuto, ...): dicts with
        name, address, duration, timer (class name from the action's +0x08 string)."""
        p = self.p
        G = self._u(DUSTMANAGER + self.delta)
        seq = self._u(G + 0x28)
        arr, n = struct.unpack('<2I', p.read(seq + 0x18, 8))
        if not 0 <= n <= 256:
            return []
        out = []
        for a in (struct.unpack('<%dI' % n, p.read(arr, 4 * n)) if n else ()):
            raw = p.read(a, 0x14)
            if not raw or len(raw) < 0x14 or struct.unpack_from('<I', raw, 0)[0] in self.vt:
                continue
            dur, timer = struct.unpack_from('<2f', raw, 0x0C)
            out.append(dict(name=self._name(struct.unpack_from('<I', raw, 8)[0]), address=a, duration=dur, timer=timer))
        return out

    # ------------------------------------------------------------------ the tide (fluid manager)
    _fluid = ()

    def find_fluid_manager(self):
        """Look up the fluid manager objects (DustAi::SpecieFluid) by their vtables (~2 s memory scan; run it
        off the UI thread, again after a level change). Two match: the class default (all tide fields 0)
        and the level's own; tide() picks the one with a tide running."""
        self._fluid = tuple(self.p.find(struct.pack('<2I', *(v + self.delta for v in FLUID_MANAGER_VTABLES))))
        return self._fluid

    def tide(self):
        """The game's tide this moment, as level_schedule keeps it (h0 high level, amp, high / low / trans
        durations, state 1 falling / 2 low / 3 rising / 4 high, timer = seconds in state 2 / 4, speed per
        second) plus level = the current border sea level; None without a running tide. Fields from the
        tide setup 0x100A7DD0 and per-frame state machine 0x100FC60C (findings/water-lava-sim.md "Tides")."""
        want = struct.pack('<2I', *(v + self.delta for v in FLUID_MANAGER_VTABLES))
        for a in self._fluid:
            if self.p.read(a, 8) != want:          # freed / reused: find_fluid_manager() again on a level change
                continue
            raw = self.p.read(a + 0x4C4, 0x28)
            if not raw or len(raw) < 0x28:
                continue
            amp, high, low, trans, speed, timer, h0, level = struct.unpack_from('<8f', raw, 0)
            state = struct.unpack_from('<I', raw, 0x20)[0]
            if 1 <= state <= 4 and trans > 0:
                return dict(h0=h0, amp=amp, high=high, low=low, trans=trans, state=state, timer=timer,
                            speed=speed, level=level, address=a)
        return None

    # ------------------------------------------------------------------ the whole script (rule lists)
    def _name(self, a):
        """A class-name string (static in dustai, so cached by address)."""
        c = self.__dict__.setdefault('_names', {})
        if a not in c:
            raw = self.p.read(a, 48) if a else None
            c[a] = raw.split(b'\0')[0].decode('latin1') if raw else '?'
        return c[a]

    def script(self):
        """The level script as the game runs it now: the root rule list ("GlobalSequence", sequence manager
        +0x10) with every Sequence's own list inside, or None. List: timer (its clock; the root's = level
        time), duration, playing, loops, rules. Rule: id (ObjectId, as in the level file), start, duration,
        state (0 waiting, 1 armed, 2 expired, 3 fired), vtime (level time it fired), conds (class names),
        effects (name, duration, timer, list = a Sequence's own list). Layouts from the serializers
        0x10099490 (rule) and 0x100A08E0 (list); findings/script-effects.md "Reading the script live"."""
        G = self._u(DUSTMANAGER + self.delta)
        seq = self._u(G + 0x28)
        root = self._u(seq + 0x10)
        return self._list(root, 0) if root else None

    def _list(self, L, depth):
        p = self.p
        raw = p.read(L, 0x20)
        if not raw or len(raw) < 0x20 or depth > 16:
            return None
        rp, n = struct.unpack_from('<2I', raw, 0x08)
        timer, dur = struct.unpack_from('<2f', raw, 0x14)
        flags = struct.unpack_from('<I', raw, 0x1C)[0]
        if not 0 <= n <= 1024:
            return None
        rules = []
        for R in (struct.unpack('<%dI' % n, p.read(rp, 4 * n)) if n else ()):
            b = p.read(R, 0x4C)
            if not b or len(b) < 0x4C:
                return None
            cp, cn = struct.unpack_from('<2I', b, 0x0C)
            ep, en = struct.unpack_from('<2I', b, 0x20)
            start, rdur = struct.unpack_from('<2f', b, 0x2C)
            state = struct.unpack_from('<I', b, 0x34)[0]
            vtime = struct.unpack_from('<f', b, 0x44)[0]
            oid = struct.unpack_from('<I', b, 0x48)[0]
            if cn > 64 or en > 256:
                return None
            conds = [self._name(self._u(c + 0x0C)) for c in (struct.unpack('<%dI' % cn, p.read(cp, 4 * cn)) if cn else ())]
            effects = []
            for e in (struct.unpack('<%dI' % en, p.read(ep, 4 * en)) if en else ()):
                eb = p.read(e, 0x20)
                if not eb or len(eb) < 0x20:
                    continue
                name = self._name(struct.unpack_from('<I', eb, 8)[0])
                edur, etimer = struct.unpack_from('<2f', eb, 0x0C)
                sub = self._list(struct.unpack_from('<I', eb, 0x1C)[0], depth + 1) if name == 'Sequence' else None
                effects.append(dict(name=name, duration=edur, timer=etimer, list=sub))
            rules.append(dict(id='%08X' % oid, start=start, duration=rdur, state=state, vtime=vtime, conds=conds,
                              effects=effects))
        return dict(address=L, timer=timer, duration=dur, playing=bool(flags & 1), loops=bool(flags & 2), rules=rules)


# ---------------------------------------------------------------------- matching the live script to a level file
_LEVEL_IDS = None


def level_for(script):
    """The level file (name without .sav, in level_schedule.INGAME) whose top-level rule IDs are the live
    script's, or None. The index of all level files is built on first use (~2-3 s)."""
    global _LEVEL_IDS
    import level_schedule, sav, sav_sources as ss
    if _LEVEL_IDS is None:
        idx = {}
        for f in sorted(os.listdir(level_schedule.INGAME)):
            if not f.lower().endswith('.sav'):
                continue
            try:
                root = ss.find_root(sav.read_sav(os.path.join(level_schedule.INGAME, f))[1])
            except Exception:
                continue
            if root:
                idx.setdefault(tuple(r['id'] for r in root['rules']), f[:-4])
        _LEVEL_IDS = idx
    return _LEVEL_IDS.get(tuple(r['id'] for r in script['rules'])) if script else None


def apply_live(sch, script, running=(), others=(), border_level=None, tide=None):
    """Lay the game's script state onto `sch` (a level_schedule.LevelSchedule of the same level file), for
    DustView's Script tab: level time, each list's clock / playing flag, each rule's state, the events of
    fired rules (at the level time they fired) and the running actions (TerraForming, waves, tsunamis, the
    rest by name), and the tide (Reader.tide(): state and timer from the game's fluid manager, for the
    Script tab's tide graph). Nothing is simulated: the schedule is only a container for the game's state.
    Returns False if the live script does not match the level file (then nothing is trusted)."""
    import types, level_schedule as ls, sav_sources as ss
    sch.live = True
    sch.time = max(script['timer'], 0.0)
    if border_level is not None:
        sch.border_level = border_level
    if tide is not None:
        sch.border_level = tide['level']       # the fluid manager's own copy (the parameter follows it)
    lists, events, ok = [], [], [True]

    def pair(lst, live):
        lst.t = max(live['timer'], 0.0)
        lst.playing = live['playing'] or lst is sch.root
        if lst.playing:
            lists.append(lst)
        if len(lst.rules) != len(live['rules']):
            ok[0] = False
            return
        for x, lr in zip(lst.rules, live['rules']):
            r = x['r']
            if r['id'] != lr['id']:
                ok[0] = False
                return
            x['state'], x['vtime'] = lr['state'], lr['vtime']
            x['conds'] = [dict(c=c, t=0.0, live=n) for c, n in zip(r['conditions'], lr['conds'] + [None] * 64)] \
                if lr['state'] == 1 else None
            if lr['state'] == 3:
                for e in r['effects']:
                    events.append((lr['vtime'], 'Sequence starts' if e['name'] == 'Sequence' else ss.describe_effect(e, [])))
            subs = x.setdefault('subs', {})
            for i, (e, le) in enumerate(zip(r['effects'], lr['effects'])):
                if e['name'] == 'Sequence' and le['name'] == 'Sequence' and le['list'] is not None:
                    sub = subs.get(i)
                    if sub is None:
                        sub = subs[i] = ls.RuleList(e)
                    pair(sub, le['list'])

    pair(sch.root, script)
    sch.lists = lists
    events.sort(key=lambda ev: ev[0])
    sch.events = events
    sch.terraforms, sch.waves, sch.active = [], [], []
    sch.tide = None if tide is None else {k: v for k, v in tide.items() if k not in ('level', 'address')}
    sch.others = []
    for d in running:
        n = d['name']
        if n == 'TerraForming':
            T = d['duration'] if d['duration'] > 0 else 1.0
            sch.terraforms.append(types.SimpleNamespace(f=dict(d, duration=T), elapsed=d['timer'], T=T))
        elif n == 'Wave':                          # as the model keeps them: time within the cycle, cycle length
            cyc = d['cycle_duration'] if d['cycle_duration'] > 0 else 1.0
            sch.waves.append(dict(kind='wave', side=ls.SIDE.get(d['direction'], d['direction']), amp=d['amplitude'],
                                  t=d['timer'] % cyc if d['cycle'] else d['timer'], dur=cyc))
        elif n == 'Tsunami':
            sch.waves.append(dict(kind='tsunami', side=ls.SIDE.get(d['direction'], d['direction']),
                                  amp=d['amplitude'], t=d['timer'], dur=d['duration']))
        elif n == 'Tide':
            if tide is not None:                   # shown as the tide row (with its graph) instead
                continue
            sch.others.append(dict(name='Tide: -%g over %gs, low %gs, high %gs' % (
                d['amplitude'], d['transition_duration'], d['low_duration'], d['high_duration']),
                timer=d['timer'], duration=d['duration']))
        else:
            sch.others.append(dict(name=n, timer=d['timer'], duration=d['duration']))
    sch.others += [dict(o) for o in others]
    return ok[0]


def main():
    import memscan
    sys.stdout.reconfigure(encoding='utf-8')
    r = Reader(memscan.Proc())
    if sys.argv[1:] == ['tide']:                   # the fluid manager's tide fields
        r.find_fluid_manager()
        while True:
            t = r.tide()
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items()} if t else 'no tide running', flush=True)
            time.sleep(1)
    if sys.argv[1:] == ['script']:                 # the whole script once, as a tree
        s = r.script()
        print('level file:', level_for(s), '| level time %.2f' % s['timer'])

        def show(lst, ind):
            print('%slist t %.2f dur %g %s%s' % (ind, lst['timer'], lst['duration'], 'playing' if lst['playing'] else 'stopped',
                                                ', loops' if lst['loops'] else ''))
            for x in lst['rules']:
                print('%s  rule %s start %g dur %g state %d fired %.2f conds %s: %s' % (
                    ind, x['id'], x['start'], x['duration'], x['state'], x['vtime'], x['conds'],
                    ', '.join(e['name'] for e in x['effects'])))
                for e in x['effects']:
                    if e['list']:
                        show(e['list'], ind + '    ')
        show(s, '')
        return
    while True:
        for d in r.running() + r.others():
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items() if k != 'address'})
        print('-')
        time.sleep(1)


if __name__ == '__main__':
    main()

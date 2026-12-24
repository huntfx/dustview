"""List the fluid generators (springs, lava vents, drains) of the running From Dust level (read-only).

Finds dustai's load address (it is relocated: e.g. +0x1660000 from its preferred base 0x10000000),
then every object whose vtable is the generator class (preferred VA 0x1015A4D8), and prints its
runtime fields (offsets from dustai's field registration at 0x10066080 and the update code):
  +0x1E8 m_size (diameter), +0x1EC m_quantity, +0x1F0 m_temperature (editor), +0x1F4 m_sediment %,
  +0x1F8 m_quantityPerFrame (rate), +0x1FC m_buryTresholhd, +0x200 m_geiser (a reference, not a bool),
  +0x208 Mode (0 off, 1 in game, 2 in game + sandbox, 3 sphere power only), +0x20C switched on,
  +0x1D8 height mode (base entity: 0 stored height +0x1DC, only lowered by erosion; 1 surface + offset;
  2 follows the surface, so never buried), +0x214 fade-in length (ticks), +0x218 fade-in counter, +0x21C activity (1 = free, 0 = buried).
The object with mode 0 and rate 0.667 / size 5 that is in no map's list is the class default.

Usage: .venv/Scripts/python tools/live_generators.py
"""
import os, struct, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, xref

DLL = r'D:\Games\Steam\steamapps\common\From Dust\AInative\bin\dll\dustai.win32.f.dll'
GENERATOR_VTABLE = 0x1015A4D8
MODES = {0: 'off', 1: 'in game', 2: 'in game + sandbox', 3: 'sphere power only'}


def dustai_delta(p):
    """Relocation of dustai in the running game (actual address - preferred address)."""
    d = open(DLL, 'rb').read()
    base, secs = xref.sections(d)
    marker = b'DustAi::GameSceneManager\0'
    va = xref.off2va(base, secs, d.find(marker))
    for h in p.find(marker):
        delta = h - va
        if p.find(struct.pack('<I', GENERATOR_VTABLE + delta)):
            return delta
    raise SystemExit('dustai not found in the game process')


def generators(p, delta=None):
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for a in p.find(struct.pack('<I', GENERATOR_VTABLE + delta)):
        g = read_generator(p, a)
        if g is not None:
            out.append(g)
    return out


def read_generator(p, a):
    """Runtime fields of the generator object at address a (None if it does not look like one)."""
    raw = p.read(a, 0x220)
    if raw is None or len(raw) < 0x220:
        return None
    size, qty, temp, sed = struct.unpack_from('<4i', raw, 0x1E8)
    rate, bury = struct.unpack_from('<2f', raw, 0x1F8)
    geiser, _, mode, on = struct.unpack_from('<4I', raw, 0x200)
    fade_len, fade, activity = struct.unpack_from('<3f', raw, 0x214)
    height_mode = struct.unpack_from('<I', raw, 0x1D8)[0]
    stored_z = struct.unpack_from('<f', raw, 0x1DC)[0]
    if not (0 <= size <= 128 and mode <= 3 and on <= 1 and abs(rate) < 1000):
        return None                                 # stray match, not an object
    return (dict(address=hex(a), size=size, radius=size / 2, quantity=qty, temperature_editor=temp,
                    temperature=temp / 8, sediment=sed / 100, rate=rate, bury_threshold=bury,
                    geiser=hex(geiser), mode=mode, on=on, fade=fade, fade_length=fade_len, activity=activity,
                    height_mode=height_mode, stored_z=stored_z))


# ---------------------------------------------------------------- the simulator's per-tick modifier list
# Every tick the game clears and refills a list of 36-byte entries that the simulation applies:
#   u32 type (ISimulatorWaterConst::tModifier: 0 fluid source, 1 RepulseFluid, 2 HardGround, 3 SoftGround,
#   4 RemoveWater (fire trees, Map 6), 5 AddWater, 6 RemoveLava, 7 AddLava), f32 col, f32 row, f32 radius, f32 ?,
#   f32 amount (fluid per cell this tick, after burying / fade-in / Jellify; negative = drain),
#   f32 ? (+-1 on type 1), f32 sediment fraction, f32 temperature (internal; > 0 = lava)
# held by a vector {u32 data pointer, u32 count, u32 capacity}. Found 2026-11-13 on Map 10: the count
# goes 0 -> full once per tick and stays full for most of it.
ENTRY = 36


def _valid_entry(raw, o):
    t = struct.unpack_from('<I', raw, o)[0]
    col, row, rad = struct.unpack_from('<3f', raw, o + 4)
    return 0 <= t <= 7 and 0 <= col < 512 and 0 <= row < 512 and col == int(col) and row == int(row) and 0 < rad < 64


_HINT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data', 'live', 'modifier_list_address.txt')


def valid_modifier_list(p, vec):
    """Does `vec` look like the per-tick modifier vector {ptr, count, capacity}? Count <= capacity <= 4096 and
    the entries in use (or, with count 0 as while paused, the first one in the buffer) are valid."""
    try:
        hdr = p.read(vec, 12)
        if hdr is None:
            return False
        ptr, n, cap = struct.unpack('<3I', hdr)
        if not (0 < cap <= 4096 and n <= cap and ptr):
            return False
        raw = p.read(ptr, ENTRY * max(n, 1))
        return raw is not None and all(_valid_entry(raw, ENTRY * k) for k in range(max(n, 1)))
    except Exception:
        return False


def known_modifier_list(p):
    """The address remembered from an earlier search (it stayed at 0x7ED70124 across levels and game restarts
    on 2026-11-18), if it still checks out; else None."""
    try:
        for line in open(_HINT_FILE, encoding='utf-8'):
            vec = int(line.split()[0], 16)
            if valid_modifier_list(p, vec):
                return vec
    except (OSError, ValueError, IndexError):
        pass
    return None


def remember_modifier_list(vec):
    try:
        os.makedirs(os.path.dirname(_HINT_FILE), exist_ok=True)
        open(_HINT_FILE, 'w', encoding='utf-8').write('%08X  per-tick modifier list vector (found by find_modifier_list)\n' % vec)
    except OSError:
        pass


def find_modifier_list(p, gens):
    """Address of the vector {ptr, count, capacity} (or None). Locates one entry by a generator running at
    full strength (radius, 0, rate), walks back to the array start, then finds the pointer to it."""
    for g in gens:
        if g['mode'] == 0 or g['activity'] < 1:
            continue
        for a in p.find(struct.pack('<3f', g['radius'], 0.0, g['rate'])):
            start = a - 12                                   # entry: type, col, row, radius, 0, rate
            raw = p.read(start - ENTRY * 64, ENTRY * 65)
            if raw is None or not _valid_entry(raw, ENTRY * 64):
                continue
            k = 64
            while k > 0 and _valid_entry(raw, ENTRY * (k - 1)):
                k -= 1
            first = start - ENTRY * (64 - k)
            for v in p.find(struct.pack('<I', first)):
                n, cap = struct.unpack('<2I', p.read(v + 4, 8))
                if n <= cap <= 4096 and cap > 0:
                    return v
    return None


def read_modifier_list(p, vec, settle=0.03, last_tick=False):
    """Current entries of the modifier list as dicts. Waits (up to `settle` s) for the refill to finish:
    reads until the count has stopped changing and is not 0.
    last_tick: if the count is 0 (the game empties the list after each tick, so it stays 0 while the game is
    paused), read the entries still in the buffer instead: the last tick's list (contiguous valid entries up
    to the capacity; a longer older list could leave extra stale entries behind it). Use only when paused."""
    import time
    t0, last = time.time(), None
    ptr, n, cap = struct.unpack('<3I', p.read(vec, 12))
    while time.time() - t0 < settle:
        ptr, n, cap = struct.unpack('<3I', p.read(vec, 12))
        if n and n == last:
            break
        last = n
        time.sleep(0.001)
    if not n and last_tick and 0 < cap <= 4096:
        raw = p.read(ptr, ENTRY * cap)
        while raw is not None and n < cap and _valid_entry(raw, ENTRY * n):
            n += 1
    if not n or n > 4096:
        return []
    raw = p.read(ptr, ENTRY * n)
    if raw is None:
        return []
    out = []
    for k in range(n):
        t = struct.unpack_from('<I', raw, ENTRY * k)[0]
        f = struct.unpack_from('<8f', raw, ENTRY * k + 4)
        out.append(dict(type=t, col=f[0], row=f[1], radius=f[2], f3=f[3], amount=f[4], f5=f[5], sediment=f[6], temperature=f[7]))
    return out


# ---------------------------------------------------------------- the manager's cell lists (findings/ground-writers.md)
DUST_MANAGER = 0x1017989C            # DustManager pointer; [+0x2C] = the cell-list manager M (whose +0x11C is the
                                     # per-tick modifier list's {ptr, count, cap}, the `vec` above)
# M + offset -> (name, value format); entries (u32 col, u32 row, value), 12 bytes; vector {?, ptr, count, cap}.
# The manager's update (dustai 0x100DC610) writes them into the grid in this order and then empties every list.
CELL_LISTS = ((0x38, 'sand', 'f'), (0x48, 'ground', 'f'), (0x58, 'fluid', 'f'), (0x68, 'comp3', 'f'),
              (0x78, 'comp3b', 'f'), (0x08, 'plant', 'I'), (0x18, 'vegtime', 'I'), (0x28, 'firetime', 'I'))
RING_LIST = 0x128                    # 20-byte entries {u32 col, u32 row, f32 amount, i32 radius, i32 mode} (Vestiges)
CELL_LIST_MAX = 20000


def cell_manager(p, delta, vec=None):
    """Address of the cell-list manager M: [[DustManager] + 0x2C], or vec - 0x11C from the modifier list's vector."""
    if delta is not None:
        try:
            g = struct.unpack('<I', p.read(DUST_MANAGER + delta, 4))[0]
            m = struct.unpack('<I', p.read(g + 0x2C, 4))[0] if g else 0
            if m:
                return m
        except Exception:
            pass
    return vec - 0x11C if vec is not None else None


def read_cell_lists(p, M):
    """The manager's cell lists as they are now: {name: [(col, row, value), ...]} in push order (only non-empty
    lists), plus 'ring': [(col, row, amount, radius, mode), ...]. The game empties them every frame, so poll."""
    hdr = p.read(M, 0x140)
    if hdr is None:
        return {}
    out = {}
    for off, name, fmt in CELL_LISTS:
        ptr, n = struct.unpack_from('<2I', hdr, off + 4)
        if 0 < n <= CELL_LIST_MAX and ptr:
            raw = p.read(ptr, 12 * n)
            if raw is not None:
                out[name] = list(struct.iter_unpack('<2I' + fmt, raw))
    ptr, n = struct.unpack_from('<2I', hdr, RING_LIST + 4)
    if 0 < n <= 4096 and ptr:
        raw = p.read(ptr, 20 * n)
        if raw is not None:
            out['ring'] = list(struct.iter_unpack('<2Ifii', raw))
    return out


# ---------------------------------------------------------------- totems (DustAi::Statue / DustAi::Village)
STATUE_VTABLES = (0x1015B470, 0x1015B460)     # +0, +4 of a Statue object (preferred VAs)
VILLAGE_VTABLES = (0x1015BEE0, 0x1015BED0)    # +0, +4 of a Village object


def totems(p, delta=None):
    """Live totems: statue objects (+0x54 handle ID, +0x144/+0x148 grid cell, +0x1B0 power index) and
    their Village objects (+0x238 statue handle; +0x2C4 = 1 on the one totem without a built village on
    Map 12, so built = (+0x2C4 == 0): inferred from one level). The class-default object is skipped."""
    delta = dustai_delta(p) if delta is None else delta
    out = {}
    for a in p.find(struct.pack('<2I', STATUE_VTABLES[0] + delta, STATUE_VTABLES[1] + delta)):
        raw = p.read(a, 0x228)
        if raw is None:
            continue
        hid = struct.unpack_from('<I', raw, 0x54)[0]
        col, row = struct.unpack_from('<2I', raw, 0x144)
        if hid in (0xFFFFFFFE, 0xFFFFFFFF) or not (0 < col < 512 and 0 < row < 512):
            continue
        out[hid] = dict(id='%X' % hid, col=col, row=row, power=struct.unpack_from('<I', raw, 0x1B0)[0], built=False)
    for a in p.find(struct.pack('<2I', VILLAGE_VTABLES[0] + delta, VILLAGE_VTABLES[1] + delta)):
        raw = p.read(a, 0x2C8)
        if raw is None:
            continue
        sid = struct.unpack_from('<I', raw, 0x238)[0]
        if sid in out:
            out[sid]['built'] = struct.unpack_from('<I', raw, 0x2C4)[0] == 0
    return list(out.values())



# ---------------------------------------------------------------- fire trees (Map 6)
FIRE_TREE_VTABLES = (0x1015D7F8, 0x1015D7EC)     # +0, +4 of the tree object (0x468 bytes, constructor 0x10082C40)
FIRE_TREE_STATES = {0x1015D34C: 1, 0x1015D260: 2, 0x1015D9DC: 3, 0x1015D2C0: 4, 0x1015D2A0: 5,
                    0x1015D2E0: 'exploding', 0x1015D9FC: 7}
# state object vtable -> state id (vtable slot 1 returns it; read 2026-12-24 from the constructors 0x1007E790 /
# 0x10082C40): 1 seed (+0x2A4), 2 growing (+0x308), 3 burning cycle (+0x444), 4 withering (+0x328), 5 flowering
# (+0x334, never entered by fire trees: m_secondBetweenSeedsGeneration -1), 6 exploding (+0x344; named as
# dustsim.bang_tree_step names it), 7 one-frame burst state (+0x45C, only set by id from loading)


def fire_trees(p, delta=None):
    """Live fire trees (class DustAi::Pyrix: +0x360 m_burningStatePeriod, +0x364 m_burningStateDuration, +0x368
    m_waterEvaporationRadius, +0x36C m_waterEvaporationSpeed; state 1 = SEED, 3 = burning cycle) (decoded 2026-11-27 from dustai 0x10083540 / 0x10082E80, checked against the per-tick list):
    grid cell +0x144 / +0x148 (u32), +0x360 idle time (s, 40), +0x364 active time (s, 20), +0x368 size (= radius of
    the RemoveWater disc, 10), +0x36C rate (water per second per cell, 5), +0x440 = 1 while active and some cell within
    int(size x 2/3) holds > 0.1 water; state object at +0x2A0 (its +8 = the tree's clock in s, +0x14 = when the next
    active phase starts). Only state 3 runs the cycle (dustsim.fire_tree_entries); state 1 trees do nothing to water."""
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for a in p.find(struct.pack('<2I', FIRE_TREE_VTABLES[0] + delta, FIRE_TREE_VTABLES[1] + delta)):
        raw = p.read(a, 0x468)
        if raw is None:
            continue
        col, row = struct.unpack_from('<2I', raw, 0x144)
        hid = struct.unpack_from('<I', raw, 0x54)[0]
        if hid >= 0xFFFFFFF0 or not (0 < col < 512 and 0 < row < 512):
            continue                                                  # class default / stray match
        idle, active, size, rate = struct.unpack_from('<4f', raw, 0x360)
        sub = struct.unpack_from('<I', raw, 0x2A0)[0]
        s = p.read(sub, 0x18) if sub else None
        if s is None:
            continue
        state = FIRE_TREE_STATES.get(struct.unpack_from('<I', s, 0)[0] - delta)
        clock, nxt = struct.unpack_from('<f', s, 8)[0], struct.unpack_from('<f', s, 0x14)[0]
        out.append(dict(address=hex(a), id='%X' % hid, col=col, row=row, state=state, idle=idle, active_time=active,
                        size=size, rate=rate, clock=clock, next=nxt, water=struct.unpack_from('<I', raw, 0x440)[0],
                        active=state == 3 and nxt <= clock < nxt + active))
    return out


# ---------------------------------------------------------------- water trees
WATER_TREE_VTABLES = (0x1015D420, 0x1015D414)    # +0, +4 of DustAi::Figuier (0x3D8 bytes, constructor 0x10081790)
WATER_TREE_FIELDS = ('max_quantity', 'generation_speed', 'absorption_radius', 'absorption_cell_min', 'absorption_speed',
                     'absorption_factor', 'rejection_radius', 'rejection_speed', 'quantity_to_blow_up',
                     'blow_up_rejection_speed', 'danger_radius')   # +0x360 .. +0x388 (m_water... names, dustai 0x10081C8E)
WATER_TREE_STATE_VTABLES = {0x1015D780: 'absorbing', 0x1015D7A0: 'blow_up'}  # state objects at +0x3B4 / +0x3C8
TREE_STATE_VTABLES = {0x1015D34C: 'seed', 0x1015D260: 'growing', 0x1015D2C0: 'withering'}
# DustTree states 1 (SEED), 2 (growing, 15 s) and 4 (withering, 10 s, then a seed)
TREE_SETTINGS = (('time_to_activate_seed', 0x228, 'f'), ('time_to_grow_tree', 0x22C, 'f'),
                 ('explosion_duration', 0x288, 'f'), ('nb_seeds', 0x210, 'i'), ('nb_seeds_random', 0x214, 'i'),
                 ('diffusion_radius_min', 0x21C, 'f'), ('diffusion_radius_max', 0x220, 'f'),
                 ('water_threshold_max', 0xFC, 'f'))   # DustTree / DustEntity fields (dustai 0x1007F9A0 / 0x10064940)


def water_trees(p, delta=None):
    """Live water trees (class DustAi::Figuier, decoded 2026-11-27, findings/water-lava-sim.md "Water trees"):
    grid cell +0x144 / +0x148, class settings +0x360..+0x388 (WATER_TREE_FIELDS), +0x39C water stored, +0x3D4 bits
    (0 danger: pours instead of drinking, 1 absorbed this frame, 2 store ran out while pouring, 3 generated),
    +0x35C bit 2 hit by an explosive tree's blast (acted on in the absorbing state: blow-up).
    The current state is the state object that the tree's +0x2A0 points at (absorbing / blow_up / other)."""
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for a in p.find(struct.pack('<2I', WATER_TREE_VTABLES[0] + delta, WATER_TREE_VTABLES[1] + delta)):
        raw = p.read(a, 0x3D8)
        if raw is None:
            continue
        col, row = struct.unpack_from('<2I', raw, 0x144)
        hid = struct.unpack_from('<I', raw, 0x54)[0]
        if hid >= 0xFFFFFFF0 or not (0 < col < 512 and 0 < row < 512):
            continue
        d = dict(address=hex(a), id='%X' % hid, col=col, row=row)
        d.update(zip(WATER_TREE_FIELDS, struct.unpack_from('<11f', raw, 0x360)))
        d['stored'] = struct.unpack_from('<f', raw, 0x39C)[0]
        bits = struct.unpack_from('<I', raw, 0x3D4)[0]
        d.update(bits=bits, danger=bool(bits & 1))
        d['hit'] = bool(struct.unpack_from('<I', raw, 0x35C)[0] & 4)   # hit by a blast (DustTree +0x35C bit 2)
        sub = struct.unpack_from('<I', raw, 0x2A0)[0]
        st = 'none'
        if sub == a + 0x3B4:
            st = 'absorbing'
        elif sub == a + 0x3C8:
            st = 'blow_up'
        elif sub:
            s = p.read(sub, 0x18)
            vt = struct.unpack_from('<I', s, 0)[0] - delta if s else None
            st = TREE_STATE_VTABLES.get(vt, 'other vtable %X' % vt if s else '?')
            if s:
                d['state_clock'] = d['clock'] = struct.unpack_from('<f', s, 8)[0]
        for name, off, f in TREE_SETTINGS:
            d[name] = struct.unpack_from('<' + f, raw, off)[0]
        d['state'] = st
        d['danger_cell'] = struct.unpack_from('<2i', raw, 0x3AC)
        out.append(d)
    return out


# ---------------------------------------------------------------- explosive trees
BANG_TREE_VTABLES = (0x1015CB40, 0x1015CB34)     # +0, +4 of DustAi::BangTree (0x3A4 bytes, constructor 0x1007D380)
BANG_TREE_FIELDS = ('hole_radius', 'hole_depth', 'grid_perception_radius', 'entities_perception_radius')  # +0x360..
BANG_TREE_STATE_OFFSETS = {0x2A4: 'seed', 0x308: 'growing', 0x374: 'adult', 0x328: 'ending', 0x334: 'state5',
                           0x344: 'exploding'}   # state objects inside the tree; +0x2A0 points at the current one
BANG_TREE_SETTINGS = (('explosion_delay', 0x28C, 'f'),) + TREE_SETTINGS + (('lava_threshold_max', 0x104, 'f'),)


def bang_trees(p, delta=None):
    """Live explosive trees (class DustAi::BangTree, decoded 2026-11-27, findings/water-lava-sim.md "Explosive
    trees"): grid cell +0x144 / +0x148, settings +0x360.. (BANG_TREE_FIELDS), +0x388 / +0x38C the grid / entity
    sensor ids, +0x394 / +0x398 the grid sensor's hit cell (outside 33..478 = nothing found), +0x3A0 bit 0 = danger
    (grid hit or a burning fire tree in reach), +0x35C bit 2 = hit by another blast. The current state is the state
    object +0x2A0 points at; the adult state's +8 = clock, +0xC = life time (-1 = none), +0x10 = danger timer."""
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for a in p.find(struct.pack('<2I', BANG_TREE_VTABLES[0] + delta, BANG_TREE_VTABLES[1] + delta)):
        d = bang_tree_at(p, a, delta)
        if d is not None:
            out.append(d)
    return out


def bang_tree_at(p, a, delta):
    """One explosive tree at address a (as bang_trees; None if it is not a live tree any more). Cheap: use it to
    follow trees found once by bang_trees (which scans memory, ~1.5 s)."""
    raw = p.read(a, 0x3A4)
    if raw is None or struct.unpack_from('<2I', raw, 0) != (BANG_TREE_VTABLES[0] + delta, BANG_TREE_VTABLES[1] + delta):
        return None
    col, row = struct.unpack_from('<2I', raw, 0x144)
    hid = struct.unpack_from('<I', raw, 0x54)[0]
    if hid >= 0xFFFFFFF0 or not (0 < col < 512 and 0 < row < 512):
        return None
    d = dict(address=hex(a), id='%X' % hid, col=col, row=row)
    d.update(zip(BANG_TREE_FIELDS, struct.unpack_from('<4f', raw, 0x360)))
    for name, off, f in BANG_TREE_SETTINGS:
        d[name] = struct.unpack_from('<' + f, raw, off)[0]
    gc, gr = struct.unpack_from('<2i', raw, 0x394)
    bits = struct.unpack_from('<I', raw, 0x3A0)[0]
    d.update(grid_hit=(gc, gr) if 33 <= gc < 479 and 33 <= gr < 479 else None, bits=bits, danger=bool(bits & 1),
             hit=bool(struct.unpack_from('<I', raw, 0x35C)[0] & 4))
    sub = struct.unpack_from('<I', raw, 0x2A0)[0]
    d['state'] = BANG_TREE_STATE_OFFSETS.get(sub - a, 'other' if sub else 'none')
    s = p.read(sub, 0x14) if sub else None
    if s:
        d['clock'] = struct.unpack_from('<f', s, 8)[0]
        if d['state'] == 'adult':
            d['life_time'], d['danger_timer'] = struct.unpack_from('<2f', s, 0xC)
    return d


# ---------------------------------------------------------------- volcanoes
VOLCANO_VTABLE = 0x1015C1B0                      # DustAi::Volcano (a FluidGenerator subclass; tools/volcano.py)


def volcanoes(p, delta=None):
    """Addresses of the live volcano objects (scans memory, ~1.5 s; follow them with volcano_at). The class
    template (state 0) and stray matches are skipped."""
    delta = dustai_delta(p) if delta is None else delta
    return [a for a in p.find(struct.pack('<I', VOLCANO_VTABLE + delta)) if a % 4 == 0 and volcano_at(p, a, delta)]


def volcano_at(p, a, delta):
    """One live volcano (None if a is not one any more), with the keys of sav_sources.volcanoes so
    volcano.Volcano can be built from it, plus base (+0x2B4: the vent's ground minus the stored current height,
    fixed when the level loads; 91.21 on Story 9 = the level file's ground at the vent) and pending (+0x2C0, a
    phase the script asked for). Offsets: findings/volcanoes.md / sav_sources.volcanoes (read live 2026-12-01,
    Story 9: grid cell +0x144 / +0x148 = 132 / 268 as in the level file)."""
    raw = p.read(a, 0x2D0)
    if raw is None or len(raw) < 0x2D0 or struct.unpack_from('<I', raw, 0)[0] != VOLCANO_VTABLE + delta:
        return None
    u = lambda o: struct.unpack_from('<I', raw, o)[0]
    f = lambda o: struct.unpack_from('<f', raw, o)[0]
    col, row, size, state, bmin, bmax = u(0x144), u(0x148), u(0x1E8), u(0x2BC), u(0x284), u(0x288)
    if not (0 < col < 512 and 0 < row < 512 and 0 < size <= 128 and 1 <= state <= 4 and bmin <= bmax <= 100):
        return None
    return dict(address=hex(a), id='%X' % u(0x54), index=0, col=col, row=row, size=size, radius=size / 2,
                mode=u(0x208), height=f(0x1DC), height_mode=u(0x1D8), temperature_editor=u(0x1F0), rate=f(0x1F8),
                time_between_explosions=f(0x2B8), state=state, state_timer=f(0x2C4), bombs_left=u(0x2C8),
                bomb_timer=f(0x2CC), sleeping_duration=f(0x240), explosive_duration=f(0x254),
                eruptive_duration=f(0x22C), quantity_factor=f(0x224), temperature_factor=f(0x228),
                crater_depth_factor=f(0x2AC), crater_radius_factor=f(0x2B0), current_height=f(0x220),
                bombs_min=bmin, bombs_max=bmax, ashes_radius=f(0x294), ashes_strength=f(0x290),
                base=f(0x2B4), pending=u(0x2C0))


# ---------------------------------------------------------------- village repel songs
SONG_VTABLES = {'water': 0x1016C1CC, 'lava': 0x1016C214}     # dustai objects for entities 0x20400009 / 0x2040000A


def songs(p, delta=None):
    """Live repel-song objects: kind ('water' / 'lava'), grid cell (+0x7C / +0x80), size ([+0x74]+0x1EC)
    and the RepulseFluid entry the game pushes for it every tick (water radius trunc(size x 2/3),
    lava size x 2/3; mode -1 water / +1 lava; amount 1). Works without the per-tick modifier list (which
    needs a running generator to be found)."""
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for kind, vt in SONG_VTABLES.items():
        for a in p.find(struct.pack('<I', vt + delta)):
            raw = p.read(a, 0x8C)
            if raw is None:
                continue
            col, row = struct.unpack_from('<2I', raw, 0x7C)
            if not (0 < col < 512 and 0 < row < 512):
                continue                                      # code bytes that mention the vtable
            sz = p.read(struct.unpack_from('<I', raw, 0x74)[0] + 0x1EC, 4)
            size = struct.unpack('<f', sz)[0] if sz else float('nan')
            if not (1 < size < 200):
                continue
            radius = float(int(size * 2 / 3)) if kind == 'water' else size * 2 / 3
            out.append(dict(kind=kind, col=col, row=row, size=size, type=1, radius=radius, amount=1.0,
                            f5=-1.0 if kind == 'water' else 1.0, f3=0.0, sediment=0.0, temperature=0.0))
    return out


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    p = memscan.Proc()
    gens = generators(p)
    print('%d generator objects' % len(gens))
    for g in gens:
        print('  %s radius %4.1f rate %7.4f sediment %.2f temperature %6.2f | mode %d (%s) on %d | fade-in %g/%g | activity %.3f | bury threshold %g | height mode %d stored z %.2f | geiser %s' % (
            g['address'], g['radius'], g['rate'], g['sediment'], g['temperature'], g['mode'], MODES.get(g['mode'], '?'),
            g['on'], g['fade'], g['fade_length'], g['activity'], g['bury_threshold'], g['height_mode'], g['stored_z'], g['geiser']))


if __name__ == '__main__':
    main()


CREATURE_VTABLES = {0x10159E30: ('destroyer', 0x4D4), 0x1015B118: ('planter', 0x4C4)}   # DustAi::Destroyer / Planteur


def creatures(p, delta=None):
    """Live worms (destroyers) and planters (fields checked live on Story 3, 2026-12-17, tools/live_creatures.py):
    world position copy +0x178 / +0x17C (follows the creature; cell = trunc((x + 384) x 2/3)), wander anchor
    +0x3C0 / +0x3C4, m_maxAge +0x1D4, m_currentAge +0x1D8, m_timeSinceLastBreeding +0x24C, flags +0x4B4.
    Class defaults (cell 0, 0) and stray matches are skipped."""
    delta = dustai_delta(p) if delta is None else delta
    out = []
    for vt, (kind, size) in CREATURE_VTABLES.items():
        for a in p.find(struct.pack('<I', vt + delta)):
            raw = p.read(a, size)
            if raw is None or len(raw) < size:
                continue
            f = lambda o: struct.unpack_from('<f', raw, o)[0]
            col, row = struct.unpack_from('<2I', raw, 0x144)
            d = dict(kind=kind, address=hex(a), col=col, row=row, wx=f(0x178), wy=f(0x17C), ax=f(0x3C0), ay=f(0x3C4),
                     max_age=f(0x1D4), age=f(0x1D8), since_breed=f(0x24C), flags=struct.unpack_from('<I', raw, 0x4B4)[0])
            if not (0 < col < 512 and 0 < row < 512 and 0 <= d['age'] < 1e5 and 0 <= d['since_breed'] < 1e5
                    and 0 < d['max_age'] < 1e5):
                continue
            out.append(d)
    return out

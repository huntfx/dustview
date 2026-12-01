"""Log the running game's per-tick modifier list (read-only): every fluid / ground edit the game applies
outside the simulation step (sources, village repels, the player's powers), with its temperature.

Each tick the list is read right after the tick counter moves (live_generators.read_modifier_list).
Entries are written one line per run of identical entries (type, cell, radius, amount, temperature,
f3 / f5), with the tick range and count, so a power held for a second is one line. For lava entries
(types 6 / 7) the grid's lava depth and temperature at the entry's cell are read 5 ticks later
(component 3 = temperature, simulator units; lava vents use 255 for "fresh").
Types (dustsim.modifier_calls): 0 RepulseFluid, 2 HardGround, 3 SoftGround, 4 RemoveWater, 5 AddWater,
6 RemoveLava, 7 AddLava.

Usage: .venv/Scripts/python tools/live_modifiers.py [seconds=300] [types=all|4,5,6,7]
Output: data/live/modifiers_<time>.log
"""
import os, struct, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, live_check as lc, live_generators as lg

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = {0: 'RepulseFluid', 2: 'HardGround', 3: 'SoftGround', 4: 'RemoveWater', 5: 'AddWater', 6: 'RemoveLava',
         7: 'AddLava'}


def cell(p, base, buf, row, col, comp):
    """One float of grid component `comp` at (row, col) from buffer address `buf`."""
    g, x = col >> 4, col & 15
    return struct.unpack('<f', p.read(buf + ((row << 12) + g * 128 + comp * 16 + x) * 4, 4))[0]


def main():
    a = sys.argv[1:]
    secs = float(a[0]) if a else 300
    types = None if len(a) < 2 or a[1] == 'all' else {int(t) for t in a[1].split(',')}
    os.makedirs(os.path.join(HERE, 'data', 'live'), exist_ok=True)
    path = os.path.join(HERE, 'data', 'live', time.strftime('modifiers_%Y%m%d_%H%M%S.log'))
    log = open(path, 'w', encoding='utf-8')

    def out(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
    p = memscan.Proc()
    base = lc.find_sim(p)
    vec = lg.known_modifier_list(p)
    if vec is None:
        out('modifier list address not known: searching (needs a running spring / vent) ...')
        vec = lg.find_modifier_list(p, lg.generators(p))
        if vec:
            lg.remember_modifier_list(vec)
    if not vec:
        out('modifier list not found')
        return
    out('simulator 0x%X, modifier list 0x%X; log %s' % (base, vec, path))
    out('ticks             n  type          col    row  radius   amount   temp      f3      f5   | lava after 5 ticks: depth / temperature')
    frame = lambda: struct.unpack('<I', p.read(base + 0x92C, 4))[0]
    runs = {}                                  # key -> [first tick, last tick, count]
    pending = []                               # (tick due, key, row, col)
    last = frame()
    t0 = time.time()

    def flush(k, v):
        t, c, r, rad, amt, temp, f3, f5 = k
        out('%7d-%-7d %4d  %-12s %6.1f %6.1f %6.2f %8.4f %7.2f %7.3f %7.3f' % (v[0], v[1], v[2], NAMES.get(t, t), c, r, rad,
                                                                         amt, temp, f3, f5))
    while time.time() - t0 < secs:
        f = frame()
        if f == last:
            time.sleep(0.001)
            continue
        last = f
        ents = lg.read_modifier_list(p, vec, settle=0.004)
        seen = set()
        for e in ents:
            if types is not None and e['type'] not in types:
                continue
            k = (e['type'], round(e['col'], 1), round(e['row'], 1), round(e['radius'], 2), round(e['amount'], 4),
                 round(e['temperature'], 2), round(e['f3'], 3), round(e['f5'], 3))
            seen.add(k)
            if k in runs and runs[k][1] >= f - 2:
                runs[k][1] = f
                runs[k][2] += 1
            else:
                if k in runs:
                    flush(k, runs[k])
                runs[k] = [f, f, 1]
                if e['type'] in (6, 7):
                    pending.append((f + 5, k, int(e['row']), int(e['col'])))
        for k in [k for k, v in runs.items() if v[1] < f - 2]:
            flush(k, runs.pop(k))
        due = [x for x in pending if x[0] <= f]
        if due:
            bufs = struct.unpack('<2I', p.read(base + 0x950, 8))
            buf = bufs[(f - 1) & 1]
            for _, k, r, c in due:
                w, tm = cell(p, base, buf, r, c, 2), cell(p, base, buf, r, c, 3)
                out('    %s at col %d row %d, 5 ticks later: fluid %.3f (negative = lava) temperature %.2f' % (
                    NAMES.get(k[0], k[0]), c, r, w, tm))
            pending = [x for x in pending if x[0] > f]
    for k, v in runs.items():
        flush(k, v)
    out('done')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

"""Watch where lava appears or grows in the running game and log its temperature (read-only).

Reads the whole grid (complete buffer) several times a second; cells whose lava depth rose by more than
`min_rise` since the previous sample are grouped into 8-connected patches, and each patch is logged with
its tick, centre, cell count, lava added and the temperature of those cells (grid component 3,
simulator units; lava vents use 255 for fresh lava). Meant for the player's powers (Breath of lava,
picking lava up / dropping it), which do not go through the per-tick modifier list.

With fluid=water (4th argument) it follows water instead: patches where water rose or fell by more
than min_rise, with the grid's component 3 there (sediment for water cells), plus the map's total water
per sample (the step itself only moves water, so jumps in the total are sources / sinks / powers).

Usage: .venv/Scripts/python tools/live_lava_added.py [seconds=300] [per_second=8] [min_rise=0.3] [fluid=lava|water]
Output: data/live/lava_added_<time>.log or water_changes_<time>.log
"""
import os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, live_check as lc

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_all(p, base):
    """(tick, components[8, 512, 512]) from the complete buffer, or None if a step started meanwhile."""
    n = struct.unpack('<I', p.read(base + 0x92C, 4))[0]
    buf = struct.unpack('<2I', p.read(base + 0x950, 8))[(n - 1) & 1]
    raw = p.read(buf, 512 * 512 * 8 * 4)
    if raw is None or struct.unpack('<I', p.read(base + 0x92C, 4))[0] != n:
        return None
    return n, np.frombuffer(raw, np.float32).reshape(512, 32, 8, 16).transpose(2, 0, 1, 3).reshape(8, 512, 512)


def main():
    from scipy import ndimage
    a = sys.argv[1:]
    secs = float(a[0]) if a else 300
    rate = float(a[1]) if len(a) > 1 else 8
    rise = float(a[2]) if len(a) > 2 else 0.3
    water = len(a) > 3 and a[3] == 'water'
    if water:
        return main_water(secs, rate, rise)
    os.makedirs(os.path.join(HERE, 'data', 'live'), exist_ok=True)
    path = os.path.join(HERE, 'data', 'live', time.strftime('lava_added_%Y%m%d_%H%M%S.log'))
    log = open(path, 'w', encoding='utf-8')

    def out(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
    p = memscan.Proc()
    base = lc.find_sim(p)
    out('simulator 0x%X; %gs at %g per second, rise > %g; %s' % (base, secs, rate, rise, path))
    out('  tick  ticks | patch centre row col | cells  lava added | temperature of those cells min / median / max | max lava temp on map')
    prev = None
    t0 = time.time()
    while time.time() - t0 < secs:
        got = read_all(p, base)
        if got is None:
            continue
        n, G = got
        lava = np.maximum(-G[2], 0)
        if prev is not None and n != prev[0]:
            d = lava - prev[1]
            m = d > rise
            if m.any():
                lab, k = ndimage.label(m, structure=np.ones((3, 3)))
                tmax = float(G[3][lava > 0].max()) if (lava > 0).any() else 0
                for i in range(1, k + 1):
                    mm = lab == i
                    if mm.sum() < 2:
                        continue
                    rr, cc = np.nonzero(mm)
                    t = G[3][mm]
                    out('%6d %6d | %7.1f %7.1f | %5d %9.2f | %7.2f %7.2f %7.2f | %7.2f' % (
                        n, n - prev[0], rr.mean(), cc.mean(), mm.sum(), d[mm].sum(), t.min(), np.median(t), t.max(), tmax))
        if prev is None or n != prev[0]:
            prev = (n, lava)
        time.sleep(max(0.0, 1 / rate - 0.03))
    out('done')


def main_water(secs, rate, rise):
    from scipy import ndimage
    os.makedirs(os.path.join(HERE, 'data', 'live'), exist_ok=True)
    path = os.path.join(HERE, 'data', 'live', time.strftime('water_changes_%Y%m%d_%H%M%S.log'))
    log = open(path, 'w', encoding='utf-8')

    def out(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
    p = memscan.Proc()
    base = lc.find_sim(p)
    out('simulator 0x%X; water, %gs at %g per second, change > %g; %s' % (base, secs, rate, rise, path))
    out('  tick  ticks | map water total  change | patch: sign rows cols centre | cells  change | comp3 (sediment) min / median / max')
    prev = None
    t0 = time.time()
    while time.time() - t0 < secs:
        got = read_all(p, base)
        if got is None:
            continue
        n, G = got
        w = np.maximum(G[2], 0)
        if prev is not None and n != prev[0]:
            d = w - prev[1]
            tot = float(w.sum())
            lines = []
            for sign, m in (('+', d > rise), ('-', d < -rise)):
                if not m.any():
                    continue
                lab, k = ndimage.label(m, structure=np.ones((3, 3)))
                for i in range(1, k + 1):
                    mm = lab == i
                    if mm.sum() < 3:
                        continue
                    rr, cc = np.nonzero(mm)
                    s3 = G[3][mm]
                    lines.append('      %s %3d-%3d %3d-%3d (%5.1f %5.1f) | %5d %+9.2f | %7.4f %7.4f %7.4f' % (
                        sign, rr.min(), rr.max(), cc.min(), cc.max(), rr.mean(), cc.mean(), mm.sum(), d[mm].sum(),
                        s3.min(), np.median(s3), s3.max()))
            if lines or abs(tot - prev[2]) > 5:
                out('%6d %6d | %14.1f %+8.2f' % (n, n - prev[0], tot, tot - prev[2]))
                for l in lines:
                    out(l)
        if prev is None or n != prev[0]:
            prev = (n, w, float(w.sum()))
        time.sleep(max(0.0, 1 / rate - 0.03))
    out('done')


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

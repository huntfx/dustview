"""Log where the ground changes anywhere on the map in the running game (read-only).

Reads the game's complete grid (live_terraform.read_grid) a few times a second and records every cell
whose ground (grid component 0) moved by more than a threshold since the previous sample, with the tick.
Meant for script events that can land anywhere (Story 13's cracks, quakes), to compare against the
model afterwards. Water / lava are not logged.

Usage: .venv/Scripts/python tools/live_ground_changes.py [seconds=600] [per_second=4] [threshold=0.05]
Output: data/live/ground_changes_<time>.log (progress: per sample the tick, cells changed, total change,
bounding box) and .npz (first / last ground, and per change: tick, row, col, before, after).
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, live_check as lc
from live_terraform import read_grid

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    a = sys.argv[1:]
    secs = float(a[0]) if len(a) > 0 else 600
    rate = float(a[1]) if len(a) > 1 else 4
    thr = float(a[2]) if len(a) > 2 else 0.05
    os.makedirs(os.path.join(HERE, 'data', 'live'), exist_ok=True)
    stem = os.path.join(HERE, 'data', 'live', time.strftime('ground_changes_%Y%m%d_%H%M%S'))
    log = open(stem + '.log', 'w', encoding='utf-8')

    def out(s):
        print(s, flush=True)
        log.write(s + '\n')
        log.flush()
    p = memscan.Proc()
    base = None
    while base is None:
        try:
            base = lc.find_sim(p)
        except SystemExit:
            out('waiting for a level ...')
            time.sleep(3)
    out('simulator at 0x%X; %gs at %g per second, threshold %g; %s.log' % (base, secs, rate, thr, stem))
    first = prev = None
    rec = []                                     # (tick, row, col, before, after)
    t0 = time.time()
    last_tick = None
    while time.time() - t0 < secs:
        got = read_grid(p, base)
        if got is None:
            continue
        n, ground, _ = got
        if n == last_tick:
            time.sleep(0.2)
            continue
        if last_tick is not None and n < last_tick:
            out('tick went back (%d -> %d): level reloaded, new baseline' % (last_tick, n))
            prev = None
        last_tick = n
        g = ground.copy()
        if first is None:
            first = g
        if prev is not None:
            d = g - prev
            rr, cc = np.nonzero(np.abs(d) > thr)
            if len(rr):
                for r, c in zip(rr, cc):
                    rec.append((n, r, c, prev[r, c], g[r, c]))
                out('%6.1fs tick %7d | %6d cells  sum %+10.1f  min %+7.2f max %+7.2f | rows %d-%d cols %d-%d' % (
                    time.time() - t0, n, len(rr), d[rr, cc].sum(), d[rr, cc].min(), d[rr, cc].max(),
                    rr.min(), rr.max(), cc.min(), cc.max()))
        prev = g
        time.sleep(max(0.0, 1 / rate - 0.03))
    arr = np.array(rec, dtype=np.float64).reshape(-1, 5)
    np.savez_compressed(stem + '.npz', first=first, last=prev, changes=arr)
    out('saved %s.npz (%d changes)' % (stem, len(arr)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()

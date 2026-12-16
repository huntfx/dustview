"""Where a level's plants come from: level file vs the player's save, and a village-seeded spread test.

  python veg_start.py saves                 plants per type in each story level file vs profile_01's save,
                                            with distance to the save's villages (type 11 = village disc)
  python veg_start.py spread N [R] [LOG]    Story N: no plants, plant each saved village's type-11 disc
                                            (radius R cells, default 19, sand >= 0.5), run the exact plant
                                            step (ganja_step) for the save's level time with the save's ground /
                                            water held fixed, print plants vs the save every 100 s

Findings: ../findings/vegetation-fire-layers.md "How vegetation starts on a level".
"""
import glob, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sav, sav_sources as ss

ING = os.path.join(ss.INSTALL, 'DUST', 'DustSave', 'Ingame')
PROF = os.path.join(ss.PROGRESS_DIR, 'profile_01', 'ingame')
YY, XX = np.mgrid[:512, :512]


def level_file(n):
    return [f for f in glob.glob(os.path.join(ING, f'ALPHA_Map{n}_*.sav')) if 'Demo' not in f][0]


def save_file(n):
    return os.path.join(PROF, f'MAP_{n - 1:02d}.SAV')


def village_distance(villages):
    if not villages:
        return np.full((512, 512), 999.0)
    return np.min([np.hypot(XX - v['col'], YY - v['row']) for v in villages], axis=0)


def counts(t):
    k, c = np.unique(t[t > 0], return_counts=True)
    return dict(zip(k.tolist(), c.tolist()))


def saves():
    for n in range(1, 14):
        if not os.path.exists(save_file(n)):
            print(f'Story {n}: no save')
            continue
        _, a = sav.read_sav(level_file(n))
        _, b = sav.read_sav(save_file(n))
        ta = sav.vegetation_layers(a)['byte'] & 15
        tb = sav.vegetation_layers(b)['byte'] & 15
        vil = ss.villages(b)
        dv = village_distance(vil)
        print(f'Story {n}: level file {int((ta > 0).sum())} plants {counts(ta)}; save {int((tb > 0).sum())} {counts(tb)}; '
              f'{len(vil)} villages, level time {ss.find_root(b)["timer"]:.0f} s')
        for ty in sorted(counts(tb)):
            d = dv[tb == ty]
            print(f'   type {ty:2d}: distance to nearest village median {np.median(d):4.0f}, 10-90 % {np.percentile(d, 10):.0f}-{np.percentile(d, 90):.0f}')


def spread(n, R=19, log=None):
    import vegsim, ganja_step, galileo as g
    out = open(log, 'w', buffering=1) if log else sys.stdout
    path = save_file(n)
    _, u = sav.read_sav(path)
    grid = vegsim.from_sav(path)
    save_t = (grid[6] & 15).copy()
    level_t = ss.find_root(u)['timer']
    ticks = int(level_t * 31)
    grid[6] &= ~np.uint32(0xFF)
    grid[7][:] = 0
    soft = grid[g.SOFT].view(np.float32)
    for v in ss.villages(u):      # Andres circles of radius 0..R tile the disc; approximated by distance <= R + 0.5
        m = (np.hypot(XX - v['col'], YY - v['row']) <= R + 0.5) & (soft >= 0.5)
        m[:33] = m[479:] = False
        m[:, :33] = m[:, 479:] = False
        grid[6][m] = (grid[6][m] & ~np.uint32(0xFF)) | np.uint32(11)
    block, prop = vegsim.ganja_block(vegsim.level_set(os.path.basename(level_file(n)))), vegsim.propagate_table()
    print(f'Story {n}, R {R}, level time {level_t:.0f} s = {ticks} ticks; village disc cells {int((grid[6] & 15 > 0).sum())}',
          file=out, flush=True)
    t0 = time.time()
    for k in range(1, ticks + 1):
        grid[6], grid[7] = ganja_step.step(grid, block, prop)
        if k % 3100 == 0 or k == ticks:
            t = grid[6] & 15
            print(f'tick {k} ({k / 31:.0f} s): plants {int((t > 0).sum())} (save {int((save_t > 0).sum())}), '
                  f'also in save {int(((t > 0) & (save_t > 0)).sum())}, types {counts(t)}, {time.time() - t0:.0f} s',
                  file=out, flush=True)
    return grid[6] & 15, save_t


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[:1] == ['saves']:
        saves()
    elif a[:1] == ['spread']:
        spread(int(a[1]), int(a[2]) if len(a) > 2 else 19, a[3] if len(a) > 3 else None)
    else:
        print(__doc__)

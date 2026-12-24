"""Checks for the tree-seed rules (dustsim.seed_step; findings/water-lava-sim.md "Seeds: sinking, floating, rooting").

  python seed_check.py saves       every seed in the player's saves, run for 60 s on its save's grid held still:
                                   which root, and when (the game's saved seeds did not root, bar one)
  python seed_check.py synthetic   flat sand of several depths on rock: time to root per tree kind (expected
                                   size / 0.2 s where the sand is at least the size thick, never otherwise), and a
                                   floating seed carried by a steady flow until it reaches shallow water

Offline only (no game needed); the grid does not change during a run.
"""
import glob, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sav, sav_sources, dustsim

DT = 1 / 31


def grid_from_save(u):
    G = {k: np.array(sav.float_layer(u, i), np.float32).reshape(512, 512) for k, i in (('T', 0), ('W', 1), ('soft', 2))}
    G['sed'] = np.zeros_like(G['T'])
    G['F'] = np.zeros((4, 512, 512), np.int32)
    return G


def run(G, kind, t, seconds, can_root):
    surf = dustsim.seed_surfaces(G)
    for k in range(int(seconds / DT)):
        if dustsim.seed_step(G, t, kind, DT, can_root, surf):
            return k * DT
    return None


def saves():
    for path in sorted(glob.glob(os.path.expanduser('~/Documents/Dust/DustSave/profile_*/ingame/*.SAV'))):
        _, u = sav.read_sav(path)
        G = grid_from_save(u)
        totems = [dict(col=s['col'], row=s['row'], built=False) for s in sav_sources.statues(u)]
        built = {v['statue'] for v in sav_sources.villages(u)}
        for s, o in zip(sav_sources.statues(u), totems):
            o['built'] = s['index'] in built
        stones = sav_sources.knowledge_stones(u)
        lists = (('fire', [t for t in sav_sources.fire_trees(u) if t['state'] == 1]),
                 ('water', [t for t in sav_sources.water_trees(u) if t['state'] == 'seed']),
                 ('bang', [t for t in sav_sources.bang_trees(u) if t['state'] == 'seed']))
        for kind, seeds in lists:
            for t in seeds:
                t0 = dict(t)
                if kind == 'fire':
                    cfg = dict(dustsim.FIRE_TREE_SEED)
                    ok = lambda: dustsim._tree_cell_ok(G['W'], dict(t, **cfg)) and all(
                        np.hypot(o['col'] - t['col'], o['row'] - t['row']) * 1.5 >= cfg['exclusion_statue'] for o in totems)
                elif kind == 'water':
                    ok = lambda: dustsim._water_tree_cell_ok(G['W'], t)
                else:
                    ok = lambda: dustsim._tree_cell_ok(G['W'], t)
                when = run(G, kind, t, 60, ok)
                print('%-12s %-5s (%3d,%3d) phys %d ratio %.2f -> %s  (phys %d, ratio %.2f, moved %.1f cells)' % (
                    os.path.basename(path), kind, t0['col'], t0['row'], t0.get('phys', 0), t0.get('bury_ratio', 0),
                    'roots at %.1f s' % when if when is not None else 'no root in 60 s', t['phys'], t['bury_ratio'],
                    np.hypot(t.get('x', 0) - t0['x'], t.get('y', 0) - t0['y']) / 1.5), flush=True)


def synthetic():
    yes = lambda: True
    for kind in ('bang', 'water', 'fire'):
        size = dustsim.SEED_BURY_SIZE[kind]
        for sand in (0.5 * size, 0.99 * size, 1.01 * size, 2 * size):
            G = {'T': np.full((512, 512), 50 + sand, np.float32), 'soft': np.full((512, 512), sand, np.float32),
                 'W': np.zeros((512, 512), np.float32), 'sed': np.zeros((512, 512), np.float32),
                 'F': np.zeros((4, 512, 512), np.int32)}
            t = dict(col=256, row=256)
            when = run(G, kind, t, 60, yes)
            print('%-5s size %.2f sand %5.2f -> %s (expected %s)' % (
                kind, size, sand, '%.2f s' % when if when is not None else 'never',
                '%.2f s' % (size / 0.2) if sand > size else 'never'))
    # a lake 5 deep (rock 40, water to 45) with a steady flow of 1 unit to +x, shore (dry sand 6 thick) from col 300
    G = {'T': np.full((512, 512), 40, np.float32), 'soft': np.zeros((512, 512), np.float32),
         'W': np.full((512, 512), 5, np.float32), 'sed': np.zeros((512, 512), np.float32),
         'F': np.zeros((4, 512, 512), np.int32)}
    G['F'][1] = 256
    G['T'][:, 300:] = 46
    G['soft'][:, 300:] = 6
    G['W'][:, 300:] = 0
    t = dict(col=250, row=256)
    surf = dustsim.seed_surfaces(G)
    for k in range(int(120 / DT)):
        r = dustsim.seed_step(G, t, 'water', DT, lambda: dustsim._water_tree_cell_ok(G['W'], t), surf)
        if k % int(5 / DT) == 0 or r:
            print('  %5.1f s  col %3d  phys %d  v %.2f  ratio %.2f%s' % (k * DT, t['col'], t['phys'],
                                                                     np.hypot(t['vx'], t['vy']), t['bury_ratio'],
                                                                     '  ROOTS' if r else ''))
        if r:
            break


if __name__ == '__main__':
    {'saves': saves, 'synthetic': synthetic}[sys.argv[1] if len(sys.argv) > 1 else 'synthetic']()

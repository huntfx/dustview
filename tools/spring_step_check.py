"""Do springs make the model's water step and the game's own step fall apart in big patches?

Runs a level from its start file twice, tick for tick: once with DustView's model step (dustsim.step, numba)
and once with the game's DLL step (resident simstep helper). Both get exactly the same input every tick: the
level script's springs / vents / drains (schedule run on the model's ground; burial worked out once per tick
from the model's state and handed to both runs), the script's edge waves / tide, no villages, no plants, no
terraforming. So any difference comes from the step itself, not from what compare mode feeds in.

Once per simulated second it prints the largest connected patch of cells whose water differs by more than
--blob units, and how far that patch is from the nearest spring. Difference pictures (orange = model has less
water, blue = model has more, as DustView's differences view) go to data/spring_check/.

Usage (FromDust/, project venv):
  .venv/Scripts/python tools/spring_step_check.py [MAP] [--seconds 180] [--blob 1.0] [--png-every 30]
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim
from tsunami_step_check import stop_model_thread

RATE = 31
HERE = os.path.dirname(os.path.abspath(__file__))


def patches(mask):
    """Connected patches (4-neighbour) of a boolean mask: (label image, sizes by label, label 0 unused)."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    return lab, np.bincount(lab.ravel(), minlength=n + 1)


def diff_png(path, Wm, Wg, T):
    from PIL import Image
    d = np.clip(Wm - Wg, -5, 5) / 5                      # +: model has more (blue), -: model has less (orange)
    g = np.clip((T - T[32:480, 32:480].min()) / max(1e-6, np.ptp(T[32:480, 32:480])), 0, 1) * 160 + 40
    rgb = np.stack([g, g, g], -1)
    a = np.abs(d)[..., None]
    col = np.where(d[..., None] > 0, np.array([40, 140, 255]), np.array([255, 140, 0]))
    rgb = rgb * (1 - a) + col * a
    Image.fromarray(rgb[::-1].astype(np.uint8)).resize((1024, 1024), Image.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('map', nargs='?', default='ALPHA_Map3_Vallee')
    ap.add_argument('--seconds', type=float, default=180.0)
    ap.add_argument('--blob', type=float, default=1.0, help='water difference that counts towards a patch')
    ap.add_argument('--png-every', type=float, default=30.0, help='seconds between difference pictures')
    ap.add_argument('--drop', metavar='I:S:N', help='model run only: leave spring I (index among the springs that are '
                    'on) out for N ticks from simulated second S, as a misread live list would (default: off)')
    a = ap.parse_args()
    drop = tuple(int(float(v) * (RATE if j == 1 else 1)) for j, v in enumerate(a.drop.split(':'))) if a.drop else None

    import dustview
    ms = dustview.model_from_map(a.map)
    stop_model_thread(ms)
    P = dict(ms.P)
    sch = ms.schedule
    G0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ms.G.items()}
    runs = {'model': dict(G0), 'game': dict(G0)}
    steps = {'model': None, 'game': ms._game_step}
    out_dir = os.path.join(HERE, '..', 'data', 'spring_check')
    os.makedirs(out_dir, exist_ok=True)
    print('%s: model step vs game DLL step, same springs / waves each tick, %g s' % (a.map, a.seconds), flush=True)
    print('   s  springs on  |dW| max  cells>%g  biggest patch (cells, centre col/row, to nearest spring)   water model / game'
          % a.blob, flush=True)
    t0 = time.time()
    for k in range(int(a.seconds * RATE)):
        srcs, prof = list(ms.static_sources), None
        if sch is not None:
            sch.tick(1 / RATE, ground=runs['model']['T'])
            srcs = sch.sources()
            P['BorderWaterSurfaceHeight'] = sch.border_level
            prof = sch.profiles
        dustsim.update_bury(runs['model'], srcs, P)       # burial from the model's state, the same for both runs
        for name in ('model', 'game'):
            G = dustsim.tick(dict(runs[name], plants=None), P, (), (), step_fn=steps[name])
            use = srcs
            if drop and name == 'model' and drop[1] <= k < drop[1] + drop[2]:
                on = [x for x in srcs if x['rate'] * x.get('activity', 1) != 0]
                use = [x for x in srcs if x is not on[drop[0]]] if drop[0] < len(on) else srcs
            dustsim.apply_sources(G, use, P, bury=False)
            if prof:
                dustsim.apply_edges(G, P['BorderWaterSurfaceHeight'], prof)
            runs[name] = G
        if ms.helper_failed:
            sys.exit('game step helper not available')
        if (k + 1) % RATE == 0:
            s = (k + 1) // RATE
            Wm, Wg = runs['model']['W'], runs['game']['W']
            d = np.abs(Wm - Wg)
            d[:32] = d[480:] = 0; d[:, :32] = d[:, 480:] = 0
            lab, sizes = patches(d > a.blob)
            on = [x for x in srcs if x['rate'] * x.get('activity', 1) != 0]
            big = ''
            if len(sizes) > 1:
                i = int(np.argmax(sizes[1:])) + 1
                ys, xs = np.nonzero(lab == i)
                cy, cx = ys.mean(), xs.mean()
                near = min((np.hypot(x['col'] - cx, x['row'] - cy) for x in on), default=float('nan'))
                big = '%6d  (%3.0f, %3.0f)  %5.0f cells' % (sizes[i], cx, cy, near)
            wm, wg = Wm[Wm > 0].sum(), Wg[Wg > 0].sum()
            print('%4d  %10d  %8.2f  %8d   %-40s   %.0f / %.0f' % (s, len(on), d.max(), int((d > a.blob).sum()),
                                                                  big, wm, wg), flush=True)
            if a.png_every and s % int(a.png_every) == 0:
                diff_png(os.path.join(out_dir, '%s%s_%04ds.png' % (a.map, '_drop' + a.drop.replace(':', '-') if a.drop else '', s)),
                         Wm, Wg, runs['model']['T'])
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

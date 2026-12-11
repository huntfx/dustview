"""Does the model's water step move a tsunami like the game's own step does?

Plays one tsunami (the game's rule: level_schedule.add_wave_profile + dustsim.apply_edges, decoded from
dustai 0x10110B40 / 0x10111250) on a level's start grid and runs the same ticks twice: with DustView's
model step (dustsim.step, numba) and with the game's DLL step (resident simstep helper). No springs,
villages or script: the edge water is the only input, so any difference comes from the step itself.
Prints, once per simulated second, the water difference between the two runs and how far each front has
come in from the edge (furthest cell, along each edge-normal line, that gained > 1 unit of water).

Usage (FromDust/, project venv):
  .venv/Scripts/python tools/tsunami_step_check.py [MAP] [--dir 6] [--amp 75] [--dur 40] [--seconds 60]
Default: ALPHA_Map3_Vallee, column 476 edge (Direction 6), amplitude 75, 40 s (Map 3's tsunami).
"""
import argparse, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim, level_schedule

RATE = 31   # ticks per simulated second, as DustView's model


def front_depth(gain, side):
    """Per edge-normal line, the furthest distance from the edge line that gained > 1 water; returns
    (median, max) over lines that gained anything."""
    g = gain > 1.0
    if side == 0:        # column 36, water moves towards higher x
        m = g[:, 36:480]
    elif side == 2:      # column 476, towards lower x
        m = g[:, 476:31:-1]
    elif side == 1:      # row 476, towards lower y
        m = g[476:31:-1, :].T
    else:                # row 36, towards higher y
        m = g[36:480, :].T
    any_ = m.any(axis=1)
    if not any_.any():
        return 0, 0
    last = m.shape[1] - 1 - np.argmax(m[:, ::-1], axis=1)
    d = last[any_]
    return int(np.median(d)), int(d.max())


def stop_model_thread(ms):
    """model_from_map starts DustView's own model thread, which runs the level script and uses the same
    simstep helper (TerraForming brushes through the game's job): driving the helper from here at the same
    time corrupted the game-step run at random moments (2026-12-11, Story 11: 7 % of the water gone in one
    tick, at a different time on every run). Stop that thread (it closes its helper on the way out) first."""
    import threading
    ms.stop()
    for th in threading.enumerate():
        if getattr(th, '_target', None) == ms._loop:
            th.join(10)
    ms.helper, ms._helper_image, ms._helper_holds, ms.helper_failed = None, None, None, False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('map', nargs='?', default='ALPHA_Map3_Vallee')
    ap.add_argument('--dir', type=int, default=6, help='Tsunami Direction (2, 4, 6, 8)')
    ap.add_argument('--amp', type=float, default=75.0)
    ap.add_argument('--dur', type=float, default=40.0)
    ap.add_argument('--seconds', type=float, default=60.0)
    a = ap.parse_args()

    import dustview
    ms = dustview.model_from_map(a.map)
    stop_model_thread(ms)
    P = dict(ms.P)
    border = P['BorderWaterSurfaceHeight']
    side = level_schedule.SIDE[a.dir]
    G0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in ms.G.items()}
    runs = {'model': dict(G0), 'game': dict(G0)}
    steps = {'model': None, 'game': ms._game_step}
    W0 = G0['W'].copy()
    dt = 1 / RATE
    t0 = time.time()
    print('%s: tsunami dir %d (edge %d) amplitude %g for %g s, border level %.2f; model step vs game DLL step'
          % (a.map, a.dir, side, a.amp, a.dur, border), flush=True)
    print('  s   front model (median/max)   front game   |dW| max   cells |dW|>1   cells >5   shown', flush=True)
    for k in range(int(a.seconds * RATE)):
        t = k * dt
        prof = {}
        if t < a.dur:
            level_schedule.add_wave_profile(prof, side, a.amp, t, a.dur, level_schedule.tsunami_table())
        for name in ('model', 'game'):
            G = dustsim.tick(runs[name], P, (), (), step_fn=steps[name])
            if prof:
                dustsim.apply_edges(G, border, prof)
            runs[name] = G
        if ms.helper_failed:
            sys.exit('game step helper not available')
        if (k + 1) % RATE == 0:
            Wm, Wg = runs['model']['W'], runs['game']['W']
            d = np.abs(Wm - Wg)[32:480, 32:480]
            fm = front_depth(np.abs(Wm) - np.abs(W0), side)
            fg = front_depth(np.abs(Wg) - np.abs(W0), side)
            # cells DustView's differences view colours: above 0.05 and above 3 % of the local depth
            depth = np.maximum(np.maximum(Wm, 0), np.maximum(Wg, 0))[32:480, 32:480]
            shown = int((d > np.maximum(0.05, 0.03 * depth)).sum())
            print('%3d   %4d / %4d             %4d / %4d   %8.3f   %10d   %8d   %5d'
                  % ((k + 1) // RATE, fm[0], fm[1], fg[0], fg[1], d.max(), (d > 1).sum(), (d > 5).sum(), shown), flush=True)
    print('done in %.0f s' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()

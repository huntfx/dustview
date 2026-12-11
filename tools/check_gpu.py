"""Check the GPU step (dustsim_gpu) against the compiled CPU step (dustsim_nb), and time both.

Not bit-exact (the GPU fuses multiply-adds), so this reports how far the two drift apart over the steps:
max and mean absolute difference per field, cells differing by more than TOL, and total water / lava / ground.
Both runs start from the same state and each feeds on its own output, so the drift accumulates.

Usage (FromDust/.venv): python tools/check_gpu.py [steps] [map ...]
"""
import os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim_nb, dustsim_gpu
from check_nb import state, DEFAULT_MAPS

TOL = 1e-3


def report(A, B):
    out = []
    for k in ('T', 'soft', 'W', 'sed'):
        d = np.abs(A[k].astype(np.float64) - B[k])
        out.append('%s max %.2g mean %.1e >tol %d' % (k, np.nanmax(d), np.nanmean(d), int((d > TOL).sum())))
    dF = np.abs(A['F'] - B['F'])
    out.append('F max %d diff %d' % (dF.max(), int((dF != 0).sum())))
    return ' | '.join(out)


def totals(G):
    W = G['W'].astype(np.float64)
    return 'water %.0f lava %.0f ground %.0f' % (W[W > 0].sum(), -W[W < 0].sum(), G['T'].astype(np.float64).sum())


def main():
    if not dustsim_gpu.available():
        sys.exit('GPU step not available: ' + dustsim_gpu.why())
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    maps = sys.argv[2:] or DEFAULT_MAPS
    G, P = state(maps[0])
    dustsim_nb.step(G, P); dustsim_gpu.step(G, P)            # compile / warm up
    for name in maps:
        G0, P = state(name)
        A, B = G0, {k: v.copy() for k, v in G0.items()}
        ta = tb = 0.0
        for s in range(steps):
            t0 = time.perf_counter(); A = dustsim_nb.step(A, P); t1 = time.perf_counter()
            B = dustsim_gpu.step(B, P); t2 = time.perf_counter()
            ta += t1 - t0; tb += t2 - t1
            if s + 1 in (1, 10, steps):
                print('%-28s step %4d  %s' % (name, s + 1, report(A, B)), flush=True)
        print('%-28s numba %5.2f ms/step, GPU %5.2f ms/step' % (name, 1000 * ta / steps, 1000 * tb / steps))
        print('%-28s   CPU %s\n%-28s   GPU %s' % ('', totals(A), '', totals(B)), flush=True)


if __name__ == '__main__':
    main()

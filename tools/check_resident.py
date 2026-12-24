"""Headless check + timing of DustView's model with the grid kept on the GPU (tools/resident_gpu.py) against the
phase-1 GPU path (each GPU step copies the grid up and back) and the CPU steps. No window.

  python check_resident.py check MAP [SAVE] [ticks]   both GPU paths stepped tick by tick from the same start
                                                      (paused + single steps), grids compared bit for bit
  python check_resident.py time  MAP [SAVE] [secs]    ticks/s flat out: CPU / GPU phase 1 / GPU, grid kept there

MAP is a level file name (e.g. ALPHA_Map6_Fire); SAVE an optional player's save of it (read only).
The model thread is held at its start (ModelSource._run_loop wrapped) so each run begins from tick 0.
"""
import os, sys, threading, time
TOOLS = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, TOOLS)
os.chdir(TOOLS)
import numpy as np
import dustview

GATE = threading.Event()
_orig = dustview.ModelSource._run_loop


def _gated(self):
    self._gate.wait()
    _orig(self)


dustview.ModelSource._run_loop = _gated


def make(name, save, fluid, plants, resident):
    dustview.FLUID_STEP, dustview.VEGETATION_STEP, dustview.RESIDENT_GPU = fluid, plants, resident
    gate = threading.Event()
    dustview.ModelSource._gate = gate
    src = dustview.model_from_map(name, None, 'auto' if save else 'none', grid_path=save)
    return src, gate


def state(src):
    with src.lock:
        G, ex = src.G, src.extra
    out = {k: np.ascontiguousarray(G[k]).view(np.uint32) for k in ('T', 'soft', 'W', 'sed')}
    out['F'] = np.ascontiguousarray(G['F'])
    out['c6'], out['c7'] = np.asarray(ex[6]), np.asarray(ex[7])
    return out


def run_steps(src, gate, n):
    src.paused, src.step_req = True, n
    gate.set()
    while src.step_req > 0 or src.tick < n:
        time.sleep(0.01)
    time.sleep(0.05)
    return state(src), src.tick


def check(name, save, n):
    res = {}
    for label, resident in (('phase1', False), ('resident', True)):
        src, gate = make(name, save, 'gpu', 'gpu', resident)
        t0 = time.perf_counter()
        res[label], tick = run_steps(src, gate, n)
        print('%-9s %d ticks in %.1f s, status: %s' % (label, tick, time.perf_counter() - t0, src.step_modes()), flush=True)
        print('          plants %d, any fire %s, worms %s' % (src._plant_count(), src._any_fire(), src.creatures.counts()), flush=True)
        src.stop(); time.sleep(0.3)
    A, B = res['phase1'], res['resident']
    same = True
    for k in A:
        d = int((A[k] != B[k]).sum())
        same &= d == 0
        print('  %-4s %s' % (k, 'same' if d == 0 else '%d cells differ' % d))
    print('BIT-IDENTICAL' if same else 'DIFFERENT', flush=True)


def timing(name, save, secs):
    for label, fluid, plants, resident in (('CPU', 'model', 'model', False), ('GPU phase 1', 'gpu', 'gpu', False),
                                           ('GPU resident', 'gpu', 'gpu', True)):
        src, gate = make(name, save, fluid, plants, resident)
        src.speed = 0
        gate.set()
        time.sleep(3)                                  # warm up (kernel load, first allocations)
        t0, k0 = time.perf_counter(), src.tick
        time.sleep(secs)
        rate = (src.tick - k0) / (time.perf_counter() - t0)
        print('%-13s %6.1f ticks/s  (%.2fx game speed)  %s' % (label, rate, rate / 31, src.step_modes()), flush=True)
        src.stop(); time.sleep(0.5)


if __name__ == '__main__':
    mode, name = sys.argv[1], sys.argv[2]
    save = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].replace('.', '').isdigit() else None
    num = float(sys.argv[-1]) if sys.argv[-1].replace('.', '').isdigit() else (300 if mode == 'check' else 10)
    (check if mode == 'check' else timing)(name, save, int(num) if mode == 'check' else num)

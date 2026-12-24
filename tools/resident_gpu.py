"""DustView's model grid kept on the GPU between ticks (GPU phase 2, item 1; docs/dustview-performance.md).

Used by dustview.ModelSource when the water / lava / sand step is GPU and the vegetation / fire step is GPU or off.
Before this, each GPU step copied the whole grid up and back every tick (phase 1); here the grid lives on the GPU
and only these copies are made per tick:

  1. step(P)          border ring (saved), water step this -> next, band restored, ring put back; the next fluid
                      layers come down into the host copy M (5 layers, ~8 MB)
  -- CPU: springs / vents / drains, repels, trees, brushes, cracks, edges work on M in place, as before --
  2. plants(...)      M's fluid goes up into next, the (fire-tree-burst) plants up into this; the vegetation step
                      this -> next; the new plants come down into M (2 MB)
  -- CPU: village planting, worms / planters / wanderers, huts, tree cells on M in place --
  3. finish()         ground, sand and plants go up into next (creatures dig, plants painted; 4 MB), next becomes
                      this. Not waited for: the next tick's copies queue behind it on the same stream.

So the game-object code runs unchanged on full-size host arrays (pinned memory, no extra copies) and nothing
about it needs porting. M is the model's own working copy and is never published: publish() gives fresh copies
for the window (DustView calls it at most ~40 times a second).

Grid layout as everywhere in DustView: component 0 ground T, 1 sand, 2 fluid W, 3 sediment / lava heat,
6 / 7 vegetation / fire; outflows F (4 x N x N int32) apart. M = {'T', 'soft', 'W', 'sed', 'F', 'plants'} and
M_extra (8 x N x N uint32, components 6 / 7 used) are views of the pinned host copy.

One ResidentGrid per model (no shared buffers: DustView runs two model threads for a moment while a map loads,
docs/dustview-performance.md "GPU steps and switching maps"). All calls from the model's own thread.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dustsim_gpu
import ganja_gpu
import grid_gpu
import dustsim_nb as _nb

cuda = dustsim_gpu.cuda
f32, u32, i32 = np.float32, np.uint32, np.int32
FLUID = ('T', 'soft', 'W', 'sed')


class ResidentGrid:
    def __init__(self, N=512):
        self.N = N
        self.stream = cuda.stream()
        e = lambda dt: cuda.device_array((N, N), dt)
        self.S = [dict(T=e(f32), soft=e(f32), W=e(f32), sed=e(f32), F=cuda.device_array((4, N, N), i32),
                       c6=e(u32), c7=e(u32)) for _ in range(2)]
        self.cur = 0
        self.ring = grid_gpu.ring_buffer()
        self.ws = dustsim_gpu.Scratch(N, N)
        self.vs = ganja_gpu.Scratch(N)
        self.c = cuda.to_device(np.zeros(_nb.NCONST, f32))
        self.blocking = cuda.to_device(np.zeros(16, np.uint8))
        self.c_key = self.blk_key = None
        self.H = cuda.pinned_array((8, N, N), u32)       # host copy: components 0-7 (4 / 5 unused)
        self.HF = cuda.pinned_array((4, N, N), i32)      # host copy: outflows
        self.H[...] = 0
        self.M = {'T': self.H[0].view(f32), 'soft': self.H[1].view(f32), 'W': self.H[2].view(f32),
                  'sed': self.H[3].view(f32), 'F': self.HF, 'plants': self.H[6]}
        self.M_extra = self.H

    # ---- host <-> device helpers
    def _down(self, S, keys):
        s = self.stream
        for k in keys:
            S[k].copy_to_host(self._host(k), stream=s)

    def _up(self, S, keys):
        s = self.stream
        for k in keys:
            S[k].copy_to_device(self._host(k), stream=s)

    def _host(self, k):
        return {'T': self.M['T'], 'soft': self.M['soft'], 'W': self.M['W'], 'sed': self.M['sed'],
                'F': self.HF, 'c6': self.H[6], 'c7': self.H[7]}[k]

    @property
    def this(self):
        return self.S[self.cur]

    @property
    def next(self):
        return self.S[1 - self.cur]

    # ---- whole-state load / publish
    def load(self, G, extra):
        """The whole state from host arrays (start, after edits): G {'T', 'soft', 'W', 'sed', 'F'}, extra the
        8-component grid with plants in 6 / 7 (None: no plants)."""
        self.stream.synchronize()                        # an upload from the host copy may still be running
        for k in FLUID:
            self.M[k][...] = G[k]
        self.HF[...] = G['F']
        if extra is not None and len(extra) > 7:
            self.H[6], self.H[7] = extra[6], extra[7]
        else:
            self.H[6:8] = 0
        self._up(self.this, FLUID + ('F', 'c6', 'c7'))
        self.stream.synchronize()

    def publish(self):
        """Fresh host copies of the current state for the window: (G, extra) as ModelSource keeps them."""
        G = {k: self.M[k].copy() for k in FLUID}
        G['F'] = self.HF.copy()
        extra = np.zeros((8, self.N, self.N), u32)       # lazily zeroed: only 6 / 7 are written
        extra[6:8] = self.H[6:8]
        G['plants'] = extra[6]
        return G, extra

    # ---- one tick, in three parts
    def step(self, P):
        """Water / lava / sand step this -> next (border ring, band as dustsim.tick); next's fluid comes down
        into M. Returns M. Plants in M (6 / 7) stay this tick's (the step reads them for erosion blocking)."""
        from dustsim import EROSION_BLOCKING
        s, A, B = self.stream, self.this, self.next
        key = tuple(sorted((k, float(v)) for k, v in P.items() if isinstance(v, (int, float, np.floating))))
        if key != self.c_key:
            self.c.copy_to_device(_nb.constants(P), stream=s)
            self.c_key = key
        blk = EROSION_BLOCKING.tobytes()
        if blk != self.blk_key:
            self.blocking.copy_to_device(np.ascontiguousarray(EROSION_BLOCKING, np.uint8), stream=s)
            self.blk_key = blk
        grid_gpu.set_border_ring(A['T'], A['soft'], A['W'], A['sed'], P, stream=s, save=self.ring)
        dustsim_gpu.step_device(A['T'], A['soft'], A['W'], A['sed'], A['F'], A['c6'], self.blocking, self.c,
                                B['T'], B['soft'], B['W'], B['sed'], B['F'], self.ws, s)
        grid_gpu.restore_band(B, A, stream=s)
        grid_gpu.restore_ring(A['T'], A['soft'], A['W'], A['sed'], self.ring, stream=s)
        self._down(B, FLUID + ('F',))
        s.synchronize()
        return self.M

    def plants(self, block, propagate, on=True):
        """After the CPU's fluid edits: M's fluid up into next, M's plants (this tick's, with fire-tree bursts)
        up into this; the vegetation / fire step on this tick's starting state (ground, sand, water from before
        the water step, the game's job order) -> next; the new plants come down into M. on=False: plants kept."""
        s, A, B = self.stream, self.this, self.next
        self._up(B, FLUID + ('F',))
        if on:
            self._up(A, ('c6', 'c7'))
            ganja_gpu.step_device(A['c6'], A['c7'], A['T'], A['soft'], A['W'], block, propagate,
                                  out=(B['c6'], B['c7']), stream=s, scratch=self.vs)
            self._down(B, ('c6', 'c7'))
        s.synchronize()
        return self.M_extra

    def finish(self):
        """After the CPU's creature / village / planting edits: ground, sand and plants up into next; next
        becomes this. Not waited for (stream order covers the next tick; load() waits)."""
        self._up(self.next, ('T', 'soft', 'c6', 'c7'))
        self.cur = 1 - self.cur

    def counts(self):
        """(type 1 + 13 plant cells, burning cells) of the current plants (grid_gpu.vegetation_counts)."""
        return grid_gpu.vegetation_counts(self.this['c6'], stream=self.stream)

    def close(self):
        self.stream.synchronize()

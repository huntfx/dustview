"""The player sphere's pick-up and drop, as the game does them (dustai 0x100D8F00, read 2026-12-18).

The cursor (DustAi::Cursor) does not touch the grid itself: each frame it fills one of two request blocks
on the cell-list manager M = [[0x1017989C]+0x2C] (absorb: 0x10086A20 -> M+0x224..+0x250, flag M+0x284 bit 1;
drop: 0x10086AC0 -> M+0x254..+0x278, bit 2), and M's update 0x100DC610 runs them through 0x100D8F00 with the
frame time dt (seconds), then clears the flag. Rules: findings/ground-writers.md "The player sphere".

Grid: dustsim's dict G (T ground incl. sand, soft = sand, W fluid (lava < 0), sed = sediment for water /
temperature / 8 for lava); `extra` = the 8-component uint32 grid (components 6 / 7 for plants) or None.
Requests: dicts with the block's fields (names below); `read_requests` reads them from the running game.

    python sphere.py check     runs a pick-up and a drop of each material on a level file and prints the totals
"""
import math
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dustsim  # noqa: E402

SAND, WATER, LAVA = -1, -4, -8          # material codes in the request (M+0x224 / M+0x254)
LO, HI = 33, 479                        # cells 33..478 only (both axes)
F = np.float32
TWO_THIRDS = F(2.0 / 3.0)               # [0x10154ADC]
PI = F(math.pi)                         # [0x10163280]
PLANT_KIND = 0x10100000                 # cursor +0x614 = this + plant type

# Cursor_0.ai m_absorbedParams (memory order radius-to-absorb, radius-to-drop, rate, capacity); set 1 = Amplify
ABSORBED = {0: {WATER: (8.0, 9.0, 10.0, 1100.0), LAVA: (5.0, 8.0, 22.0, 2200.0), SAND: (6.0, 12.0, 16.0, 1100.0),
                'plants': (5.0, 11.0, 1.0, 1100.0)}}
LAVA_EXPEL_TEMPERATURE = 120.0          # m_lavaExpelTemperature as seen live (dropped lava = 15.00 = 120 x 0.125)


def _ok(c, r):
    return LO <= c < HI and LO <= r < HI


def _set_sand(G, c, r, v):
    """0x100D80F0: sand := clamp(v, 0, 255); ground := clamp(hard + v, 0, 255), hard = max(ground - sand, 0)."""
    T, S = G['T'], G['soft']
    hard = max(F(T[r, c] - S[r, c]), F(0))
    S[r, c] = min(max(F(v), F(0)), F(255))
    T[r, c] = min(max(F(hard + F(v)), F(0)), F(255))


def _clear_plant(extra, c, r, ptype=0):
    """Plant byte := ptype, vegetation time := 0, fire time := 0 with the fire bit off (0x100D74B0)."""
    if extra is None:
        return
    c6, c7 = extra[6], extra[7]
    c6[r, c] = np.uint32((int(c6[r, c]) & ~0xFF) | (ptype & 0xFF))
    c7[r, c] = 0


def absorb(G, req, dt, extra=None):
    """One frame of the absorb request. req: material, col, row, capacity (+0x230), radius (+0x234), rate (+0x238),
    temperature (+0x23C, carried average), sed_conc (+0x240, carried average), strength (+0x244), held (+0x248),
    flags (+0x250: bit 0 = an "infinite" effect, bit 1 = the plants effect).
    Returns dict(held, temperature, sed_conc, plant_counts) = what the cursor stores afterwards (for sand also
    the most common plant type picked up, which feeds the cursor's plant memory 0x100D7590)."""
    mat, col, row = req['material'], int(req['col']), int(req['row'])
    cap, rad, rate = F(req['capacity']), F(req['radius']), F(req['rate'])
    strength, held, flags = F(req['strength']), F(req['held']), int(req.get('flags', 0))
    avg_t, avg_s = F(req.get('temperature', 0.0)), F(req.get('sed_conc', 0.0))
    counts = [0] * 16
    W, Sd, S = G['W'], G['sed'], G['soft']
    if mat == SAND:
        amount = F(rate * strength * F(dt))
        lo, hi = F(0), F(cap - held)                    # 0x10026EE0 clamp
        amount = hi if hi - amount < 0 else (amount if amount - lo >= 0 else lo)
        r = int(F(F(rad * strength) * TWO_THIRDS))
        plants_mode = bool(flags & 2)
        if plants_mode:
            amount = F(0.1)
        acc = F(0)
        go = cap > held or bool(flags & 3)
        for c, y in dustsim.game_disc_cells(col, row, r):
            if not go:
                break
            if _ok(c, y):
                ptype = int(extra[6][y, c]) & 0xF if extra is not None else 0
                a = F(0) if plants_mode and ptype == 0 else amount
                s = F(S[y, c])
                if s > a:
                    _set_sand(G, c, y, F(s - a))
                    took = a
                else:
                    _set_sand(G, c, y, F(0))
                    took = s
                counts[ptype] += 1
                _clear_plant(extra, c, y)
                acc = F(acc + took)
            go = cap > F(acc + held) or bool(flags & 1) or plants_mode
        held = F(held + acc) if not (flags & 3) else F(0)
        return dict(held=held, temperature=avg_t, sed_conc=avg_s, plant_counts=counts, taken=acc)
    # water / lava: up to `amount` from every cell of the disc while the sphere is not full
    rr = F(rate * strength * F(dt))
    amount = max(rr, F(0))
    if F(cap - held) - rr < 0:
        amount = F(cap - held)
    r = int(F(F(strength * rad) * TWO_THIRDS))
    taken = F(0)
    for c, y in dustsim.game_disc_cells(col, row, r):
        if not (cap > held or flags):
            break
        if not _ok(c, y):
            continue
        w = F(W[y, c])
        if mat == WATER and w > 0:
            tcell = F(0)                                # 0x10018E00: water has no temperature
            take = w if amount - w >= 0 else amount
            sed = F(Sd[y, c])
            W[y, c] = F(w - take)
            sed_taken = F(F(sed / w) * take)
            Sd[y, c] = F(sed - sed_taken)
            new = F(take + held)
            avg_t = max(F(F(F(take * tcell) + F(held * avg_t)) / new), F(0))
            avg_s = max(F(F(F(held * avg_s) + sed_taken) / new), F(0))
            held, taken = new, F(taken + take)
        elif mat == LAVA and w < 0:
            tcell = F(F(Sd[y, c]) * F(8))
            take = min(amount, F(-w))
            nw = F(take + w)
            W[y, c] = nw
            if nw >= 0:
                Sd[y, c] = F(0)
            new = F(take + held)
            avg_t = max(F(F(F(take * tcell) + F(held * avg_t)) / new), F(0))
            held, taken = new, F(taken + take)
    return dict(held=held, temperature=avg_t, sed_conc=(avg_s if mat == WATER else F(0)), plant_counts=counts,
                taken=taken)


def drop(G, req, dt, extra=None, P=None):
    """One frame of the drop request. req: material, col, row, radius (+0x264), rate (+0x260, 0 when the ground +
    fluid at the cursor is 250 or more: 0x10086310), temperature (+0x268: carried average; for lava the cursor
    passes m_lavaExpelTemperature instead), sed_conc (+0x26C), strength (+0x270; below 0 = drop everything at once,
    radius-to-drop), held (+0x274), flags (+0x278: bit 0 infinite, bit 1 plants), plant_type (cursor +0x614 minus
    0x10100000, sand only; 0 = none). Returns dict(held) and for fluids the modifier entry it sent."""
    mat, col, row = req['material'], int(req['col']), int(req['row'])
    rad, rate, strength = F(req['radius']), F(req['rate']), F(req['strength'])
    held, flags = F(req['held']), int(req.get('flags', 0))
    r_f = F(int(F(rad * TWO_THIRDS)))                  # trunc, then floor (no-op for radius >= 0)
    if mat in (WATER, LAVA):
        area = F(F(r_f * r_f) * PI)
        if strength < 0:
            per = F(held / area)
            per = per if per >= 0 else F(0)
        else:
            rr = F(F(strength * rate) * F(dt))
            per = max(rr, F(0))
            if held - rr < 0:
                per = held
        entry = dict(type=0, col=col, row=row, radius=float(r_f), amount=float(per),
                     sediment=float(F(per * F(req.get('sed_conc', 0.0)))),
                     temperature=float(F(F(req.get('temperature', 0.0)) * F(0.125))))
        ys, xs = dustsim.disc(col, row, float(r_f))     # the simulator's own Modify (slot 9), like a spring
        dustsim.fluid_modifier(G, ys, xs, entry['amount'], entry['sediment'], entry['temperature'], P)
        left = F(0) if strength < 0 else F(held - F(per * area))
        return dict(held=left, entry=entry)
    # sand: written straight into the grid
    plants_mode = bool(flags & 2)
    if strength >= 0:
        per = F(F(strength * rate) * F(dt))
        per = held if held - per < 0 else (per if per >= 0 else F(0))
        r = int(F(strength * r_f))
    else:
        per = max(F(held / F(math.floor(F(F(r_f * r_f) * PI)))), F(0))
        r = int(r_f)
    ptype = int(req.get('plant_type', 0))
    dropped = F(0)
    go = held > 0
    for c, y in dustsim.game_disc_cells(col, row, r):
        if not go:
            break
        if _ok(c, y):
            s = F(G['soft'][y, c])
            if plants_mode:
                bare = extra is None or (int(extra[6][y, c]) & 0xF) == 0
                x = F(0.5) if bare else F(0)
            else:
                x = per
            _set_sand(G, c, y, F(s + x))
            _clear_plant(extra, c, y, ptype)
            dropped = F(dropped + x)
        go = held > dropped or bool(flags & 3)
    left = max(F(held - dropped), F(0)) if strength >= 0 else F(0)
    return dict(held=left, dropped=dropped)


def plant_memory(state, picked_type, count, sand_taken, first=20, change=0, clearing=2500000.0):
    """The cursor's carried plant type (0x100D7590; state dict: type (+0x614), candidate (+0x61C), count (+0x620),
    bare (+0x624)). picked_type 0 = no plants this frame: the bare-sand total grows and past `clearing`
    (m_clearingVegetationSoftQuantity) the type is forgotten. Else counts toward the candidate; the type is
    taken once the count passes `first` (m_firstVegetationThreshold, while none is carried) or `change`
    (m_changeVegetationThreshold; not in Cursor_0.ai and not set by the constructor, so presumably 0: any
    plant pick-up then sets the type at once)."""
    if picked_type == 0:
        state['bare'] = state.get('bare', 0.0) + sand_taken
        if state['bare'] >= clearing and state.get('type', 0):
            state.update(type=0, count=0, candidate=0, bare=0.0)
        return state
    if state.get('candidate') != picked_type:
        state['candidate'], state['count'] = picked_type, count
    else:
        state['count'] = state.get('count', 0) + count
    if (state['count'] > first and not state.get('type')) or state['count'] > change:
        state.update(type=state['candidate'], count=0, candidate=0)
    state['bare'] = 0.0
    return state


# ---------------------------------------------------------------- the cursor around the requests
MIN_FLUID, MIN_SOFT, MIN_LAVA = 0.1, 0.05, 0.0   # Cursor_0.ai m_minFluidHeight / m_minSoftHeight / m_minLavaHeight
RAMP_PER_FRAME = 0.1        # input manager 0x10116B60: a mouse / key "trigger" rises 0.1 per frame while held,
FRAME = 1.0 / 30            # falls 0.1 per frame after release, clamped 0..1 ([0x10159424]); a pad trigger = its pressure
SAND_PLANT_FIRST, SAND_PLANT_CHANGE = 20, 0       # m_firstVegetationThreshold; m_changeVegetationThreshold (not set)
CLEARING_SOFT = 2500000.0                          # m_clearingVegetationSoftQuantity


def _any_cell(col, row, radius, test):
    for c, y in dustsim.game_disc_cells(col, row, radius):
        if _ok(c, y) and test(y, c):
            return True
    return False


def pick_material(G, col, row, material=None, held=0.0, params=None):
    """What the cursor would pick up at (col, row) (dustai 0x10088880, grid part; villagers / trees / items
    under the cursor come first in the game and are not modelled). Checked in this order, a later find wins:
      water: any cell within trunc(absorb radius 8) with water > m_minFluidHeight 0.1;
      lava:  any cell within trunc(5) with lava > m_minLavaHeight 0;
      sand:  only when the cursor's own cell has 0 <= fluid < 0.1 (with m_minLavaHeight 0 a lava cell never
             qualifies), then any cell within trunc(6) with sand > m_minSoftHeight 0.05.
    The radius is the whole absorb radius (not x 2/3, not x strength). A material is only looked for while the
    sphere is empty or holds that material, and holds less than its capacity (a Breath power lifts both limits;
    not modelled). Returns SAND / WATER / LAVA or None."""
    params = params or ABSORBED[0]
    W, S = G['W'], G['soft']
    found = None
    for mat, test in ((WATER, lambda y, c: W[y, c] > MIN_FLUID), (LAVA, lambda y, c: -W[y, c] > MIN_LAVA)):
        if material in (None, mat) and params[mat][3] > held and _any_cell(col, row, int(params[mat][0]), test):
            found = mat
    f = float(W[row, col])
    if (MIN_FLUID > f >= 0) or (MIN_LAVA > -f and f <= 0):
        if material in (None, SAND) and params[SAND][3] > held and \
                _any_cell(col, row, int(params[SAND][0]), lambda y, c: S[y, c] > MIN_SOFT):
            found = SAND
    return found


class Sphere:
    """The player's sphere between frames: what it holds and how much (cursor +0x608 / +0x650), the carried
    temperature / sediment concentration (+0x65C / +0x660), the carried plant type (+0x614..+0x624) and the two
    button values (strength). frame() is one game frame of holding the pick-up or the drop button."""
    NAMES = {WATER: 'water', LAVA: 'lava', SAND: 'sand', None: 'nothing'}

    def __init__(self, params=None, ramp=True):
        self.params = params or ABSORBED[0]
        self.ramp = ramp                 # True: mouse / key ramp (0.1 per frame); False: full strength at once
        self.material, self.held, self.temperature, self.sed_conc = None, F(0), F(0), F(0)
        self.plants = {}                 # plant_memory state; 'type' = carried plant type (0 = none)
        self.values = {'absorb': 0.0, 'drop': 0.0}
        self.last = None                 # what the last frame did, for the status line

    def capacity(self):
        return self.params[self.material][3] if self.material is not None else 0.0

    def _input(self, button, dt):
        """The input manager's trigger value for this frame: rises while `button` is held, the other falls."""
        step = RAMP_PER_FRAME * dt / FRAME
        for k in self.values:
            if k == button:
                self.values[k] = min(1.0, self.values[k] + step) if self.ramp else 1.0
            else:
                self.values[k] = max(0.0, self.values[k] - step)
        return self.values.get(button, 0.0)

    def frame(self, G, col, row, button, dt=FRAME, extra=None, P=None):
        """button: 'absorb' (pick-up held), 'drop' (drop held), 'drop all' (everything at once, strength -1,
        dt 1, as the cursor's forced drop 0x1008D06C) or None (released). Changes G / extra in place."""
        self.last = None
        strength = self._input(button if button != 'drop all' else None, dt)
        if button == 'absorb':
            mat = pick_material(G, col, row, self.material, float(self.held), self.params)
            if mat is None:
                f = float(G['W'][row, col])
                if self.material is not None and self.held >= self.capacity():
                    self.last = ('waiting', 'full')
                elif self.material == SAND and f >= MIN_FLUID:
                    # sand is only taken from a dry centre; slumping sand flows as mud (fluid), so a dug hole
                    # often holds > 0.1 for a while (findings/ground-writers.md "What gets picked up")
                    self.last = ('waiting', 'mud / water %.2f under the cursor (sand only from a dry centre)' % f)
                elif self.material == SAND and f < 0:
                    self.last = ('waiting', 'lava under the cursor')
                else:
                    self.last = ('waiting', 'no %s within reach' % self.NAMES[self.material]
                                 if self.material is not None else 'nothing to pick up here')
                return
            rad, _, rate, cap = self.params[mat]
            out = absorb(G, dict(material=mat, col=col, row=row, capacity=cap, radius=rad, rate=rate,
                                 temperature=self.temperature, sed_conc=self.sed_conc, strength=strength,
                                 held=self.held, flags=0), dt, extra)
            self.material, self.held = mat, out['held']
            self.temperature, self.sed_conc = out['temperature'], out['sed_conc']
            if mat == SAND:
                counts = out['plant_counts']
                best = max(range(1, 16), key=lambda t: (counts[t], -t))
                n = counts[best]
                plant_memory(self.plants, best if n else 0, n, float(out['taken']),
                             SAND_PLANT_FIRST, SAND_PLANT_CHANGE, CLEARING_SOFT)
            self.last = ('picked up', mat, float(out['taken']), strength)
            return
        if button not in ('drop', 'drop all') or self.material is None or self.held <= 0:
            return
        mat = self.material
        rad, rdrop, rate, _ = self.params[mat]
        if button == 'drop all':
            strength, dt = -1.0, 1.0
        if float(G['T'][row, col]) + abs(float(G['W'][row, col])) >= 250:   # 0x10086310: no room above
            rate = 0.0
        temp = LAVA_EXPEL_TEMPERATURE if mat == LAVA else float(self.temperature)
        before = float(self.held)
        out = drop(G, dict(material=mat, col=col, row=row, radius=(rad if strength >= 0 else rdrop), rate=rate,
                           temperature=temp, sed_conc=self.sed_conc, strength=strength, held=self.held, flags=0,
                           plant_type=self.plants.get('type', 0)), dt, extra, P)
        self.held = out['held']
        self.last = ('dropped', mat, before - float(self.held), strength)
        if self.held <= 0:               # empty: forget the material, its averages and the plant type (0x1008BCE3)
            self.material, self.held, self.temperature, self.sed_conc = None, F(0), F(0), F(0)
            self.plants = {}

    def empty(self):
        self.material, self.held, self.temperature, self.sed_conc, self.plants = None, F(0), F(0), F(0), {}

    def describe(self):
        if self.material is None:
            return 'sphere empty' + ('\nnot picking up: %s' % self.last[1]
                                     if self.last is not None and self.last[0] == 'waiting' else '')
        s = 'sphere: %s %.0f / %.0f' % (self.NAMES[self.material], float(self.held), self.capacity())
        if self.material == SAND and self.plants.get('type'):
            s += ', carrying plant type %d' % self.plants['type']
        if self.last is not None and self.last[0] == 'waiting':
            s += '\nnot picking up: %s' % self.last[1]
        return s


# ---------------------------------------------------------------- live
ABSORB_FMT = '<i2i8fII'    # M+0x224: material, col, row, capacity, radius, rate, temperature, sed_conc, strength, held, ?, ?flags
DROP_FMT = '<i2i6fI'       # M+0x254: material, col, row, rate, radius, temperature, sed_conc, strength, held, flags


def read_requests(p, M):
    """The last absorb / drop request blocks (they stay filled after the update clears the M+0x284 flags) and
    the pending flags. p: a process reader with read(addr, n); M: the cell-list manager's address."""
    a = struct.unpack(ABSORB_FMT, p.read(M + 0x224, 0x30))
    d = struct.unpack(DROP_FMT, p.read(M + 0x254, 0x28))
    flags = struct.unpack('<I', p.read(M + 0x284, 4))[0]
    absorb_req = dict(zip(('material', 'col', 'row', 'capacity', 'radius', 'rate', 'temperature', 'sed_conc',
                           'strength', 'held', 'unused', 'flags'), a))
    drop_req = dict(zip(('material', 'col', 'row', 'rate', 'radius', 'temperature', 'sed_conc', 'strength', 'held',
                         'flags'), d))
    return absorb_req, drop_req, flags


def _check():
    import compare_sim
    T, So, W, C3, _ = compare_sim.load_map(sys.argv[2] if len(sys.argv) > 2 else 'ALPHA_Map3_Vallee')
    G = dict(T=T, soft=So, W=W, sed=C3, F=np.zeros((4, 512, 512), np.int32))
    wet = np.argwhere(W > 2)
    dry = np.argwhere((W == 0) & (So > 2))
    wr, wc = (int(v) for v in wet[len(wet) // 2])
    sr, sc = (int(v) for v in dry[len(dry) // 2])
    dt = 1 / 30
    for name, mat, (r_, c_) in (('water', WATER, (wr, wc)), ('sand', SAND, (sr, sc))):
        rad, rdrop, rate, cap = ABSORBED[0][mat]
        held = F(0)
        before = float((W if mat == WATER else So).sum())
        for _ in range(30):
            out = absorb(G, dict(material=mat, col=c_, row=r_, capacity=cap, radius=rad, rate=rate, strength=1.0,
                                 held=held, flags=0), dt)
            held = out['held']
        after = float((W if mat == WATER else So).sum())
        print(f'{name}: 30 frames of pick-up at ({c_}, {r_}) strength 1: sphere {held:.2f}, grid lost {before - after:.2f}')
        before = after
        out = drop(G, dict(material=mat, col=c_ + 40, row=r_, radius=rdrop, rate=rate, strength=-1.0, held=held,
                           flags=0), dt)
        after = float((W if mat == WATER else So).sum())
        print(f'{name}: drop all at ({c_ + 40}, {r_}): sphere {out["held"]:.2f}, grid gained {after - before:.2f}')


def _hold():
    """Hold pick-up for 2 s then drop for 2 s (mouse ramp, 30 fps) on water and on dry sand; per-second totals."""
    import compare_sim
    T, So, W, C3, _ = compare_sim.load_map(sys.argv[2] if len(sys.argv) > 2 else 'ALPHA_Map3_Vallee')
    G = dict(T=T, soft=So, W=W, sed=C3, F=np.zeros((4, 512, 512), np.int32))
    wet = np.argwhere(W > 2)
    dry = np.argwhere((W == 0) & (So > 2))
    for name, (r_, c_) in (('water', wet[len(wet) // 2]), ('sand', dry[len(dry) // 2])):
        r_, c_ = int(r_), int(c_)
        sp = Sphere()
        print('%s at (%d, %d): picks up %s' % (name, c_, r_, Sphere.NAMES[pick_material(G, c_, r_)]))
        for button, where in (('absorb', c_), ('drop', c_ + 30)):
            for f in range(60):
                sp.frame(G, where, r_, button)
                if f in (0, 4, 9, 29, 59):
                    print('  %s frame %2d strength %.1f: %s; %s' % (button, f + 1, sp.values.get(button, 0),
                          'nothing' if sp.last is None or sp.last[0] == 'waiting' else '%.1f' % sp.last[2], sp.describe()))
            sp.frame(G, where, r_, None)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'hold':
        _hold()
    elif len(sys.argv) > 1 and sys.argv[1] == 'check':
        _check()
    else:
        print(__doc__)

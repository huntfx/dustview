"""Worms (destroyers, Creature_H) and planters (Creature_A) for DustView's model mode.

Rules from dustai, the .ai settings and a 12-minute live log on Story 3 (2026-12-17); evidence in
findings/villages-villagers-creatures.md "Destroyers (worms)" and "How worms arrive", and the dig in
findings/water-lava-sim.md "Worms". What is exact and what is approximated:

  exact (from the code / settings, checked live where noted):
    - arrival: the level script's SpawnAnimal puts NbAnimals at one cell centre (LevelSchedule.animal_spawns),
      once type 1 + type 13 plant cells reach the rule's threshold (plant_count);
    - start values: age random 0..50 s, time since breeding random 0..30 s;
    - speed (walk 4 units/s for worms, 3 for planters; 1 cell = 1.5 units), moves into cells outside 33..478 refused;
    - life 500 s (checked live), then ~4 s dying (no digging), then gone;
    - breeding: one young at the parent's spot when time since breeding > 200 s (x 2 with more than one other
      of its kind within 10 units), only while planters + destroyers alive number under 10; every animal due
      breeds in the same frame when the cap opens (checked live: whole generations of ~10);
    - death by drowning (water deeper than 7 at its point), lava at its cell, or its cell's plant burning;
    - the worm's dig: every AI update, a 5-cell plus around the cell of the previous update loses 0.02 sand
      (ground drops with it, never into rock) and its plants (cells 33..478 only; two worms on one cell in
      one frame dig once: the game's lists set values); the planter: each time its cell changes, the plus
      around it gets plant type 13 (no sand check).
  approximated:
    - keeping out of deep water: the animal's grid sensor (3 units) is set up with its water limit 7 and a slope
      limit 2 and the steering is repelled by the cells it lists; the sensor's own test was not read, so here
      cells within 2 cells holding water deeper than 7 push it away (slopes not used);
    - the walk: the game steers with boids flocking (separation / cohesion / alignment) and otherwise a
      random wander step whose turn angle comes from the engine's shared random generator (not read), so the
      paths here only match on average: a random heading jitter (WANDER_TURN), pulled back towards the
      anchor beyond the wander radius (13.3 cells), plus separation from close neighbours;
    - a new walk (new anchor at the current spot) after 20-55 s (live: 36 anchor changes, median 37 s);
    - the drowning depth: bilinear over the 4 cells around the point (the game: 2 x 2 corner means and a
      triangle plane, findings "Death").
  not modelled: rage (worms among trees run instead of digging; what it does to the trees is not read),
  fleeing from villagers (villagers are not simulated), the sphere's attract power, behaviour 0x07.

An animal is a dict: kind ('destroyer' / 'planter'), x, y (cell units: cell = int(x), centre = c + 0.5),
heading (radians), vx, vy, ax, ay (anchor), walk (seconds left of this walk), age, since (time since last
breeding), dying (seconds left, or None), prev (col, row) of the previous update, why (cause of death).
"""
import math, random
import numpy as np

UNITS_PER_CELL = 1.5                       # dustai 0x101400C0: cell = trunc((x + 384) * 2 / 3)
DT = 1 / 31                                # one AI update per simulation tick (live: one dig per tick)
KINDS = {                                  # Creature_H_1.ai / Creature_A_1.ai
    'destroyer': dict(walk=4.0, dig=True, plant=None),
    'planter': dict(walk=3.0, dig=False, plant=13),
}
SPAWN_KIND = {'10040008': 'destroyer', '10040001': 'planter'}   # SpawnAnimal species (sav_sources.SPAWN_SPECIES)
MAX_AGE = 500.0                            # m_maxAge
RANDOM_AGE = 50.0                          # m_randomCurrentAge
RANDOM_SINCE = 30.0                        # m_randomTimeSinceLastBreeding
BREED_EVERY = 200.0                        # m_timeBetweenBreedings
CROWD_FACTOR = 2.0                         # m_timeBetweenBreedingsModifier, with > m_congenersCountThreshold (1) near
PERCEPTION = 10.0 / UNITS_PER_CELL         # m_perceptionRadius, in cells
WANDER_RADIUS = 2 * PERCEPTION             # +0x3D8 = perception x 2 = 13.3 cells
SEPARATION = 12.0 / UNITS_PER_CELL         # m_separationRadius, in cells
CAP = 10                                   # VGD_0.ai m_nbMaxAnimals: planters + destroyers
DYING_TIME = 4.0                           # live: gone ~4 s after age 500
WATER_MAX = 7.0                            # m_waterThresholdMax
TURN_RATE = math.pi                        # m_walkingRotationSpeed 180 deg/s
SENSOR = 2                                 # grid sensor reach: 3 units = 2 cells
REPULSION = 2.0                            # m_repulsionFactor
BLEND = 0.2                                # new velocity blended in per frame
WANDER_TURN = math.radians(15)             # approximation: random heading change per frame, uniform +-
WALK_TIME = (20.0, 55.0)                   # approximation: seconds per walk (live median 37 s between anchors)
DIG_DEPTH = 0.02                           # m_fDestroyDeepth (per AI update, not per second)
PLUS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))   # radius trunc(2 x 2/3) = 1
LO, HI = 33, 478                           # cells the AI edits / walks on


def cell_of_world(x):
    return int((x + 384) * 2 / 3)


def new_animal(kind, x, y, rng, age=None, since=None, anchor=None):
    """An animal at (x, y) in cell units with the game's start values (dustai 0x1004FC70) unless given."""
    h = rng.uniform(-math.pi, math.pi)
    ax, ay = anchor if anchor is not None else (x, y)
    return dict(kind=kind, x=float(x), y=float(y), heading=h, vx=0.0, vy=0.0, ax=float(ax), ay=float(ay),
                walk=rng.uniform(*WALK_TIME), age=rng.uniform(0, RANDOM_AGE) if age is None else float(age),
                since=rng.uniform(0, RANDOM_SINCE) if since is None else float(since), dying=None,
                prev=(int(x), int(y)), why=None)


def from_save(records, rng):
    """Animals from sav_sources.animals(u) records (world position, age, since breeding, anchor cell)."""
    out = []
    for a in records:
        x, y = (a['x'] + 384) / UNITS_PER_CELL, (a['y'] + 384) / UNITS_PER_CELL
        if not (LO <= x < HI + 1 and LO <= y < HI + 1):
            continue
        out.append(new_animal(a['kind'], x, y, rng, age=a['age'], since=a['since_breeding'],
                              anchor=(a['anchor_col'] + 0.5, a['anchor_row'] + 0.5)))
    return out


def from_live(records, rng):
    """Animals from live_generators.creatures(p) records (world x / y, anchor, age, since breeding)."""
    out = []
    for a in records:
        x, y = (a['wx'] + 384) / UNITS_PER_CELL, (a['wy'] + 384) / UNITS_PER_CELL
        if not (LO <= x < HI + 1 and LO <= y < HI + 1):
            continue
        ax, ay = a.get('ax'), a.get('ay')
        anchor = ((ax + 384) / UNITS_PER_CELL, (ay + 384) / UNITS_PER_CELL) if (
            ax == ax and ay == ay and abs(ax) < 1e4 and abs(ay) < 1e4) else None
        out.append(new_animal(a['kind'], x, y, rng, age=min(a['age'], MAX_AGE), since=a['since_breed'], anchor=anchor))
    return out


def spawn(kind, col, row, count, rng):
    """SpawnAnimal: `count` animals at the centre of cell (col, row) (dustai 0x100A75D0 / 0x10012EE0)."""
    return [new_animal(kind, col + 0.5, row + 0.5, rng) for _ in range(int(count))]


def plant_count(c6):
    """The level script's plant cover (LevelParameters m_nbVegetCell): cells whose plant type (component 6 low
    nibble) is 1 or 13, the two species in m_vegetToCount (dustai 0x100359B0; findings "How worms arrive")."""
    t = np.asarray(c6, np.uint32) & 15
    return int(np.count_nonzero((t == 1) | (t == 13)))


def _depth(W, x, y):
    """Water depth at point (x, y): bilinear over the 4 cells around it (lava counts as 0)."""
    fx, fy = x - 0.5, y - 0.5
    c0, r0 = int(math.floor(fx)), int(math.floor(fy))
    tx, ty = fx - c0, fy - r0
    d = 0.0
    for dc, dr, w in ((0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)), (0, 1, (1 - tx) * ty), (1, 1, tx * ty)):
        c, r = min(max(c0 + dc, 0), 511), min(max(r0 + dr, 0), 511)
        d += w * max(float(W[r, c]), 0.0)
    return d


def _steer(a, others, rng, dt, W=None):
    """New heading for a walking animal: away from deep water and neighbours if any are close, else a random
    wander step, turned back towards the anchor once outside the wander radius (approximation of 0x10027B00)."""
    sx = sy = 0.0
    if W is not None:                      # the grid sensor (+0x434 / +0x438): cells within 3 units, filter kind 6
        col, row = int(a['x']), int(a['y'])   # with m_waterThresholdMax 7 (and a slope limit 2, not modelled)
        for dr in range(-SENSOR, SENSOR + 1):
            for dc in range(-SENSOR, SENSOR + 1):
                c, r = col + dc, row + dr
                if (dc or dr) and 0 <= c < 512 and 0 <= r < 512 and W[r, c] > WATER_MAX:
                    dx, dy = a['x'] - (c + 0.5), a['y'] - (r + 0.5)
                    d2 = max(dx * dx + dy * dy, 0.05)
                    sx += REPULSION * dx / d2
                    sy += REPULSION * dy / d2
    for b in others:
        if b is a:
            continue
        dx, dy = a['x'] - b['x'], a['y'] - b['y']
        d2 = dx * dx + dy * dy
        if 1e-6 < d2 < SEPARATION * SEPARATION:
            sx += dx / d2
            sy += dy / d2
        elif d2 <= 1e-6:                   # on the same spot (just spawned / born): push apart at random
            ang = rng.uniform(-math.pi, math.pi)
            sx += math.cos(ang)
            sy += math.sin(ang)
    h = a['heading']
    ox, oy = a['ax'] - a['x'], a['ay'] - a['y']
    if sx or sy:
        want = math.atan2(sy, sx)
    elif ox * ox + oy * oy > WANDER_RADIUS * WANDER_RADIUS:
        want = math.atan2(oy, ox)
    else:                                  # random wander step
        return h + rng.uniform(-WANDER_TURN, WANDER_TURN)
    turn = (want - h + math.pi) % (2 * math.pi) - math.pi
    lim = TURN_RATE * dt                   # steering forces and the pull home turn at the rotation speed
    return h + max(-lim, min(lim, turn))


class Creatures:
    """The animals of one model run, stepped once per simulation tick."""

    def __init__(self, animals=(), seed=1):
        self.rng = random.Random(seed)
        self.animals = [dict(a) for a in animals]
        self.births = self.deaths = 0
        self.last_death = None             # (kind, why, age)

    def add(self, animals):
        self.animals = self.animals + list(animals)

    def counts(self):
        alive = [a for a in self.animals if a['dying'] is None]
        return (sum(1 for a in alive if a['kind'] == 'destroyer'), sum(1 for a in alive if a['kind'] == 'planter'))

    def step(self, G, c6, c7, dt=DT):
        """One AI update: ages, deaths, breeding, movement, then the digs / planting written into G (T, soft,
        W) and the plant layers c6 / c7 (in place; c6 / c7 may be None, then plants are neither read nor
        written). Returns True if any cell changed."""
        rng = self.rng
        animals = self.animals
        W = G['W']
        alive = [a for a in animals if a['dying'] is None]
        allowed = len(alive) < CAP         # VGD: one flag for both species, checked before anyone breeds
        born, dig, plant = [], set(), set()
        for a in animals:
            a['age'] = min(a['age'] + dt, MAX_AGE)
            a['since'] += dt
            if a['dying'] is not None:
                a['dying'] -= dt
                continue
            col, row = int(a['x']), int(a['y'])
            why = None
            if a['age'] >= MAX_AGE:
                why = 'age'
            elif W[row, col] < 0:
                why = 'lava'
            elif W[row, col] > 0 and _depth(W, a['x'], a['y']) > WATER_MAX:
                why = 'drowned'
            elif c6 is not None and int(c6[row, col]) & 0x40:
                why = 'fire'
            if why:
                a['dying'], a['why'] = DYING_TIME, why
                self.deaths += 1
                self.last_death = (a['kind'], why, a['age'])
                continue
            near = [b for b in alive if b is not a and b['kind'] == a['kind']
                    and (b['x'] - a['x']) ** 2 + (b['y'] - a['y']) ** 2 <= PERCEPTION * PERCEPTION]
            every = BREED_EVERY * (CROWD_FACTOR if len(near) > 1 else 1.0)
            if allowed and a['since'] > every:
                born.append(new_animal(a['kind'], a['x'], a['y'], rng))
                born[-1]['heading'] = a['heading']
                a['since'] = 0.0
                self.births += 1
            # walk
            spec = KINDS[a['kind']]
            a['walk'] -= dt
            if a['walk'] <= 0:             # a new walk behaviour: the anchor moves to where it stands
                a['ax'], a['ay'], a['walk'] = a['x'], a['y'], rng.uniform(*WALK_TIME)
            a['heading'] = _steer(a, alive, rng, dt, W)
            v = spec['walk'] / UNITS_PER_CELL
            a['vx'] += BLEND * (v * math.cos(a['heading']) - a['vx'])
            a['vy'] += BLEND * (v * math.sin(a['heading']) - a['vy'])
            nx, ny = a['x'] + a['vx'] * dt, a['y'] + a['vy'] * dt
            if LO <= nx < HI + 1 and LO <= ny < HI + 1:
                a['x'], a['y'] = nx, ny
            else:                          # the game refuses the move; turn round so it does not stick
                a['heading'] += math.pi
                a['vx'] = a['vy'] = 0.0
            # dig / plant
            if spec['dig']:                # around the cell stored at the previous update, then store this one
                pc, pr = a['prev']
                dig.update((pc + dc, pr + dr) for dc, dr in PLUS)
            cell = (int(a['x']), int(a['y']))
            if spec['plant'] and cell != a['prev']:
                plant.update((cell[0] + dc, cell[1] + dr) for dc, dr in PLUS)
            a['prev'] = cell
        gone = [a for a in animals if a['dying'] is not None and a['dying'] <= 0]
        self.animals = [a for a in animals if not (a['dying'] is not None and a['dying'] <= 0)] + born
        changed = False
        T, S = G['T'], G['soft']
        f = np.float32
        for c, r in dig:                   # sand list then ground list (dustai 0x100218F0): values set once per cell
            if not (LO <= c <= HI and LO <= r <= HI):
                continue
            s = S[r, c]
            ns = max(s - f(DIG_DEPTH), f(0))
            if ns != s:
                T[r, c] = (T[r, c] - s) + ns
                S[r, c] = ns
                changed = True
            if c6 is not None and int(c6[r, c]) & 0xFF:   # plant cleared: type 0, fire off, timers 0
                c6[r, c] = np.uint32(int(c6[r, c]) & ~0xFF)
                c7[r, c] = 0
                changed = True
        if c6 is not None:
            for c, r in plant:
                if LO <= c <= HI and LO <= r <= HI:
                    c6[r, c] = np.uint32((int(c6[r, c]) & ~0xFF) | 13)
                    c7[r, c] = 0
                    changed = True
        return changed or bool(gone) or bool(born)

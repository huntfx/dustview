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
    - water deeper than 7 at its point starts a swim (dustai behaviour 0x0E, state 0x100295C0; read 2026-12-18):
      towards the nearest shore cell (dry plus of 5 cells, ground <= surface + 5, within 20 rings) at 5 units/s
      (planter 3) plus a drift of net outflow x 10, no digging / breeding; ends at depth <= 2 or a dry cell;
      still deeper than 2 after 20 s = drowned (until 2026-12-18 the model drowned it at once at 7);
    - death by drowning (above), lava at its cell, or its cell's plant burning;
    - the worm's dig: every AI update, a 5-cell plus around the cell of the previous update loses 0.02 sand
      (ground drops with it, never into rock) and its plants (cells 33..478 only; two worms on one cell in
      one frame dig once: the game's lists set values); the planter: each time its cell changes, the plus
      around it gets plant type 13 (no sand check).
    - what the animal steers away from (its grid sensor, dustai 0x100C4C30 / 0x100C2DA0, read 2026-12-18): the
      cells of the 5 x 5 square around it (not its own) with water above 7, any lava, a tree (plant type 9 / 10,
      m_humansBlockingFactor 0) or a slope |ground difference| / distance (world units) above 2.
  approximated:
    - steering forces as in the game's flocking sum (0x100D6150, read 2026-12-18): obstacles = m_repulsionFactor 2
      x the unit vector from the listed cells' centroid, separation = m_separationFactor 7 x the clamped sum of
      (1 - d / 12 units) x unit vectors; cohesion / alignment (0.25 each) left out; the result only sets the
      direction the animal turns to;
    - the walk: the game steers with boids flocking (separation / cohesion / alignment) and otherwise a
      random wander step whose turn angle comes from the engine's shared random generator (not read), so the
      paths here only match on average: a random heading jitter (WANDER_TURN), pulled back towards the
      anchor beyond the wander radius (13.3 cells), plus separation from close neighbours;
    - fleeing (worms only, brain check priority 9): while a villager (here: a village's wanderer, the only
      villagers simulated) is within 7 units, the worm runs straight away from the centroid of those within range
      at m_runningSpeed 10 units/s, still digging; steering as the game's 0x10023390 (centroid force x 20 + separation x 7, water / lava not avoided); worms also
      flee burning plants and lava within 6 cells (the threat sensor, `threat_cells`);
    - rage: the plant share is the type 9 / 10 cells within m_perceptionRadius (a disc of 6.7 cells) / 169,
      recomputed every 11th AI update (every 6th while raging), as the game's plant sensor; the back-to-centre
      go-to runs at walking speed (its speed mode was not read); the spiral turns anticlockwise (not read);
    - the drowning depth: bilinear over the 4 cells around the point (the game: 2 x 2 corner means and a
      triangle plane, findings "Death").
    - the anchor (wander centre): the game's walk-and-dig never ends by itself (read 2026-12-18), so the anchor moves
      only when another behaviour interrupted the walk: after a swim, a flee, a rage or breeding (until 2026-12-18
      the model started a new walk every 20-55 s, fitted to the live log's median of 37 s between anchor changes;
      that log came from Story 3 with villages near the worms, where fleeing restarts the walk often).
  also exact (dustai, read 2026-12-18, not checked live):
    - rage (priority 6, worms and planters): when more than half (m_vegetationProportionTriggeringRage 0.5) of the
      share above is trees, a spiral run around the spot where it started: a point circles that spot at 0.98 x
      1.2 x m_runningSpeed and moves out at 0.02 x 1.2 x m_runningSpeed units/s; the animal runs after it; at
      m_vegetationAreaToDestroyRadius 20 units (~83 s) it goes back to the centre. No digging, planting or plant
      change while raging (findings "Rage");
    - worms remove villagers within m_fDestroyRadius 2 units on every frame they dig (walking or fleeing), with no
      death (findings "Worms remove buildings and villagers"). The village replaces a lost villager (one per
      10 s); here a lost wanderer comes back at its village after 1 + a random 0..10 s (the village's spawn timer
      phase is not modelled).
  not modelled: village buildings (the model has none, so the worms' knocking down of buildings within 2 units is
  left out), fleeing from the villagers who are not wanderers (not simulated), the threat list +0x458, the sphere's
  attract power, behaviour 0x07.

Villagers who plant (Wanderers, 2026-12-18): villagers are not simulated, only the ones that change the plants.
Once the level script's SpecieHumanMustModifyVegetation has fired, a villager whose current behaviour is 0x31
(wander) and who stands on a type-1 cell turns a disc of radius trunc(9 x 2/3) = 6 into type 5 every AI frame
(dustai 0x10033EA0). Only a village's wanderers (role 1: at most 3, m_maxNbWander) wander, each walking
(2 units/s) to a random point at a uniform random distance up to m_wanderRadius 100 units (~67 cells) and a
random angle from the village, then choosing again (dustai 0x10046B60 / 0x100730D0; findings
"Villager roles"). Approximated: always 3 wanderers per village (the game: 2 among the first 6 villagers,
3 from the 7th, by m_wanderRatio 0.3), all the time (the game interrupts wandering for rituals, powers,
fleeing), straight-line walks that give up on water deeper than 1 or lava (the game uses its path finder),
starting at the village.

An animal is a dict: kind ('destroyer' / 'planter'), x, y (cell units: cell = int(x), centre = c + 0.5),
heading (radians), vx, vy, ax, ay (anchor), walk (unused since 2026-12-18), age, since (time since last
breeding), dying (seconds left, or None), prev (col, row) of the previous update, why (cause of death); set while
running: swim (seconds swimming, -1 = drowning), mode (None = walk, 'flee', 'rage'), rage (spiral state), share
(tree share from the last plant-sensor query), sense (updates since that query).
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
SEPARATION_FACTOR = 7.0                    # m_separationFactor
CAP = 10                                   # VGD_0.ai m_nbMaxAnimals: planters + destroyers
DYING_TIME = 4.0                           # live: gone ~4 s after age 500
WATER_MAX = 7.0                            # m_waterThresholdMax
RUN = {'destroyer': 10.0, 'planter': 6.0}   # m_runningSpeed, units/s
FLEE_RADIUS = 7.0 / UNITS_PER_CELL         # m_InterSpecieTolerance: villagers (0x20080001) within 7 units, in cells
DESTROY_RADIUS = 2.0 / UNITS_PER_CELL      # m_fDestroyRadius: villagers / buildings removed while digging
RAGE_SHARE = 0.5                           # m_vegetationProportionTriggeringRage
RAGE_RADIUS = 20.0 / UNITS_PER_CELL        # m_vegetationAreaToDestroyRadius, in cells
RAGE_FACTOR = 1.2                          # rage runs at m_runningSpeed x 1.2
RAGE_AROUND, RAGE_OUT = 0.98, 0.02         # the spiral point's speed around / away from the centre (x rage speed)
SENSE_EVERY, SENSE_EVERY_RAGE = 11, 6      # the plant sensor queries every 11th AI update, every 6th while raging
TURN_RATE = math.pi                        # m_walkingRotationSpeed 180 deg/s
SENSOR = 2                                 # grid sensor reach: 3 units x 2/3 = 2 rings of cells
SLOPE_MAX = 2.0                            # min(|m_navigationTerrainSlopeMin/MaxThreshold|): height per world unit
BLOCKING = (9, 10)                         # plant types whose species has m_humansBlockingFactor 0 (the trees)
REPULSION = 2.0                            # m_repulsionFactor
FLEE_TIMER = {'destroyer': 0.0, 'planter': 5.0}   # m_fFleeTimer (Creature_H_1 / Creature_A_1.ai)
FLEE_REPULSION = 10.0                      # the flee steering multiplies it by 10 (dustai 0x100237B1)
BLEND = 0.2                                # new velocity blended in per frame
WANDER_TURN = math.radians(15)             # approximation: random heading change per frame, uniform +-
DIG_DEPTH = 0.02                           # m_fDestroyDeepth (per AI update, not per second)
PLUS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))   # radius trunc(2 x 2/3) = 1
LO, HI = 33, 478                           # cells the AI edits / walks on
# swimming (dustai swim state 0x100295C0, behaviour 0x0E; findings "Swimming"): SpecieCreature_H_0.ai / _A.ai
SWIM_TIME = 20.0                           # m_swimmingTime: still in water deeper than SWIM_END after this -> drowned
SWIM_END = 2.0                             # m_waterHeightEndingSwimming: depth at which the swim ends
SWIM_SPEED = {'destroyer': 5.0, 'planter': 3.0}   # m_swimmingSpeed, units/s
DRIFT = 10.0                               # net outflow (1/256 units) x 10 units/s added to the swim (0x10029664)
SHORE_RINGS = int(30.0 * 2 / 3)            # m_groundSideDetectionDistance 30 units -> 20 rings of cells
SHORE_HEIGHT = 5.0                         # m_groundSideDetectionMaxHeightDiff


def cell_of_world(x):
    return int((x + 384) * 2 / 3)


def new_animal(kind, x, y, rng, age=None, since=None, anchor=None):
    """An animal at (x, y) in cell units with the game's start values (dustai 0x1004FC70) unless given."""
    h = rng.uniform(-math.pi, math.pi)
    ax, ay = anchor if anchor is not None else (x, y)
    return dict(kind=kind, x=float(x), y=float(y), heading=h, vx=0.0, vy=0.0, ax=float(ax), ay=float(ay),
                walk=0.0, age=rng.uniform(0, RANDOM_AGE) if age is None else float(age),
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


def shore(col, row, W, T):
    """The swim target (dustai 0x10050020, grid sensor kind 0x0E, cell test 0x100C3010): the nearest cell, by square
    rings 1..20 around (col, row), inside 33..478, that is dry (fluid exactly 0) with its 4 side neighbours dry,
    and whose ground is at most 5 above the surface (ground + |fluid|) at (col, row). The game grows the search
    one ring per query and keeps the first hit in its ring order; here the whole search runs at once and the
    closest cell of the first ring with a hit is taken. Returns (col, row) or None."""
    R = SHORE_RINGS
    r0, r1 = max(row - R, LO), min(row + R, HI)
    c0, c1 = max(col - R, LO), min(col + R, HI)
    if r0 > r1 or c0 > c1:
        return None
    w = W[r0 - 1:r1 + 2, c0 - 1:c1 + 2]
    dry = w == 0
    plus = dry[1:-1, 1:-1] & dry[:-2, 1:-1] & dry[2:, 1:-1] & dry[1:-1, :-2] & dry[1:-1, 2:]
    ref = float(T[row, col]) + abs(float(W[row, col])) + SHORE_HEIGHT
    ok = plus & (T[r0:r1 + 1, c0:c1 + 1] <= ref)
    if r0 <= row <= r1 and c0 <= col <= c1:
        ok[row - r0, col - c0] = False     # rings start at 1
    ys, xs = np.nonzero(ok)
    if not len(ys):
        return None
    ring = np.maximum(np.abs(ys + r0 - row), np.abs(xs + c0 - col))
    d2 = (ys + r0 - row) ** 2 + (xs + c0 - col) ** 2
    i = int(np.lexsort((d2, ring))[0])
    return int(xs[i] + c0), int(ys[i] + r0)


def _swim(a, G, dt):
    """One frame of the swim state (dustai 0x100295C0): towards the shore at the species' swim speed plus a drift
    with the cell's net outflow x 10 units/s. Moves into cells outside 33..478 refused."""
    W, T, F = G['W'], G['T'], G.get('F')
    col, row = int(a['x']), int(a['y'])
    vx = vy = 0.0
    if F is not None:                      # (R - L, U - D) / 256, U = +row (dustsim.repulse_fluid)
        vx = DRIFT * (int(F[1, row, col]) - int(F[0, row, col])) / 256.0 / UNITS_PER_CELL
        vy = DRIFT * (int(F[2, row, col]) - int(F[3, row, col])) / 256.0 / UNITS_PER_CELL
    tgt = shore(col, row, W, T)
    if tgt is not None:
        dx, dy = tgt[0] + 0.5 - a['x'], tgt[1] + 0.5 - a['y']
        d = math.hypot(dx, dy)
        if d > 1e-6:
            v = SWIM_SPEED[a['kind']] / UNITS_PER_CELL
            vx += v * dx / d
            vy += v * dy / d
            a['heading'] = math.atan2(dy, dx)
    a['vx'], a['vy'] = vx, vy
    nx, ny = a['x'] + vx * dt, a['y'] + vy * dt
    if LO <= nx < HI + 1 and LO <= ny < HI + 1:
        a['x'], a['y'] = nx, ny


def sensed(col, row, W, T=None, c6=None):
    """The cells the animal's grid sensor lists around cell (col, row) (dustai 0x100C4C30 / 0x100C2DA0, filter kind
    6): rings 1 and 2 (the 5 x 5 square without its own cell), cells 33..478, listed for water above 7, else any
    lava, else a tree (types 9 / 10), else a slope |T - T(own)| / distance above 2 (distance between cell centres
    in world units). T = ground (component 0, sand included), c6 = plant layer; either may be None (test skipped).
    Returns [(col, row, reason)]."""
    out = []
    t0 = float(T[row, col]) if T is not None else 0.0
    for dr in range(-SENSOR, SENSOR + 1):
        for dc in range(-SENSOR, SENSOR + 1):
            c, r = col + dc, row + dr
            if not (dc or dr) or not (LO <= c <= HI and LO <= r <= HI):
                continue
            w = W[r, c]
            if w > WATER_MAX:
                why = 'water'
            elif w < 0:
                why = 'lava'
            elif c6 is not None and (int(c6[r, c]) & 15) in BLOCKING:
                why = 'tree'
            elif T is not None and abs(float(T[r, c]) - t0) > SLOPE_MAX * UNITS_PER_CELL * math.hypot(dc, dr):
                why = 'slope'
            else:
                continue
            out.append((c, r, why))
    return out


THREAT_RINGS = int(10.0 * 2.0 / 3.0)        # threat sensor radius: m_perceptionRadius 10 units x 2/3 = 6 cells
THREAT_MAX = 32                            # the sensor keeps at most 32 cells


def threat_cells(col, row, W, c6=None):
    """The animal's threat sensor (filter kind 0xD, flags 3, registered at 0x10053050; query 0x100C6508 -> ring test
    0x100C54E0 -> cell test 0x100C2E90, read 2026-12-18): square rings around the animal's cell out to 6 cells, cells
    33..478, listed when the plant is burning (component 6 bit 0x40) or the cell is lava; at most 32. A destroyer
    flees while this list is not empty (0x1003FD00), from these points too. Ring order kept, order within a ring
    approximated (row-major). Returns points as dicts x, y (cell centres)."""
    R = THREAT_RINGS
    r0, r1, c0, c1 = max(row - R, LO), min(row + R, HI), max(col - R, LO), min(col + R, HI)
    if r0 > r1 or c0 > c1:
        return []
    hot = np.asarray(W[r0:r1 + 1, c0:c1 + 1]) < 0
    if c6 is not None:
        hot |= (np.asarray(c6[r0:r1 + 1, c0:c1 + 1], np.uint32) & 0x40) != 0
    ys, xs = np.nonzero(hot)
    if not len(ys):
        return []
    ys, xs = ys + r0, xs + c0
    ring = np.maximum(np.abs(ys - row), np.abs(xs - col))
    order = np.lexsort((xs, ys, ring))[:THREAT_MAX]
    return [dict(x=float(xs[k]) + 0.5, y=float(ys[k]) + 0.5) for k in order]


def _separation(a, others, rng):
    """Separation force before its factor: sum over neighbours within m_separationRadius of (1 - d / R) x the unit
    vector away, clamped to length 1 (dustai 0x100D6150)."""
    px = py = 0.0
    for b in others:
        if b is a:
            continue
        dx, dy = a['x'] - b['x'], a['y'] - b['y']
        d = math.hypot(dx, dy)
        if 1e-3 < d < SEPARATION:
            px += (1 - d / SEPARATION) * dx / d
            py += (1 - d / SEPARATION) * dy / d
        elif d <= 1e-3:                    # on the same spot (just spawned / born): push apart at random
            ang = rng.uniform(-math.pi, math.pi)
            px += math.cos(ang)
            py += math.sin(ang)
    n = math.hypot(px, py)
    if n > 1:
        px, py = px / n, py / n
    return px, py


def _flee_heading(a, threats, others, rng):
    """Heading while fleeing (dustai 0x10023390, read 2026-12-18): the same flocking sum as the walk (0x100D6150) but
    its obstacle points are the fled-from entities (and the threat list's cells, not modelled) instead of the grid
    sensor's cells, with m_repulsionFactor x 10 (= 20) and attraction x 0; separation x 7 stays. So the unit vector
    away from the villagers' centroid dominates, and water / lava are not avoided while fleeing."""
    dx = a['x'] - sum(w['x'] for w in threats) / len(threats)
    dy = a['y'] - sum(w['y'] for w in threats) / len(threats)
    d = math.hypot(dx, dy)
    sx, sy = (REPULSION * FLEE_REPULSION * dx / d, REPULSION * FLEE_REPULSION * dy / d) if d > 1e-6 else (0.0, 0.0)
    px, py = _separation(a, others, rng)
    sx += SEPARATION_FACTOR * px
    sy += SEPARATION_FACTOR * py
    return math.atan2(sy, sx) if (sx or sy) else a['heading'] + math.pi


def _steer(a, others, rng, dt, W=None, T=None, c6=None):
    """New heading for a walking animal: away from the cells its grid sensor lists (sensed) and from close
    neighbours if any, else a random wander step, turned back towards the anchor once outside the wander radius
    (approximation of 0x10027B00)."""
    # the game's flocking sum (dustai 0x100D6150): each force a unit vector times its factor; the obstacles'
    # force points from the centroid of the listed cells to the animal (m_repulsionFactor 2), separation adds
    # (1 - d / R) x the unit vector away from each close neighbour, clamped to length 1 (m_separationFactor 7)
    sx = sy = 0.0
    if W is not None:                      # the grid sensor (+0x434 / +0x438)
        cells = sensed(int(a['x']), int(a['y']), W, T, c6)
        if cells:
            dx = a['x'] - (sum(c for c, _, _ in cells) / len(cells) + 0.5)
            dy = a['y'] - (sum(r for _, r, _ in cells) / len(cells) + 0.5)
            d = math.hypot(dx, dy)
            if d > 1e-6:
                sx += REPULSION * dx / d
                sy += REPULSION * dy / d
    px, py = _separation(a, others, rng)
    sx += SEPARATION_FACTOR * px
    sy += SEPARATION_FACTOR * py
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


def tree_share(col, row, c6):
    """The rage check's plant share (dustai 0x10050DD0): plant cells within m_perceptionRadius (10 units = 6.7 cells,
    between cell centres) whose species has m_humansBlockingFactor < 1, i.e. types 9 / 10, divided by 13 x 13."""
    R = int(PERCEPTION)
    r0, r1, c0, c1 = max(row - R, 0), min(row + R, 511), max(col - R, 0), min(col + R, 511)
    t = np.asarray(c6[r0:r1 + 1, c0:c1 + 1], np.uint32) & 15
    yy, xx = np.mgrid[r0 - row:r1 - row + 1, c0 - col:c1 - col + 1]
    inside = yy * yy + xx * xx <= PERCEPTION * PERCEPTION
    return int(np.count_nonzero(inside & ((t == 9) | (t == 10)))) / 169.0


def _restart_walk(a):
    """The default walk-and-dig starts again: its wander state's enter stores the current spot as the anchor."""
    a['mode'] = None
    a['rage'] = None
    a['ax'], a['ay'] = a['x'], a['y']


def _go(a, tx, ty, speed, dt):
    """Move straight towards (tx, ty) at `speed` cells/s (moves outside 33..478 refused). Returns the distance left."""
    dx, dy = tx - a['x'], ty - a['y']
    d = math.hypot(dx, dy)
    if d > 1e-9:
        s = min(speed * dt, d)
        nx, ny = a['x'] + dx / d * s, a['y'] + dy / d * s
        a['heading'] = math.atan2(dy, dx)
        a['vx'], a['vy'] = dx / d * speed, dy / d * speed
        if LO <= nx < HI + 1 and LO <= ny < HI + 1:
            a['x'], a['y'] = nx, ny
            d -= s
    return d


def _rage(a, dt):
    """One frame of rage (behaviour 0x27; dustai 0x10021490 / 0x10021350, then the go-to 0x10026320): the spiral
    point circles the centre and moves out, the animal runs after it; past RAGE_RADIUS it walks back to the centre.
    Returns True when the rage is over."""
    r = a['rage']
    speed = RUN[a['kind']] * RAGE_FACTOR / UNITS_PER_CELL
    if r['phase'] == 'spiral':
        dx, dy = r['px'] - r['cx'], r['py'] - r['cy']
        d = math.hypot(dx, dy)
        ang = math.atan2(dy, dx) + RAGE_AROUND * speed * dt / max(d, 1e-6)   # arc length 0.98 x speed x dt
        d += RAGE_OUT * speed * dt
        r['px'] = min(max(r['cx'] + d * math.cos(ang), LO), HI + 0.999)
        r['py'] = min(max(r['cy'] + d * math.sin(ang), LO), HI + 0.999)
        _go(a, r['px'], r['py'], speed, dt)
        if d >= RAGE_RADIUS:
            r['phase'] = 'back'
        return False
    return _go(a, r['cx'], r['cy'], KINDS[a['kind']]['walk'] / UNITS_PER_CELL, dt) <= ARRIVE


class Creatures:
    """The animals of one model run, stepped once per simulation tick."""

    def __init__(self, animals=(), seed=1):
        self.rng = random.Random(seed)
        self.animals = [dict(a) for a in animals]
        self.births = self.deaths = 0
        self.last_death = None             # (kind, why, age)
        self.causes = {}                   # deaths by cause ('age', 'lava', 'drowned', 'fire')
        self.swims = 0                     # swims started (water deeper than 7 at the animal's point)
        self.rages = 0                     # rages started (trees on more than half the area around)
        self.flees = 0                     # flees started (a villager within 7 units)
        self.villagers_removed = 0         # villagers a digging worm came within 2 units of

    def modes(self):
        """(raging, fleeing) animals alive now."""
        alive = [a for a in self.animals if a['dying'] is None]
        return (sum(1 for a in alive if a.get('mode') == 'rage'), sum(1 for a in alive if a.get('mode') == 'flee'))

    def add(self, animals):
        self.animals = self.animals + list(animals)

    def counts(self):
        alive = [a for a in self.animals if a['dying'] is None]
        return (sum(1 for a in alive if a['kind'] == 'destroyer'), sum(1 for a in alive if a['kind'] == 'planter'))

    def step(self, G, c6, c7, dt=DT, villagers=None):
        """One AI update: ages, deaths, swims, flees, rages, breeding, movement, then the digs / planting written
        into G (T, soft, W) and the plant layers c6 / c7 (in place; c6 / c7 may be None, then plants are neither
        read nor written). villagers: dicts with x, y in cells (Wanderers.walkers()); worms flee them and set
        'removed' on those they dig next to. Returns True if any cell changed."""
        villagers = [w for w in (villagers or ()) if not w.get('removed')]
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
            elif a.get('swim') is not None and a['swim'] < 0:
                why = 'drowned'            # the swim state set the drowning flag last frame
            elif W[row, col] < 0:
                why = 'lava'
            elif c6 is not None and int(c6[row, col]) & 0x40:
                why = 'fire'
            if why:
                a['dying'], a['why'] = DYING_TIME, why
                self.deaths += 1
                self.last_death = (a['kind'], why, a['age'])
                self.causes[why] = self.causes.get(why, 0) + 1
                continue
            # drowning check (0x10042A40, priority 12) starts the swim (behaviour 0x0E); the swim state
            # (0x100295C0) ends it at depth <= 2 or on a dry cell, or flags a drowning after 20 s
            if a.get('swim') is None and W[row, col] > 0 and _depth(W, a['x'], a['y']) > WATER_MAX:
                a['swim'] = 0.0
                a['mode'] = a['rage'] = None   # priority 12 replaces a flee or rage
                self.swims += 1
            if a.get('swim') is not None:
                if W[row, col] <= 0 or _depth(W, a['x'], a['y']) <= SWIM_END:
                    a['swim'] = None
                    _restart_walk(a)       # the default walk-and-dig starts again: new anchor
                elif a['swim'] > SWIM_TIME:
                    a['swim'] = -1.0       # drowning flag: the next death check kills
                else:
                    _swim(a, G, dt)
                    a['swim'] += dt
                    a['prev'] = (int(a['x']), int(a['y']))
                    continue               # no breeding, walking or digging while swimming
            spec = KINDS[a['kind']]
            mode = a.get('mode')
            # flee (priority 9; worms: brain slot 6 0x100442A0, planters: the generic brain's 0x10042100, same
            # trigger 0x1003FD00): a villager within 7 units or the threat sensor's burning plants / lava within 6
            # cells. A flee lasts m_fFleeTimer: 0 s for worms (one frame at a time, so while threatened), 5 s for
            # planters (fleeing from the last points seen); when it stops, the walk starts again with a new anchor
            threats = [w for w in villagers if (w['x'] - a['x']) ** 2 + (w['y'] - a['y']) ** 2
                       <= FLEE_RADIUS * FLEE_RADIUS]
            threats = threats + threat_cells(col, row, G['W'], c6)
            if threats:
                if mode != 'flee':
                    a['mode'], a['rage'] = 'flee', None
                    self.flees += 1
                a['flee_left'], a['flee_from'] = FLEE_TIMER[a['kind']], threats
            elif mode == 'flee':
                a['flee_left'] = a.get('flee_left', 0.0) - dt
                if a['flee_left'] > 0 and a.get('flee_from'):
                    threats = a['flee_from']
                else:
                    _restart_walk(a)
            # rage (priority 6): the plant sensor refreshes the tree share every 11th update (6th while raging)
            a['sense'] = a.get('sense', 0) + 1
            if c6 is not None and a['sense'] >= (SENSE_EVERY_RAGE if a.get('mode') == 'rage' else SENSE_EVERY):
                a['sense'] = 0
                a['share'] = tree_share(col, row, c6)
            if a.get('mode') is None and a.get('share', 0.0) > RAGE_SHARE:
                a['mode'] = 'rage'
                a['rage'] = dict(cx=a['x'], cy=a['y'], px=a['x'] + 0.01 / UNITS_PER_CELL, py=a['y'], phase='spiral')
                self.rages += 1
            # breeding (priority 3): only from the default walk; the walk then starts again (new anchor)
            mode = a.get('mode')
            if mode is None and allowed:
                near = [b for b in alive if b is not a and b['kind'] == a['kind']
                        and (b['x'] - a['x']) ** 2 + (b['y'] - a['y']) ** 2 <= PERCEPTION * PERCEPTION]
                every = BREED_EVERY * (CROWD_FACTOR if len(near) > 1 else 1.0)
                if a['since'] > every:
                    born.append(new_animal(a['kind'], a['x'], a['y'], rng))
                    born[-1]['heading'] = a['heading']
                    a['since'] = 0.0
                    self.births += 1
                    _restart_walk(a)
            # move
            if mode == 'rage':
                if _rage(a, dt):
                    _restart_walk(a)
            else:
                if mode == 'flee':         # the game's flee steering (0x10023390), at running speed
                    a['heading'] = _flee_heading(a, threats, alive, rng)
                    v = RUN[a['kind']] / UNITS_PER_CELL
                else:                      # the default walk around the anchor
                    a['heading'] = _steer(a, alive, rng, dt, W, G['T'], c6)
                    v = spec['walk'] / UNITS_PER_CELL
                a['vx'] += BLEND * (v * math.cos(a['heading']) - a['vx'])
                a['vy'] += BLEND * (v * math.sin(a['heading']) - a['vy'])
                nx, ny = a['x'] + a['vx'] * dt, a['y'] + a['vy'] * dt
                if LO <= nx < HI + 1 and LO <= ny < HI + 1:
                    a['x'], a['y'] = nx, ny
                else:                      # the game refuses the move; turn round so it does not stick
                    a['heading'] += math.pi
                    a['vx'] = a['vy'] = 0.0
            # dig / plant: walking and fleeing worms dig, walking planters plant; nothing while raging
            cell = (int(a['x']), int(a['y']))
            if mode != 'rage':
                if spec['dig']:            # around the cell stored at the previous update, then store this one
                    pc, pr = a['prev']
                    dig.update((pc + dc, pr + dr) for dc, dr in PLUS)
                    for w in villagers:    # then villagers within 2 units are removed (0x10061C70)
                        if not w.get('removed') and (w['x'] - a['x']) ** 2 + (w['y'] - a['y']) ** 2 \
                                <= DESTROY_RADIUS * DESTROY_RADIUS:
                            w['removed'] = True
                            self.villagers_removed += 1
                if spec['plant'] and mode is None and cell != a['prev']:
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


# ---------------------------------------------------------------- villagers who plant (see the module docstring)
WANDERERS = 3                              # Village_0.ai m_maxNbWander
VILLAGE_WANDER = 100.0 / UNITS_PER_CELL    # m_wanderRadius, in cells
VILLAGER_WALK = 2.0 / UNITS_PER_CELL       # Human_0.ai walk speed (WalkFlag 1), cells per second
ARRIVE = 0.75 / UNITS_PER_CELL             # go-to TargetDistance 0.75 units
WADE_MAX = 1.0                             # m_navigationWaterHeightMaxThreshold (approximation of the path finder)
PLANT_INIT, PLANT_FINAL = 1, 5             # SpecieHumanMustModifyVegetation vegetationTypeInit / Final
PLANT_DISC = int(9.0 * 2 / 3)              # trunc(transformationRadius 9 x 2/3) = 6 cells
RESPAWN = (1.0, 11.0)                      # a lost wanderer's replacement: MinTimeBetweenHumanSpawning 10 s (timer
                                           # phase not modelled) + 1 s before a newborn starts behaviours


class Wanderers:
    """Each built village's wanderers: walk to random points around the village; once `planting` (the script's
    SpecieHumanMustModifyVegetation), one standing on type 1 paints a type-5 disc of radius 6 each AI update."""

    def __init__(self, seed=2):
        self.rng = random.Random(seed)
        self.by_village = {}               # (col, row) -> list of dict(x, y, tx, ty, wait)
        self.discs = 0                     # discs painted so far
        self.respawn = {}                  # (col, row) -> seconds until each lost wanderer's replacement
        self.lost = 0                      # wanderers removed by worms

    def walkers(self):
        return [w for ws in self.by_village.values() for w in ws]

    def _target(self, w, vc, vr, W):
        """A point at a uniform random distance up to the wander radius, random angle (dustai 0x100730D0); 5 tries
        for one inside 33..478 that is not deep water / lava, else wait a second."""
        rng = self.rng
        for _ in range(5):
            d, ang = rng.uniform(0, VILLAGE_WANDER), rng.uniform(0, 2 * math.pi)
            tx, ty = vc + 0.5 + d * math.cos(ang), vr + 0.5 + d * math.sin(ang)
            c, r = int(tx), int(ty)
            if LO <= c <= HI and LO <= r <= HI and 0 <= W[r, c] <= WADE_MAX:
                w['tx'], w['ty'], w['wait'] = tx, ty, 0.0
                return
        w['tx'], w['ty'], w['wait'] = w['x'], w['y'], 1.0

    def step(self, villages, G, c6, c7, planting, dt=DT):
        """One AI update. villages: (col, row) of every built village. Returns True if the plants changed."""
        W = G['W']
        keep = {(int(c), int(r)) for c, r in villages}
        for k in list(self.by_village):
            if k not in keep:
                del self.by_village[k]
                self.respawn.pop(k, None)
        for k, ws in self.by_village.items():   # wanderers a worm removed (Creatures.step): replaced from the village
            gone = [w for w in ws if w.get('removed')]
            if gone:
                self.by_village[k] = [w for w in ws if not w.get('removed')]
                self.respawn.setdefault(k, []).extend(self.rng.uniform(*RESPAWN) for _ in gone)
                self.lost += len(gone)
            left = []
            for t in self.respawn.get(k, ()):
                t -= dt
                if t <= 0:
                    self.by_village[k].append(dict(x=k[0] + 0.5, y=k[1] + 0.5, tx=k[0] + 0.5, ty=k[1] + 0.5, wait=0.0))
                else:
                    left.append(t)
            if k in self.respawn:
                self.respawn[k] = left
        for k in keep:
            if k not in self.by_village:   # new village: its wanderers start at the totem
                self.by_village[k] = [dict(x=k[0] + 0.5, y=k[1] + 0.5, tx=k[0] + 0.5, ty=k[1] + 0.5, wait=0.0)
                                      for _ in range(WANDERERS)]
        changed = False
        for (vc, vr), ws in self.by_village.items():
            for w in ws:
                if w['wait'] > 0:
                    w['wait'] -= dt
                else:
                    dx, dy = w['tx'] - w['x'], w['ty'] - w['y']
                    d = math.hypot(dx, dy)
                    if d <= ARRIVE:
                        self._target(w, vc, vr, W)
                    else:
                        s = min(VILLAGER_WALK * dt, d)
                        nx, ny = w['x'] + dx / d * s, w['y'] + dy / d * s
                        c, r = int(nx), int(ny)
                        if 0 <= W[r, c] <= WADE_MAX:
                            w['x'], w['y'] = nx, ny
                        else:              # blocked by water / lava: choose another point
                            self._target(w, vc, vr, W)
                if planting and c6 is not None:
                    c, r = int(w['x']), int(w['y'])
                    if (int(c6[r, c]) & 15) == PLANT_INIT:
                        import dustsim
                        for pc, pr in dustsim.game_disc_cells(c, r, PLANT_DISC):
                            if LO <= pc <= HI and LO <= pr <= HI:
                                c6[pr, pc] = np.uint32((int(c6[pr, pc]) & ~0xFF) | PLANT_FINAL)
                                c7[pr, pc] = 0
                        self.discs += 1
                        changed = True
        return changed

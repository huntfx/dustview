"""Village huts and village destruction, as read from dustai (2026-12-19; findings/villages-villagers-creatures.md
"How huts and villages are destroyed").

Rules (code addresses in the findings):
  * A founded village places m_annexNbMax = 7 huts at once (0x10077750), each at a random spot 14-19 world units
    (9.3-12.7 cells) from the village, uniform angle and distance, at least sqrt(5^2 + 5^2) = 7.07 units from
    the other huts (0x10076D40 -> 0x10141A60, 20 tries; when no spot is found the influence radius grows x 1.5).
  * The huts wait, start building together once the village timer reaches 5 - 2 = 3 s, and stand 8 s later
    (m_buildingDuration). A village is "under construction" until 3 huts stand.
  * Every hut has a small brain (vtable 0x10157C14, update 0x100438D0) that removes it when its own cell has
    water deeper than m_waterThresholdMax 2.0, any lava (fluid < 0), a burning plant (component 6 bit 0x40),
    or when the ground (component 0) of one of its 4 neighbours differs from its own by more than
    m_heightMarge 10. A removed hut collapses for 8 s and no longer counts.
  * The village brain refills the hut list to 7 every frame (0x1004DE40); a refill hut waits for a villager
    to build it (not modelled: REBUILD_WAIT stands in for the walk), then takes 8 s.
  * The village itself (0x100744B0, every frame): while under construction it is removed if its own cell fails
    the hut test (water > 2, lava, burning plant); once complete it is removed when fewer than 3 huts are
    building or standing. Removal drops its huts, and each song it knew becomes a knowledge stone nearby.
"""
import math
import numpy as np

UNITS_PER_CELL = 1.5
N_HUTS = 7                        # SpecieVillage m_annexNbMax
MIN_HUTS = 3                      # Village m_minNbAnnexInVillage
HUT_INNER = 14.0                  # Village +0x2D0 (world units): influence 19 live - hut interaction radius 5
HUT_OUTER = 19.0                  # Village m_influenceRadius as live on Map 10 (+0x1C8)
HUT_SPACING2 = 5.0 ** 2 + 5.0 ** 2   # other hut's m_interactionRadius^2 + spacing max(5, 2 + 3)^2
SPOT_TRIES = 20
BUILD_START = 3.0                 # NbOfHumansForVillageConstruction - ...Aux (s, village timer +0x264)
BUILD_TIME = 8.0                  # Annex m_buildingDuration
COLLAPSE_TIME = 8.0               # the collapse state also times out at m_buildingDuration
REBUILD_WAIT = 10.0               # model's stand-in for a villager walking to a refill hut (chosen, not read)
WATER_MAX = 2.0                   # Annex m_waterThresholdMax
HEIGHT_MARGE = 10.0               # Annex m_heightMarge
FIRE_BIT = 0x40
CELL_LO, CELL_HI = 33, 478        # spots outside are rejected by the game's cell test (0x21..0x1DE)

WAITING, BUILDING, STANDING, COLLAPSING = 'waiting', 'building', 'standing', 'collapsing'


def cell_bad(G, plants, c, r):
    """The game's survival test 0x100258B0 with the hut's limits: 'drowned' (water > 2), 'lava', 'fire' (a burning
    plant) or None."""
    if plants is not None and int(plants[r, c]) & FIRE_BIT:
        return 'fire'                                       # death type 7 (burning) in the game
    w = float(G['W'][r, c])
    if w < 0:
        return 'lava'                                       # death type 7 too
    if w > WATER_MAX:
        return 'drowned'
    return None


def slope_bad(G, c, r):
    """The hut brain's second test 0x100437B0: |ground - neighbour ground| > m_heightMarge for any of 4."""
    T = G['T']
    h = float(T[r, c])
    for dc, dr in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        if abs(h - float(T[r + dr, c + dc])) > HEIGHT_MARGE:
            return True
    return False


class Village:
    def __init__(self, totem, rng):
        self.totem = totem
        self.col, self.row = float(totem['col']) + 0.5, float(totem['row']) + 0.5
        self.outer = HUT_OUTER
        self.age = 0.0
        self.complete = False
        self.huts = []
        self.rng = rng
        for _ in range(N_HUTS):
            self.add_hut(WAITING, 0.0)

    def spot(self):
        """0x10141A60: random angle, distance uniform in [inner, outer], rejected near other huts."""
        others = [(h['x'], h['y']) for h in self.huts]
        for _ in range(SPOT_TRIES):
            d = self.rng.uniform(min(HUT_INNER, self.outer), self.outer)
            a = self.rng.uniform(0, 2 * math.pi)
            x = self.col * UNITS_PER_CELL + d * math.cos(a)
            y = self.row * UNITS_PER_CELL + d * math.sin(a)
            c, r = int(x / UNITS_PER_CELL), int(y / UNITS_PER_CELL)
            if not (CELL_LO <= c <= CELL_HI and CELL_LO <= r <= CELL_HI):
                continue
            if all((x - ox) ** 2 + (y - oy) ** 2 >= HUT_SPACING2 for ox, oy in others):
                return x, y, c, r
        self.outer *= 1.5                                   # 0x10076DF4: no spot -> influence radius x 1.5
        return None

    def add_hut(self, state, wait):
        s = self.spot()
        if s is None:
            return
        x, y, c, r = s
        self.huts.append(dict(x=x, y=y, col=c, row=r, state=state, t=0.0, wait=wait))

    def counted(self):
        return sum(1 for h in self.huts if h['state'] in (BUILDING, STANDING))

    def step(self, dt, G, plants):
        """One frame. Returns None, or why the village was destroyed."""
        self.age += dt
        for h in self.huts:
            st = h['state']
            if st == COLLAPSING:
                h['t'] += dt
                continue
            why = cell_bad(G, plants, h['col'], h['row'])
            if why is None and slope_bad(G, h['col'], h['row']):
                why = 'undercut'
            if why is not None:
                h['state'], h['t'], h['why'] = COLLAPSING, 0.0, why
                continue
            if st == WAITING:
                if not self.complete:
                    if self.age >= BUILD_START:
                        h['state'], h['t'] = BUILDING, 0.0
                else:
                    h['t'] += dt
                    if h['t'] >= h['wait']:
                        h['state'], h['t'] = BUILDING, 0.0
            elif st == BUILDING:
                h['t'] += dt
                if h['t'] > BUILD_TIME:
                    h['state'] = STANDING
        self.huts = [h for h in self.huts if not (h['state'] == COLLAPSING and h['t'] > COLLAPSE_TIME)]
        while len(self.huts) < N_HUTS:                      # 0x1004DE40: refill, every frame
            n = len(self.huts)
            self.add_hut(WAITING, REBUILD_WAIT)
            if len(self.huts) == n:
                break
        if not self.complete:
            why = cell_bad(G, plants, int(self.col), int(self.row))
            if why is not None:
                return why
            if sum(1 for h in self.huts if h['state'] == STANDING) >= MIN_HUTS:
                self.complete = True
        elif self.counted() < MIN_HUTS:
            return 'lost its huts'
        return None


class Villages:
    """Huts of every built totem in a model. step() returns the totems whose village was destroyed this frame,
    as (totem, reason)."""

    def __init__(self, seed=3):
        self.rng = np.random.default_rng(seed)
        self.by_totem = {}
        self.destroyed = []                                  # (level time, col, row, reason), newest last
        self.last_lost = {}                                  # id(totem) -> its collapsing huts, when destroyed

    def sync(self, totems):
        """Villages appear for newly built totems (hut placement as founded) and go for unbuilt ones."""
        built = {id(t): t for t in totems if t.get('built')}
        for k in [k for k in self.by_totem if k not in built]:
            del self.by_totem[k]
        for k, t in built.items():
            if k not in self.by_totem:
                self.by_totem[k] = Village(t, self.rng)

    def found_complete(self, totem):
        """A village that was already standing (save / live takeover): huts placed and standing."""
        v = Village(totem, self.rng)
        for h in v.huts:
            h['state'] = STANDING
        v.complete = True
        v.age = BUILD_START + BUILD_TIME
        self.by_totem[id(totem)] = v

    def step(self, dt, G, plants):
        out = []
        self.last_lost = {}
        for k, v in list(self.by_totem.items()):
            why = v.step(dt, G, plants)
            if why is not None:
                del self.by_totem[k]
                self.last_lost[k] = [h for h in v.huts if h['state'] == COLLAPSING]
                out.append((v.totem, why))
        return out

    def huts(self):
        return [h for v in self.by_totem.values() for h in v.huts]


def song_stones(totem, rng, songs=('water', 'lava')):
    """Event 5 of a village going away: each song becomes a knowledge stone at a free spot near the village
    (0x10075DA0, 20 tries within the influence radius). Spot approximated: uniform in the 19-unit disc."""
    out = []
    for s in songs:
        if totem.get(s):
            d = rng.uniform(0, HUT_OUTER) / UNITS_PER_CELL
            a = rng.uniform(0, 2 * math.pi)
            out.append(dict(col=int(totem['col'] + d * math.cos(a)), row=int(totem['row'] + d * math.sin(a)),
                            song=s, dropped=True))
    return out

"""Evaluate From Dust level-script conditions that need the level's statues, villages or player actions.

Rules decoded from each condition class's per-frame method in dustai (findings/script-conditions.md);
the fields come from sav_sources.condition. The level scheduler (tools/level_schedule.py) handles
CreatedVillagesCount, Population(Under), CheckVegetationNumberOnce and RandomTime itself; this module
covers the rest and also answers those if asked.

    import script_conditions as sc
    mem = {}                                   # one per condition instance (sticky flags, timers)
    v = sc.evaluate(cond, state, mem, dt)      # True / False / None (= not knowable from `state`)

`state` (dict; every key optional):
  totems      list of dicts as DustView keeps them (ModelSource.totems): 'id' (statue handle, hex str),
              'statue_id' or 'power' (the StatueId 0-3; sav_sources.statues calls it both), 'built'
              (bool), 'water' / 'lava' (repel songs learned; > 0 = has it), optional 'villages' (number
              of villages on the statue, default 1 if built), 'ghost' (village not counted as built,
              see below), 'moved' (VillageWasNotMoved fails), 'warning' (current warning type or None)
  villages    number of villages built (CreatedVillagesCount)
  population  number of humans
  vegetation  cells covered (CheckVegetationNumberOnce)
  fire        True if anything burns on the map (NoFireOnMap); None = unknown
  flags       set of player actions that happened: 'RitualCalled', 'IsMigrationDoorOpen',
              'Knowledge:10400009' / 'Knowledge:1040000A' (a knowledge stone taught that song)
  cinematics_ended  set of CinematicIDs that have finished (see cinematic_id(); the model has no
              cinematics, so the scheduler can mark one ended when its Cinematic effect starts)
  path_clear  callable((col, row), (col, row)) -> bool / None for PathIsClear
"""

POWER_NAMES = {'10400009': 'repel water', '1040000A': 'repel lava'}   # song class ids (save tags 0x2040000x)
STICKY = {'VillageHasPower', 'VillageHasNoPower', 'CinematicEnd', 'RitualCalled', 'IsMigrationDoorOpen',
          'CountVillageWarnings', 'VillageWasNotMoved', 'PathIsClear', 'KnowledgeAcquired'}
# Cinematic lengths as played (seconds of level time), for the CinematicEnd condition: the firing time of the
# rule waiting on CinematicEnd(n) minus that of the rule that started Cinematic n, both from the rules'
# _VerificationTime in the player's saves (profile_01 MAP_00 / 01 / 05 / 12; the waiting rules have no other
# condition). One play-through each; a skipped cinematic would read shorter. The level clock runs during
# cinematics (these gaps are level time). Not measured: Story 6's 32 (its waiting rule had not fired in the save)
# and the ones no story rule waits on; the scheduler falls back to the effect's Duration for those.
CINEMATIC_LENGTHS = {0: 91.7, 26: 10.63,            # Story 1
                     7: 15.17, 22: 17.07,           # Story 2
                     9: 16.93, 31: 12.03,           # Story 6
                     28: 26.9, 29: 19.57}           # Story 13
PLAYER_ACTIONS = ('RitualCalled', 'IsMigrationDoorOpen', 'KnowledgeAcquired')


def cinematic_id(effect):
    """CinematicID of a `Cinematic` effect dict (sav_sources.effect): the first word of its fields."""
    raw = effect.get('raw') or ''
    return int(raw[:8], 16) if len(raw) >= 8 else None


def _sid(t):
    v = t.get('statue_id', t.get('power'))
    return None if v is None else int(v)


def _on_statue(state, statue=None, handle=None):
    for t in state.get('totems') or ():
        if statue is not None and _sid(t) == statue:
            return t
        if handle is not None and str(t.get('id', '')).upper() == handle.upper():
            return t
    return None


def _villages(t, built_only):
    if t is None:
        return 0
    n = t.get('villages', 1 if t.get('built') else 0)
    if built_only and t.get('ghost'):
        return 0
    return n


def _has_power(t, power):
    if t is None or not t.get('built'):
        return None if t is None else False
    key = {'10400009': 'water', '1040000A': 'lava'}.get(power.upper())
    return None if key is None else bool(t.get(key))


TYPETEST = {'<=': lambda a, b: a <= b, '<': lambda a, b: a < b, '==': lambda a, b: a == b,
            '>': lambda a, b: a > b, '>=': lambda a, b: a >= b}


def _raw(c, state, mem, dt):
    n = c['name']
    flags = state.get('flags') or set()
    if n == 'VillageNbOnStatue':                  # dustai 0x1009DA10: built[StatueId] >= NumberMin
        t = _on_statue(state, statue=c.get('statue'))
        return _villages(t, True) >= c.get('number_min', 1)
    if n == 'VillageIsNotBuild':                  # 0x1009DB10: all[StatueId] == 0 (ghosts included)
        return _villages(_on_statue(state, statue=c.get('statue')), False) == 0
    if n == 'VillageIsNotBuildAndNotGhostLOL':    # 0x1009DC10: built[StatueId] == 0
        return _villages(_on_statue(state, statue=c.get('statue')), True) == 0
    if n == 'VillageHasPower':                    # 0x1009E440: statue (by handle) has the power
        return _has_power(_on_statue(state, handle=c.get('statue_handle', '')), c.get('power', ''))
    if n == 'VillageHasNoPower':                  # 0x1009F2E0: a village is on the statue and lacks it
        t = _on_statue(state, statue=c.get('statue'))
        if t is None or not t.get('built'):
            return False
        h = _has_power(t, c.get('power', ''))
        return None if h is None else not h
    if n == 'KnowledgeAcquired':
        # dustai: set by message 0x3B9ACDEA (handler 0x1009C610), sent by the statue's add-song method
        # 0x1006F2E0 whenever any totem learns a song it did not know (knowledge stone, villager
        # delivery, GiveRepelPower). Left to the player-action flag: the model gives every totem the
        # water song by assumption (dustview.with_knowledge), so its totems cannot tell.
        return ('Knowledge:' + c.get('knowledge', '')).upper() in {f.upper() for f in flags}
    if n == 'CinematicEnd':                       # 0x1009CAA0: last finished cinematic == CinematicID
        cid = c.get('cinematic', -1)
        return cid > -1 and cid in (state.get('cinematics_ended') or set())
    if n == 'RitualCalled':                       # 0x1009EB20: migration stone's "launched" bit == IsLaunched
        if 'stone_exists' in state and not state['stone_exists']:
            return False
        return ('RitualCalled' in flags) == bool(c.get('is_launched', 0))
    if n == 'IsMigrationDoorOpen':                # 0x1009CAE0: migration manager state == 1
        return 'IsMigrationDoorOpen' in flags
    if n == 'NoFireOnMap':                        # 0x1009CA70: global "fire present" bit clear
        f = state.get('fire')
        return None if f is None else not f
    if n == 'PopulationUnder':                    # 0x1009C9D0: humans < PopulationMax
        p = state.get('population')
        return None if p is None else p < c.get('population', 0)
    if n == 'Population':
        p = state.get('population')
        return None if p is None else p >= c.get('population', 0)
    if n == 'CreatedVillagesCount':
        v = state.get('villages')
        return None if v is None else TYPETEST.get(c.get('test'), lambda a, b: False)(v, c.get('villages', 0))
    if n == 'CheckVegetationNumberOnce':
        v = state.get('vegetation')
        return None if v is None else v >= c.get('cells', 0)
    if n == 'CountVillageWarnings':               # 0x1009EA00: count warning episodes of WarningType
        t = _on_statue(state, handle=c.get('statue_handle', ''))
        if t is None or 'warning' not in t:
            return None
        w = t.get('warning')
        if w is None:
            mem['armed'] = True                   # +0x28: re-armed while the village has no warning
        elif mem.get('armed', False) and c.get('warning_type', -1) in (-1, w):
            mem['count'] = mem.get('count', 0) + 1
            mem['armed'] = False
        return mem.get('count', 0) == c.get('warning_count', 1)
    if n == 'VillageWasNotMoved':                 # 0x1009E0F0: Timer s pass without the statue's moved flag
        t = _on_statue(state, handle=c.get('statue_handle', ''))
        if t is None:
            return False
        if t.get('moved'):
            mem['failed'] = True
        if mem.get('failed'):
            return False
        mem['left'] = mem.get('left', c.get('timer', 0.0)) - dt
        return mem['left'] <= 0
    if n == 'PathIsClear':                        # 0x1009F3C0: pathfinding request Start -> End succeeds
        f = state.get('path_clear')
        return None if f is None else f(c.get('start'), c.get('end'))
    if n == 'RandomTime':
        return None                               # the scheduler keeps the random wait
    return None


# Villagers' walking limits (Human_0.ai, handed to the pathfinder by SpecieHuman 0x100FE3C0 for PathIsClear):
# m_navigationTerrainSlopeMin / MaxThreshold -1.8 / 1.8, m_navigationWaterHeightMaxThreshold 1.0.
HUMAN_SLOPE = 1.8
HUMAN_WATER_MAX = 1.0


def villager_path_clear(G, start, end, water_max=HUMAN_WATER_MAX, slope=HUMAN_SLOPE, margin=64):
    """Approximate PathIsClear: True if a villager could walk from cell `start` to `end` (col, row) over cells
    with no lava and water <= water_max, each step (8 neighbours) changing the ground by at most `slope`.
    The game asks its own pathfinder ([0x1017989C]+0x34) with these limits and also needs the path cost
    below 10000; the pathfinder's cell size, cost terms (plants, cost tables) and how it measures slope
    were not read, so this is a stand-in (findings/script-conditions.md). Searches the box around both
    points plus `margin` cells."""
    import numpy as np
    if start is None or end is None:
        return None
    T, W = np.asarray(G['T']), np.asarray(G['W'])
    n = T.shape[0]
    (c0, r0), (c1, r1) = (int(start[0]), int(start[1])), (int(end[0]), int(end[1]))
    if not (0 <= c0 < n and 0 <= r0 < n and 0 <= c1 < n and 0 <= r1 < n):
        return False
    ra, rb = max(min(r0, r1) - margin, 0), min(max(r0, r1) + margin + 1, n)
    ca, cb = max(min(c0, c1) - margin, 0), min(max(c0, c1) + margin + 1, n)
    t, w = T[ra:rb, ca:cb].astype(np.float32), W[ra:rb, ca:cb]
    ok = (w >= 0) & (w <= water_max)
    s0, s1 = (r0 - ra, c0 - ca), (r1 - ra, c1 - ca)
    if not (ok[s0] and ok[s1]):
        return False
    reach = np.zeros_like(ok)
    reach[s0] = True
    H, Wd = ok.shape
    moves = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while True:
        new = reach.copy()
        for dr, dc in moves:          # cell (r, c) from its neighbour (r - dr, c - dc)
            dst = (slice(max(dr, 0), H + min(dr, 0)), slice(max(dc, 0), Wd + min(dc, 0)))
            src = (slice(max(-dr, 0), H + min(-dr, 0)), slice(max(-dc, 0), Wd + min(-dc, 0)))
            new[dst] |= reach[src] & ok[dst] & (np.abs(t[dst] - t[src]) <= slope)
        if new[s1]:
            return True
        if (new == reach).all():
            return False
        reach = new


def evaluate(cond, state, mem=None, dt=0.0):
    """True / False / None for one condition. `mem` (a dict kept per condition instance) carries sticky
    results and timers; without it every call is independent."""
    mem = {} if mem is None else mem
    if mem.get('true') and cond['name'] in STICKY:
        return True
    v = _raw(cond, state, mem, dt)
    if v and cond['name'] in STICKY:
        mem['true'] = True
    return v


def describe(cond):
    """Short text for a condition (for the Script tab / timelines)."""
    n = cond['name']
    if n == 'VillageNbOnStatue':
        return 'villages on statue %d >= %d' % (cond.get('statue', -1), cond.get('number_min', 1))
    if n == 'VillageIsNotBuild':
        return 'no village on statue %d' % cond.get('statue', -1)
    if n == 'VillageIsNotBuildAndNotGhostLOL':
        return 'no built village on statue %d' % cond.get('statue', -1)
    if n == 'VillageHasPower':
        return 'village at statue %s knows %s' % (cond.get('statue_handle'), POWER_NAMES.get(cond.get('power', '').upper(), cond.get('power')))
    if n == 'VillageHasNoPower':
        return 'village on statue %d lacks %s' % (cond.get('statue', -1), POWER_NAMES.get(cond.get('power', '').upper(), cond.get('power')))
    if n == 'KnowledgeAcquired':
        return 'knowledge %s learned' % POWER_NAMES.get(cond.get('knowledge', '').upper(), cond.get('knowledge'))
    if n == 'CinematicEnd':
        return 'cinematic %d ended' % cond.get('cinematic', -1)
    if n == 'RitualCalled':
        return 'final ritual %s' % ('called' if cond.get('is_launched') else 'not called yet')
    if n == 'CountVillageWarnings':
        return '%d warnings (type %d) at statue %s' % (cond.get('warning_count', 0), cond.get('warning_type', -1), cond.get('statue_handle'))
    if n == 'VillageWasNotMoved':
        return 'village at statue %s not moved for %gs' % (cond.get('statue_handle'), cond.get('timer', 0))
    if n == 'PathIsClear':
        return 'path clear %s -> %s' % (cond.get('start'), cond.get('end'))
    if n == 'NoFireOnMap':
        return 'no fire on the map'
    if n == 'IsMigrationDoorOpen':
        return 'migration door open'
    return n


if __name__ == '__main__':                        # census of the conditions in every level file
    import collections, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sav, sav_sources as ss
    d = os.path.join(ss.INSTALL, 'DUST', 'DustSave', 'Ingame')
    cnt, where = collections.Counter(), collections.defaultdict(set)

    def walk(lst, f):
        for r in lst['rules']:
            for c in r['conditions']:
                cnt[c['name']] += 1
                where[c['name']].add(f)
            for e in r['effects']:
                if e['name'] == 'Sequence':
                    walk(e, f)
    for f in sorted(os.listdir(d)):
        if f.endswith('.sav'):
            root = ss.find_root(sav.read_sav(os.path.join(d, f))[1])
            if root:
                walk(root, f[:-4].replace('ALPHA_', ''))
    for k, v in cnt.most_common():
        print('%4d  %-32s %s' % (v, k, ', '.join(sorted(where[k]))))

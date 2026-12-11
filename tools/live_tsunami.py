"""Log a tsunami from the running game, tick by tick (read-only), for checking the model against it.

Every game tick (read right when the simulator's tick counter moves, as DustView's LiveGame does):
  - the tsunami object(s) (dustai vtable 0x10167EF0, constructor 0x1010EAF0): +0x0C amplitude, +0x10
    direction, +0x14 timer, +0x18 duration, +0x1025C flags (bit 1 active, 3 front routine running, 2 village
    protection); per-frame code 0x10110B40
  - the running Tsunami / Wave script actions (live_script.Reader: timer, duration, amplitude, direction)
  - BorderWaterSurfaceHeight (simulator parameter 31)
  - the four edge lines the wave manager writes (column 36 / 476, row 36 / 476): water and ground, all 512
  - the game's per-tick modifier list (sources, repels), if its remembered address checks out
While a tsunami is active and for 60 s after: the whole grid (8 components, raw uint32, 8 MB) once per
second, plus the frame from the tick before the tsunami started, as grid_<tick>.npy.

Output: data/live/tsunami_<time>/ (ticks.npz rewritten every 30 s and at the end, grid_*.npy, log.txt).
Progress is printed to log.txt in that folder (and stdout).

Usage (FromDust/, project venv; game running a level with a tsunami):
  .venv/Scripts/python tools/live_tsunami.py [--minutes 20]
"""
import argparse, os, struct, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, live_check, live_generators, live_script, galileo

TSUNAMI_VTABLE = 0x10167EF0
GRID_BYTES = 8 * 512 * 512 * 4
HERE = os.path.dirname(os.path.abspath(__file__))
AFTER_S = 60


def find_tsunami_objects(p, delta):
    """Addresses of tsunami objects (memory scan, slow: once and after a level load)."""
    return [a for a in p.find(struct.pack('<I', TSUNAMI_VTABLE + delta)) if not a & 3]   # aligned only


def tsunami_objects(p, addrs):
    out = []
    for a in addrs:
        raw = p.read(a, 0x1C)
        fl = p.read(a + 0x1025C, 4)
        if raw is None or fl is None:
            continue
        amp, = struct.unpack_from('<f', raw, 0x0C)
        dirn, = struct.unpack_from('<I', raw, 0x10)
        timer, dur = struct.unpack_from('<2f', raw, 0x14)
        out.append(dict(addr=a, amp=amp, dir=dirn, timer=timer, dur=dur, flags=struct.unpack('<I', fl)[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=20)
    a = ap.parse_args()
    out = os.path.join(HERE, '..', 'data', 'live', time.strftime('tsunami_%Y%m%d_%H%M%S'))
    os.makedirs(out)
    logf = open(os.path.join(out, 'log.txt'), 'w', encoding='utf-8')

    def log(*s):
        line = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in s)
        print(line, flush=True)
        logf.write(line + '\n')
        logf.flush()

    p = memscan.Proc()
    delta = live_generators.dustai_delta(p)
    base = live_check.find_sim(p)
    reader = live_script.Reader(p, delta)
    vec = live_generators.known_modifier_list(p)
    taddr = find_tsunami_objects(p, delta)
    objs = tsunami_objects(p, taddr)
    log('simulator at %08X, dustai delta %X, tsunami objects %s, modifier list %s'
        % (base, delta, ['%08X' % o['addr'] for o in objs], '%08X' % vec if vec else 'not known'))
    log('writing to', os.path.abspath(out))

    rec = dict(tick=[], wall=[], border=[], tsu=[], acts=[], mods=[])
    edges = dict(band_W=[], band_T=[], band_soft=[], band_sed=[])          # columns 464-479, all rows
    last_m, prev_raw, prev_m = None, None, None
    active_until, last_snap, last_save, last_status = -1, -10 ** 9, time.time(), 0.0
    t_end = time.time() + a.minutes * 60
    n_snap, dropped = 0, 0

    def save():
        np.savez_compressed(os.path.join(out, 'ticks.npz'),
                            tick=np.array(rec['tick']), wall=np.array(rec['wall']), border=np.array(rec['border']),
                            tsu=np.array(rec['tsu'], np.float64).reshape(len(rec['tick']), -1),
                            acts=np.array(repr(rec['acts'])), mods=np.array(repr(rec['mods'])),
                            **{k: np.array(v, np.float32) for k, v in edges.items()})

    t_tick = time.time()
    armed = False

    def action_names():
        G = struct.unpack('<I', p.read(live_script.DUSTMANAGER + delta, 4))[0]
        seq = struct.unpack('<I', p.read(G + 0x28, 4))[0]
        arr, n = struct.unpack('<2I', p.read(seq + 0x18, 8))
        names = []
        for a_ in (struct.unpack('<%dI' % n, p.read(arr, 4 * n)) if 0 < n < 256 else ()):
            sp = struct.unpack('<I', p.read(a_ + 8, 4))[0]
            raw = p.read(sp, 24) or b''
            names.append(raw.split(b'\0')[0].decode('latin-1', 'replace'))
        return names

    last_idle = 0.0
    while time.time() < t_end and not armed:
        try:
            names = action_names()
            tsu0 = tsunami_objects(p, taddr)
        except Exception as e:
            names, tsu0 = [], []
        if any(n in ('RenderParam', 'PlaySound', 'Tsunami') for n in names) or any(o['flags'] & 2 for o in tsu0):
            armed = True
            log('armed: actions %s' % names)
            break
        if time.time() - last_idle > 30:
            last_idle = time.time()
            log('waiting (no grid reads): actions %s' % names)
        time.sleep(0.5)
    while time.time() < t_end:
        try:
            m = struct.unpack('<I', p.read(base + 0x92C, 4))[0]
        except Exception:
            m = last_m
        if m == last_m:
            if time.time() - t_tick > 3:              # no tick for 3 s: menu, loading or a new simulator object
                try:
                    nb = live_check.find_sim(p)
                except Exception:
                    nb = None
                if nb and nb != base:
                    base, last_m, prev_raw = nb, None, None
                    taddr = find_tsunami_objects(p, delta)
                    log('new simulator at %08X (level loaded?), tsunami objects %s' % (base, ['%08X' % x for x in taddr]))
                t_tick = time.time()
            time.sleep(0.0005)
            continue
        last_m, t_tick = m, time.time()
        bufs = struct.unpack('<2I', p.read(base + 0x950, 8))
        raw = p.read(bufs[(m - 1) & 1], GRID_BYTES)
        params = np.frombuffer(p.read(base + 0x20, 224), np.float32)
        mods = live_generators.read_modifier_list(p, vec, settle=0.0) if vec else []
        tsu = tsunami_objects(p, taddr)
        acts = [dict(name=x['name'], timer=round(x['timer'], 4), duration=x['duration'],
                     amp=x.get('amplitude'), dir=x.get('direction'))
                for x in reader.running() if x['name'] in ('Tsunami', 'Wave')]
        if raw is None or len(raw) != GRID_BYTES or struct.unpack('<I', p.read(base + 0x92C, 4))[0] != m:
            dropped += 1
            continue
        g = galileo.unpack(raw)
        W, T = g[2].view(np.float32), g[0].view(np.float32)
        tick = m - 1
        rec['tick'].append(tick)
        rec['wall'].append(time.time())
        rec['border'].append(float(params[31]))
        rec['tsu'].append([v for o in tsu for v in (o['amp'], o['dir'], o['timer'], o['dur'], o['flags'])])
        rec['acts'].append(acts)
        rec['mods'].append([(d['type'], round(d['col'], 2), round(d['row'], 2), round(d['radius'], 2), round(d['amount'], 4),
                             round(d['f5'], 3)) for d in mods])
        edges['band_W'].append(W[:, 464:480].copy()); edges['band_T'].append(T[:, 464:480].copy())
        edges['band_soft'].append(g[1].view(np.float32)[:, 464:480].copy()); edges['band_sed'].append(g[3].view(np.float32)[:, 464:480].copy())

        running = any(o['flags'] & 2 for o in tsu) or any(x['name'] == 'Tsunami' for x in acts)
        if active_until < 0 and tick - last_snap >= 62:            # armed, before the tsunami: a frame every 2 s
            np.save(os.path.join(out, 'grid_%d.npy' % tick), g); last_snap = tick; n_snap += 1
        if running:
            if active_until < tick and prev_raw is not None:       # just started: keep the frame before it
                np.save(os.path.join(out, 'grid_%d.npy' % prev_m), galileo.unpack(prev_raw))
                n_snap += 1
                log('tsunami started at tick %d: %s; actions %s' % (tick, tsu, acts))
            active_until = tick + AFTER_S * 31
        elif active_until >= 0 and tick > active_until:
            break
        if tick <= active_until and tick - last_snap >= 62:
            np.save(os.path.join(out, 'grid_%d.npy' % tick), g)
            last_snap = tick
            n_snap += 1
        prev_raw, prev_m = raw, tick
        now = time.time()
        if now - last_status > 5:
            last_status = now
            log('tick %d border %.2f tsunami %s actions %s mods %d snapshots %d dropped %d'
                % (tick, params[31], [(round(o['timer'], 2), round(o['dur'], 1), o['dir'], round(o['amp'], 1), hex(o['flags'])) for o in tsu],
                   [(x['name'], x['timer']) for x in acts], len(mods), n_snap, dropped))
        if now - last_save > 30:
            save()
            last_save = now
    save()
    log('done: %d ticks, %d snapshots, %d dropped' % (len(rec['tick']), n_snap, dropped))


if __name__ == '__main__':
    main()

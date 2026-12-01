"""Log the music manager's beat state from the running game (read-only), to find the bar / beat timing
that drives the village repel pulses.

Chain: DustManager [0x1017989C + delta] +0x58 = music manager M (dustai vtable 0x10163DD0). M+0x14 is an
embedded interface (vtable 0x10163DB0) whose slot +0x10 (0x100EBC00) is the "trigger" the water repel AI asks;
it forwards to M+0x18 = music player P (exe vtable 0x8EE03C) slot +0x24 (exe 0x855FE0), which returns
[[P+8]+0x190]; slot +0x28 returns [[P+8]+0x194]; 0x855F30 hands out [[P+8]+0x18C] (float) with the bar length.
M+0x58 counts up about once a second (also while paused).

Logs every change of Q+0x180..+0x1A0 (Q = [P+8]), M+0x58 and M+0x14+0xD08 (flags), with wall time and the
simulation step counter ([[0x921534]+0xC]+0x92C, exe, no ASLR).

Output: data/live/music_<time>.log (also printed). Usage: .venv/Scripts/python tools/live_music.py [seconds=180]
"""
import os, struct, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memscan, live_generators as lg  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUSTMANAGER = 0x1017989C


class BarReader:
    """The music bar's position in the running game: pos() = steps since the bar started ([[P+8]+0x184]: 1 on
    the step of the bar flag, 0 = paused / no music). The game lists a village's peak push 1 step after the flag,
    so a peak comes at the bar's start. pos counts frames, not steps (it falls 1-5 behind the tick counter within
    a bar), so take the tick at which it wraps (DustView: LiveGame._poll_bar)."""

    def __init__(self, p, delta=None):
        self.p = p
        self.delta = lg.dustai_delta(p) if delta is None else delta

    def _u(self, a):
        return struct.unpack('<I', self.p.read(a, 4))[0]

    def pos(self):
        G = self._u(DUSTMANAGER + self.delta)
        q = self._u(self._u(self._u(G + 0x58) + 0x18) + 8)     # music manager -> player -> state block
        return self._u(q + 0x184)


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 180
    p = memscan.Proc(); d = lg.dustai_delta(p)
    u = lambda a: struct.unpack('<I', p.read(a, 4))[0]
    G = u(DUSTMANAGER + d); M = u(G + 0x58); P = u(M + 0x18); Q = u(P + 8)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = os.path.join(HERE, 'data', 'live', 'music_%s.log' % stamp)
    f = open(path, 'w', encoding='utf-8')
    t0 = time.time()

    def log(s):
        s = '%8.3fs  %s' % (time.time() - t0, s)
        print(s, flush=True); f.write(s + '\n'); f.flush()

    log('M %#x P %#x Q %#x -> %s' % (M, P, Q, path))

    def step():
        try:
            return u(u(u(0x921534) + 0xC) + 0x92C)
        except Exception:
            return -1

    def fmt(o, v):
        fl = struct.unpack('<f', struct.pack('<I', v))[0]
        return '%#x' % v if not (1e-6 < abs(fl) < 1e7) or v < 0x10000 else '%.6g' % fl

    prev = None
    while time.time() - t0 < secs:
        q = p.read(Q + 0x180, 0x24)
        m58 = u(M + 0x58); fl = u(M + 0x14 + 0xD08)
        cur = dict(('Q+%03X' % (0x180 + i * 4), struct.unpack_from('<I', q, i * 4)[0]) for i in range(9))
        cur['M+58'] = m58; cur['flags'] = fl
        if prev is not None:
            ch = ['%s %s->%s' % (k, fmt(0, prev[k]), fmt(0, v)) for k, v in cur.items() if v != prev[k]]
            if ch:
                log('step %d  %s' % (step(), '  '.join(ch)))
        else:
            log('step %d  start  %s' % (step(), '  '.join('%s=%s' % (k, fmt(0, v)) for k, v in cur.items())))
        prev = cur
        time.sleep(0.002)
    log('done')


if __name__ == '__main__':
    main()

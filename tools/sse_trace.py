"""Symbolic trace of a straight-line SSE function from a dumpbin disassembly.

Walks the instructions of one function (no branches followed; the water step's Step1 / Step2_split /
Step4 have none) and builds an expression for every 32-bit lane of every xmm register, stack slot
and memory store. Registers spilled to the stack are followed, so the result reads as formulas in
terms of the function's inputs (memory reached through the argument registers, xmm0 / xmm1 on
entry). Used to read the game's exact operation order (findings/water-lava-sim.md, "Exact step").

Usage (from FromDust/, disassembly with bytes as dumpbin writes it by default):
  python tools/sse_trace.py <file.asm> <function-name-substring> [--lane N] [--all-lanes]

Output: one SSA line per value that is used more than once or stored, for one lane (default 0;
lane i of a 16-byte block = cell x+i). Memory inputs read as `base+off` where base is the register
or pointer chain they came from, e.g. `[edx+C8]+10` = 4th..7th float at the pointer stored at
this+0xC8. A neighbour lane shows as `.L+1` (one cell to the right) etc.
Opaque integer byte / word shuffles (punpcklbw, pshufb, ...) keep their operands whole.
"""
import re
import sys
from collections import Counter

ADDR = re.compile(r'^\s+([0-9A-F]{8}): ((?:[0-9A-F]{2} )+)\s*(\S+)\s*(.*?)\s*$')

# ------------------------------------------------------------------ expression nodes (hash-consed)
NODES = {}


class Node(tuple):
    """(op, args...) with identity-based interning (tuples would re-hash whole subtrees)."""
    __slots__ = ()

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other


def _key(a):
    if isinstance(a, Node):
        return ('#', id(a))
    if isinstance(a, tuple):
        return tuple(_key(b) for b in a)
    return a


def node(*t):
    """Intern a node (op, args...)."""
    k = tuple(_key(a) for a in t)
    n = NODES.get(k)
    if n is None:
        n = NODES[k] = Node(t)
    return n


def mem(base, off):
    return node('mem', base, off)


def const(v):
    return node('const', v & 0xFFFFFFFF)


ZERO = const(0)

FLOAT_OPS = {'addps': '+', 'subps': '-', 'mulps': '*', 'divps': '/'}


def hexoff(o):
    return ('+%X' % o) if o >= 0 else ('-%X' % -o)


class Tracer:
    def __init__(self):
        self.x = {f'xmm{i}': [node('in', f'xmm{i}', l) for l in range(4)] for i in range(8)}
        self.g = {r: ('reg', r, 0) for r in ['eax', 'ebx', 'ecx', 'edx', 'esi', 'edi', 'ebp', 'esp']}
        self.g['esp'] = ('stk', 0)
        self.stack = {}          # stack byte offset -> lane node (dword granularity)
        self.gstack = {}         # stack byte offset -> general register value stored there
        self.memw = {}           # (base, off) -> value stored by this function (forwarded to later loads)
        self.stores = []         # (addr string, lane, node)
        self.loads = {}

    # ---- operand parsing
    def addr(self, s):
        """Memory operand -> ('stk', off) or ('ptr', basename, off)."""
        s = s[s.index('[') + 1:s.index(']')]
        parts = re.findall(r'[+-]?[^+-]+', s)
        base = None; off = 0
        for p in parts:
            sign = -1 if p.startswith('-') else 1
            p = p.lstrip('+-')
            if re.fullmatch(r'[0-9A-F]+h|\d+', p):
                off += sign * (int(p[:-1], 16) if p.endswith('h') else int(p))
            elif p in self.g:
                if base is not None:
                    raise ValueError('two registers in ' + s)
                base = self.g[p]
            elif base is None:
                m = re.search(r'c?vf32_(\w+?)@', p)
                base = ('reg', 'G.' + (m.group(1) if m else p[:24]), 0)     # global constant
            else:
                raise ValueError('operand ' + s)
        if base[0] == 'stk':
            return ('stk', base[1] + off)
        if base[0] == 'reg':
            return ('ptr', base[1], base[2] + off)
        if base[0] == 'ptr':          # pointer loaded from memory
            return ('ptr', base[1], base[2] + off)
        raise ValueError(base)

    def baseobj(self, a):
        return a[1], a[2]

    def read_vec(self, op, n=4):
        if op in self.x:
            return list(self.x[op])
        a = self.addr(op)
        if a[0] == 'stk':
            return [self.stack.get(a[1] + 4 * i, node('stk?', a[1] + 4 * i)) for i in range(n)] + [ZERO] * (4 - n)
        return [self.memw.get((a[1], a[2] + 4 * i)) or mem(a[1], a[2] + 4 * i) for i in range(n)] + [ZERO] * (4 - n)

    def write_vec(self, op, v, n=4):
        if op in self.x:
            self.x[op] = list(v)
            return
        a = self.addr(op)
        if a[0] == 'stk':
            for i in range(n):
                self.stack[a[1] + 4 * i] = v[i]
        else:
            for i in range(n):
                self.stores.append(('%s%s' % (a[1], hexoff(a[2] + 4 * i)), v[i]))
                self.memw[(a[1], a[2] + 4 * i)] = v[i]

    # ---- one instruction
    def step(self, mn, ops):
        x = self.x
        lane = lambda f, a, b: [f(a[i], b[i]) for i in range(4)]
        if mn in ('movaps', 'movups', 'movdqa', 'movdqu', 'lddqu'):
            self.write_vec(ops[0], self.read_vec(ops[1]))
        elif mn in FLOAT_OPS:
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], lane(lambda p, q: node(FLOAT_OPS[mn], p, q), a, b))
        elif mn in ('minps', 'maxps'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], lane(lambda p, q: node(mn[:3], p, q), a, b))
        elif mn in ('andps', 'pand', 'orps', 'por', 'xorps', 'pxor', 'andnps', 'pandn'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            if mn in ('xorps', 'pxor') and ops[0] == ops[1]:
                self.write_vec(ops[0], [ZERO] * 4)
                return
            k = {'andps': 'and', 'pand': 'and', 'orps': 'or', 'por': 'or', 'xorps': 'xor', 'pxor': 'xor',
                 'andnps': 'andn', 'pandn': 'andn'}[mn]
            self.write_vec(ops[0], lane(lambda p, q: node(k, p, q), a, b))
        elif mn.startswith('cmp') and mn.endswith('ps'):
            pred = mn[3:-2]
            if pred == '':
                raise ValueError('cmpps with imm')
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], lane(lambda p, q: node('cmp' + pred, p, q), a, b))
        elif mn in ('pcmpeqd', 'pcmpgtd'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            if mn == 'pcmpeqd' and ops[0] == ops[1]:
                self.write_vec(ops[0], [const(0xFFFFFFFF)] * 4)
                return
            self.write_vec(ops[0], lane(lambda p, q: node(mn, p, q), a, b))
        elif mn == 'blendvps':
            a, b, m = self.read_vec(ops[0]), self.read_vec(ops[1]), x['xmm0']
            self.write_vec(ops[0], [node('blendv', a[i], b[i], m[i]) for i in range(4)])
        elif mn in ('rcpps', 'rsqrtps', 'sqrtps', 'cvtdq2ps', 'cvtps2dq', 'cvttps2dq'):
            a = self.read_vec(ops[1])
            self.write_vec(ops[0], [node(mn, p) for p in a])
        elif mn in ('paddd', 'psubd', 'pmulld'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], lane(lambda p, q: node(mn, p, q), a, b))
        elif mn in ('psrld', 'pslld', 'psrad') and re.fullmatch(r'[0-9A-F]+h|\d+', ops[1]):
            k = int(ops[1][:-1], 16) if ops[1].endswith('h') else int(ops[1])
            a = self.read_vec(ops[0])
            self.write_vec(ops[0], [node(mn, p, k) for p in a])
        elif mn == 'pshufd':
            a = self.read_vec(ops[1]); k = int(ops[2].rstrip('h'), 16)
            self.write_vec(ops[0], [a[(k >> (2 * i)) & 3] for i in range(4)])
        elif mn == 'shufps':
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1]); k = int(ops[2].rstrip('h'), 16)
            self.write_vec(ops[0], [a[k & 3], a[(k >> 2) & 3], b[(k >> 4) & 3], b[(k >> 6) & 3]])
        elif mn in ('unpcklps', 'punpckldq'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], [a[0], b[0], a[1], b[1]])
        elif mn in ('unpckhps', 'punpckhdq'):
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], [a[2], b[2], a[3], b[3]])
        elif mn == 'punpcklqdq':
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], [a[0], a[1], b[0], b[1]])
        elif mn == 'punpckhqdq':
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1])
            self.write_vec(ops[0], [a[2], a[3], b[2], b[3]])
        elif mn == 'palignr':
            a, b = self.read_vec(ops[0]), self.read_vec(ops[1]); k = int(ops[2].rstrip('h'), 16)
            if k % 4:
                self.write_vec(ops[0], [node('palignr', tuple(a), tuple(b), k, i) for i in range(4)])
            else:
                cat = b + a                  # (a:b) >> k bytes
                self.write_vec(ops[0], [cat[k // 4 + i] if k // 4 + i < 8 else ZERO for i in range(4)])
        elif mn in ('pslldq', 'psrldq'):
            a = self.read_vec(ops[0]); k = int(ops[1].rstrip('h'), 16)
            if k % 4:
                raise ValueError(mn)
            s = k // 4
            v = ([ZERO] * s + a)[:4] if mn == 'pslldq' else (a[s:] + [ZERO] * s)
            self.write_vec(ops[0], v)
        elif mn in ('punpcklbw', 'punpckhbw', 'punpcklwd', 'punpckhwd', 'pshufb', 'packssdw', 'packusdw',
                    'packsswb', 'packuswb', 'pmovzxbd', 'pmovsxbd', 'pmovzxwd', 'psrlw', 'psllw', 'psraw'):
            a = self.read_vec(ops[0]); b = self.read_vec(ops[1]) if not re.fullmatch(r'[0-9A-F]+h|\d+', ops[1]) else ops[1]
            self.write_vec(ops[0], [node(mn, tuple(a), tuple(b) if isinstance(b, list) else b, i) for i in range(4)])
        elif mn == 'movd':
            if ops[0] in self.x:
                src = ops[1]
                v = self.g.get(src)
                n = node('gpr', str(v)) if v is None or v[0] != 'imm' else const(v[1])
                if src.startswith('dword') or src.startswith('['):
                    a = self.addr(src)
                    n = self.stack.get(a[1]) if a[0] == 'stk' else mem(a[1], a[2])
                self.write_vec(ops[0], [n, ZERO, ZERO, ZERO])
            else:
                v = x[ops[1]][0]
                if ops[0] in self.g:
                    self.g[ops[0]] = ('val', v)
                else:
                    self.write_vec(ops[0], [v], n=1)
        elif mn == 'movss':
            if ops[0] in self.x and ops[1] in self.x:
                a, b = x[ops[0]], x[ops[1]]
                x[ops[0]] = [b[0], a[1], a[2], a[3]]
            elif ops[0] in self.x:
                self.write_vec(ops[0], self.read_vec(ops[1], n=1))
            else:
                self.write_vec(ops[0], [x[ops[1]][0]], n=1)
        elif mn.startswith('prefetch'):
            pass
        # ---- general registers: enough to follow pointers and the stack
        elif mn == 'push':
            self.g['esp'] = ('stk', self.g['esp'][1] - 4)
        elif mn == 'pop':
            self.g['esp'] = ('stk', self.g['esp'][1] + 4)
            if ops[0] in self.g and ops[0] != 'esp':
                self.g[ops[0]] = ('reg', ops[0] + "'", 0)
        elif mn == 'mov' and ops[0] in self.g:
            src = ops[1]
            if src in self.g:
                self.g[ops[0]] = self.g[src]
            elif '[' in src:
                a = self.addr(src)
                if a[0] == 'stk' and a[1] in self.gstack:
                    self.g[ops[0]] = self.gstack[a[1]]
                    return
                name = ('stk%s' % hexoff(a[1])) if a[0] == 'stk' else '[%s%s]' % (a[1], hexoff(a[2]))
                self.g[ops[0]] = ('ptr', name, 0)
            else:
                v = int(src[:-1], 16) if src.endswith('h') else int(src)
                self.g[ops[0]] = ('imm', v)
        elif mn == 'mov':
            if '[' in ops[0] and ops[1] in self.g:          # general register saved to the stack
                a = self.addr(ops[0])
                if a[0] == 'stk':
                    self.gstack[a[1]] = self.g[ops[1]]
        elif mn in ('add', 'sub') and ops[0] in self.g and ops[0] != 'esp' and re.fullmatch(r'[0-9A-F]+h|\d+', ops[1]):
            k = int(ops[1][:-1], 16) if ops[1].endswith('h') else int(ops[1])
            v = self.g[ops[0]]
            k = k if mn == 'add' else -k
            if v[0] in ('reg', 'ptr'):
                self.g[ops[0]] = (v[0], v[1], v[2] + k)
            elif v[0] == 'stk':
                self.g[ops[0]] = ('stk', v[1] + k)
            elif v[0] == 'imm':
                self.g[ops[0]] = ('imm', v[1] + k)
        elif mn in ('and', 'sub', 'add') and ops[0] == 'esp':
            if mn == 'and':
                self.g['esp'] = ('stk', 0)          # aligned frame: restart offsets (args via ebp)
                self.stack = {}
            else:
                k = int(ops[1][:-1], 16) if ops[1].endswith('h') else int(ops[1])
                self.g['esp'] = ('stk', self.g['esp'][1] + (k if mn == 'add' else -k))
        elif mn == 'mov' or mn in ('lea',):
            if mn == 'lea':
                a = self.addr(ops[1])
                self.g[ops[0]] = ('stk', a[1]) if a[0] == 'stk' else ('reg', a[1], a[2])
        elif mn in ('ret',):
            return 'ret'
        else:
            self.unknown[mn] += 1

    unknown = Counter()


def parse_function(path, name):
    lines = open(path, encoding='latin-1').read().split('\n')
    start = next(i for i, l in enumerate(lines) if l.endswith(':') and name in l and not l.startswith(' '))
    out = []
    for l in lines[start + 1:]:
        if l and not l.startswith(' '):
            break
        m = ADDR.match(l)
        if not m:
            continue
        mn, rest = m.group(3), m.group(4)
        ops = [o.strip() for o in re.split(r',(?![^\[]*\])', rest)] if rest else []
        out.append((int(m.group(1), 16), mn, ops))
    return lines[start][:-1], out


# ------------------------------------------------------------------ printing
def fmt_leaf(n, lane):
    if n[0] == 'mem':
        base, off = n[1], n[2]
        # lane-relative: cell offset within a 16-byte block
        blk, l = off - (off % 16), (off % 16) // 4
        rel = l - lane
        s = '%s%s' % (base, hexoff(blk))
        return s + ('' if rel == 0 else '.L%+d' % rel)
    if n[0] == 'const':
        v = n[1]
        import struct
        f = struct.unpack('<f', struct.pack('<I', v))[0]
        if v in (0, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF) or v < 0x10000:
            return '0x%X' % v
        return '%.9g' % f
    if n[0] == 'in':
        return '%s.L%+d' % (n[1], n[2] - lane) if n[2] != lane else n[1]
    if n[0] == 'stk?':
        return 'stk%s?' % hexoff(n[1])
    return None


INFIX = {'+', '-', '*', '/'}


def is_node(a):
    return isinstance(a, Node)


def render(roots, lane, names_limit=1):
    """roots: list of (label, node). Prints SSA lines; shared subexpressions get names."""
    uses = Counter()
    seen = set()

    def count(n):
        uses[n] += 1
        if n in seen:
            return
        seen.add(n)
        for a in n[1:]:
            if is_node(a):
                count(a)
            elif isinstance(a, tuple):
                for b in a:
                    if is_node(b):
                        count(b)
    for _, r in roots:
        count(r)
    names = {}
    lines = []

    def expr(n, top=False):
        lf = fmt_leaf(n, lane)
        if lf is not None:
            return lf
        if n in names:
            return names[n]
        op = n[0]
        args = n[1:]
        def sub(a):
            if is_node(a):
                return expr(a)
            if isinstance(a, tuple):
                return '(' + ', '.join(sub(b) for b in a) + ')'
            return str(a)
        if op in INFIX:
            s = '(%s %s %s)' % (sub(args[0]), op, sub(args[1]))
        else:
            s = '%s(%s)' % (op, ', '.join(sub(a) for a in args))
        if not top and uses[n] > names_limit:
            nm = 't%d' % len(names)
            names[n] = nm
            lines.append('%s = %s' % (nm, s[1:-1] if s.startswith('(') else s))
            return nm
        return s
    for label, r in roots:
        s = expr(r, top=True)
        lines.append('%s := %s' % (label, s))
    return lines


def main():
    sys.setrecursionlimit(100000)
    path, name = sys.argv[1], sys.argv[2]
    lane = 0
    if '--lane' in sys.argv:
        lane = int(sys.argv[sys.argv.index('--lane') + 1])
    full, ins = parse_function(path, name)
    print('#', full, '-', len(ins), 'instructions')
    t = Tracer()
    for addr, mn, ops in ins:
        try:
            if t.step(mn, ops) == 'ret':
                break
        except Exception as e:
            print('# %08X %s %s: %s' % (addr, mn, ','.join(ops), e))
    if t.unknown:
        print('# not handled:', dict(t.unknown))
    roots = []
    for a, v in t.stores:
        # keep lane of interest: store address lane
        m = re.search(r'([+-][0-9A-F]+)$', a)
        off = int(m.group(1), 16)
        if (off % 16) // 4 == lane:
            roots.append(('[%s]' % a, v))
    roots.append(('ret xmm0', t.x['xmm0'][lane]))
    for l in render(roots, lane):
        print(l)


if __name__ == '__main__':
    main()

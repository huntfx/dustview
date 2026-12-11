"""LyN scenery meshes: follow a placed object to its mesh and read the mesh's vertices / triangles.

Chain (all links are entry keys, bf.py record +100, searched across every BinPC archive):
  .obj  322 bytes: key of its visual at end-12 (also 3x4 scale*rotation at end-164, position at end-36)
  .vii  visual: ends with reference triples (u32 key, u32 0x10000001, u32 offset); first = mesh
        (.lod or .geo), second = material
  .lod  ends with the same triples, one per detail level; the first is the most detailed .geo
  .geo  u32 position count at 0x56, float32 xyz positions from 0x7E, then the same number of
        float32 unit normals. Header u32s from 0x52: 43, positions, three unknown counts (ilot:
        2735 / 2602 / 2549), positions again, render-vertex count (0x6A; 571 vs 386 positions on
        the cliff). Later: a block DE C0 + u32 size (= render vertices x 32 bytes) of packed render
        vertices (UV = half floats at bytes 24-27, no position), then triangle lists over render
        vertices. The game's own faces (over the positions) are in the face list before that block:
        read_mesh() below (decoded 2026-12-11), which also pairs render vertices with positions for UVs.
        topdown_surface() (a Delaunay rebuild) is only the fallback now.
Decoded 2026-11-27 on Story 1's islands / cliffs; layout of the rest of the .geo not looked at.
"""
import functools, os, struct, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bf

BIN = r'D:\Games\Steam\steamapps\common\From Dust\BinPC'
REF_FLAG = 0x10000001


@functools.lru_cache(None)
def key_index():
    """{key: (archive path, entry)} over every archive."""
    out = {}
    for f in sorted(os.listdir(BIN)):
        if f.endswith('.bf'):
            p = os.path.join(BIN, f)
            for e in bf.read_index(p):
                out.setdefault(e['key'], (p, e))
    return out


def entry_by_key(key):
    hit = key_index().get(key)
    if not hit:
        return None, None
    p, e = hit
    with open(p, 'rb') as f:
        f.seek(e['offset'])
        return e['name'], f.read(e['size'])


def refs(d):
    """Trailing (key, offset) reference triples of a .vii / .lod entry."""
    out, end = [], len(d)
    while end >= 12:
        k, flag, off = struct.unpack_from('<III', d, end - 12)
        if flag != REF_FLAG:
            break
        out.append(k)
        end -= 12
    return out[::-1]


def mesh_key_for_obj(obj_bytes):
    vii_key = struct.unpack_from('<I', obj_bytes, len(obj_bytes) - 12)[0]
    name, d = entry_by_key(vii_key)
    if not name or not name.endswith('.vii'):
        return None
    r = refs(d)
    if not r:
        return None
    k = r[0]
    name, d = entry_by_key(k)
    if name and name.endswith('.lod'):
        lr = refs(d)
        k = lr[0] if lr else None
    return k


@functools.lru_cache(None)
def read_geo(key):
    """(name, positions (n, 3) float32) or None. Positions are in the mesh's own axes and units."""
    name, d = entry_by_key(key)
    if not name or not name.endswith('.geo') or len(d) < 0x7E:
        return None
    nv = struct.unpack_from('<I', d, 0x56)[0]
    if nv == 0 or 0x7E + nv * 12 > len(d):
        return None
    v = np.frombuffer(d, '<f4', nv * 3, 0x7E).reshape(-1, 3).copy()
    return (name, v) if np.isfinite(v).all() else None


def topdown_surface(w, trim=4.0):
    """Triangles (m, 3) for seeing world points w (n, 3) from above: Delaunay in x/y, dropping
    triangles with an edge longer than trim x the median edge (keeps bays / concave outlines).
    NOT the game's own triangles (not decoded, see module docstring); good for a top-down view only."""
    from scipy.spatial import Delaunay
    xy = w[:, :2]
    if len(xy) < 3 or np.ptp(xy, 0).min() <= 0:
        return np.zeros((0, 3), np.int32)
    t = Delaunay(xy).simplices
    e = np.stack([np.linalg.norm(xy[t[:, i]] - xy[t[:, (i + 1) % 3]], axis=1) for i in range(3)], 1)
    return t[e.max(1) <= trim * np.median(e)].astype(np.int32)


def obj_transform(obj_bytes):
    """(3x3 matrix M, position p): world = local @ M + p (row vectors). M = diag(scale) @ R: each row
    is a scale times the matching row of the pure rotation stored after it (end-100, 4x4); checked
    exactly on non-uniformly scaled cliffs, where the column reading does not match."""
    n = len(obj_bytes)
    m = np.array(struct.unpack_from('<12f', obj_bytes, n - 164), np.float64).reshape(3, 4)[:, :3]
    p = np.array(struct.unpack_from('<3f', obj_bytes, n - 36), np.float64)
    return m, p


# ---- the full mesh (2026-12-11): the game's own faces, and per-corner UVs
#
# .geo layout after the header (u32s from 0x52: 43, positions, three per-corner vector counts, normals,
# render vertices):
#   positions float32 xyz, normals float32 xyz (one per position on the meshes looked at), three
#   per-corner unit-vector arrays (float32 xyz, the three counts; tangent-like, not UVs), on some meshes an
#   unknown extra block (falaise_Lod0: 1352 bytes), then the FACE LIST: 00 00 FF FF 00 00, u32 face count,
#   u32 name length, name (e.g. 'ilot_lod0\0'), then 48-byte faces:
#     u16 position x 3 | u16 wedge x 3 | u16 index into each per-corner array x 3 (x 3 arrays) |
#     u16 position x 3 again | u32 0, u32 1, u32 0
#   A wedge is a corner with its own UV: wedge = position index where there is no UV seam, seam copies
#   numbered after the positions; wedge count = render vertex count, and each wedge has one position.
#   Later: the render vertex block (DE C0 + u32 count x 32): 32-byte vertices, UV = two half floats at
#   bytes 24-27, no position; then triangle lists over render vertices (one copy per LOD slot), then a u16
#   table after 0xC83F (not the vertex map) and the faces' position triples again.
# The render vertices are the wedges in another order, and no stored table maps them. The render triangle
# list is the wedge face list renumbered (same triangle counts per vertex, checked on ilot_lod0 and
# falaise_Lod0), so `render_to_wedge` recovers the numbering: per connected UV patch, seed one triangle on
# every candidate face whose corner degrees fit, grow the match across shared edges, keep complete matches
# and, if several fit (look-alike patches), the one whose UV triangle angles best match the 3D ones.

def _face_list_offset(d, name, start):
    stem = name.split('.')[0].lower().encode('latin1')
    o = start
    while True:
        o = d.find(b'\x00\x00\xff\xff\x00\x00', o)
        if o < 0 or o + 14 > len(d):
            return None
        nf, nl = struct.unpack_from('<II', d, o + 6)
        if 0 < nl < 128 and o + 14 + nl <= len(d) and d[o + 14:o + 14 + nl].lower().startswith(stem):
            return o, nf, nl
        o += 1


@functools.lru_cache(None)
def read_mesh(key):
    """dict(name, pos (n, 3), nrm (n, 3) per position (computed from the faces when the .geo stores none), faces (m, 3) position indices, wedges (m, 3),
    uv (m, 3, 2) per face corner or None) or None. v = 0 is the texture's first row. uv is None when the
    render vertices could not be paired with the wedges."""
    name, d = entry_by_key(key)
    if not name or not name.endswith('.geo') or len(d) < 0x7E:
        return None
    h = struct.unpack_from('<7I', d, 0x52)
    nv, c0, c1, c2, nn, nrv = h[1], h[2], h[3], h[4], h[5], h[6]
    o = 0x7E
    if nn not in (nv, 0) or o + (nv + nn + c0 + c1 + c2) * 12 > len(d):
        return None
    pos = np.frombuffer(d, '<f4', nv * 3, o).reshape(-1, 3).astype(np.float64)
    o += nv * 12
    nrm = np.frombuffer(d, '<f4', nn * 3, o).reshape(-1, 3).astype(np.float64)
    o += nn * 12 + (c0 + c1 + c2) * 12
    hit = _face_list_offset(d, name, o)
    if hit is None:
        return None
    fo, nf, nl = hit
    fo += 14 + nl
    if fo + nf * 48 > len(d):
        return None
    F = np.frombuffer(d, '<u2', nf * 24, fo).reshape(nf, 24).astype(np.int64)
    faces, wedges = F[:, 0:3].copy(), F[:, 3:6].copy()
    if faces.max() >= nv or wedges.max() >= nrv:
        return None
    if nn == 0:                     # no stored normals (default.geo): area-weighted from the faces
        nrm = np.zeros_like(pos)
        fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]])
        for k in range(3):
            np.add.at(nrm, faces[:, k], fn)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    out = dict(name=name, pos=pos, nrm=nrm, faces=faces, wedges=wedges, uv=None)
    try:
        uv, T = _render_data(d, nrv, fo + nf * 48)
        if uv is not None and T is not None:
            wpos = np.zeros(nrv, np.int64)
            wpos[wedges.ravel()] = faces.ravel()
            m = render_to_wedge(T[:nf], wedges, uv, pos[wpos])
            if m is not None:
                wuv = np.full((nrv, 2), np.nan)
                wuv[m] = uv
                out['uv'] = wuv[wedges]
    except Exception:
        pass
    return out


def _render_data(d, nrv, start):
    """(uv (nrv, 2), triangles (t, 3) over render vertices) of the first render vertex block / list."""
    rvo = d.find(b'\xde\xc0' + struct.pack('<I', nrv * 32), start)
    if rvo < 0:
        return None, None
    blk = np.frombuffer(d, np.uint8, nrv * 32, rvo + 6).reshape(nrv, 32)
    uv = blk[:, 24:28].copy().view('<f2').astype(np.float64)
    j = rvo + 6 + nrv * 32
    while True:
        j = d.find(b'\xde\xc0', j + 1)
        if j < 0 or j + 18 > len(d):
            return uv, None
        cnt, two, ff = struct.unpack_from('<3I', d, j + 2)
        if two == 2 and ff == 0xFFFFFFFF and cnt % 3 == 0 and j + 18 + cnt * 2 <= len(d):
            return uv, np.frombuffer(d, '<u2', cnt, j + 18).astype(np.int64).reshape(-1, 3)


def _components(tris):
    """Triangle index lists of the edge-connected parts of a triangle list."""
    em = {}
    for ti, t in enumerate(tris.tolist()):
        for i in range(3):
            em.setdefault(frozenset((t[i], t[(i + 1) % 3])), []).append(ti)
    seen, comps = np.zeros(len(tris), bool), []
    for s in range(len(tris)):
        if seen[s]:
            continue
        stack, comp = [s], []
        seen[s] = True
        while stack:
            t = stack.pop()
            comp.append(t)
            tv = tris[t].tolist()
            for i in range(3):
                for nb in em[frozenset((tv[i], tv[(i + 1) % 3]))]:
                    if not seen[nb]:
                        seen[nb] = True
                        stack.append(nb)
        comps.append(comp)
    return comps, em


def _tri_angles(p):
    a, b, c = p[..., 0, :], p[..., 1, :], p[..., 2, :]
    out = []
    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
        u, v = y - x, z - x
        cs = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-12)
        out.append(np.arccos(np.clip(cs, -1, 1)))
    return np.stack(out, -1)


def render_to_wedge(T, W, uv=None, wpos=None):
    """Render vertex -> wedge index (array; -1 where unmatched) for render triangles T that are the wedge
    faces W renumbered, or None if nothing matched. uv / wpos (render UVs, wedge positions) break ties
    between look-alike patches by triangle angles."""
    from collections import deque
    n = int(W.max()) + 1
    if len(T) != len(W):
        return None
    rcomps, rem = _components(T)
    wcomps, wem = _components(W)
    dr = np.bincount(T.ravel(), minlength=n)
    dw = np.bincount(W.ravel(), minlength=n)
    m = -np.ones(n, np.int64)
    face_used = np.zeros(len(W), bool)

    def grow(t0, f0, order, comp_size):
        mm = dict(zip(T[t0].tolist(), order))
        tf, fu, q = {t0: f0}, {f0}, deque([t0])
        while q:
            tv = T[q.popleft()].tolist()
            for i in range(3):
                a, b = tv[i], tv[(i + 1) % 3]
                for nb in rem[frozenset((a, b))]:
                    if nb in tf:
                        continue
                    cands = [c for c in wem.get(frozenset((mm[a], mm[b])), ()) if c not in fu and not face_used[c]]
                    if len(cands) != 1:
                        return None
                    tp = [v for v in W[cands[0]].tolist() if v not in (mm[a], mm[b])]
                    tr = [v for v in T[nb].tolist() if v not in (a, b)]
                    if len(tp) != 1 or len(tr) != 1 or mm.get(tr[0], tp[0]) != tp[0]:
                        return None
                    mm[tr[0]] = tp[0]
                    tf[nb] = cands[0]; fu.add(cands[0]); q.append(nb)
        if len(tf) != comp_size or len(set(mm.values())) != len(mm):
            return None
        return mm, tf

    wsize = {}
    for wc in wcomps:
        wsize.setdefault(len(wc), []).extend(wc)
    for comp in sorted(rcomps, key=len, reverse=True):
        t0 = comp[0]
        tdeg = [dr[v] for v in T[t0]]
        found = []
        for f0 in wsize.get(len(comp), ()):
            if face_used[f0]:
                continue
            for rot in range(3):
                o = list(np.roll(W[f0], -rot))
                for order in (o, [o[0], o[2], o[1]]):
                    if [dw[v] for v in order] != tdeg or any(m[r] >= 0 for r in T[t0]):
                        continue
                    g = grow(t0, f0, order, len(comp))
                    if g is not None:
                        found.append(g)
            if len(found) >= 12:
                break
        if not found:
            continue
        if len(found) > 1 and uv is not None and wpos is not None:
            def score(g):
                mm, tf = g
                ts = np.array(list(tf.keys()))
                ru = np.concatenate([uv[T[ts]], np.zeros((len(ts), 3, 1))], -1)
                wp = wpos[np.vectorize(mm.get)(T[ts])]
                return np.abs(_tri_angles(ru) - _tri_angles(wp)).mean()
            found.sort(key=score)
        mm, tf = found[0]
        for r, w in mm.items():
            m[r] = w
        for f in tf.values():
            face_used[f] = True
    return m if (m >= 0).any() else None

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
        vertices (16-bit values, half floats, 80 80 80 80 fill), then triangle lists DE C0 + u32 index
        count, u32 2, u32 0xFFFFFFFF, u32 render-vertex count, u16 indices (in first-use order:
        0 1 2, 2 1 3, ...), then u32 0xC83F, u32 render-vertex count, u16 table (a permutation of
        the positions on the island). NOT solved: neither the table, its inverse, nor matching
        normals maps render vertices onto the positions (triangles came out mesh-wide), and the
        packed columns do not fit the positions linearly. So topdown_surface() rebuilds a surface
        from the positions instead.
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

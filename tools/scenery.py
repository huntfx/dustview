"""Scenery meshes in DustView: the level's islands / cliffs / stones that stand on the simulated grid,
drawn from above and hidden wherever the simulated floor or fluid is higher.

Read straight from the game files (BinPC), nothing precomputed:
  placed .obj in the level's NN.wor -> .vii -> mesh (.lod -> .geo; geo.py)
                                    -> material .mat -> .mta -> its colour texture (*_D.tex ->
                                       <name>.PC.tdt by name, decoded with tdt.py)
Materials without a colour texture (the islands' DunesChara: only normal + AO maps; it seems to take
its colour from the terrain shader) are coloured like the grid's rock: RampeGround_D at the rock row
(flowtex.RAMP_V_HARD) shifted by HardGround_2_D's alpha, as terrain shader 96 does.

Built once per level (`Scenery.build`), in grid orientation, R pixels per cell:
  z    (N*R, N*R) float32  highest mesh point over each pixel (world z), -inf where no mesh
  rgb  (N*R, N*R, 3) uint8 its colour: the texture projected straight down by world x / y (the
       mesh's own UVs are not decoded, geo.py), times the lighting from DustView's light with the mesh's
       own vertex normals (after the positions in the .geo), interpolated across each triangle and taken
       in cell units as dustview.shade does for the grid, so both get the same relief
Surfaces are geo.topdown_surface of the vertices that do not face down (Delaunay in x / y; the game's
own triangles are not decoded), so outlines are approximate.

Per frame (`composite`, numba, only over the meshes' screen rectangle): a mesh pixel shows where its
height is above floor = ground (incl. sand) + lava; water above it (water surface - mesh height) blends
in the already drawn map pixel, which is that water as drawn, with opacity 1 - exp(-depth / WATER_FADE).

Heights: world z and grid heights are compared directly (same units assumed; findings/off-map-scenery.md).
"""
import os, re, struct, sys, threading

import numba
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bf, geo, wor_objects

N = 512
R = 4                       # raster pixels per grid cell
CELL = 1.5                  # world units per cell
SCENERY = re.compile(r'ilot|falaise|stone|default', re.I)   # mesh names drawn (topdown.py's set)
GROUND_TILE = 768.0 / 16    # world units per texture repeat, as the ground textures (flowtex.GROUND_TILES)
WATER_FADE = 2.0            # depth (height units) for 63 % water opacity over a mesh (natural view: 2.0)


def _tdt_by_name():
    out = {}
    for k, (p, e) in geo.key_index().items():
        if e['name'].endswith('.PC.tdt'):
            out.setdefault(e['name'].lower(), p)
    return out


_TDT = None
_TEX = {}


def texture(name):
    """Decoded texture <name>.PC.tdt as float32 (h, w, 3) 0..1, or None. Cached."""
    global _TDT
    key = name.lower()
    if key not in _TEX:
        if _TDT is None:
            _TDT = _tdt_by_name()
        p, out = _TDT.get(key + '.pc.tdt'), None
        if p:
            try:
                import tdt
                px, _ = tdt.decode(bf.read_entry(p, [e['name'] for e in bf.read_index(p)
                                                     if e['name'].lower() == key + '.pc.tdt'][0]))
                out = np.ascontiguousarray(px[0][..., :3].astype(np.float32) / 255)
            except Exception:
                out = None
        _TEX[key] = out
    return _TEX[key]


def colour_texture_name(obj_bytes):
    """Stem of the object's colour texture (e.g. 'falaise_D'), or None: .vii -> second ref (.mat) -> .mta ->
    the first *_D.tex it names."""
    vii_key = struct.unpack_from('<I', obj_bytes, len(obj_bytes) - 12)[0]
    n, d = geo.entry_by_key(vii_key)
    if not n or not n.endswith('.vii'):
        return None
    r = geo.refs(d)
    for mk in r[1:2]:
        n, d = geo.entry_by_key(mk)
        if not n or not n.endswith('.mat'):
            continue
        for tk in geo.refs(d):
            n, d = geo.entry_by_key(tk)
            if not n or not n.endswith('.mta'):
                continue
            for xk in geo.refs(d):
                tn = geo.entry_by_key(xk)[0] or ''
                if re.search(r'_D\.tex$', tn, re.I):
                    return tn[:-4]
    return None


def geo_normals(key, count):
    """The .geo's float32 unit normals (count, 3), stored right after the positions (geo.py), or None."""
    name, d = geo.entry_by_key(key)
    off = 0x7E + count * 12
    if not d or off + count * 12 > len(d):
        return None
    v = np.frombuffer(d, '<f4', count * 3, off).reshape(-1, 3).astype(np.float64)
    ln = np.linalg.norm(v, axis=1)
    return v if np.isfinite(v).all() and np.abs(ln - 1).max() < 0.05 else None


def placed_meshes(level):
    """[(object, mesh name, texture stem or None, world vertices (n, 3), triangles (m, 3), unit normals (n, 3))]
    of the scenery
    in story level `level` (int or '05bis'-style string)."""
    key = '%02d' % level if isinstance(level, int) else level
    path = wor_objects.level_archives()[key]
    out = []
    with open(path, 'rb') as f:
        for e in bf.read_index(path):
            if not e['name'].endswith('.obj') or e['size'] != 322:
                continue
            f.seek(e['offset'])
            d = f.read(322)
            k = geo.mesh_key_for_obj(d)
            g = geo.read_geo(k) if k else None
            if not g or not SCENERY.search(g[0]):
                continue
            m, p = geo.obj_transform(d)
            w = g[1].astype(np.float64) @ m + p
            col, row = 256 + w[:, 0] / CELL, 256 + w[:, 1] / CELL
            if col.max() < 0 or col.min() > N or row.max() < 0 or row.min() > N:
                continue                                    # wholly outside the grid: never visible here
            nl = geo_normals(k, len(w))
            if nl is not None:
                n = nl @ np.linalg.inv(m).T                 # normals take the inverse transpose
                n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
                keep = n[:, 2] > -0.2                       # bottoms face down: never seen from above
                if keep.sum() >= 3:
                    w, n = w[keep], n[keep]
            else:
                n = np.tile([0.0, 0.0, 1.0], (len(w), 1))
            out.append((e['name'][:-4], g[0], colour_texture_name(d), w, geo.topdown_surface(w), n))
    return out


@numba.njit(cache=True)
def _raster(px, py, pz, nrm, tris, mid, zbuf, ids, nbuf):
    """Z-buffer (keep the highest) of triangles in raster pixel coordinates; ids = mesh number, nbuf = the
    vertex normals interpolated across the triangle."""
    H, W = zbuf.shape
    for t in range(tris.shape[0]):
        a, b, c = tris[t, 0], tris[t, 1], tris[t, 2]
        x0, y0, z0 = px[a], py[a], pz[a]
        x1, y1, z1 = px[b], py[b], pz[b]
        x2, y2, z2 = px[c], py[c], pz[c]
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        i0 = max(int(np.floor(min(x0, x1, x2))), 0)
        i1 = min(int(np.ceil(max(x0, x1, x2))), W - 1)
        j0 = max(int(np.floor(min(y0, y1, y2))), 0)
        j1 = min(int(np.ceil(max(y0, y1, y2))), H - 1)
        for j in range(j0, j1 + 1):
            y = j + 0.5
            for i in range(i0, i1 + 1):
                x = i + 0.5
                l0 = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den
                l1 = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den
                l2 = 1.0 - l0 - l1
                if l0 < -1e-6 or l1 < -1e-6 or l2 < -1e-6:
                    continue
                z = l0 * z0 + l1 * z1 + l2 * z2
                if z > zbuf[j, i]:
                    zbuf[j, i] = z
                    ids[j, i] = mid
                    for q in range(3):
                        nbuf[j, i, q] = l0 * nrm[a, q] + l1 * nrm[b, q] + l2 * nrm[c, q]


def _rock_colour(wx, wy):
    """Grid-rock colour (k, 3) 0..1 at world points, as terrain shader 96 with no sand (flowtex)."""
    import flowtex
    _, hard, ramp, _ = flowtex.load_ground_textures()
    t = hard[0]
    h, w = t.shape[:2]
    u = ((wx / GROUND_TILE) % 1.0 * w).astype(np.int64) % w
    v = ((wy / GROUND_TILE) % 1.0 * h).astype(np.int64) % h
    rv = flowtex.RAMP_V_HARD + (t[v, u, 3] * 2 - 1) * 0.25
    nr = ramp.shape[0]
    r = np.clip(rv * nr - 0.5, 0, nr - 1)
    r0 = r.astype(np.int64)
    r1 = np.minimum(r0 + 1, nr - 1)
    f = (r - r0)[:, None]
    return (ramp[r0] + (ramp[r1] - ramp[r0]) * f) / 255


def build(level, light):
    """(z, rgb, info) in grid orientation (row 0 first), R pixels per cell; light = dustview.LIGHT (grid axes:
    x = columns, y = rows, z up). info = [(object, mesh, texture)]."""
    meshes = placed_meshes(level)
    M = N * R
    zbuf = np.full((M, M), -np.inf, np.float32)
    ids = np.full((M, M), -1, np.int32)
    nbuf = np.zeros((M, M, 3), np.float32)
    for mi, (_, _, _, w, t, n) in enumerate(meshes):
        if len(t) == 0:
            continue
        px = (256 + w[:, 0] / CELL) * R
        py = (256 + w[:, 1] / CELL) * R
        _raster(px, py, w[:, 2], n, t.astype(np.int64), mi, zbuf, ids, nbuf)
    rgb = np.zeros((M, M, 3), np.uint8)
    hit = ids >= 0
    if hit.any():
        jj, ii = np.nonzero(hit)
        which = ids[jj, ii]
        nv = nbuf[jj, ii].astype(np.float64)
        nv[:, :2] *= CELL                                    # slope per cell, as dustview.shade
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
        nv *= np.sign(nv[:, 2:3] + 1e-12)                    # seen from above
        lit = np.clip(nv @ np.asarray(light, np.float64), 0, 1) * 0.75 + 0.25
        wx = ((ii + 0.5) / R - 256) * CELL
        wy = ((jj + 0.5) / R - 256) * CELL
        col = np.empty((len(which), 3), np.float64)
        for mi, m in enumerate(meshes):
            sel = which == mi
            if not sel.any():
                continue
            tx = texture(m[2]) if m[2] else None
            if tx is None:
                col[sel] = _rock_colour(wx[sel], wy[sel])
                continue
            h, wd = tx.shape[:2]
            u = ((wx[sel] / GROUND_TILE) % 1.0 * wd).astype(np.int64) % wd
            v = ((wy[sel] / GROUND_TILE) % 1.0 * h).astype(np.int64) % h
            col[sel] = tx[v, u]
        col *= lit[:, None]
        rgb[jj, ii] = np.clip(col * 255, 0, 255).astype(np.uint8)
    return zbuf, rgb, [m[:3] for m in meshes]


@numba.njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _composite(img, mz, mrgb, floor, wsurf, x0, y0, k, r0, r1, c0, c1, fade):
    """img (H, W, 3) uint8 screen pixels, drawn in place over rows r0..r1, cols c0..c1. Pixel (r, c) shows
    display cell (y0 + (r + 0.5) / k, x0 + (c + 0.5) / k). mz / mrgb: mesh raster (display orientation, R per
    cell); floor / wsurf: (N, N) display orientation, sampled bilinearly between cell centres."""
    M = mz.shape[0]
    n = floor.shape[0]
    for r in numba.prange(r0, r1):
        dy = y0 + (r + 0.5) / k
        j = int(dy * R)
        if j < 0 or j >= M:
            continue
        gy = dy - 0.5
        ya = int(np.floor(gy))
        fy = gy - ya
        ya0, ya1 = min(max(ya, 0), n - 1), min(max(ya + 1, 0), n - 1)
        for c in range(c0, c1):
            dx = x0 + (c + 0.5) / k
            i = int(dx * R)
            if i < 0 or i >= M:
                continue
            z = mz[j, i]
            if z == -np.inf:
                continue
            gx = dx - 0.5
            xa = int(np.floor(gx))
            fx = gx - xa
            xa0, xa1 = min(max(xa, 0), n - 1), min(max(xa + 1, 0), n - 1)
            fl = ((floor[ya0, xa0] * (1 - fx) + floor[ya0, xa1] * fx) * (1 - fy)
                  + (floor[ya1, xa0] * (1 - fx) + floor[ya1, xa1] * fx) * fy)
            if z <= fl:
                continue
            ws = ((wsurf[ya0, xa0] * (1 - fx) + wsurf[ya0, xa1] * fx) * (1 - fy)
                  + (wsurf[ya1, xa0] * (1 - fx) + wsurf[ya1, xa1] * fx) * fy)
            a = 0.0
            if ws > z:
                a = 1.0 - np.exp(-(ws - z) / fade)
            for ch in range(3):
                img[r, c, ch] = np.uint8(mrgb[j, i, ch] * (1 - a) + img[r, c, ch] * a + 0.5)


class Scenery:
    """Per-level mesh rasters, built in a background thread on first use; display-oriented copies cached."""

    def __init__(self, on_ready=None):
        self.on_ready = on_ready    # called (from the build thread) when a level's rasters are ready
        self._built = {}            # (level, light) -> (z, rgb, info) or None (no meshes / no archive)
        self._oriented = {}         # (level, light, flip, rotate) -> (z, rgb, bbox in display cells)
        self._busy = set()
        self._lock = threading.Lock()
        self.status = ''

    def _build_bg(self, key):
        level, light = key
        try:
            res = build(level, np.array(light))
            if not res[2]:
                res = None
            self.status = '%d meshes' % len(res[2]) if res else 'no scenery on this level'
        except (KeyError, OSError, ValueError) as e:        # no NN.wor (story 7, challenge maps)
            res = None
            self.status = 'no scenery (%s)' % e.__class__.__name__
        except ImportError:                                 # geo.topdown_surface needs scipy
            res = None
            self.status = 'scenery needs scipy (pip install scipy into the venv)'
            print(self.status, flush=True)
        with self._lock:
            self._built[key] = res
            self._busy.discard(key)
        if self.on_ready:
            self.on_ready()

    def get(self, level, light, orient):
        """(z, rgb, (rmin, rmax, cmin, cmax) display cells) or None while building / when there is none.
        orient = the App's orient function (rot90 + flip), applied to the rasters once."""
        light = tuple(round(float(v), 4) for v in light)
        key = (level, light)
        with self._lock:
            if key not in self._built:
                if key not in self._busy:
                    self._busy.add(key)
                    self.status = 'loading scenery...'
                    threading.Thread(target=self._build_bg, args=(key,), daemon=True).start()
                return None
            res = self._built[key]
        if res is None:
            return None
        okey = key + (orient(np.arange(4).reshape(2, 2)).tobytes(),)
        if okey not in self._oriented:
            if len(self._oriented) > 4:
                self._oriented.clear()
            z = np.ascontiguousarray(orient(res[0]))
            rgb = np.ascontiguousarray(orient(res[1]))
            ys, xs = np.nonzero(np.isfinite(z))
            bbox = (ys.min() / R, (ys.max() + 1) / R, xs.min() / R, (xs.max() + 1) / R)
            self._oriented[okey] = (z, rgb, bbox)
        return self._oriented[okey]

    def draw(self, img, level, light, orient, ground, lava, water, x0, y0, k):
        """Draw the scenery into img ((size, size, 3) uint8, C-contiguous, the visible window in display
        orientation: display cells from (y0, x0) at k pixels per cell), in place; returns img. ground / lava /
        water: the frame's (N, N) arrays in grid orientation. Nothing is drawn until the level is built."""
        if level is None:
            return img
        got = self.get(level, light, orient)
        if got is None:
            return img
        z, rgb, (ya, yb, xa, xb) = got
        size = img.shape[0]
        r0, r1 = max(int((ya - y0) * k) - 1, 0), min(int(np.ceil((yb - y0) * k)) + 1, size)
        c0, c1 = max(int((xa - x0) * k) - 1, 0), min(int(np.ceil((xb - x0) * k)) + 1, size)
        if r0 >= r1 or c0 >= c1:
            return img
        floor = ground + lava
        fl = np.ascontiguousarray(orient(floor), np.float32)
        ws = np.ascontiguousarray(orient(floor + water), np.float32)
        _composite(img, z, rgb, fl, ws, float(x0), float(y0), float(k), r0, r1, c0, c1, WATER_FADE)
        return img


def main():
    """python scenery.py LEVEL [SAV]: build the raster, write a check picture to the scratch folder, and (with a
    .sav) compare mesh heights with the grid at the meshes' outlines (units check)."""
    sys.stdout.reconfigure(encoding='utf-8')
    level = int(sys.argv[1])
    light = np.array([-0.6, -0.6, 0.55]) / np.linalg.norm([-0.6, -0.6, 0.55])
    import time
    t = time.time()
    z, rgb, info = build(level, light)
    print('built in %.1f s: %d meshes' % (time.time() - t, len(info)))
    for o, m, tx in info:
        print('  %-24s %-28s %s' % (o, m, tx))
    if len(sys.argv) > 2:
        import sav
        _, u = sav.read_sav(sys.argv[2])
        ground = np.frombuffer(sav.float_layer(u, 0), np.float32).reshape(N, N)
        hit = np.isfinite(z)
        cell = hit.reshape(N, R, N, R).any((1, 3))
        zc = np.where(hit, z, -np.inf).reshape(N, R, N, R).max((1, 3))
        p = np.pad(cell, 1)
        edge = cell & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])
        inner = np.zeros_like(cell)
        inner[32:480, 32:480] = True
        d = (zc - ground)[edge & inner]
        print('outline cells inside the band: %d, mesh z - ground: median %.2f, quartiles %.2f / %.2f'
              % (d.size, np.median(d), *np.percentile(d, [25, 75])))
        print('mesh cells above ground: %.0f %%' % (100 * (zc > ground)[cell].mean()))
    if len(sys.argv) > 3:
        from PIL import Image
        Image.fromarray(rgb[::-1]).save(sys.argv[3])


if __name__ == '__main__':
    main()

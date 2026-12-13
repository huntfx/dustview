"""Scenery meshes in DustView: the level's islands / cliffs / stones that stand on the simulated grid,
drawn from above and hidden wherever the simulated floor or fluid is higher.

Read straight from the game files (BinPC), nothing precomputed:
  placed .obj in the level's NN.wor -> .vii -> mesh (.lod -> .geo; geo.py)
                                    -> material .mat -> .mta -> its colour texture (slot 1 of the
                                       Dust_Character shader -> <name>.PC.tdt by name, tdt.py)
The islands' colour texture is dunes_AO (in the colour slot despite its name): a baked picture of the
whole island, put on by the mesh's own UVs.

Built once per level (`Scenery.build`), in grid orientation, R pixels per cell:
  z    (N*R, N*R) float32  highest mesh point over each pixel (world z), -inf where no mesh
  albedo (N*R, N*R, 3) uint8 its unlit colour, and nrm (N*R, N*R, 3) int8 its normal; lighting is
       applied per frame (_composite), so changing the sun needs no rebuild. Colour = the texture at the
       mesh's own UVs (geo.read_mesh: the game's faces, render vertices paired with them; projected
       straight down by world x / y where a mesh's UVs could not be paired). Normals = the mesh's own
       vertex normals, interpolated across each triangle and taken in cell units as dustview.shade does
       for the grid; lit with DustView's light. The game's mesh shader (Dust_Character, fxcache 362 and variants: colour = DiffuseAndMask x
       (0.2 + 0.8 x sat(N . sun)) x sun colour + env cubemap(N) x ambient x ClassicMask.b x classicConst.z;
       N bent by the normal map) mixes in no terrain or sand texture; DustView keeps the 0.2 / 0.8 split and
       leaves out the normal map, sun colour and env term (run-time constants)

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
    """Stem of the object's colour texture, or None: .vii -> second ref (.mat) -> .mta (shader
    Dust_Character) -> its texture slot 1 (slot 0 is the normal map; slots 1 and 2 name the same texture:
    falaise_D on the cliffs, dunes_AO on the islands, which is a baked picture of the whole island)."""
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
            tex = [geo.entry_by_key(xk)[0] or '' for xk in geo.refs(d)]
            tex = [t for t in tex if t.lower().endswith('.tex')]
            if tex:
                return (tex[1] if len(tex) > 1 else tex[0])[:-4]
    return None


def placed_meshes(level):
    """[dict(obj, mesh, tex, w (n, 3) world vertices, tris (m, 3), nrm (n, 3) world unit normals,
    uv (m, 3, 2) per corner or None)] of the scenery in story level `level` (int or '05bis'-style string).
    Triangles are the game's own faces (geo.read_mesh); a mesh whose face list is not found falls back to
    geo.topdown_surface of its upward-facing vertices, without UVs."""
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
            full = geo.read_mesh(k)
            if full is not None:
                n = full['nrm'] @ np.linalg.inv(m).T        # normals take the inverse transpose
                tris, uv = full['faces'], full['uv']
            else:
                n = np.tile([0.0, 0.0, 1.0], (len(w), 1))
                tris, uv = geo.topdown_surface(w), None
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
            out.append(dict(obj=e['name'][:-4], mesh=g[0], tex=colour_texture_name(d), w=w, tris=tris,
                            nrm=n, uv=uv))
    return out


@numba.njit(cache=True)
def _raster(px, py, pz, nrm, tris, uvc, mid, zbuf, ids, nbuf, uvbuf):
    """Z-buffer (keep the highest) of triangles in raster pixel coordinates; ids = mesh number; nbuf / uvbuf =
    vertex normals / corner UVs (uvc (m, 3, 2), NaN where unknown) interpolated across the triangle."""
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
                    for q in range(2):
                        uvbuf[j, i, q] = l0 * uvc[t, 0, q] + l1 * uvc[t, 1, q] + l2 * uvc[t, 2, q]


def _rock_colour(wx, wy):
    """Grid-rock colour (k, 3) 0..1 at world points, as terrain shader 96 with no sand (flowtex). Used only
    for a mesh whose colour texture is not found."""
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


def _sample(tx, u, v):
    """Bilinear, wrapping sample of tx (h, w, 3) at UV (v = 0: first row)."""
    h, w = tx.shape[:2]
    x, y = u * w - 0.5, v * h - 0.5
    x0, y0 = np.floor(x), np.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64) % w, y0.astype(np.int64) % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    return ((tx[y0, x0] * (1 - fx) + tx[y0, x1] * fx) * (1 - fy)
            + (tx[y1, x0] * (1 - fx) + tx[y1, x1] * fx) * fy)


def build(level):
    """(z, albedo, nrm, info) in grid orientation (row 0 first), R pixels per cell: albedo (M, M, 3) uint8 =
    the unlit texture colour, nrm (M, M, 3) int8 = unit normal x 127 in grid axes (x = columns, y = rows,
    z up; slope per cell as dustview.shade; turned to face up). Lighting is applied per frame (_composite),
    so a sun change needs no rebuild. info = [(object, mesh, texture, has UVs)]."""
    meshes = placed_meshes(level)
    M = N * R
    zbuf = np.full((M, M), -np.inf, np.float32)
    ids = np.full((M, M), -1, np.int32)
    nbuf = np.zeros((M, M, 3), np.float32)
    uvbuf = np.full((M, M, 2), np.nan, np.float32)
    for mi, ms in enumerate(meshes):
        w, t = ms['w'], ms['tris']
        if len(t) == 0:
            continue
        uvc = ms['uv'] if ms['uv'] is not None else np.full((len(t), 3, 2), np.nan)
        px = (256 + w[:, 0] / CELL) * R
        py = (256 + w[:, 1] / CELL) * R
        _raster(px, py, w[:, 2], ms['nrm'], t.astype(np.int64), uvc.astype(np.float64), mi, zbuf, ids, nbuf, uvbuf)
    rgb = np.zeros((M, M, 3), np.uint8)
    nrm8 = np.zeros((M, M, 3), np.int8)
    hit = ids >= 0
    if hit.any():
        jj, ii = np.nonzero(hit)
        which = ids[jj, ii]
        nv = nbuf[jj, ii].astype(np.float64)
        nv[:, :2] *= CELL                                    # slope per cell, as dustview.shade
        nv /= np.maximum(np.linalg.norm(nv, axis=1, keepdims=True), 1e-9)
        nv *= np.sign(nv[:, 2:3] + 1e-12)                    # seen from above
        nrm8[jj, ii] = np.round(nv * 127).astype(np.int8)
        wx = ((ii + 0.5) / R - 256) * CELL
        wy = ((jj + 0.5) / R - 256) * CELL
        uv = uvbuf[jj, ii].astype(np.float64)
        col = np.empty((len(which), 3), np.float64)
        for mi, ms in enumerate(meshes):
            sel = which == mi
            if not sel.any():
                continue
            tx = texture(ms['tex']) if ms['tex'] else None
            if tx is None:
                col[sel] = _rock_colour(wx[sel], wy[sel])
                continue
            has = sel & np.isfinite(uv).all(1)
            if has.any():                                    # the mesh's own UVs
                col[has] = _sample(tx, uv[has, 0], uv[has, 1])
            rest = sel & ~has                                # no UVs: projected from above
            if rest.any():
                col[rest] = _sample(tx, wx[rest] / GROUND_TILE, wy[rest] / GROUND_TILE)
        rgb[jj, ii] = np.clip(col * 255, 0, 255).astype(np.uint8)
    return zbuf, rgb, nrm8, [(ms['obj'], ms['mesh'], ms['tex'], ms['uv'] is not None) for ms in meshes]


def lit_preview(rgb, nrm8, light):
    """The albedo lit as _composite does (for check pictures)."""
    n = nrm8.astype(np.float32) / 127
    lit = np.clip(n @ np.asarray(light, np.float32), 0, 1) * 0.8 + 0.2
    return np.clip(rgb * lit[..., None], 0, 255).astype(np.uint8)


@numba.njit(parallel=True, nogil=True, fastmath=True, cache=True)
def _composite(img, mz, mrgb, mn, lx, ly, lz, floor, wsurf, x0, y0, k, r0, r1, c0, c1, fade):
    """img (H, W, 3) uint8 screen pixels, drawn in place over rows r0..r1, cols c0..c1. Pixel (r, c) shows
    display cell (y0 + (r + 0.5) / k, x0 + (c + 0.5) / k). mz / mrgb / mn: mesh raster (display orientation, R
    per cell; mn = normals x 127 in grid axes, so the light (lx, ly, lz) is dustview.LIGHT as is, whatever the
    flip / rotation); lit as Dust_Character: sat(N . L) x 0.8 + 0.2. floor / wsurf: (N, N) display orientation,
    sampled bilinearly between cell centres."""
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
            d = (mn[j, i, 0] * lx + mn[j, i, 1] * ly + mn[j, i, 2] * lz) / 127.0
            lit = min(max(d, 0.0), 1.0) * 0.8 + 0.2
            for ch in range(3):
                v = min(mrgb[j, i, ch] * lit, 255.0)
                img[r, c, ch] = np.uint8(v * (1 - a) + img[r, c, ch] * a + 0.5)


class Scenery:
    """Per-level mesh rasters, built in a background thread on first use; display-oriented copies cached."""

    def __init__(self, on_ready=None):
        self.on_ready = on_ready    # called (from the build thread) when a level's rasters are ready
        self._built = {}            # level -> (z, albedo, nrm, info) or None (no meshes / no archive)
        self._oriented = {}         # (level, orientation) -> (z, albedo, nrm, bbox in display cells)
        self._busy = set()
        self._lock = threading.Lock()
        self.status = ''

    def _build_bg(self, key):
        level = key
        try:
            res = build(level)
            if not res[3]:
                res = None
                self.status = 'no scenery on this level'
            elif not np.isfinite(res[0]).any():             # Story 6: all meshes lie far outside the map
                self.status = 'no scenery near the map (%d meshes, all further out)' % len(res[3])
                res = None
            else:
                self.status = '%d meshes' % len(res[3])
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

    def get(self, level, orient):
        """(z, albedo, nrm, (rmin, rmax, cmin, cmax) display cells) or None while building / when there is
        none. orient = the App's orient function (rot90 + flip), applied to the rasters once."""
        key = level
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
        okey = (key, orient(np.arange(4).reshape(2, 2)).tobytes())
        if okey not in self._oriented:
            if len(self._oriented) > 4:
                self._oriented.clear()
            z = np.ascontiguousarray(orient(res[0]))
            rgb = np.ascontiguousarray(orient(res[1]))
            nrm = np.ascontiguousarray(orient(res[2]))
            ys, xs = np.nonzero(np.isfinite(z))
            bbox = (ys.min() / R, (ys.max() + 1) / R, xs.min() / R, (xs.max() + 1) / R)
            self._oriented[okey] = (z, rgb, nrm, bbox)
        return self._oriented[okey]

    def draw(self, img, level, light, orient, ground, lava, water, x0, y0, k):
        """Draw the scenery into img ((size, size, 3) uint8, C-contiguous, the visible window in display
        orientation: display cells from (y0, x0) at k pixels per cell), in place; returns img. ground / lava /
        water: the frame's (N, N) arrays in grid orientation; light = dustview.LIGHT (grid axes), applied per
        frame. Nothing is drawn until the level is built."""
        if level is None:
            return img
        got = self.get(level, orient)
        if got is None:
            return img
        z, rgb, nrm, (ya, yb, xa, xb) = got
        size = img.shape[0]
        r0, r1 = max(int((ya - y0) * k) - 1, 0), min(int(np.ceil((yb - y0) * k)) + 1, size)
        c0, c1 = max(int((xa - x0) * k) - 1, 0), min(int(np.ceil((xb - x0) * k)) + 1, size)
        if r0 >= r1 or c0 >= c1:
            return img
        floor = ground + lava
        fl = np.ascontiguousarray(orient(floor), np.float32)
        ws = np.ascontiguousarray(orient(floor + water), np.float32)
        lx, ly, lz = (float(v) for v in light)
        _composite(img, z, rgb, nrm, lx, ly, lz, fl, ws, float(x0), float(y0), float(k), r0, r1, c0, c1, WATER_FADE)
        return img


def main():
    """python scenery.py LEVEL [SAV]: build the raster, write a check picture to the scratch folder, and (with a
    .sav) compare mesh heights with the grid at the meshes' outlines (units check)."""
    sys.stdout.reconfigure(encoding='utf-8')
    level = int(sys.argv[1])
    light = np.array([-0.6, -0.6, 0.55]) / np.linalg.norm([-0.6, -0.6, 0.55])
    import time
    t = time.time()
    z, alb, nrm8, info = build(level)
    rgb = lit_preview(alb, nrm8, light)
    print('built in %.1f s: %d meshes' % (time.time() - t, len(info)))
    for o, m, tx, has_uv in info:
        print('  %-24s %-28s %-20s %s' % (o, m, tx, 'UVs' if has_uv else 'projected'))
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

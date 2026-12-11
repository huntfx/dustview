// d3dlog: read-only Direct3D 9 logging for dusthook (observes, never changes what the game draws).
//
// How: at load, a thread creates its own IDirect3D9 and patches CreateDevice in the (shared) IDirect3D9
// vtable. When the game creates its device, the device's vtable gets patched for SetTexture (65),
// DrawPrimitive / DrawIndexedPrimitive / ...UP (81-84), Present (17), SetPixelShader (107) and
// SetPixelShaderConstantF (109). Every hook calls the original first or last, unchanged.
//
// What it logs (to dusthook.log, about once every 10 s per pass):
//   - the WaterParams converter shader (fxcache 105 / 343): its g_BorderConsts c128-c130 whenever they change
//   - each new pixel shader that belongs to the water (its CTAB names: UVScrollParams, WaterParams, ...)
//   - for a draw with such a shader: the constant registers c36-c42 last set (WaterTime, SedimentColor,
//     UVScrollParams, ?, WaterNormalmapParams, ?, WaterDetailParams) and the textures bound to stages
//     0-15 (format, size, pool, usage)
//   - the terrain shader (fxcache 96, CTAB name af4_TerrainRampUV): constants c55-c70 and c128-c135 plus its
//     textures, same rate (c59 = terrain ramp rows, c131 = ground tiling / ramp distance term)
//   - the lava terrain shader (fxcache 97 / 299 / 364, CTAB g_SamplerLava) the same way, plus: SetRenderTarget is
//     watched, and any draw into the lava's g_FlowUVs texture (s5) is logged as "flowwriter" (its shader code saved
//     once to dustdump_flowwriter_<ptr>.ps)
//   - after each full log, the next 12 draws of that kind log one "burst" line each (frame, c36, c38, c67-c69) so
//     per-frame rates can be read (the 10 s interval aliases anything that cycles faster)
// F3 (in the game window): dump the textures bound to the next draw of each water pass to
//   dustdump_<pass>_s<stage>.bin next to the DLL (header: u32 width, height, format, pitch; then rows),
//   if they can be read (managed / system-memory / dynamic textures by LockRect, render targets by
//   GetRenderTargetData).
// The final composite (kind "post": shaders with samp_ColoremapR, colour grading) logs c0-c31, its sampler states and
// sRGB states; with F3 its textures are dumped and the back buffer at the next Present (dustdump_backbuffer_s0.bin).
// The fog pass (kind "fog": fxcache 73, g_WaterZBufferFog) logs c44-c51 (attenuation, colour, ViewI, ...) and its
// blend states; F3 dumps its textures.
// Shader 117 (the final water pass, kind "water") also logs, at each full log: its camera matrix c50-c52
//   (ViewI), the cloud constants c65-c66, the vertex-shader constants c20-c36 last set (VS_DustConst:
//   g_mWorld, ..., f4_sunDir c33) and the address modes of samplers 3 (water ramp) and 8 (cubemap).
//   The terrain draw logs VS c20-c36 too (g_mWorld = how a heightfield value becomes world z).
//   F3 also dumps cube textures, one file per face: dustdump_<pass>_s<stage>_f<face>.bin.

#include <windows.h>
#include <d3d9.h>
#include <stdio.h>
#include <string.h>

void Log(const char *fmt, ...);          // from dusthook.cpp
extern char g_logDir[MAX_PATH];
volatile LONG g_dumpRequest = 0;

typedef HRESULT (STDMETHODCALLTYPE *CreateDeviceFn)(IDirect3D9 *, UINT, D3DDEVTYPE, HWND, DWORD, D3DPRESENT_PARAMETERS *, IDirect3DDevice9 **);
typedef HRESULT (STDMETHODCALLTYPE *SetRTFn)(IDirect3DDevice9 *, DWORD, IDirect3DSurface9 *);
static SetRTFn g_SetRT;
static IDirect3DSurface9 *g_rt0;          // current render target 0
static IDirect3DSurface9 *g_lavaFlowSurf; // level 0 of the lava shader's g_FlowUVs (s5)
static int g_burst[16];                   // consecutive-draw lines still to log, per kind
typedef HRESULT (STDMETHODCALLTYPE *SetTextureFn)(IDirect3DDevice9 *, DWORD, IDirect3DBaseTexture9 *);
typedef HRESULT (STDMETHODCALLTYPE *DrawPrimitiveFn)(IDirect3DDevice9 *, D3DPRIMITIVETYPE, UINT, UINT);
typedef HRESULT (STDMETHODCALLTYPE *DrawIndexedPrimitiveFn)(IDirect3DDevice9 *, D3DPRIMITIVETYPE, INT, UINT, UINT, UINT, UINT);
typedef HRESULT (STDMETHODCALLTYPE *DrawPrimitiveUPFn)(IDirect3DDevice9 *, D3DPRIMITIVETYPE, UINT, CONST void *, UINT);
typedef HRESULT (STDMETHODCALLTYPE *DrawIndexedPrimitiveUPFn)(IDirect3DDevice9 *, D3DPRIMITIVETYPE, UINT, UINT, UINT, CONST void *, D3DFORMAT, CONST void *, UINT);
typedef HRESULT (STDMETHODCALLTYPE *PresentFn)(IDirect3DDevice9 *, CONST RECT *, CONST RECT *, HWND, CONST RGNDATA *);
typedef HRESULT (STDMETHODCALLTYPE *SetPixelShaderFn)(IDirect3DDevice9 *, IDirect3DPixelShader9 *);
typedef HRESULT (STDMETHODCALLTYPE *SetPSConstFn)(IDirect3DDevice9 *, UINT, CONST float *, UINT);
static SetPSConstFn g_SetVSConst;           // same signature (slot 94)

static CreateDeviceFn g_CreateDevice;
static SetTextureFn g_SetTexture;
static DrawPrimitiveFn g_DrawPrimitive;
static DrawIndexedPrimitiveFn g_DrawIndexedPrimitive;
static DrawPrimitiveUPFn g_DrawPrimitiveUP;
static DrawIndexedPrimitiveUPFn g_DrawIndexedPrimitiveUP;
static PresentFn g_Present;
static SetPixelShaderFn g_SetPixelShader;
static SetPSConstFn g_SetPSConst;

// ---- state shadow -----------------------------------------------------------------
static float g_psConst[256][4];
static float g_vsConst[256][4];
static IDirect3DBaseTexture9 *g_tex[16];
static IDirect3DPixelShader9 *g_curPS;
static DWORD g_frame;

// water pass kinds, recognised by names in the shader's constant table
enum { K_NONE = 0, K_UVSCROLL, K_WATER, K_FOAMPACK, K_PARAMS, K_OTHERWATER, K_CONVERT, K_TERRAIN, K_LAVA, K_FLOWWRITER, K_POST, K_FOG, K_COUNT };
static const char *kKindName[K_COUNT] = { "none", "uvscroll", "water", "foampack", "params", "otherwater", "convert", "terrain", "lava", "flowwriter", "post", "fog" };
struct ShaderKind { IDirect3DPixelShader9 *ps; int kind; };
static ShaderKind g_kinds[512];
static int g_nkinds;
static DWORD g_lastLog[K_COUNT];
static LONG g_dumpPending[K_COUNT];
static LONG g_bbPending;                   // dump the back buffer at the next Present (after a post-pass dump)

static bool Has(const BYTE *b, UINT n, const char *s) {
    size_t m = strlen(s);
    for (UINT i = 0; i + m <= n; i++)
        if (memcmp(b + i, s, m) == 0) return true;
    return false;
}

static int Classify(IDirect3DPixelShader9 *ps) {
    if (!ps) return K_NONE;
    for (int i = 0; i < g_nkinds; i++)
        if (g_kinds[i].ps == ps) return g_kinds[i].kind;
    int kind = K_NONE;
    UINT n = 0;
    if (SUCCEEDED(ps->GetFunction(NULL, &n)) && n > 0 && n < (1 << 20)) {
        BYTE *buf = (BYTE *)malloc(n);
        if (buf && SUCCEEDED(ps->GetFunction(buf, &n))) {
            UINT m = n < 4096 ? n : 4096;
            if (Has(buf, m, "samp_ColoremapR")) kind = K_POST;                  // fxcache 137 / 151 / 184 / 248 / 252 / 255: final composite with colour grading
            else if (Has(buf, m, "g_WaterZBufferFog")) kind = K_FOG;                // fxcache 73: fog over the scene (height x distance)
            else if (Has(buf, m, "g_SamplerLava")) kind = K_LAVA;                   // fxcache 97 / 299 / 364: terrain with lava
            else if (Has(buf, m, "af4_TerrainRampUV")) kind = K_TERRAIN;            // fxcache 96: sand / rock terrain
            else if (Has(buf, m, "samp_MatWeigthTex")) kind = K_CONVERT;          // fxcache 105 / 343: builds WaterParams
            else if (Has(buf, m, "g_SamplerPreviousUV")) kind = K_UVSCROLL;
            else if (Has(buf, m, "g_SamplerWaterFoam")) kind = K_FOAMPACK;
            else if (Has(buf, m, "PS_f4_UVScrollParams") && Has(buf, m, "g_SamplerWaterParams")) kind = K_WATER;
            else if (Has(buf, m, "WaterParams")) kind = K_PARAMS;
            else if (Has(buf, m, "Water")) kind = K_OTHERWATER;
            if (kind != K_NONE) Log("d3d: pixel shader %p = %s (%u bytes)", ps, kKindName[kind], n);
        }
        free(buf);
    }
    if (g_nkinds < 512) { g_kinds[g_nkinds].ps = ps; g_kinds[g_nkinds].kind = kind; g_nkinds++; }
    return kind;
}

static const char *PoolName(D3DPOOL p) {
    switch (p) { case D3DPOOL_DEFAULT: return "default"; case D3DPOOL_MANAGED: return "managed";
                 case D3DPOOL_SYSTEMMEM: return "sysmem"; case D3DPOOL_SCRATCH: return "scratch"; }
    return "?";
}

static void FormatName(D3DFORMAT f, char *out, size_t n) {
    if (f > 0xFFFF) { sprintf_s(out, n, "%c%c%c%c", f & 0xFF, (f >> 8) & 0xFF, (f >> 16) & 0xFF, (f >> 24) & 0xFF); return; }
    switch (f) {
    case D3DFMT_A8R8G8B8: strcpy_s(out, n, "A8R8G8B8"); return;
    case D3DFMT_X8R8G8B8: strcpy_s(out, n, "X8R8G8B8"); return;
    case D3DFMT_A16B16G16R16F: strcpy_s(out, n, "A16B16G16R16F"); return;
    case D3DFMT_G16R16F: strcpy_s(out, n, "G16R16F"); return;
    case D3DFMT_A32B32G32R32F: strcpy_s(out, n, "A32B32G32R32F"); return;
    case D3DFMT_G32R32F: strcpy_s(out, n, "G32R32F"); return;
    case D3DFMT_R32F: strcpy_s(out, n, "R32F"); return;
    case D3DFMT_R16F: strcpy_s(out, n, "R16F"); return;
    case D3DFMT_G16R16: strcpy_s(out, n, "G16R16"); return;
    case D3DFMT_A16B16G16R16: strcpy_s(out, n, "A16B16G16R16"); return;
    case D3DFMT_L8: strcpy_s(out, n, "L8"); return;
    case D3DFMT_A8: strcpy_s(out, n, "A8"); return;
    case D3DFMT_A8L8: strcpy_s(out, n, "A8L8"); return;
    case D3DFMT_A8B8G8R8: strcpy_s(out, n, "A8B8G8R8"); return;
    }
    sprintf_s(out, n, "fmt%u", (unsigned)f);
}

static bool Describe(IDirect3DBaseTexture9 *t, char *out, size_t n, IDirect3DTexture9 **tex2d) {
    *tex2d = NULL;
    if (!t) return false;
    if (t->GetType() != D3DRTYPE_TEXTURE) { sprintf_s(out, n, "%p type %d", t, t->GetType()); return true; }
    IDirect3DTexture9 *tx = (IDirect3DTexture9 *)t;
    D3DSURFACE_DESC d;
    if (FAILED(tx->GetLevelDesc(0, &d))) { sprintf_s(out, n, "%p ?", t); return true; }
    char f[32]; FormatName(d.Format, f, sizeof(f));
    sprintf_s(out, n, "%p %ux%u %s %s%s%s levels %u", t, d.Width, d.Height, f, PoolName(d.Pool),
              (d.Usage & D3DUSAGE_RENDERTARGET) ? " rendertarget" : "", (d.Usage & D3DUSAGE_DYNAMIC) ? " dynamic" : "",
              tx->GetLevelCount());
    *tex2d = tx;
    return true;
}

static void DumpSurface(IDirect3DDevice9 *dev, IDirect3DSurface9 *src, const char *pass, int stage, int face) {
    D3DSURFACE_DESC d;
    if (FAILED(src->GetDesc(&d))) { src->Release(); return; }
    IDirect3DSurface9 *tmp = NULL;
    D3DLOCKED_RECT lr;
    bool locked = false;
    if (d.Pool != D3DPOOL_DEFAULT || (d.Usage & D3DUSAGE_DYNAMIC)) {
        locked = SUCCEEDED(src->LockRect(&lr, NULL, D3DLOCK_READONLY));
    } else if (d.Usage & D3DUSAGE_RENDERTARGET) {
        if (SUCCEEDED(dev->CreateOffscreenPlainSurface(d.Width, d.Height, d.Format, D3DPOOL_SYSTEMMEM, &tmp, NULL)) &&
            SUCCEEDED(dev->GetRenderTargetData(src, tmp)))
            locked = SUCCEEDED(tmp->LockRect(&lr, NULL, D3DLOCK_READONLY));
    }
    if (!locked) {
        Log("d3d: dump %s s%d: not readable (pool %s, usage %08X)", pass, stage, PoolName(d.Pool), d.Usage);
    } else {
        char path[MAX_PATH];
        if (face < 0) sprintf_s(path, "%sdustdump_%s_s%d.bin", g_logDir, pass, stage);
        else sprintf_s(path, "%sdustdump_%s_s%d_f%d.bin", g_logDir, pass, stage, face);
        FILE *f = NULL;
        if (fopen_s(&f, path, "wb") == 0 && f) {
            UINT hdr[4] = { d.Width, d.Height, (UINT)d.Format, (UINT)lr.Pitch };
            fwrite(hdr, 4, 4, f);
            UINT rows = d.Height;
            if (d.Format == D3DFMT_DXT1 || d.Format == D3DFMT_DXT5 || d.Format == D3DFMT_DXT3) rows = (d.Height + 3) / 4;
            for (UINT y = 0; y < rows; y++) fwrite((BYTE *)lr.pBits + y * lr.Pitch, 1, lr.Pitch, f);
            fclose(f);
            Log("d3d: dumped %s s%d to %s", pass, stage, path);
        }
        (tmp ? tmp : src)->UnlockRect();
    }
    if (tmp) tmp->Release();
    src->Release();
}

static void DumpTexture(IDirect3DDevice9 *dev, IDirect3DTexture9 *tx, const char *pass, int stage) {
    IDirect3DSurface9 *src = NULL;
    if (SUCCEEDED(tx->GetSurfaceLevel(0, &src)) && src) DumpSurface(dev, src, pass, stage, -1);
}

static void DumpCube(IDirect3DDevice9 *dev, IDirect3DCubeTexture9 *cx, const char *pass, int stage) {
    D3DSURFACE_DESC d;
    if (FAILED(cx->GetLevelDesc(0, &d))) return;
    char f[32]; FormatName(d.Format, f, sizeof(f));
    Log("d3d:    s%-2d cube %p %ux%u %s %s%s levels %u", stage, cx, d.Width, d.Height, f, PoolName(d.Pool),
        (d.Usage & D3DUSAGE_RENDERTARGET) ? " rendertarget" : "", cx->GetLevelCount());
    for (int face = 0; face < 6; face++) {
        IDirect3DSurface9 *src = NULL;
        if (SUCCEEDED(cx->GetCubeMapSurface((D3DCUBEMAP_FACES)face, 0, &src)) && src) DumpSurface(dev, src, pass, stage, face);
    }
}

static void OnDraw(IDirect3DDevice9 *dev) {
    __try {
        int kind = Classify(g_curPS);
        if (g_lavaFlowSurf && g_rt0 == g_lavaFlowSurf) {   // a draw INTO the lava flow UVs: whatever shader it is
            static IDirect3DPixelShader9 *saved;
            if (g_curPS && g_curPS != saved) {                 // save its code once (disassemble with fxcache)
                saved = g_curPS;
                UINT n = 0;
                if (SUCCEEDED(g_curPS->GetFunction(NULL, &n)) && n > 0 && n < (1 << 20)) {
                    BYTE *buf = (BYTE *)malloc(n);
                    if (buf && SUCCEEDED(g_curPS->GetFunction(buf, &n))) {
                        char path[MAX_PATH]; sprintf_s(path, "%sdustdump_flowwriter_%p.ps", g_logDir, g_curPS);
                        FILE *f = NULL; if (fopen_s(&f, path, "wb") == 0 && f) { fwrite(buf, 1, n, f); fclose(f); }
                        Log("d3d: flow-UV writer shader %p (%u bytes, kind %s) saved to %s", g_curPS, n, kKindName[kind], path);
                    }
                    free(buf);
                }
            }
            kind = K_FLOWWRITER;
        }
        if (kind == K_NONE || kind == K_OTHERWATER) return;
        if (g_burst[kind] > 0 && kind != K_CONVERT) {        // consecutive draws after a full log: rates / phases
            g_burst[kind]--;
            Log("d3d: burst frame %u %s %p c36 %.5f %.5f %.5f %.5f c38 %.5f %.5f %.5f %.5f c67 %.5f %.5f %.5f %.5f c68 %.5f %.5f %.5f %.5f c69 %.5f %.5f %.5f %.5f",
                g_frame, kKindName[kind], g_curPS, g_psConst[36][0], g_psConst[36][1], g_psConst[36][2], g_psConst[36][3],
                g_psConst[38][0], g_psConst[38][1], g_psConst[38][2], g_psConst[38][3],
                g_psConst[67][0], g_psConst[67][1], g_psConst[67][2], g_psConst[67][3], g_psConst[68][0], g_psConst[68][1], g_psConst[68][2], g_psConst[68][3],
                g_psConst[69][0], g_psConst[69][1], g_psConst[69][2], g_psConst[69][3]);
        }
        if (kind == K_CONVERT) {                      // log the border constants whenever they change
            static float last[3][4];
            static bool first = true;
            if (first || memcmp(last, g_psConst[128], sizeof(last)) != 0) {
                memcpy(last, g_psConst[128], sizeof(last));
                first = false;
                Log("d3d: frame %u convert shader %p g_BorderConsts:", g_frame, g_curPS);
                for (int r = 128; r <= 130; r++)
                    Log("d3d:    c%d %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            }
            if (!g_dumpPending[kind]) return;
        }
        DWORD now = GetTickCount();
        bool dump = InterlockedCompareExchange(&g_dumpPending[kind], 0, 1) == 1;
        if (!dump && now - g_lastLog[kind] < 10000) return;
        g_lastLog[kind] = now;
        g_burst[kind] = 12;
        if (kind == K_LAVA && g_tex[5] && g_tex[5]->GetType() == D3DRTYPE_TEXTURE) {
            IDirect3DSurface9 *sf = NULL;
            if (SUCCEEDED(((IDirect3DTexture9 *)g_tex[5])->GetSurfaceLevel(0, &sf)) && sf) {
                if (sf != g_lavaFlowSurf) Log("d3d: lava g_FlowUVs surface %p (watching for draws into it)", sf);
                g_lavaFlowSurf = sf; sf->Release();
            }
        }
        Log("d3d: frame %u draw with %s shader %p", g_frame, kKindName[kind], g_curPS);
        if (kind == K_TERRAIN || kind == K_LAVA) {                      // terrain shader: c55-c70 (c59 = af4_TerrainRampUV, c67 detail) and c128-c135 (c131 tiling)
            for (int r = 55; r <= 70; r++)
                Log("d3d:    c%d %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            for (int r = 128; r <= 135; r++)
                Log("d3d:    c%d %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
        }
        if (kind == K_WATER || kind == K_TERRAIN) {
            for (int r = 20; r <= 36; r++)
                Log("d3d:    vs c%d %12.6f %12.6f %12.6f %12.6f", r, g_vsConst[r][0], g_vsConst[r][1], g_vsConst[r][2], g_vsConst[r][3]);
        }
        if (kind == K_POST) {                         // colour grading pass: all low constants (c12 = f4_SaturationParams), samplers
            for (int r = 0; r <= 31; r++)
                Log("d3d:    c%d %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            for (int st = 0; st < 16; st++) {
                if (!g_tex[st]) continue;
                DWORD au = 0, av = 0, mn = 0, mg = 0, mp = 0, srgb = 0;
                dev->GetSamplerState(st, D3DSAMP_ADDRESSU, &au); dev->GetSamplerState(st, D3DSAMP_ADDRESSV, &av);
                dev->GetSamplerState(st, D3DSAMP_MINFILTER, &mn); dev->GetSamplerState(st, D3DSAMP_MAGFILTER, &mg);
                dev->GetSamplerState(st, D3DSAMP_MIPFILTER, &mp); dev->GetSamplerState(st, D3DSAMP_SRGBTEXTURE, &srgb);
                Log("d3d:    sampler s%d address u %u v %u (1 wrap, 3 clamp), filter min %u mag %u mip %u, srgb %u", st, au, av, mn, mg, mp, srgb);
            }
            DWORD wsrgb = 0; dev->GetRenderState(D3DRS_SRGBWRITEENABLE, &wsrgb);
            Log("d3d:    srgb write %u, render target %p", wsrgb, g_rt0);
            if (dump) g_bbPending = 1;
        }
        if (kind == K_FOG) {                          // fog: c44 f4_AttenuationDH, c45 f4_Color, c47-c49 f44_ViewI, c50 ProjWidthHeight, c51 ViewPos
            for (int r = 44; r <= 51; r++)
                Log("d3d:    c%d %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            DWORD ab = 0, sb = 0, db = 0, op = 0;
            dev->GetRenderState(D3DRS_ALPHABLENDENABLE, &ab); dev->GetRenderState(D3DRS_SRCBLEND, &sb);
            dev->GetRenderState(D3DRS_DESTBLEND, &db); dev->GetRenderState(D3DRS_BLENDOP, &op);
            Log("d3d:    blend enable %u src %u dest %u op %u (5 srcalpha, 6 invsrcalpha), render target %p", ab, sb, db, op, g_rt0);
        }
        if (kind == K_WATER) {
            for (int r = 50; r <= 52; r++)
                Log("d3d:    c%d ViewI %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            for (int r = 65; r <= 66; r++)
                Log("d3d:    c%d clouds %12.6f %12.6f %12.6f %12.6f", r, g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
            int ss[2] = { 3, 8 };
            for (int i = 0; i < 2; i++) {
                DWORD au = 0, av = 0, aw = 0, mn = 0, mg = 0, mp = 0;
                dev->GetSamplerState(ss[i], D3DSAMP_ADDRESSU, &au); dev->GetSamplerState(ss[i], D3DSAMP_ADDRESSV, &av);
                dev->GetSamplerState(ss[i], D3DSAMP_ADDRESSW, &aw); dev->GetSamplerState(ss[i], D3DSAMP_MINFILTER, &mn);
                dev->GetSamplerState(ss[i], D3DSAMP_MAGFILTER, &mg); dev->GetSamplerState(ss[i], D3DSAMP_MIPFILTER, &mp);
                Log("d3d:    sampler s%d address u %u v %u w %u (1 wrap, 3 clamp), filter min %u mag %u mip %u", ss[i], au, av, aw, mn, mg, mp);
            }
        }
        static const char *cname[7] = { "WaterTime", "SedimentColor", "UVScrollParams", "c39", "WaterNormalmapParams", "c41", "WaterDetailParams" };
        for (int r = 36; r <= 42 && kind != K_TERRAIN && kind != K_LAVA; r++)
            Log("d3d:    c%d %-20s %10.5f %10.5f %10.5f %10.5f", r, cname[r - 36], g_psConst[r][0], g_psConst[r][1], g_psConst[r][2], g_psConst[r][3]);
        for (int s = 0; s < 16; s++) {
            char desc[160]; IDirect3DTexture9 *tx;
            if (Describe(g_tex[s], desc, sizeof(desc), &tx)) {
                Log("d3d:    s%-2d %s", s, desc);
                if (dump && tx) DumpTexture(dev, tx, kKindName[kind], s);
                if (dump && !tx && g_tex[s]->GetType() == D3DRTYPE_CUBETEXTURE) DumpCube(dev, (IDirect3DCubeTexture9 *)g_tex[s], kKindName[kind], s);
            }
        }
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        Log("d3d: exception 0x%08X in OnDraw (ignored)", GetExceptionCode());
    }
}

// ---- hooks -------------------------------------------------------------------------
static HRESULT STDMETHODCALLTYPE Hk_SetRT(IDirect3DDevice9 *d, DWORD i, IDirect3DSurface9 *sf) {
    if (i == 0) g_rt0 = sf;
    return g_SetRT(d, i, sf);
}
static HRESULT STDMETHODCALLTYPE Hk_SetTexture(IDirect3DDevice9 *d, DWORD stage, IDirect3DBaseTexture9 *t) {
    if (stage < 16) g_tex[stage] = t;
    return g_SetTexture(d, stage, t);
}
static HRESULT STDMETHODCALLTYPE Hk_SetPixelShader(IDirect3DDevice9 *d, IDirect3DPixelShader9 *ps) {
    g_curPS = ps;
    return g_SetPixelShader(d, ps);
}
static HRESULT STDMETHODCALLTYPE Hk_SetPSConst(IDirect3DDevice9 *d, UINT start, CONST float *v, UINT count) {
    if (v && start < 256) {
        UINT n = count; if (start + n > 256) n = 256 - start;
        memcpy(g_psConst[start], v, n * 16);
    }
    return g_SetPSConst(d, start, v, count);
}
static HRESULT STDMETHODCALLTYPE Hk_SetVSConst(IDirect3DDevice9 *d, UINT start, CONST float *v, UINT count) {
    if (v && start < 256) {
        UINT n = count; if (start + n > 256) n = 256 - start;
        memcpy(g_vsConst[start], v, n * 16);
    }
    return g_SetVSConst(d, start, v, count);
}
static HRESULT STDMETHODCALLTYPE Hk_DrawPrimitive(IDirect3DDevice9 *d, D3DPRIMITIVETYPE t, UINT a, UINT b) {
    OnDraw(d); return g_DrawPrimitive(d, t, a, b);
}
static HRESULT STDMETHODCALLTYPE Hk_DrawIndexedPrimitive(IDirect3DDevice9 *d, D3DPRIMITIVETYPE t, INT a, UINT b, UINT c, UINT e, UINT f) {
    OnDraw(d); return g_DrawIndexedPrimitive(d, t, a, b, c, e, f);
}
static HRESULT STDMETHODCALLTYPE Hk_DrawPrimitiveUP(IDirect3DDevice9 *d, D3DPRIMITIVETYPE t, UINT a, CONST void *p, UINT s) {
    OnDraw(d); return g_DrawPrimitiveUP(d, t, a, p, s);
}
static HRESULT STDMETHODCALLTYPE Hk_DrawIndexedPrimitiveUP(IDirect3DDevice9 *d, D3DPRIMITIVETYPE t, UINT a, UINT b, UINT c, CONST void *i, D3DFORMAT f, CONST void *v, UINT s) {
    OnDraw(d); return g_DrawIndexedPrimitiveUP(d, t, a, b, c, i, f, v, s);
}
static HRESULT STDMETHODCALLTYPE Hk_Present(IDirect3DDevice9 *d, CONST RECT *a, CONST RECT *b, HWND w, CONST RGNDATA *r) {
    g_frame++;
    if (InterlockedExchange(&g_dumpRequest, 0)) {
        for (int k = 0; k < K_COUNT; k++) g_dumpPending[k] = 1;
        Log("d3d: F3 - dumping the textures of the next draw of each water pass");
    }
    if (InterlockedExchange(&g_bbPending, 0)) {     // the finished frame of the post-pass dump (for checking a re-implementation)
        IDirect3DSurface9 *bb = NULL;
        if (SUCCEEDED(d->GetBackBuffer(0, 0, D3DBACKBUFFER_TYPE_MONO, &bb)) && bb) DumpSurface(d, bb, "backbuffer", 0, -1);
    }
    return g_Present(d, a, b, w, r);
}

static void Patch(void **vt, int slot, void *hook, void **orig) {
    DWORD old;
    if (!VirtualProtect(&vt[slot], sizeof(void *), PAGE_EXECUTE_READWRITE, &old)) return;
    if (vt[slot] != hook) { *orig = vt[slot]; vt[slot] = hook; }
    VirtualProtect(&vt[slot], sizeof(void *), old, &old);
}

static HRESULT STDMETHODCALLTYPE Hk_CreateDevice(IDirect3D9 *self, UINT ad, D3DDEVTYPE type, HWND w, DWORD flags,
                                                 D3DPRESENT_PARAMETERS *pp, IDirect3DDevice9 **out) {
    HRESULT hr = g_CreateDevice(self, ad, type, w, flags, pp, out);
    Log("d3d: CreateDevice(type %d, flags %08X) -> %08X, device %p", type, flags, hr, (out && SUCCEEDED(hr)) ? *out : NULL);
    if (SUCCEEDED(hr) && out && *out) {
        void **vt = *(void ***)*out;
        Patch(vt, 17, (void *)Hk_Present, (void **)&g_Present);
        Patch(vt, 65, (void *)Hk_SetTexture, (void **)&g_SetTexture);
        Patch(vt, 37, (void *)Hk_SetRT, (void **)&g_SetRT);
        Patch(vt, 81, (void *)Hk_DrawPrimitive, (void **)&g_DrawPrimitive);
        Patch(vt, 82, (void *)Hk_DrawIndexedPrimitive, (void **)&g_DrawIndexedPrimitive);
        Patch(vt, 83, (void *)Hk_DrawPrimitiveUP, (void **)&g_DrawPrimitiveUP);
        Patch(vt, 84, (void *)Hk_DrawIndexedPrimitiveUP, (void **)&g_DrawIndexedPrimitiveUP);
        Patch(vt, 107, (void *)Hk_SetPixelShader, (void **)&g_SetPixelShader);
        Patch(vt, 109, (void *)Hk_SetPSConst, (void **)&g_SetPSConst);
        Patch(vt, 94, (void *)Hk_SetVSConst, (void **)&g_SetVSConst);
        Log("d3d: device vtable %p patched (Present, SetTexture, Draw*, SetPixelShader, SetPixelShaderConstantF, SetVertexShaderConstantF)", vt);
    }
    return hr;
}

DWORD WINAPI D3DHookThread(LPVOID) {
    HMODULE m = LoadLibraryA("d3d9.dll");
    typedef IDirect3D9 *(WINAPI *Create9Fn)(UINT);
    Create9Fn create = m ? (Create9Fn)GetProcAddress(m, "Direct3DCreate9") : NULL;
    IDirect3D9 *d3d = create ? create(D3D_SDK_VERSION) : NULL;
    if (!d3d) { Log("d3d: could not create IDirect3D9, no graphics logging"); return 0; }
    void **vt = *(void ***)d3d;
    Patch(vt, 16, (void *)Hk_CreateDevice, (void **)&g_CreateDevice);
    Log("d3d: IDirect3D9 vtable %p: CreateDevice hooked (waiting for the game to create its device)", vt);
    d3d->Release();
    return 0;
}

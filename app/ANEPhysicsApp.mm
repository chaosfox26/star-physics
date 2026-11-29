#import <Cocoa/Cocoa.h>
#import <Metal/Metal.h>
#import <QuartzCore/QuartzCore.h>
#import <simd/simd.h>
#import "../engine/ane_direct.h"
#import "../engine/physics_mil_compiler.h"
#import <vector>
#import <atomic>
#import <math.h>
#import <algorithm>
#import <mach/mach_time.h>

enum SimMode {
    MODE_OBB_TORQUE  = 0,
    MODE_TRIMESH_CAP = 1,
    MODE_TILED_4096  = 2,
    MODE_GAMEPLAY_3D = 3,
    MODE_CITY_1024   = 4,
    MODE_VFX_262K    = 5,
    MODE_RAGDOLLS_3D = 6,
    MODE_NBODY_512   = 7,
    MODE_FLUID_NS    = 8,
    MODE_SOFTBODY_3D = 9,
    MODE_CLOTH_3D    = 10,
    MODE_WAVE_OPTICS = 11,
    MODE_BLAST_2D    = 12,
    MODE_VEHICLES_3D = 13,
    MODE_JOINTS_3D   = 14,
    MODE_NEURAL_SDF  = 15,
    MODE_XPBD_DESTR  = 16,
};

static inline float clampf(float v, float lo, float hi) { return v < lo ? lo : (v > hi ? hi : v); }

static constexpr int OBB_N      = 128;
static constexpr int CAP_N      = 128;
static constexpr int TILE_K     = 16;
static constexpr int TILE_B     = 256;
static constexpr int TILED_N    = TILE_K * TILE_B;
static constexpr int CITY_N     = 1024;
static constexpr int GAME_N     = 256;
static constexpr int PART_BATCH = 4;
static constexpr int PART_S     = 512;
static constexpr int PART_N     = PART_BATCH * PART_S * PART_S;
static constexpr int HAIR_S     = 512;
static constexpr int HAIR_L     = 32;
static constexpr int RAG_CNT    = 32;
static constexpr int RAG_N      = RAG_CNT * 8;
static constexpr int NBODY_N    = 512;
static constexpr int WS         = 256;
static constexpr int CN         = 64;
static constexpr int SHRAP_N    = 256;
static constexpr int VEH_N      = 32;
static constexpr int JNT_N      = 64;
static constexpr int NSDF_N     = 512;
static constexpr int XPBD_N     = 64;

struct ZeroCopyPair {
    id<MTLBuffer> bufA;
    id<MTLBuffer> bufB;
    id<MTLBuffer> current(ANEKernel *k) const {
        int idx = 0;
        ane_get_zero_copy_buffers(k, NULL, NULL, NULL, &idx);
        return (idx == 0) ? bufA : bufB;
    }
};

static ZeroCopyPair wrapZeroCopy(id<MTLDevice> dev, ANEKernel *k) {
    void *pA = NULL, *pB = NULL; size_t bytes = 0;
    ane_get_zero_copy_buffers(k, &pA, &pB, &bytes, NULL);
    ZeroCopyPair z;
    z.bufA = [dev newBufferWithBytesNoCopy:pA length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    z.bufB = [dev newBufferWithBytesNoCopy:pB length:bytes options:MTLResourceStorageModeShared deallocator:nil];
    return z;
}

struct Vertex3D { simd_float3 pos; simd_float3 norm; };

struct BodyMeta3D {
    float shapeType;
    float glow;
    float spinAngle;
    float seed;
    simd_float4 color;
};

struct Scene3DUniforms {
    simd_float4x4 viewProj;
    simd_float3 camPos;
    float floorY;
    float halfArena;
    float timeSec;
    int32_t numBodies;
    int32_t gridSize;
};

struct GridUniforms { int32_t gridMode, gridSize; float shakeX, shakeY, timeSec, p0, p1, p2; };
struct RockUniforms { float aspect, shakeX, shakeY, timeSec; };
struct ClothUniforms { int32_t gridN; float aspect, timeSec, pad; };

static void buildCubeMesh(std::vector<Vertex3D> &out) {
    struct Face { simd_float3 n, u, v; };
    const Face faces[6] = {
        {{ 0, 0, 1}, { 1, 0, 0}, { 0, 1, 0}}, {{ 0, 0,-1}, {-1, 0, 0}, { 0, 1, 0}},
        {{ 1, 0, 0}, { 0, 0,-1}, { 0, 1, 0}}, {{-1, 0, 0}, { 0, 0, 1}, { 0, 1, 0}},
        {{ 0, 1, 0}, { 1, 0, 0}, { 0, 0,-1}}, {{ 0,-1, 0}, { 1, 0, 0}, { 0, 0, 1}},
    };
    for (auto &f : faces) {
        simd_float3 p0 = (f.n - f.u - f.v) * 0.94f, p1 = (f.n + f.u - f.v) * 0.94f;
        simd_float3 p2 = (f.n + f.u + f.v) * 0.94f, p3 = (f.n - f.u + f.v) * 0.94f;
        out.push_back({p0, f.n}); out.push_back({p1, f.n}); out.push_back({p2, f.n});
        out.push_back({p0, f.n}); out.push_back({p2, f.n}); out.push_back({p3, f.n});
    }
}

static void buildBoulderMesh(std::vector<Vertex3D> &out) {
    struct Tri { simd_float3 a, b, c; };
    simd_float3 v[6] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
    std::vector<Tri> tris = {
        {v[0],v[2],v[4]},{v[4],v[2],v[1]},{v[1],v[2],v[5]},{v[5],v[2],v[0]},
        {v[4],v[3],v[0]},{v[1],v[3],v[4]},{v[5],v[3],v[1]},{v[0],v[3],v[5]},
    };
    for (int sub = 0; sub < 2; sub++) {
        std::vector<Tri> next;
        for (auto &t : tris) {
            simd_float3 ab = simd_normalize((t.a + t.b) * 0.5f);
            simd_float3 bc = simd_normalize((t.b + t.c) * 0.5f);
            simd_float3 ca = simd_normalize((t.c + t.a) * 0.5f);
            next.push_back({t.a, ab, ca}); next.push_back({t.b, bc, ab});
            next.push_back({t.c, ca, bc}); next.push_back({ab, bc, ca});
        }
        tris = std::move(next);
    }
    auto rockDisp = [](simd_float3 p) -> simd_float3 {
        return p * (0.90f + 0.11f * sinf(p.x * 5.2f + p.y * 3.7f) + 0.08f * cosf(p.z * 6.1f - p.x * 4.3f));
    };
    for (auto &t : tris) {
        simd_float3 a = rockDisp(t.a), b = rockDisp(t.b), c = rockDisp(t.c);
        simd_float3 n = simd_normalize(simd_cross(b - a, c - a));
        out.push_back({a, n}); out.push_back({b, n}); out.push_back({c, n});
    }
}

static simd_float4x4 makePerspective(float fovRad, float aspect, float zn, float zf) {
    float ys = 1.0f / tanf(fovRad * 0.5f), xs = ys / aspect, zs = zf / (zn - zf);
    return (simd_float4x4){{ {xs,0,0,0}, {0,ys,0,0}, {0,0,zs,-1}, {0,0,zn*zs,0} }};
}

static simd_float4x4 makeLookAt(simd_float3 eye, simd_float3 center, simd_float3 up) {
    simd_float3 z = simd_normalize(eye - center);
    simd_float3 x = simd_normalize(simd_cross(up, z));
    simd_float3 y = simd_cross(z, x);
    return (simd_float4x4){{
        {x.x, y.x, z.x, 0}, {x.y, y.y, z.y, 0}, {x.z, y.z, z.z, 0},
        {-simd_dot(x, eye), -simd_dot(y, eye), -simd_dot(z, eye), 1}
    }};
}

static NSString *const kFullSuiteShadersMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Vertex3D { float3 pos; float3 norm; };
struct BodyMeta3D { float shapeType; float glow; float spinAngle; float seed; float4 color; };
struct Scene3DUniforms {
    float4x4 viewProj; float3 camPos; float floorY; float halfArena; float timeSec; int numBodies; int gridSize;
};

static inline float sampleANE(const device half *buf, int ch, float2 uv, int S) {
    float2 fc = clamp(uv * float(S) - 0.5, float2(0.0), float2(float(S - 1) - 0.001));
    int2 p0 = int2(floor(fc)), p1 = min(p0 + int2(1), int2(S - 1));
    float2 f = fract(fc);
    int base = ch * S * S;
    return mix(mix(float(buf[base + p0.y*S + p0.x]), float(buf[base + p0.y*S + p1.x]), f.x),
               mix(float(buf[base + p1.y*S + p0.x]), float(buf[base + p1.y*S + p1.x]), f.x), f.y);
}

static inline float3x3 rotAxis(float3 axis, float a) {
    float c = cos(a), s = sin(a), t = 1.0 - c, x = axis.x, y = axis.y, z = axis.z;
    return float3x3(float3(t*x*x+c, t*x*y+s*z, t*x*z-s*y),
                    float3(t*x*y-s*z, t*y*y+c, t*y*z+s*x),
                    float3(t*x*z+s*y, t*y*z-s*x, t*z*z+c));
}

struct FloorVSOut { float4 pos [[position]]; float3 worldPos; float2 uv; };

vertex FloorVSOut floor3DVS(uint vid [[vertex_id]], constant Scene3DUniforms &u [[buffer(0)]]) {
    const float2 c[6] = { {-1,-1},{1,-1},{1,1},{-1,-1},{1,1},{-1,1} };
    float2 q = c[vid] * (u.halfArena + 0.25);
    float3 wp = float3(q.x, u.floorY, q.y);
    FloorVSOut o; o.pos = u.viewProj * float4(wp, 1.0); o.worldPos = wp; o.uv = (c[vid] + 1.0) * 0.5; return o;
}

fragment float4 floor3DFS(FloorVSOut in [[stage_in]],
                          const device half *aneRB3D [[buffer(0)]],
                          const device half *aneBlast [[buffer(1)]],
                          constant Scene3DUniforms &u [[buffer(2)]]) {
    float2 g = floor(in.worldPos.xz * 1.0);
    float checker = fmod(abs(g.x + g.y), 2.0);
    float2 sub = abs(fract(in.worldPos.xz) - 0.5);
    float line = smoothstep(0.47, 0.50, max(sub.x, sub.y));
    float roadX = smoothstep(0.62, 0.52, abs(in.worldPos.x));
    float roadZ = smoothstep(0.62, 0.52, abs(in.worldPos.z));
    float road = max(roadX, roadZ);
    float3 col = mix(float3(0.08, 0.095, 0.13), float3(0.11, 0.13, 0.175), checker);
    col = mix(col, float3(0.055, 0.060, 0.075), road * 0.72);
    col = mix(col, float3(0.20, 0.28, 0.40), line * 0.42);

    float edge = max(abs(in.worldPos.x), abs(in.worldPos.z));
    if (edge > u.halfArena - 0.10) col = mix(col, float3(0.25, 0.88, 0.95), smoothstep(u.halfArena - 0.10, u.halfArena, edge));

    int N = u.numBodies;
    int step = max(1, N / 128);
    float shadow = 1.0;
    for (int i = 0; i < N; i += step) {
        float br = float(aneRB3D[6 * N + i]);
        if (br < 0.01) continue;
        float bx = float(aneRB3D[0 * N + i]), by = float(aneRB3D[1 * N + i]), bz = float(aneRB3D[2 * N + i]);
        float h = max(0.0, by - u.floorY);
        float2 d = in.worldPos.xz - float2(bx, bz);
        float rEff = br * (1.35 + h * 0.18);
        float d2 = dot(d, d);
        if (d2 < rEff * rEff) {
            shadow *= (1.0 - exp(-d2 / max(0.03, rEff * rEff * 0.45)) * (0.48 / (1.0 + h * 0.35)));
        }
    }
    col *= shadow;

    if (u.gridSize > 0) {
        int S = u.gridSize;
        float press = sampleANE(aneBlast, 0, in.uv, S);
        float heat  = sampleANE(aneBlast, 3, in.uv, S);
        float smoke = sampleANE(aneBlast, 4, in.uv, S);
        float flash = sampleANE(aneBlast, 5, in.uv, S);
        float shock = clamp(abs(press) * 0.42, 0.0, 1.3);
        col += float3(0.18, 0.78, 1.0) * pow(min(shock, 1.0), 1.25) * 1.05;
        if (smoke > 0.02) col = mix(col, float3(0.22, 0.23, 0.27), clamp(smoke * 0.65, 0.0, 0.80));
        float fire = heat + flash * 0.90;
        if (fire > 0.03) {
            col += float3(1.0, 0.18, 0.02) * clamp(fire * 1.1, 0.0, 1.0)
                 + float3(1.0, 0.68, 0.10) * clamp((fire - 0.5) * 1.0, 0.0, 1.0)
                 + float3(1.0, 0.98, 0.85) * clamp((fire - 1.3) * 0.9, 0.0, 1.0);
        }
    }
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return float4(clamp(col, 0.0, 1.0), 1.0);
}

struct Body3DVSOut {
    float4 pos [[position]]; float3 worldPos; float3 worldNorm; float4 color;
    float glow; float shapeType; float speed; float invMass;
};

vertex Body3DVSOut body3DVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                            const device Vertex3D *verts [[buffer(0)]],
                            const device half *aneRB3D [[buffer(1)]],
                            const device BodyMeta3D *meta [[buffer(2)]],
                            constant Scene3DUniforms &u [[buffer(3)]],
                            constant int &targetShape [[buffer(4)]]) {
    int N = u.numBodies;
    BodyMeta3D m = meta[iid];
    float rad = float(aneRB3D[6 * N + iid]);
    int isRock = (m.shapeType == 1.0 || m.shapeType == 3.0) ? 1 : 0;
    if (isRock != targetShape || rad < 0.01) {
        Body3DVSOut empty; empty.pos = float4(0, 0, -2.0, 1.0); return empty;
    }
    float3 center = float3(float(aneRB3D[0 * N + iid]), float(aneRB3D[1 * N + iid]), float(aneRB3D[2 * N + iid]));
    float3 vel    = float3(float(aneRB3D[3 * N + iid]), float(aneRB3D[4 * N + iid]), float(aneRB3D[5 * N + iid]));
    float invm    = float(aneRB3D[7 * N + iid]);

    float3x3 R = float3x3(1.0);
    if (invm > 0.001) {
        float3 ax = normalize(float3(0.4 + m.seed, 0.7 - m.seed * 0.5, 0.5 + sin(m.seed * 9.0) * 0.4));
        float spin = m.spinAngle + (center.x - center.z) * 0.75 + length(vel) * 0.15;
        R = rotAxis(ax, spin);
    }
    float3 scaleVec = (m.shapeType < 0.5) ? float3(rad * 1.10, rad * 0.98, rad * 1.08) : float3(rad);
    Vertex3D v = verts[vid];
    float3 wp = center + R * (v.pos * scaleVec);
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = normalize(R * v.norm);
    o.color = m.color; o.glow = m.glow; o.shapeType = m.shapeType;
    o.speed = clamp(length(vel) / 8.0, 0.0, 1.0); o.invMass = invm;
    return o;
}

fragment float4 body3DFS(Body3DVSOut in [[stage_in]], constant Scene3DUniforms &u [[buffer(3)]]) {
    float3 N = normalize(in.worldNorm), V = normalize(u.camPos - in.worldPos);
    float3 L1 = normalize(float3(-0.55, 0.85, 0.45)), L2 = normalize(float3(0.70, 0.30, -0.65));
    float diff1 = max(0.0, dot(N, L1)), diff2 = max(0.0, dot(N, L2));
    float spec = pow(max(0.0, dot(reflect(-L1, N), V)), in.shapeType > 2.5 ? 36.0 : 18.0);
    float rim  = pow(1.0 - max(0.0, dot(N, V)), 3.0);
    float3 base = in.color.rgb;
    if (in.shapeType < 2.5) base *= (0.90 + 0.15 * sin(in.worldPos.x * 11.0 + in.worldPos.y * 9.0) * cos(in.worldPos.z * 11.0));
    float3 lit = base * (0.24 + 0.82 * diff1) + base * float3(0.45, 0.65, 1.0) * diff2 * 0.32
               + float3(0.95, 0.96, 1.0) * spec * (in.shapeType > 2.5 ? 0.95 : 0.26)
               + float3(0.35, 0.75, 1.0) * rim * 0.22;
    float hot = clamp(in.glow + (in.shapeType > 2.5 ? 0.88 : in.speed * 0.24), 0.0, 1.5);
    lit += float3(1.0, 0.42, 0.06) * hot * 0.85 + float3(1.0, 0.92, 0.60) * max(0.0, hot - 0.65) * 0.95;
    if (in.invMass < 0.001) lit += float3(0.12, 0.70, 0.92) * rim * 0.60;
    lit = (lit * (2.51 * lit + 0.03)) / (lit * (2.43 * lit + 0.59) + 0.14);
    return float4(clamp(lit, 0.0, 1.0), 1.0);
}

vertex Body3DVSOut obb3DVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                           const device Vertex3D *verts [[buffer(0)]],
                           const device half *aneOBB [[buffer(1)]],
                           const device BodyMeta3D *meta [[buffer(2)]],
                           constant Scene3DUniforms &u [[buffer(3)]]) {
    int N = u.numBodies;
    float hx = float(aneOBB[13*N + iid]), hy = float(aneOBB[14*N + iid]), hz = float(aneOBB[15*N + iid]);
    if (hx < 0.005 || hy < 0.005) {
        Body3DVSOut empty; empty.pos = float4(0, 0, -2.0, 1.0); return empty;
    }
    float3 center = float3(float(aneOBB[0*N+iid]), float(aneOBB[1*N+iid]), float(aneOBB[2*N+iid]));
    float3 vel    = float3(float(aneOBB[3*N+iid]), float(aneOBB[4*N+iid]), float(aneOBB[5*N+iid]));
    float qx = float(aneOBB[6*N+iid]), qy = float(aneOBB[7*N+iid]), qz = float(aneOBB[8*N+iid]), qw = float(aneOBB[9*N+iid]);
    float invm    = float(aneOBB[16*N+iid]);

    float3 uAx = float3(1.0 - 2.0*(qy*qy + qz*qz), 2.0*(qx*qy + qw*qz), 2.0*(qx*qz - qw*qy));
    float3 vAx = float3(2.0*(qx*qy - qw*qz), 1.0 - 2.0*(qx*qx + qz*qz), 2.0*(qy*qz + qw*qx));
    float3 wAx = float3(2.0*(qx*qz + qw*qy), 2.0*(qy*qz - qw*qx), 1.0 - 2.0*(qx*qx + qy*qy));
    float3x3 R = float3x3(uAx, vAx, wAx);

    Vertex3D v = verts[vid];
    float3 wp = center + R * (v.pos * float3(hx, hy, hz) * 1.055);
    BodyMeta3D m = meta[iid];
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = normalize(R * v.norm);
    o.color = m.color; o.glow = m.glow; o.shapeType = m.shapeType;
    o.speed = clamp(length(vel) / 8.0, 0.0, 1.0); o.invMass = invm;
    return o;
}

vertex Body3DVSOut trimesh3DVS(uint vid [[vertex_id]],
                               const device Vertex3D *verts [[buffer(0)]],
                               constant Scene3DUniforms &u [[buffer(1)]]) {
    Vertex3D v = verts[vid];
    Body3DVSOut o;
    o.pos = u.viewProj * float4(v.pos, 1.0);
    o.worldPos = v.pos; o.worldNorm = v.norm;
    bool isRamp = (abs(v.norm.y) > 0.3 && abs(v.norm.y) < 0.95);
    o.color = isRamp ? float4(0.22, 0.68, 0.85, 1.0) : (v.norm.y > 0.9 ? float4(0.30, 0.44, 0.62, 1.0) : float4(0.54, 0.36, 0.30, 1.0));
    o.glow = 0.0; o.shapeType = 2.0; o.speed = 0.0; o.invMass = 0.0;
    return o;
}

vertex Body3DVSOut capsule3DVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                               const device Vertex3D *verts [[buffer(0)]],
                               const device half *aneCap [[buffer(1)]],
                               constant Scene3DUniforms &u [[buffer(2)]]) {
    int N = u.numBodies;
    float rad = float(aneCap[6*N + iid]);
    if (rad < 0.01) { Body3DVSOut e; e.pos = float4(0,0,-2.0,1.0); return e; }
    float3 ctr = float3(float(aneCap[0*N+iid]), float(aneCap[1*N+iid]), float(aneCap[2*N+iid]));
    float hh   = float(aneCap[7*N+iid]);
    float gnd  = float(aneCap[9*N+iid]);
    Vertex3D v = verts[vid];
    float3 wp = ctr + v.pos * float3(rad, rad + hh, rad);
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = normalize(v.norm * float3(1.0 / max(rad, 0.1), 1.0 / max(rad + hh, 0.1), 1.0 / max(rad, 0.1)));
    o.color = (iid == 0) ? (gnd > 0.45 ? float4(0.18, 0.96, 0.72, 1.0) : float4(1.0, 0.82, 0.25, 1.0))
                         : float4(0.88, 0.42, 0.24, 1.0);
    o.glow = (iid == 0) ? 0.55 : 0.10; o.shapeType = 1.0; o.speed = 0.0; o.invMass = 1.0;
    return o;
}

vertex Body3DVSOut tiled4096VS(uint vid [[vertex_id]], uint iid [[instance_id]],
                               const device Vertex3D *verts [[buffer(0)]],
                               const device half *aneTiled [[buffer(1)]],
                               constant Scene3DUniforms &u [[buffer(2)]]) {
    uint tile = iid / 256;
    uint loc  = iid % 256;
    uint base = tile * 8 * 256;
    float rad = float(aneTiled[base + 6*256 + loc]);
    if (rad < 0.01) { Body3DVSOut e; e.pos = float4(0,0,-2.0,1.0); return e; }
    float3 ctr = float3(float(aneTiled[base + 0*256 + loc]), float(aneTiled[base + 1*256 + loc]), float(aneTiled[base + 2*256 + loc]));
    float3 vel = float3(float(aneTiled[base + 3*256 + loc]), float(aneTiled[base + 4*256 + loc]), float(aneTiled[base + 5*256 + loc]));
    Vertex3D v = verts[vid];
    float3 wp = ctr + v.pos * float3(rad * 1.15);
    float hue = fract(float(tile) * 0.27 + float(loc & 7) * 0.04);
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = v.norm;
    o.color = float4(mix(float3(0.22, 0.68, 0.95), float3(0.95, 0.44, 0.22), hue), 1.0);
    o.glow = 0.0; o.shapeType = 0.0; o.speed = clamp(length(vel) / 8.0, 0.0, 1.0); o.invMass = 1.0;
    return o;
}

struct LineVSOut { float4 pos [[position]]; float3 color; };

vertex LineVSOut ragdollBoneVS(uint vid [[vertex_id]],
                               const device half *aneRag [[buffer(0)]],
                               constant Scene3DUniforms &u [[buffer(1)]]) {
    const int bonePairs[14] = { 0,1, 1,7, 7,2, 1,3, 1,4, 2,5, 2,6 };
    int N = u.numBodies;
    int boneIdx = int(vid / 2);
    int endPt = int(vid & 1);
    int rag = boneIdx / 7;
    int b = boneIdx % 7;
    int j = rag * 8 + bonePairs[b * 2 + endPt];
    float3 wp = float3(float(aneRag[0*N + j]), float(aneRag[1*N + j]), float(aneRag[2*N + j]));
    LineVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    float hue = fract(float(rag) * 0.173);
    o.color = mix(float3(0.25, 0.92, 1.0), float3(1.0, 0.65, 0.22), hue);
    return o;
}

struct LaserSeg3D { float4 p0; float4 p1; float4 color; };
vertex LineVSOut laserBeamVS(uint vid [[vertex_id]],
                             const device LaserSeg3D *segs [[buffer(0)]],
                             constant Scene3DUniforms &u [[buffer(1)]]) {
    LaserSeg3D s = segs[vid / 2];
    float3 wp = ((vid & 1) == 0) ? s.p0.xyz : s.p1.xyz;
    LineVSOut o; o.pos = u.viewProj * float4(wp, 1.0); o.color = s.color.rgb; return o;
}

vertex LineVSOut xpbdGirderVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                              const device half *aneXPBD [[buffer(0)]],
                              constant Scene3DUniforms &u [[buffer(1)]]) {
    const int N = u.numBodies;
    int a = int(iid / 48);
    int b = int(iid % 48);
    LineVSOut o;
    if (b <= a) { o.pos = float4(0, 0, -2.0, 1.0); o.color = float3(0); return o; }
    float restL = float(aneXPBD[(10 + a) * N + b]);
    if (restL <= 0.05) { o.pos = float4(0, 0, -2.0, 1.0); o.color = float3(0); return o; }
    float3 pa = float3(float(aneXPBD[0 * N + a]), float(aneXPBD[1 * N + a]), float(aneXPBD[2 * N + a]));
    float3 pb = float3(float(aneXPBD[0 * N + b]), float(aneXPBD[1 * N + b]), float(aneXPBD[2 * N + b]));
    float strain = abs(length(pa - pb) - restL);
    float stress = clamp(strain / 0.20, 0.0, 1.0);
    float3 wp = ((vid & 1) == 0) ? pa : pb;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.color = mix(float3(0.28, 0.88, 1.0), float3(1.0, 0.22, 0.10), stress);
    return o;
}

vertex LineVSOut jointLinkVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                             const device half *aneJnt [[buffer(0)]],
                             constant Scene3DUniforms &u [[buffer(1)]]) {
    const int N = u.numBodies;
    int a = 0, b = 1;
    float3 col = float3(1.0, 0.85, 0.30);
    if (iid < 11) {
        a = int(iid); b = a + 1;
    } else if (iid < 18) {
        a = 16 + int(iid - 11); b = a + 1;
        col = float3(0.35, 0.90, 1.0);
    } else {
        a = 24 + int(iid - 18); b = a + 1;
        col = float3(0.35, 0.90, 1.0);
    }
    int idx = ((vid & 1) == 0) ? a : b;
    float3 wp = float3(float(aneJnt[0 * N + idx]), float(aneJnt[1 * N + idx]), float(aneJnt[2 * N + idx]));
    LineVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.color = col;
    return o;
}

fragment float4 lineFS(LineVSOut in [[stage_in]]) { return float4(in.color, 1.0); }

struct PartVSOut { float4 pos [[position]]; float ptSize [[point_size]]; float3 color; float alpha; };

vertex Body3DVSOut vehicle3DVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                               const device Vertex3D *verts [[buffer(0)]],
                               const device half *aneVeh [[buffer(1)]],
                               constant Scene3DUniforms &u [[buffer(2)]]) {
    int N = u.numBodies;
    float3 ctr = float3(float(aneVeh[0*N+iid]), float(aneVeh[1*N+iid]), float(aneVeh[2*N+iid]));
    float3 vel = float3(float(aneVeh[3*N+iid]), float(aneVeh[4*N+iid]), float(aneVeh[5*N+iid]));
    float4 q   = float4(float(aneVeh[6*N+iid]), float(aneVeh[7*N+iid]), float(aneVeh[8*N+iid]), float(aneVeh[9*N+iid]));
    float qL = max(length(q), 0.001); q /= qL;
    float xx=q.x*q.x, yy=q.y*q.y, zz=q.z*q.z, xy=q.x*q.y, xz=q.x*q.z, yz=q.y*q.z, wx=q.w*q.x, wy=q.w*q.y, wz=q.w*q.z;
    float3x3 R = float3x3(float3(1-2*(yy+zz), 2*(xy+wz), 2*(xz-wy)),
                          float3(2*(xy-wz), 1-2*(xx+zz), 2*(yz+wx)),
                          float3(2*(xz+wy), 2*(yz-wx), 1-2*(xx+yy)));
    Vertex3D v = verts[vid];
    float3 sc = v.pos * float3(0.75, 0.34, 1.35);
    float3 wp = ctr + R * sc;
    float susp = float(aneVeh[16*N+iid]) + float(aneVeh[17*N+iid]);
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = normalize(R * v.norm);
    float hue = fract(float(iid) * 0.23);
    o.color = (iid == 0) ? float4(0.15, 0.94, 1.0, 1.0) : float4(mix(float3(0.92, 0.28, 0.24), float3(0.96, 0.72, 0.18), hue), 1.0);
    o.glow = (iid == 0) ? (0.35 + clamp(susp, 0.0, 0.8)) : clamp(susp * 0.6, 0.0, 0.5);
    o.shapeType = 0.0; o.speed = clamp(length(vel) / 14.0, 0.0, 1.0); o.invMass = 1.0;
    return o;
}

vertex Body3DVSOut nsdfBodyVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                              const device Vertex3D *verts [[buffer(0)]],
                              const device half *aneBodies [[buffer(1)]],
                              constant Scene3DUniforms &u [[buffer(2)]]) {
    int N = u.numBodies;
    float rad = float(aneBodies[6*N + iid]);
    if (rad < 0.01) { Body3DVSOut e; e.pos = float4(0,0,-2.0,1.0); return e; }
    float3 ctr = float3(float(aneBodies[0*N+iid]), float(aneBodies[1*N+iid]), float(aneBodies[2*N+iid]));
    float3 vel = float3(float(aneBodies[3*N+iid]), float(aneBodies[4*N+iid]), float(aneBodies[5*N+iid]));
    Vertex3D v = verts[vid];
    float3 wp = ctr + v.pos * float3(rad);
    float hue = fract(float(iid) * 0.11);
    Body3DVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.worldPos = wp; o.worldNorm = v.norm;
    o.color = float4(mix(float3(0.95, 0.48, 0.18), float3(0.28, 0.85, 0.98), hue), 1.0);
    o.glow = clamp(length(vel) * 0.08, 0.0, 0.6); o.shapeType = 1.0; o.speed = clamp(length(vel)/8.0, 0.0, 1.0); o.invMass = 1.0;
    return o;
}

vertex PartVSOut particle262kVS(uint vid [[vertex_id]],
                                const device half *anePart [[buffer(0)]],
                                constant Scene3DUniforms &u [[buffer(1)]]) {
    const uint plane = 262144;
    uint batch = vid / plane;
    uint loc   = vid % plane;
    uint base  = batch * 6 * plane;
    float3 wp  = float3(float(anePart[base + 0*plane + loc]), float(anePart[base + 1*plane + loc]), float(anePart[base + 2*plane + loc]));
    float3 vel = float3(float(anePart[base + 3*plane + loc]), float(anePart[base + 4*plane + loc]), float(anePart[base + 5*plane + loc]));
    float spd = clamp(length(vel) / 6.5, 0.0, 1.0);
    float h = clamp((wp.y + 2.4) / 5.2, 0.0, 1.0);
    PartVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.ptSize = mix(1.3, 3.0, spd);
    float3 hot  = mix(float3(1.0, 0.30, 0.05), float3(1.0, 0.88, 0.38), spd);
    float3 cool = mix(float3(0.14, 0.72, 1.0), float3(0.78, 0.35, 1.0), h);
    o.color = mix(cool, hot, clamp(1.15 - length(wp.xz) * 0.38, 0.0, 1.0));
    o.alpha = mix(0.28, 0.82, spd);
    return o;
}

fragment float4 particle262kFS(PartVSOut in [[stage_in]], float2 ptCoord [[point_coord]]) {
    float d = length(ptCoord - float2(0.5)) * 2.0;
    if (d > 1.0) discard_fragment();
    float glow = exp(-d * d * 3.0);
    return float4(in.color * glow * 1.35, in.alpha * glow);
}

vertex LineVSOut hair512VS(uint vid [[vertex_id]],
                           const device half *aneHair [[buffer(0)]],
                           constant Scene3DUniforms &u [[buffer(1)]]) {
    const int S = 512, L = 32, stride = S * L;
    int segPair = int(vid / 2), endPt = int(vid & 1);
    int strand = segPair / (L - 1);
    int row = (segPair % (L - 1)) + endPt;
    float fs = float(strand), theta = fs * 2.3999632;
    float rCrown = 0.16 + 1.05 * sqrt((fs + 0.5) / float(S));
    float3 root = float3(cos(theta) * rCrown, 1.85 - rCrown * 0.25 + sin(u.timeSec * 1.6) * 0.14, sin(theta) * rCrown);
    int idx = row * S + strand;
    float3 disp = float3(float(aneHair[0*stride + idx]), float(aneHair[1*stride + idx]), float(aneHair[2*stride + idx]));
    float t = float(row) / float(L - 1);
    float3 wp = root + float3(cos(theta) * t * 0.75, -t * 2.45, sin(theta) * t * 0.75) + disp * 0.55;
    LineVSOut o; o.pos = u.viewProj * float4(wp, 1.0);
    o.color = mix(float3(0.98, 0.66, 0.20), float3(0.30, 0.95, 0.98), t) * (0.78 + 0.30 * sin(t * 9.0 + theta));
    return o;
}

vertex PartVSOut nbody512VS(uint vid [[vertex_id]],
                            const device half *aneNB [[buffer(0)]],
                            constant Scene3DUniforms &u [[buffer(1)]]) {
    const int N = 512;
    float3 wp  = float3(float(aneNB[0*N + vid]), float(aneNB[1*N + vid]), float(aneNB[2*N + vid]));
    float3 vel = float3(float(aneNB[3*N + vid]), float(aneNB[4*N + vid]), float(aneNB[5*N + vid]));
    float mass = float(aneNB[6*N + vid]);
    PartVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    bool isBH = (mass > 1.5);
    o.ptSize = isBH ? 26.0 : mix(5.5, 11.0, clamp(length(vel) / 4.5, 0.0, 1.0));
    bool galA = (vid < 256);
    float3 starCol = galA ? mix(float3(0.18, 0.65, 1.0), float3(0.85, 0.96, 1.0), clamp(length(vel)/4.0, 0.0, 1.0))
                          : mix(float3(1.0, 0.42, 0.14), float3(1.0, 0.88, 0.52), clamp(length(vel)/4.0, 0.0, 1.0));
    o.color = isBH ? float3(1.0, 0.95, 0.82) : starCol;
    o.alpha = 1.0;
    return o;
}

vertex PartVSOut softbody3DVS(uint vid [[vertex_id]],
                              const device half *aneSB [[buffer(0)]],
                              constant Scene3DUniforms &u [[buffer(1)]]) {
    int z = int(vid / 256);
    int rem = int(vid % 256);
    int y = rem / 32, x = rem % 32;
    int cell = y * 32 + x;
    float dx = float(aneSB[(0 + z) * 256 + cell]);
    float dy = float(aneSB[(8 + z) * 256 + cell]);
    float dz = float(aneSB[(16 + z) * 256 + cell]);
    float vx = float(aneSB[(24 + z) * 256 + cell]);
    float vy = float(aneSB[(32 + z) * 256 + cell]);
    float vz = float(aneSB[(40 + z) * 256 + cell]);
    float3 rest = float3(-3.1f + float(x) * 0.20f, -1.05f + float(y) * 0.30f, -1.05f + float(z) * 0.30f);
    float3 wp = rest + float3(dx, dy, dz);
    float spd = clamp(length(float3(vx, vy, vz)) / 5.0, 0.0, 1.0);
    PartVSOut o;
    o.pos = u.viewProj * float4(wp, 1.0);
    o.ptSize = mix(10.0, 15.0, float(y) / 7.0);
    float3 base = mix(float3(0.12, 0.92, 0.58), float3(0.28, 0.72, 1.0), float(x) / 31.0);
    o.color = mix(base, float3(1.0, 0.55, 0.90), spd * 0.75 + float(z) / 14.0);
    o.alpha = 0.92;
    return o;
}

struct GridUniforms { int gridMode; int gridSize; float shakeX; float shakeY; float timeSec; float p0, p1, p2; };
struct VSOut { float4 pos [[position]]; float2 uv; };

vertex VSOut fsQuadVS(uint vid [[vertex_id]]) {
    const float2 pts[3] = { {-1,-1},{3,-1},{-1,3} };
    VSOut o; o.pos = float4(pts[vid], 0.0, 1.0);
    o.uv = float2((pts[vid].x + 1.0) * 0.5, 1.0 - (pts[vid].y + 1.0) * 0.5);
    return o;
}

fragment float4 fluidFS(VSOut in [[stage_in]],
                        const device half *aneFl [[buffer(0)]],
                        constant GridUniforms &u [[buffer(1)]]) {
    int S = u.gridSize;
    float vx = sampleANE(aneFl, 0, in.uv, S), vy = sampleANE(aneFl, 1, in.uv, S);
    float r  = sampleANE(aneFl, 3, in.uv, S), g  = sampleANE(aneFl, 4, in.uv, S), b = sampleANE(aneFl, 5, in.uv, S);
    float spd = length(float2(vx, vy));
    float3 col = float3(0.025, 0.032, 0.055) + float3(r, g, b) * 1.15 + float3(0.10, 0.25, 0.42) * clamp(spd * 0.35, 0.0, 0.8);
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return float4(clamp(col, 0.0, 1.0), 1.0);
}

static inline float hash21(float2 p) { p = fract(p * float2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }

fragment float4 destructionFS(VSOut in [[stage_in]], const device half *aneBuf [[buffer(0)]], constant GridUniforms &u [[buffer(1)]]) {
    int S = u.gridSize; float2 uv = clamp(in.uv, float2(0.001), float2(0.999)); float eps = 1.0 / float(S);
    float press = sampleANE(aneBuf, 0, uv, S), hp = sampleANE(aneBuf, 2, uv, S);
    float heat = sampleANE(aneBuf, 3, uv, S), smoke = sampleANE(aneBuf, 4, uv, S), flash = sampleANE(aneBuf, 5, uv, S);
    float hpL = sampleANE(aneBuf, 2, uv - float2(eps,0), S), hpR = sampleANE(aneBuf, 2, uv + float2(eps,0), S);
    float hpU = sampleANE(aneBuf, 2, uv - float2(0,eps), S), hpD = sampleANE(aneBuf, 2, uv + float2(0,eps), S);
    float3 col = float3(0.035, 0.045, 0.070) + float3(0.20, 0.72, 1.0) * pow(min(clamp(abs(press)*0.36, 0.0, 1.4), 1.0), 1.3) * 0.95;
    if (hp > 0.07) {
        float3 n = normalize(float3((hpL - hpR) * 2.5, (hpU - hpD) * 2.5, 0.55));
        float diff = 0.42 + 0.68 * max(0.0, dot(n, normalize(float3(-0.45, -0.60, 0.66))));
        float2 px = uv * float2(S * 2.0);
        float grain = 0.88 + 0.22 * hash21(floor(px * 0.6));
        float3 rock = (hp > 5.0) ? float3(0.18, 0.21, 0.27) : (hp > 1.35 ? float3(0.42, 0.45, 0.50) * grain : float3(0.52, 0.34, 0.28) * grain);
        col = mix(col, rock * diff + float3(1.0, 0.45, 0.10) * (heat + flash) * 0.6, smoothstep(0.07, 0.22, hp));
    }
    if (smoke > 0.015) col = mix(col, float3(0.20, 0.22, 0.26), clamp(smoke * 0.72, 0.0, 0.90));
    float fire = heat + flash * 0.95;
    if (fire > 0.03) col += float3(1.0, 0.16, 0.02)*clamp(fire*1.15,0.0,1.0) + float3(1.0, 0.62, 0.08)*clamp((fire-0.45)*1.05,0.0,1.0) + float3(1.0,0.98,0.85)*clamp((fire-1.25)*0.95,0.0,1.0);
    col = (col * (2.51 * col + 0.03)) / (col * (2.43 * col + 0.59) + 0.14);
    return float4(clamp(col, 0.0, 1.0), 1.0);
}

fragment float4 waveFS(VSOut in [[stage_in]], const device half *aneBuf [[buffer(0)]], constant GridUniforms &u [[buffer(1)]]) {
    int S = u.gridSize; float2 uv = in.uv; float eps = 1.0 / float(S);
    if (sampleANE(aneBuf, 2, uv, S) < 0.45) return float4(0.24, 0.29, 0.37, 1.0);
    float h = sampleANE(aneBuf, 0, uv, S);
    float hL = sampleANE(aneBuf, 0, uv - float2(eps,0), S), hR = sampleANE(aneBuf, 0, uv + float2(eps,0), S);
    float hU = sampleANE(aneBuf, 0, uv - float2(0,eps), S), hD = sampleANE(aneBuf, 0, uv + float2(0,eps), S);
    float3 n = normalize(float3((hL - hR) * 3.4, (hU - hD) * 3.4, 0.85)), l1 = normalize(float3(-0.45, -0.55, 0.70));
    float spec = pow(max(0.0, dot(reflect(-l1, n), float3(0,0,1))), 28.0);
    float3 w = mix(float3(0.03, 0.11, 0.24), float3(0.14, 0.78, 0.88), clamp(h * 0.9 + 0.25, 0.0, 1.0));
    w = mix(w, float3(0.06, 0.18, 0.46), clamp(-h * 0.85, 0.0, 0.75)) * (0.65 + 0.55 * max(0.0, dot(n, l1)));
    return float4(clamp(w + float3(0.75, 0.96, 1.0) * spec * 1.15, 0.0, 1.0), 1.0);
}

struct RockUniforms { float aspect; float shakeX; float shakeY; float timeSec; };
struct RockVSOut { float4 pos [[position]]; float2 local; float glow; float speed; float seed; };

vertex RockVSOut shrapnel2DVS(uint vid [[vertex_id]], uint iid [[instance_id]],
                              const device half *ane2D [[buffer(0)]], const device float *glows [[buffer(1)]], constant RockUniforms &u [[buffer(2)]]) {
    const float2 c[6] = { {-1,-1},{1,-1},{1,1},{-1,-1},{1,1},{-1,1} };
    float x = float(ane2D[iid]), y = float(ane2D[256+iid]), vx = float(ane2D[512+iid]), vy = float(ane2D[768+iid]);
    float seed = fract(float(iid) * 0.371 + 0.19), rad = (0.10 + 0.07 * seed) * 1.45;
    RockVSOut o;
    o.pos = float4(float2(x*0.25, y*0.25) + float2(c[vid].x*rad*0.25/max(u.aspect,0.5), c[vid].y*rad*0.25), 0.0, 1.0);
    o.local = c[vid] * 1.45; o.glow = glows[iid]; o.speed = clamp(length(float2(vx, vy))/7.5, 0.0, 1.0); o.seed = seed;
    return o;
}

fragment float4 shrapnel2DFS(RockVSOut in [[stage_in]], constant RockUniforms &u [[buffer(2)]]) {
    float2 p = in.local; float d = length(p);
    float ang = atan2(p.y, p.x) + in.seed * 6.283 + u.timeSec * (1.2 + in.speed * 5.0);
    float edgeR = 0.78 + 0.16 * sin(ang * 5.0 + in.seed * 12.0);
    float halo = exp(-d * d * 2.2) * (in.glow * 0.85 + in.speed * 0.35);
    if (d > edgeR + 0.05) { if (halo < 0.03) discard_fragment(); return float4(float3(1.0, 0.42, 0.08)*halo*1.4, halo*0.85); }
    float aa = 1.0 - smoothstep(edgeR - 0.06, edgeR + 0.04, d);
    float nz = sqrt(max(0.0, 1.0 - min(d*d/(edgeR*edgeR), 1.0)));
    float diff = 0.35 + 0.75 * max(0.0, dot(normalize(float3(p/edgeR, nz)), normalize(float3(-0.4, 0.55, 0.72))));
    return float4(clamp(float3(0.46, 0.44, 0.43)*diff + float3(1.0, 0.48, 0.08)*in.glow*1.1, 0.0, 1.0), max(aa, halo*0.85));
}

struct ClothUniforms { int gridN; float aspect; float timeSec; float pad; };
struct ClothVSOut { float4 pos [[position]]; float3 normal; float2 uv; float pinned; };

vertex ClothVSOut clothVS(uint vid [[vertex_id]], const device half *clothBuf [[buffer(0)]], constant ClothUniforms &u [[buffer(1)]]) {
    int N = u.gridN, cell = int(vid / 6), corner = int(vid % 6);
    int cx = cell % (N - 1), cy = cell / (N - 1), stride = N * N;
    const int2 offs[6] = { {0,0},{1,0},{1,1},{0,0},{1,1},{0,1} };
    int gx = cx + offs[corner].x, gy = cy + offs[corner].y;
    auto gp = [&](int x, int y) -> float3 {
        int ix = clamp(x, 0, N - 1), iy = clamp(y, 0, N - 1), id = iy * N + ix;
        return float3((float(ix)/float(N-1)-0.5)*1.35 + float(clothBuf[id])*0.16, -(float(iy)/float(N-1)-0.5)*1.15 + float(clothBuf[stride+id])*0.18 + 0.15, float(clothBuf[2*stride+id])*0.24);
    };
    float3 P = gp(gx, gy), Nrm = normalize(cross(gp(gx+1,gy)-gp(gx-1,gy), gp(gx,gy+1)-gp(gx,gy-1)));
    if (Nrm.z < 0.0) Nrm = -Nrm;
    float persp = 2.4 / (2.4 - P.z * 0.55);
    ClothVSOut o; o.pos = float4((P.x*persp)/max(u.aspect*0.72, 0.5), P.y*persp*1.05, 0.5 - P.z*0.1, 1.0);
    o.normal = Nrm; o.uv = float2(float(gx)/(N-1), float(gy)/(N-1)); o.pinned = 1.0 - float(clothBuf[6*stride + gy*N + gx]);
    return o;
}

fragment float4 clothFS(ClothVSOut in [[stage_in]]) {
    float3 n = normalize(in.normal), l1 = normalize(float3(-0.45, 0.55, 0.70));
    float spec = pow(max(0.0, dot(reflect(-l1, n), float3(0,0,1))), 24.0);
    float2 g = abs(fract(in.uv * 16.0) - 0.5);
    float3 silk = mix(float3(0.10, 0.52, 0.78), float3(0.28, 0.78, 0.72), in.uv.x * 0.6 + in.uv.y * 0.4);
    silk = mix(silk, silk * 1.28, smoothstep(0.42, 0.49, max(g.x, g.y)) * 0.5);
    float3 col = silk * (0.30 + 0.80 * max(0.0, dot(n, l1))) + float3(0.85, 0.95, 1.0) * spec * 0.65;
    if (in.pinned > 0.35) col = mix(col, float3(1.0, 0.82, 0.25), smoothstep(0.35, 0.85, in.pinned));
    return float4(clamp(col, 0.0, 1.0), 1.0);
}
)MSL";

@interface FullSuiteView : NSView
@property (nonatomic, assign) SimMode mode;
@property (nonatomic, assign) BOOL paused;
@property (nonatomic, assign) BOOL zeroGravity;

- (BOOL)initAllSolversAndDisplay:(char *)errBuf errSize:(size_t)errSize;
- (void)shutdownEngines;
- (void)stepAndPresent;
- (void)load3DCityScene:(int)sceneId;
- (void)resetOBBScene:(int)preset;
- (void)resetTriMeshCapsuleScene;
- (void)resetTiled4096Scene;
- (void)nukeTiled4096;
- (void)resetPlayableGame;
- (void)triggerCityAirstrike;
- (void)triggerCityMegaNuke;
- (void)triggerCityEarthquake;
- (void)toggleGravityMode;
- (void)resetVFX262kAndHair;
- (void)resetRagdolls3D;
- (void)resetNBodyGalaxies;
- (void)resetFluidJets;
- (void)dropSoftBodyJelly;
- (void)resetCloth:(BOOL)pinned;
- (void)applyWavePreset;
- (void)load2DBlastPreset;
- (void)resetVehiclesScene;
- (void)resetJointBridgeScene;
- (void)resetNeuralSDFScene;
- (void)resetXPBDSkyscraper;
- (void)detonateXPBDTower:(float)bx z:(float)bz;
- (BOOL)isModeLoaded:(SimMode)m;
- (BOOL)ensureModeLoaded:(SimMode)m;
- (void)switchToMode:(SimMode)m then:(void (^)(void))postAction;
- (NSString *)telemetrySummary;
- (void)currentPowerStates:(int *)p0 ane1:(int *)p1;
@end

@implementation FullSuiteView {
    ANEKernel *_obbK;
    ANEKernel *_triCapK;
    ANEKernel *_rayTriK;
    ANEKernel *_tiled4096K;
    ANEKernel *_gameK;
    ANEKernel *_rayK;
    ANEKernel *_cityK;
    ANEKernel *_blastK;
    ANEKernel *_part262kK;
    ANEKernel *_hair512K;
    ANEKernel *_ragdollK;
    ANEKernel *_nbodyK;
    ANEKernel *_fluidK;
    ANEKernel *_softBodyK;
    ANEKernel *_clothK;
    ANEKernel *_waveK;
    ANEKernel *_shrap2DK;
    ANEKernel *_vehK;
    ANEKernel *_jointK;
    ANEKernel *_nsdfK;
    ANEKernel *_xpbdK;

    ZeroCopyPair _zcOBB, _zcTriCap, _zcTiled, _zcGame, _zcCity, _zcBlast, _zcPart, _zcHair, _zcRag, _zcNBody, _zcFluid, _zcSoft, _zcCloth, _zcWave, _zcShrap, _zcVeh, _zcJoint, _zcNSDF, _zcXPBD;
    std::vector<PhysicsTri3D> _levelTris;

    id<MTLSharedEvent> _evLane0, _evLane1, _evGpuDone;
    uint64_t _evSeq0, _evSeq1, _gpuDoneSeq;
    BOOL _frameWaitsLane0, _frameWaitsLane1;
    float _cityCmd[16];
    float _vehCmd[16];
    int _cityPulseFrames;
    int _nsdfDropSeed;

    id<MTLDevice> _dev;
    id<MTLCommandQueue> _cmdQ;
    CAMetalLayer *_metalLayer;
    id<MTLTexture> _depthTex;
    id<MTLDepthStencilState> _depthState;

    id<MTLRenderPipelineState> _psoFloor3D, _psoBody3D, _psoOBB3D, _psoTriMesh3D, _psoCapsule3D, _psoTiled4096, _psoVehicle3D, _psoNSDFBody;
    id<MTLRenderPipelineState> _psoRagBone, _psoLaser3D, _psoXPBDGirder, _psoJointLink, _psoPart262k, _psoHair512;
    id<MTLRenderPipelineState> _psoNBody, _psoSoftBody, _psoFluid, _psoBlast, _psoWave, _psoShrap2D, _psoCloth;

    id<MTLBuffer> _cubeVB, _boulderVB, _triMeshVB, _rampVB, _canyonVB, _obbMetaBuf, _gameMetaBuf, _laserBuf, _cityMetaBuf, _ragMetaBuf, _jointMetaBuf, _xpbdMetaBuf, _glow2DBuf;
    int _cubeVertCount, _boulderVertCount, _triMeshVertCount, _rampVertCount, _canyonVertCount, _obbNextSlot, _xpbdIntactBonds, _xpbdSnappedBonds;
    float _capGrounded, _triRayDist, _triRayNY;

    BOOL _keyW, _keyA, _keyS, _keyD, _keySpace;
    int _gameScore, _gameEnemiesLeft, _gameEnemiesSeeingPlayer, _gameNextBulletSlot, _gameLaserCount;
    float _gamePlayerGrounded, _gameAimHitDist;
    simd_float3 _gameAimDir;
    NSPoint _hoverPt;

    CATextLayer *_overlayTop;
    float _camYaw, _camPitch, _camDist;
    int _nextCityProjectileSlot;

    dispatch_source_t _powerPollTimer;
    dispatch_queue_t _compileQ;
    std::atomic<int> _ane0Power, _ane1Power;
    std::atomic<bool> _shuttingDown;
    BOOL _modeCompiling[17];
    void (^_pendingPostLoad[17])(void);

    double _lastAneUs, _lastDisplayUs, _lastDualOverlap, _smoothedFps;
    int _frameCounter;
    uint64_t _startTime, _lastFrameTime;
    mach_timebase_info_data_t _tb;

    BOOL _dragging, _rightDragging;
    NSPoint _dragPt, _lastOrbitPt, _prevDragPt;
    float _screenShake;
}

- (CALayer *)makeBackingLayer { _metalLayer = [CAMetalLayer layer]; return _metalLayer; }

- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        self.wantsLayer = YES;
        mach_timebase_info(&_tb);
        _startTime = _lastFrameTime = mach_absolute_time();
        _mode = MODE_OBB_TORQUE;
        _camYaw = 0.42f; _camPitch = 0.38f; _camDist = 11.4f;
        _gameAimDir = {0, 0, -1};
        _smoothedFps = 60.0;
        _ane0Power.store(0); _ane1Power.store(0);
        _shuttingDown.store(false);
        _compileQ = dispatch_queue_create("com.local.anephysics.compile", DISPATCH_QUEUE_SERIAL);

        _overlayTop = [CATextLayer layer];
        _overlayTop.font = (__bridge CFTypeRef)[NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightBold];
        _overlayTop.fontSize = 12;
        _overlayTop.foregroundColor = [NSColor colorWithRed:1.0 green:0.88 blue:0.48 alpha:0.95].CGColor;
        _overlayTop.shadowOpacity = 0.95f; _overlayTop.shadowRadius = 2.5f; _overlayTop.shadowOffset = CGSizeMake(1, -1);
        [self.layer addSublayer:_overlayTop];
    }
    return self;
}

- (void)ensureDepthTexture:(CGSize)sz {
    NSUInteger w = (NSUInteger)fmax(1.0, sz.width), h = (NSUInteger)fmax(1.0, sz.height);
    if (_depthTex && _depthTex.width == w && _depthTex.height == h) return;
    MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float width:w height:h mipmapped:NO];
    td.storageMode = MTLStorageModePrivate; td.usage = MTLTextureUsageRenderTarget;
    _depthTex = [_dev newTextureWithDescriptor:td];
}

- (void)updateDrawableSize {
    CGFloat scale = self.window ? self.window.backingScaleFactor : (NSScreen.mainScreen ? NSScreen.mainScreen.backingScaleFactor : 2.0);
    _metalLayer.contentsScale = scale;
    CGSize ds = CGSizeMake(fmax(1.0, self.bounds.size.width * scale), fmax(1.0, self.bounds.size.height * scale));
    _metalLayer.drawableSize = ds;
    if (_dev) [self ensureDepthTexture:ds];
    [CATransaction begin]; [CATransaction setDisableActions:YES];
    _overlayTop.contentsScale = scale;
    _overlayTop.frame = NSMakeRect(16, self.bounds.size.height - 28, self.bounds.size.width - 32, 22);
    [CATransaction commit];
}
- (void)setFrameSize:(NSSize)newSize { [super setFrameSize:newSize]; [self updateDrawableSize]; }
- (void)viewDidMoveToWindow { [super viewDidMoveToWindow]; [self updateDrawableSize]; }

- (BOOL)initAllSolversAndDisplay:(char *)errBuf errSize:(size_t)errSize {
    if (!ane_init_runtime()) { snprintf(errBuf, errSize, "AppleNeuralEngine unavailable"); return NO; }

    _levelTris.clear();
    auto addQuadT = [&](float ax, float ay, float az, float bx, float by, float bz,
                        float cx, float cy, float cz, float dx, float dy, float dz) {
        _levelTris.push_back({{ax,ay,az},{bx,by,bz},{cx,cy,cz}});
        _levelTris.push_back({{ax,ay,az},{cx,cy,cz},{dx,dy,dz}});
    };
    addQuadT(-2.2f,-2.5f,+2.0f, +2.2f,-2.5f,+2.0f, +2.2f,-0.5f,-1.46f, -2.2f,-0.5f,-1.46f);
    addQuadT(-2.6f,-0.5f,-1.46f, +2.6f,-0.5f,-1.46f, +2.6f,-0.5f,-4.2f, -2.6f,-0.5f,-4.2f);
    addQuadT(-4.5f,-2.5f,+3.2f, -1.1f,-2.5f,+3.2f, -1.1f,+1.8f,+3.2f, -4.5f,+1.8f,+3.2f);
    addQuadT(+1.1f,-2.5f,+3.2f, +4.5f,-2.5f,+3.2f, +4.5f,+1.8f,+3.2f, +1.1f,+1.8f,+3.2f);
    addQuadT(-1.1f,+0.9f,+3.2f, +1.1f,+0.9f,+3.2f, +1.1f,+1.8f,+3.2f, -1.1f,+1.8f,+3.2f);
    addQuadT(-4.2f,-2.5f,-1.0f, -2.8f,-2.5f,+0.8f, -2.8f,-0.4f,+0.8f, -4.2f,-0.4f,-1.0f);
    addQuadT(+2.8f,-2.5f,+0.8f, +4.2f,-2.5f,-1.0f, +4.2f,-0.4f,-1.0f, +2.8f,-0.4f,+0.8f);

    _dev = MTLCreateSystemDefaultDevice();
    _cmdQ = [_dev newCommandQueue];
    _metalLayer.device = _dev; _metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm; _metalLayer.framebufferOnly = YES;

    _evLane0 = [_dev newSharedEvent]; _evLane1 = [_dev newSharedEvent]; _evGpuDone = [_dev newSharedEvent];
    _evSeq0 = _evSeq1 = _gpuDoneSeq = 0;
    memset(_cityCmd, 0, sizeof(_cityCmd));
    _cityCmd[0] = -9.8f; _cityCmd[1] = 1.0f;
    memset(_vehCmd, 0, sizeof(_vehCmd));
    _vehCmd[15] = 1.0f;
    _cityPulseFrames = 0;
    _nsdfDropSeed = 0;

    NSError *err = nil;
    id<MTLLibrary> lib = [_dev newLibraryWithSource:kFullSuiteShadersMSL options:nil error:&err];
    if (!lib) { snprintf(errBuf, errSize, "MSL compile error: %s", err.localizedDescription.UTF8String); return NO; }

    auto makePSO = [&](NSString *vs, NSString *fs, BOOL depth, BOOL blend) -> id<MTLRenderPipelineState> {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:vs]; d.fragmentFunction = [lib newFunctionWithName:fs];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        if (depth) d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        if (blend) {
            d.colorAttachments[0].blendingEnabled = YES;
            d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            d.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            d.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        }
        return [_dev newRenderPipelineStateWithDescriptor:d error:&err];
    };
    _psoFloor3D  = makePSO(@"floor3DVS",      @"floor3DFS",      YES, NO);
    _psoBody3D   = makePSO(@"body3DVS",       @"body3DFS",       YES, NO);
    _psoOBB3D    = makePSO(@"obb3DVS",        @"body3DFS",       YES, NO);
    _psoTriMesh3D= makePSO(@"trimesh3DVS",    @"body3DFS",       YES, NO);
    _psoCapsule3D= makePSO(@"capsule3DVS",    @"body3DFS",       YES, NO);
    _psoTiled4096= makePSO(@"tiled4096VS",    @"body3DFS",       YES, NO);
    _psoVehicle3D= makePSO(@"vehicle3DVS",    @"body3DFS",       YES, NO);
    _psoNSDFBody = makePSO(@"nsdfBodyVS",     @"body3DFS",       YES, NO);
    _psoRagBone  = makePSO(@"ragdollBoneVS",  @"lineFS",         YES, NO);
    _psoLaser3D  = makePSO(@"laserBeamVS",    @"lineFS",         YES, NO);
    _psoXPBDGirder = makePSO(@"xpbdGirderVS", @"lineFS",         YES, NO);
    _psoJointLink  = makePSO(@"jointLinkVS",  @"lineFS",         YES, NO);
    _psoPart262k = makePSO(@"particle262kVS", @"particle262kFS", YES, YES);
    _psoHair512  = makePSO(@"hair512VS",      @"lineFS",         YES, NO);
    _psoNBody    = makePSO(@"nbody512VS",     @"particle262kFS", YES, YES);
    _psoSoftBody = makePSO(@"softbody3DVS",   @"particle262kFS", YES, YES);
    _psoFluid    = makePSO(@"fsQuadVS",       @"fluidFS",        NO,  NO);
    _psoBlast    = makePSO(@"fsQuadVS",       @"destructionFS",  NO,  NO);
    _psoWave     = makePSO(@"fsQuadVS",       @"waveFS",         NO,  NO);
    _psoShrap2D  = makePSO(@"shrapnel2DVS",   @"shrapnel2DFS",   NO,  YES);
    _psoCloth    = makePSO(@"clothVS",        @"clothFS",        NO,  NO);
    if (!_psoFloor3D || !_psoBody3D || !_psoOBB3D || !_psoTriMesh3D || !_psoCapsule3D || !_psoTiled4096 || !_psoVehicle3D || !_psoNSDFBody || !_psoLaser3D || !_psoXPBDGirder || !_psoJointLink || !_psoRagBone || !_psoPart262k || !_psoHair512 || !_psoNBody || !_psoSoftBody || !_psoFluid || !_psoBlast || !_psoWave || !_psoShrap2D || !_psoCloth) {
        snprintf(errBuf, errSize, "PSO creation failed: %s", err ? err.localizedDescription.UTF8String : "unknown"); return NO;
    }

    MTLDepthStencilDescriptor *dsd = [MTLDepthStencilDescriptor new];
    dsd.depthCompareFunction = MTLCompareFunctionLess; dsd.depthWriteEnabled = YES;
    _depthState = [_dev newDepthStencilStateWithDescriptor:dsd];

    std::vector<Vertex3D> cubeV, boulderV, triV, rampV, canyonV;
    buildCubeMesh(cubeV); buildBoulderMesh(boulderV);
    for (const auto &t : _levelTris) {
        simd_float3 a = {t.v0[0],t.v0[1],t.v0[2]}, b = {t.v1[0],t.v1[1],t.v1[2]}, c = {t.v2[0],t.v2[1],t.v2[2]};
        simd_float3 n = simd_normalize(simd_cross(b - a, c - a));
        triV.push_back({a, n}); triV.push_back({b, n}); triV.push_back({c, n});
    }
    {
        simd_float3 p0={-2.2f,-2.5f,+1.5f}, p1={+2.2f,-2.5f,+1.5f}, p2={+2.2f,-1.1f,-2.5f}, p3={-2.2f,-1.1f,-2.5f};
        simd_float3 n = simd_normalize(simd_cross(p1 - p0, p2 - p0));
        rampV.push_back({p0,n}); rampV.push_back({p1,n}); rampV.push_back({p2,n});
        rampV.push_back({p0,n}); rampV.push_back({p2,n}); rampV.push_back({p3,n});
    }
    {
        const float fx[8] = {0.45f, 0.00f, 0.45f, 0.45f, 0.90f, 0.00f, 0.30f, 0.60f};
        const float fz[8] = {0.00f, 0.45f, 0.45f,-0.45f, 0.00f, 0.90f, 0.60f,-0.30f};
        const float ah[8] = {0.42f, 0.38f, 0.22f,-0.18f, 0.12f, 0.10f, 0.14f,-0.10f};
        auto surfY = [&](float x, float z) {
            float s = 0.0f;
            for (int k = 0; k < 8; k++) s += ah[k] * sinf(fx[k] * x + fz[k] * z);
            return -0.35f - 1.15f * (cosf(0.18f * x) + cosf(0.18f * z)) + s;
        };
        const int G = 32;
        for (int iz = 0; iz < G; iz++) for (int ix = 0; ix < G; ix++) {
            float x0 = -5.2f + (ix * 10.4f) / G, x1 = -5.2f + ((ix + 1) * 10.4f) / G;
            float z0 = -5.2f + (iz * 10.4f) / G, z1 = -5.2f + ((iz + 1) * 10.4f) / G;
            simd_float3 a = {x0, surfY(x0, z0), z0}, b = {x1, surfY(x1, z0), z0};
            simd_float3 c = {x1, surfY(x1, z1), z1}, d = {x0, surfY(x0, z1), z1};
            simd_float3 n1 = simd_normalize(simd_cross(c - a, b - a));
            simd_float3 n2 = simd_normalize(simd_cross(d - a, c - a));
            canyonV.push_back({a, n1}); canyonV.push_back({c, n1}); canyonV.push_back({b, n1});
            canyonV.push_back({a, n2}); canyonV.push_back({d, n2}); canyonV.push_back({c, n2});
        }
    }
    _cubeVertCount = (int)cubeV.size(); _boulderVertCount = (int)boulderV.size();
    _triMeshVertCount = (int)triV.size(); _rampVertCount = (int)rampV.size(); _canyonVertCount = (int)canyonV.size();
    _cubeVB      = [_dev newBufferWithBytes:cubeV.data()    length:cubeV.size() * sizeof(Vertex3D)    options:MTLResourceStorageModeShared];
    _boulderVB   = [_dev newBufferWithBytes:boulderV.data() length:boulderV.size() * sizeof(Vertex3D) options:MTLResourceStorageModeShared];
    _triMeshVB   = [_dev newBufferWithBytes:triV.data()     length:triV.size() * sizeof(Vertex3D)     options:MTLResourceStorageModeShared];
    _rampVB      = [_dev newBufferWithBytes:rampV.data()    length:rampV.size() * sizeof(Vertex3D)    options:MTLResourceStorageModeShared];
    _canyonVB    = [_dev newBufferWithBytes:canyonV.data()  length:canyonV.size() * sizeof(Vertex3D)  options:MTLResourceStorageModeShared];
    _obbMetaBuf  = [_dev newBufferWithLength:OBB_N * sizeof(BodyMeta3D)  options:MTLResourceStorageModeShared];
    _gameMetaBuf = [_dev newBufferWithLength:GAME_N * sizeof(BodyMeta3D) options:MTLResourceStorageModeShared];
    _laserBuf    = [_dev newBufferWithLength:512 * 48                    options:MTLResourceStorageModeShared];
    _cityMetaBuf = [_dev newBufferWithLength:CITY_N * sizeof(BodyMeta3D) options:MTLResourceStorageModeShared];
    _ragMetaBuf  = [_dev newBufferWithLength:RAG_N  * sizeof(BodyMeta3D) options:MTLResourceStorageModeShared];
    _jointMetaBuf= [_dev newBufferWithLength:JNT_N  * sizeof(BodyMeta3D) options:MTLResourceStorageModeShared];
    _xpbdMetaBuf = [_dev newBufferWithLength:XPBD_N * sizeof(BodyMeta3D) options:MTLResourceStorageModeShared];
    _glow2DBuf   = [_dev newBufferWithLength:SHRAP_N * sizeof(float)     options:MTLResourceStorageModeShared];

    if (!(_blastK = physics_compile_destruction_blast(WS, 6, 0.72f, 0.85f, errBuf, errSize))) return NO;
    _zcBlast = wrapZeroCopy(_dev, _blastK);
    [self clearBlastFloor];

    if (![self ensureModeLoaded:MODE_OBB_TORQUE]) {
        snprintf(errBuf, errSize, "Failed to compile default ANE mode"); return NO;
    }

    dispatch_after(dispatch_time(DISPATCH_TIME_NOW, (int64_t)(400 * NSEC_PER_MSEC)), dispatch_get_main_queue(), ^{
        if (!self->_shuttingDown.load()) [self loadModeAsync:MODE_XPBD_DESTR then:nil];
    });

    _powerPollTimer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0));
    dispatch_source_set_timer(_powerPollTimer, DISPATCH_TIME_NOW, 250 * NSEC_PER_MSEC, 50 * NSEC_PER_MSEC);
    __weak FullSuiteView *ws = self;
    dispatch_source_set_event_handler(_powerPollTimer, ^{
        FullSuiteView *s = ws; if (!s) return;
        int p0 = 0, p1 = 0; ane_poll_power_states(&p0, &p1);
        s->_ane0Power.store(p0, std::memory_order_relaxed); s->_ane1Power.store(p1, std::memory_order_relaxed);
    });
    dispatch_resume(_powerPollTimer);

    [self updateDrawableSize];
    return YES;
}

- (BOOL)isModeLoaded:(SimMode)m {
    switch (m) {
        case MODE_OBB_TORQUE:  return _obbK != NULL;
        case MODE_TRIMESH_CAP: return _triCapK != NULL && _rayTriK != NULL;
        case MODE_TILED_4096:  return _tiled4096K != NULL;
        case MODE_GAMEPLAY_3D: return _gameK != NULL && _rayK != NULL;
        case MODE_CITY_1024:   return _cityK != NULL;
        case MODE_VFX_262K:    return _part262kK != NULL && _hair512K != NULL;
        case MODE_RAGDOLLS_3D: return _ragdollK != NULL;
        case MODE_NBODY_512:   return _nbodyK != NULL;
        case MODE_FLUID_NS:    return _fluidK != NULL;
        case MODE_SOFTBODY_3D: return _softBodyK != NULL;
        case MODE_CLOTH_3D:    return _clothK != NULL;
        case MODE_WAVE_OPTICS: return _waveK != NULL;
        case MODE_BLAST_2D:    return _shrap2DK != NULL;
        case MODE_VEHICLES_3D: return _vehK != NULL;
        case MODE_JOINTS_3D:   return _jointK != NULL;
        case MODE_NEURAL_SDF:  return _nsdfK != NULL;
        case MODE_XPBD_DESTR:  return _xpbdK != NULL;
    }
    return NO;
}

- (BOOL)ensureModeLoaded:(SimMode)m {
    char err[256] = {0};
    if (m == MODE_OBB_TORQUE && !_obbK) {
        if (!(_obbK = physics_compile_obb_3d(OBB_N, 1.0f/180.0f, 5.2f, -2.5f, 9.8f, 900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err, sizeof(err)))) return NO;
        _zcOBB = wrapZeroCopy(_dev, _obbK);
        [self resetOBBScene:0];
    }
    return [self isModeLoaded:m];
}

- (void)loadModeAsync:(SimMode)m then:(void (^)(void))doneBlock {
    if ([self isModeLoaded:m]) {
        if (doneBlock) doneBlock();
        return;
    }
    int mi = (int)m;
    if (mi < 0 || mi >= 17) return;
    if (doneBlock) _pendingPostLoad[mi] = [doneBlock copy];
    if (_modeCompiling[mi]) return;
    _modeCompiling[mi] = YES;

    id<MTLDevice> dev = _dev;
    std::vector<PhysicsTri3D> trisCopy = _levelTris;
    dispatch_async(_compileQ, ^{
        if (self->_shuttingDown.load()) return;
        char err[256] = {0};
        ANEKernel *k0 = NULL, *k1 = NULL;
        ZeroCopyPair z0 = {nil, nil}, z1 = {nil, nil};
        switch (m) {
            case MODE_OBB_TORQUE:
                k0 = physics_compile_obb_3d(OBB_N, 1.0f/180.0f, 5.2f, -2.5f, 9.8f, 900.0f, 32.0f, 16.0f, 900.0f, 28.0f, 14.0f, 0.996f, 0.985f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_TRIMESH_CAP:
                k0 = physics_compile_trimesh_capsule_world_3d(CAP_N, trisCopy.data(), (int)trisCopy.size(), 1.0f/120.0f, 5.5f, -2.5f, 9.8f, 3800.0f, 55.0f, 900.0f, 24.0f, 0.994f, 0.05f, err, sizeof(err));
                if (k0) k1 = physics_compile_raycast_trimesh_3d(256, trisCopy.data(), (int)trisCopy.size(), err, sizeof(err));
                if (k0 && k1) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_TILED_4096:
                k0 = physics_compile_spatial_tiled_3d(TILE_K, TILE_B, 1.0f/120.0f, 8.0f, -2.5f, 9.8f, 920.0f, 14.0f, 500.0f, 0.996f, 0.05f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_GAMEPLAY_3D:
                k0 = physics_compile_gameplay_world_3d(GAME_N, 1.0f/120.0f, 5.5f, -2.5f, 9.8f, 950.0f, 34.0f, 520.0f, 0.994f, 0.07f, 18.0f, 0.016f, err, sizeof(err));
                if (k0) k1 = physics_compile_raycast_batch_3d(GAME_N, err, sizeof(err));
                if (k0 && k1) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_CITY_1024:
                k0 = physics_compile_rigid_bodies_cmd_3d(CITY_N, 1.0f/120.0f, 5.5f, -2.5f, 920.0f, 15.0f, 520.0f, 0.995f, 0.055f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_VFX_262K: {
                const PhysicsColliderSphere obs[4] = {{0,-0.5f,0,1.2f},{-2.4f,-1.0f,-1.6f,0.9f},{+2.4f,-1.0f,+1.6f,0.9f},{0,+1.2f,-2.0f,0.85f}};
                k0 = physics_compile_particles_massive_3d(PART_BATCH, PART_S, PART_S, 2, 1.0f/120.0f, 5.2f, -2.4f, 6.0f, 4.5f, 0.9f, 7.5f, 0.992f, obs, 4, err, sizeof(err));
                if (k0) k1 = physics_compile_hair_strands(HAIR_L, HAIR_S, 8, 0.008f, 38.0f, 8.0f, 0.990f, 0.85f, 0.45f, 0.30f, err, sizeof(err));
                if (k0 && k1) { z0 = wrapZeroCopy(dev, k0); z1 = wrapZeroCopy(dev, k1); }
                break;
            }
            case MODE_RAGDOLLS_3D:
                k0 = physics_compile_ragdoll_swarm_3d(RAG_CNT, 1.0f/120.0f, 4.8f, -2.5f, 9.8f, 340.0f, 850.0f, 16.0f, 520.0f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_NBODY_512:
                k0 = physics_compile_nbody_gravity_3d(NBODY_N, 1.0f/90.0f, 0.95f, 0.22f, 0.9996f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_FLUID_NS:
                k0 = physics_compile_fluid_navier_stokes(WS, 4, 0.24f, 0.025f, 0.995f, 0.16f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_SOFTBODY_3D:
                k0 = physics_compile_softbody_3d(8, 0.008f, 34.0f, 0.991f, 7.5f, -2.4f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_CLOTH_3D:
                k0 = physics_compile_cloth_mesh(CN, 8, 0.008f, 42.0f, 0.991f, 0.55f, 0.28f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_WAVE_OPTICS:
                k0 = physics_compile_wave_tank(WS, 8, 0.996f, 0.22f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_BLAST_2D:
                k0 = physics_compile_rigid_bodies(SHRAP_N, 1, 1.0f/120.0f, 0.14f, 4.0f, 5.2f, 1500.0f, 460.0f, 0.994f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_VEHICLES_3D:
                k0 = physics_compile_vehicles_cmd_3d(VEH_N, 1.0f/120.0f, 11.0f, -2.5f, 9.8f, 140.0f, 14.0f, 0.55f, 16.0f, 5.0f, 0.42f, 45.0f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_JOINTS_3D: {
                std::vector<PhysicsJoint3D> js;
                for (int i = 0; i < 11; i++) js.push_back({i, i + 1, 0.55f, 500.0f, 14.0f});
                for (int i = 16; i < 23; i++) js.push_back({i, i + 1, 0.46f, 420.0f, 10.0f});
                for (int i = 24; i < 31; i++) js.push_back({i, i + 1, 0.46f, 420.0f, 10.0f});
                k0 = physics_compile_joint_constraints_3d(JNT_N, js.data(), (int)js.size(), 1.0f/120.0f, 5.5f, -2.5f, 9.8f, 820.0f, 16.0f, 480.0f, 0.992f, 0.06f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            }
            case MODE_NEURAL_SDF:
                k0 = physics_compile_neural_sdf_world_3d(NSDF_N, 1.0f/120.0f, 5.2f, 9.8f, 650.0f, 18.0f, 700.0f, 14.0f, 0.994f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
            case MODE_XPBD_DESTR:
                k0 = physics_compile_xpbd_breakable_3d(XPBD_N, 2, 1.0f/180.0f, 6.0f, -2.5f, 9.8f, 0.24f, 0.50f, 0.996f, err, sizeof(err));
                if (k0) z0 = wrapZeroCopy(dev, k0);
                break;
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_modeCompiling[mi] = NO;
            if (self->_shuttingDown.load()) {
                if (k0) ane_destroy_kernel(k0);
                if (k1) ane_destroy_kernel(k1);
                return;
            }
            BOOL ok = YES;
            switch (m) {
                case MODE_OBB_TORQUE:  if (k0 && !self->_obbK) { self->_obbK = k0; self->_zcOBB = z0; [self resetOBBScene:0]; } else { ok = NO; } break;
                case MODE_TRIMESH_CAP: if (k0 && k1 && !self->_triCapK) { self->_triCapK = k0; self->_rayTriK = k1; self->_zcTriCap = z0; [self resetTriMeshCapsuleScene]; } else { ok = NO; } break;
                case MODE_TILED_4096:  if (k0 && !self->_tiled4096K) { self->_tiled4096K = k0; self->_zcTiled = z0; [self resetTiled4096Scene]; } else { ok = NO; } break;
                case MODE_GAMEPLAY_3D: if (k0 && k1 && !self->_gameK) { self->_gameK = k0; self->_rayK = k1; self->_zcGame = z0; [self resetPlayableGame]; } else { ok = NO; } break;
                case MODE_CITY_1024:   if (k0 && !self->_cityK) { self->_cityK = k0; self->_zcCity = z0; ane_write_cmd_f32(k0, self->_cityCmd, 16); [self load3DCityScene:0]; } else { ok = NO; } break;
                case MODE_VFX_262K:    if (k0 && k1 && !self->_part262kK) { self->_part262kK = k0; self->_hair512K = k1; self->_zcPart = z0; self->_zcHair = z1; [self resetVFX262kAndHair]; } else { ok = NO; } break;
                case MODE_RAGDOLLS_3D: if (k0 && !self->_ragdollK) { self->_ragdollK = k0; self->_zcRag = z0; [self resetRagdolls3D]; } else { ok = NO; } break;
                case MODE_NBODY_512:   if (k0 && !self->_nbodyK) { self->_nbodyK = k0; self->_zcNBody = z0; [self resetNBodyGalaxies]; } else { ok = NO; } break;
                case MODE_FLUID_NS:    if (k0 && !self->_fluidK) { self->_fluidK = k0; self->_zcFluid = z0; [self resetFluidJets]; } else { ok = NO; } break;
                case MODE_SOFTBODY_3D: if (k0 && !self->_softBodyK) { self->_softBodyK = k0; self->_zcSoft = z0; [self dropSoftBodyJelly]; } else { ok = NO; } break;
                case MODE_CLOTH_3D:    if (k0 && !self->_clothK) { self->_clothK = k0; self->_zcCloth = z0; [self resetCloth:YES]; } else { ok = NO; } break;
                case MODE_WAVE_OPTICS: if (k0 && !self->_waveK) { self->_waveK = k0; self->_zcWave = z0; [self applyWavePreset]; } else { ok = NO; } break;
                case MODE_BLAST_2D:    if (k0 && !self->_shrap2DK) { self->_shrap2DK = k0; self->_zcShrap = z0; [self load2DBlastPreset]; } else { ok = NO; } break;
                case MODE_VEHICLES_3D: if (k0 && !self->_vehK) { self->_vehK = k0; self->_zcVeh = z0; ane_write_cmd_f32(k0, self->_vehCmd, 16); [self resetVehiclesScene]; } else { ok = NO; } break;
                case MODE_JOINTS_3D:   if (k0 && !self->_jointK) { self->_jointK = k0; self->_zcJoint = z0; [self resetJointBridgeScene]; } else { ok = NO; } break;
                case MODE_NEURAL_SDF:  if (k0 && !self->_nsdfK) { self->_nsdfK = k0; self->_zcNSDF = z0; [self resetNeuralSDFScene]; } else { ok = NO; } break;
                case MODE_XPBD_DESTR:  if (k0 && !self->_xpbdK) { self->_xpbdK = k0; self->_zcXPBD = z0; [self resetXPBDSkyscraper]; } else { ok = NO; } break;
            }
            if (!ok) {
                if (k0) ane_destroy_kernel(k0);
                if (k1) ane_destroy_kernel(k1);
            }
            void (^cb)(void) = self->_pendingPostLoad[mi];
            self->_pendingPostLoad[mi] = nil;
            if (cb && self->_mode == m && [self isModeLoaded:m]) cb();
        });
    });
}

- (void)switchToMode:(SimMode)m then:(void (^)(void))postAction {
    [self flushAsyncLanesForEdit];
    _mode = m;
    [self loadModeAsync:m then:postAction];
}

- (void)setMode:(SimMode)mode {
    [self switchToMode:mode then:nil];
}

- (void)flushAsyncLanesForEdit {
    if (_evSeq0 == 0 && _evSeq1 == 0 && _gpuDoneSeq == 0) return;
    id<MTLCommandBuffer> cb = [_cmdQ commandBuffer];
    if (_evSeq0 > 0) [cb encodeWaitForEvent:_evLane0 value:_evSeq0];
    if (_evSeq1 > 0) [cb encodeWaitForEvent:_evLane1 value:_evSeq1];
    if (_gpuDoneSeq > 0) [cb encodeWaitForEvent:_evGpuDone value:_gpuDoneSeq];
    [cb commit];
    [cb waitUntilCompleted];
}

- (void)shutdownEngines {
    _shuttingDown.store(true);
    [self flushAsyncLanesForEdit];
    if (_powerPollTimer) { dispatch_source_cancel(_powerPollTimer); _powerPollTimer = nil; }
    if (_compileQ) dispatch_sync(_compileQ, ^{});
    for (int i = 0; i < 17; i++) _pendingPostLoad[i] = nil;
    _zcOBB = {}; _zcTriCap = {}; _zcTiled = {}; _zcGame = {}; _zcCity = {}; _zcBlast = {};
    _zcPart = {}; _zcHair = {}; _zcRag = {}; _zcNBody = {}; _zcFluid = {}; _zcSoft = {};
    _zcCloth = {}; _zcWave = {}; _zcShrap = {}; _zcVeh = {}; _zcJoint = {}; _zcNSDF = {}; _zcXPBD = {};
    ANEKernel *ks[] = {_obbK, _triCapK, _rayTriK, _tiled4096K, _gameK, _rayK, _cityK, _blastK, _part262kK, _hair512K, _ragdollK, _nbodyK, _fluidK, _softBodyK, _clothK, _waveK, _shrap2DK, _vehK, _jointK, _nsdfK, _xpbdK};
    for (auto *k : ks) if (k) ane_destroy_kernel(k);
    _obbK=_triCapK=_rayTriK=_tiled4096K=_gameK=_rayK=_cityK=_blastK=_part262kK=_hair512K=_ragdollK=_nbodyK=_fluidK=_softBodyK=_clothK=_waveK=_shrap2DK=_vehK=_jointK=_nsdfK=_xpbdK=NULL;
}

- (void)resetOBBScene:(int)preset {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_obbK, false);
    memset(p, 0, ane_state_elem_count(_obbK) * sizeof(__fp16));
    BodyMeta3D *meta = (BodyMeta3D *)_obbMetaBuf.contents;
    for (int i = 0; i < OBB_N; i++) {
        p[1*OBB_N + i] = (__fp16)-50.0f;
        p[9*OBB_N + i] = (__fp16)1.0f;
        meta[i] = {0, 0, 0, (float)i * 0.13f, {0.7f, 0.5f, 0.3f, 1}};
    }
    int idx = 0;
    auto addBox = [&](float x, float y, float z, float vx, float vy, float vz,
                      float yaw, float tiltZ, float hx, float hy, float hz, float invM, simd_float4 col, float glow) {
        if (idx >= OBB_N) return;
        float cy = cosf(yaw*0.5f), sy = sinf(yaw*0.5f), cz = cosf(tiltZ*0.5f), sz = sinf(tiltZ*0.5f);
        float qw = cy*cz, qx = sy*sz, qy = sy*cz, qz = cy*sz;
        p[0*OBB_N+idx]=(__fp16)x;  p[1*OBB_N+idx]=(__fp16)y;  p[2*OBB_N+idx]=(__fp16)z;
        p[3*OBB_N+idx]=(__fp16)vx; p[4*OBB_N+idx]=(__fp16)vy; p[5*OBB_N+idx]=(__fp16)vz;
        p[6*OBB_N+idx]=(__fp16)qx; p[7*OBB_N+idx]=(__fp16)qy; p[8*OBB_N+idx]=(__fp16)qz; p[9*OBB_N+idx]=(__fp16)qw;
        p[13*OBB_N+idx]=(__fp16)hx; p[14*OBB_N+idx]=(__fp16)hy; p[15*OBB_N+idx]=(__fp16)hz; p[16*OBB_N+idx]=(__fp16)invM;
        meta[idx] = {0.0f, glow, 0.0f, (float)idx * 0.17f, col};
        idx++;
    };

    if (preset == 0) {
        for (int d = 0; d < 18; d++) {
            float x = -3.8f + d * 0.44f;
            float z = sinf(d * 0.25f) * 0.45f;
            float yaw = -cosf(d * 0.25f) * 0.18f;
            float hue = (float)d / 18.0f;
            simd_float4 col = {0.20f + 0.78f * hue, 0.85f - 0.35f * hue, 0.96f - 0.70f * hue, 1.0f};
            addBox(x, -1.94f, z, (d == 0) ? 2.4f : 0.0f, 0, 0, yaw, (d == 0) ? -0.25f : 0.0f, 0.09f, 0.55f, 0.30f, 1.0f, col, (d == 0) ? 0.5f : 0.0f);
        }
        for (int row = 0; row < 6; row++) {
            float y = -2.32f + row * 0.36f;
            for (int k = -1; k <= 1; k++) {
                simd_float4 wood = ((row + k) & 1) ? simd_make_float4(0.80f, 0.58f, 0.34f, 1) : simd_make_float4(0.68f, 0.46f, 0.26f, 1);
                if (row & 1) addBox(4.05f + k * 0.48f, y, 0.0f, 0,0,0, 0, 0, 0.22f, 0.17f, 0.68f, 1.0f, wood, 0);
                else         addBox(4.05f, y, k * 0.48f, 0,0,0, 0, 0, 0.68f, 0.17f, 0.22f, 1.0f, wood, 0);
            }
        }
        for (int row = 0; row < 4; row++) {
            for (int c = 0; c < 5; c++) {
                float x = -2.2f + c * 0.92f + ((row & 1) ? 0.40f : 0.0f);
                addBox(x, -2.30f + row * 0.40f, -2.4f, 0,0,0, 0, 0, 0.42f, 0.19f, 0.28f, 1.0f,
                       ((row + c) & 1) ? simd_make_float4(0.72f, 0.36f, 0.26f, 1) : simd_make_float4(0.55f, 0.48f, 0.44f, 1), 0);
            }
        }
        addBox(-1.6f, +0.6f, +2.0f, 0,0,0, 0.3f, +0.62f, 0.45f, 0.20f, 0.26f, 1.0f, simd_make_float4(0.35f, 0.88f, 0.98f, 1), 0.25f);
        addBox( 0.0f, +1.0f, +2.0f, 0,0,0, 0.8f, -0.58f, 0.45f, 0.20f, 0.26f, 1.0f, simd_make_float4(0.98f, 0.68f, 0.25f, 1), 0.25f);
        addBox(+1.6f, +1.4f, +2.0f, 0,0,0,-0.4f, +0.70f, 0.45f, 0.20f, 0.26f, 1.0f, simd_make_float4(0.88f, 0.42f, 0.96f, 1), 0.25f);
    } else {
        for (int t = -1; t <= 1; t++) {
            float tx = t * 2.2f;
            for (int row = 0; row < 8; row++) {
                float y = -2.32f + row * 0.36f;
                for (int k = -1; k <= 1; k++) {
                    simd_float4 c = ((row + k) & 1) ? simd_make_float4(0.82f, 0.60f, 0.34f, 1) : simd_make_float4(0.62f, 0.44f, 0.28f, 1);
                    if (row & 1) addBox(tx + k * 0.46f, y, 0.0f, 0,0,0, 0, 0, 0.21f, 0.17f, 0.66f, 1.0f, c, 0);
                    else         addBox(tx, y, k * 0.46f, 0,0,0, 0, 0, 0.66f, 0.17f, 0.21f, 1.0f, c, 0);
                }
            }
        }
        addBox(-4.5f, -0.5f, 0.0f, +10.5f, 1.2f, 0.1f, 0.4f, 0.5f, 0.48f, 0.48f, 0.48f, 0.20f, simd_make_float4(1.0f, 0.42f, 0.12f, 1), 1.2f);
    }
    _obbNextSlot = std::min(idx, OBB_N - 24);
    ane_unlock_state_fp16(_obbK, false);
}

- (void)fireOBBCubeAt:(NSPoint)pt {
    [self flushAsyncLanesForEdit];
    NSRect b = self.bounds;
    float ndcX = (float)(pt.x / b.size.width) * 2.0f - 1.0f, ndcY = (float)(pt.y / b.size.height) * 2.0f - 1.0f;
    float aspect = (float)(b.size.width / fmax(1.0, b.size.height));
    float dist = fminf(_camDist, 12.0f);
    simd_float3 camPos = {dist*cosf(_camPitch)*sinf(_camYaw), dist*sinf(_camPitch)-0.35f, dist*cosf(_camPitch)*cosf(_camYaw)};
    simd_float3 fwd = simd_normalize(simd_make_float3(0, -0.55f, 0) - camPos);
    simd_float3 right = simd_normalize(simd_cross(fwd, simd_make_float3(0, 1, 0)));
    simd_float3 up = simd_cross(right, fwd);
    float tanHalf = tanf(48.0f * (3.14159f/180.0f) * 0.5f);
    simd_float3 rayD = simd_normalize(fwd + right * (ndcX * aspect * tanHalf) + up * (ndcY * tanHalf));
    simd_float3 sp = camPos + rayD * fmaxf(1.6f, dist - 4.5f);
    sp.x = clampf(sp.x, -4.6f, 4.6f); sp.y = clampf(sp.y, -1.8f, 3.8f); sp.z = clampf(sp.z, -4.6f, 4.6f);

    __fp16 *p = ane_lock_state_fp16(_obbK, false);
    BodyMeta3D *meta = (BodyMeta3D *)_obbMetaBuf.contents;
    int i = _obbNextSlot + (_frameCounter % std::max(1, OBB_N - _obbNextSlot));
    p[0*OBB_N+i]=(__fp16)sp.x; p[1*OBB_N+i]=(__fp16)sp.y; p[2*OBB_N+i]=(__fp16)sp.z;
    p[3*OBB_N+i]=(__fp16)(rayD.x*13.0f); p[4*OBB_N+i]=(__fp16)(rayD.y*13.0f+1.2f); p[5*OBB_N+i]=(__fp16)(rayD.z*13.0f);
    p[6*OBB_N+i]=(__fp16)0; p[7*OBB_N+i]=(__fp16)0; p[8*OBB_N+i]=(__fp16)0; p[9*OBB_N+i]=(__fp16)1.0f;
    p[10*OBB_N+i]=(__fp16)5.0f; p[11*OBB_N+i]=(__fp16)3.5f; p[12*OBB_N+i]=(__fp16)-4.0f;
    p[13*OBB_N+i]=(__fp16)0.36f; p[14*OBB_N+i]=(__fp16)0.36f; p[15*OBB_N+i]=(__fp16)0.36f; p[16*OBB_N+i]=(__fp16)0.25f;
    meta[i] = {3.0f, 1.3f, 0.0f, (float)i*0.1f, {1.0f, 0.45f, 0.12f, 1}};
    ane_unlock_state_fp16(_obbK, false);
}

- (void)resetTriMeshCapsuleScene {
    [self flushAsyncLanesForEdit];
    _gameLaserCount = 0;
    __fp16 *p = ane_lock_state_fp16(_triCapK, false);
    memset(p, 0, ane_state_elem_count(_triCapK) * sizeof(__fp16));
    for (int i = 0; i < CAP_N; i++) p[1*CAP_N+i] = (__fp16)-50.0f;
    p[0*CAP_N+0]=0; p[1*CAP_N+0]=(__fp16)-1.65f; p[2*CAP_N+0]=(__fp16)2.2f;
    p[6*CAP_N+0]=(__fp16)0.30f; p[7*CAP_N+0]=(__fp16)0.50f; p[8*CAP_N+0]=(__fp16)0.5f;
    for (int k = 1; k <= 28; k++) {
        float x = -1.8f + (k % 7) * 0.60f;
        float z = -3.8f + (k / 7) * 0.65f;
        p[0*CAP_N+k]=(__fp16)x; p[1*CAP_N+k]=(__fp16)(0.3f + (k % 3) * 0.45f); p[2*CAP_N+k]=(__fp16)z;
        p[6*CAP_N+k]=(__fp16)0.24f; p[7*CAP_N+k]=(__fp16)0.0f; p[8*CAP_N+k]=(__fp16)1.0f;
    }
    ane_unlock_state_fp16(_triCapK, false);
    _capGrounded = 0.0f; _triRayDist = 100.0f; _triRayNY = 0.0f;
}

- (void)resetTiled4096Scene {
    [self flushAsyncLanesForEdit];
    if (_mode == MODE_TILED_4096) [self clearBlastFloor];
    __fp16 *p = ane_lock_state_fp16(_tiled4096K, false);
    memset(p, 0, ane_state_elem_count(_tiled4096K) * sizeof(__fp16));
    for (int t = 0; t < TILE_K; t++) {
        float tx = ((t % 4) - 1.5f) * 3.5f;
        float tz = ((t / 4) - 1.5f) * 3.5f;
        __fp16 *tp = p + (size_t)t * 8 * TILE_B;
        for (int i = 0; i < TILE_B; i++) {
            int layer = i / 16, cell = i % 16;
            int gx = cell % 4, gz = cell / 4;
            tp[0*TILE_B+i] = (__fp16)(tx + (gx - 1.5f) * 0.34f);
            tp[1*TILE_B+i] = (__fp16)(-2.34f + layer * 0.33f);
            tp[2*TILE_B+i] = (__fp16)(tz + (gz - 1.5f) * 0.34f);
            tp[6*TILE_B+i] = (__fp16)0.15f;
            tp[7*TILE_B+i] = (__fp16)1.0f;
        }
    }
    ane_unlock_state_fp16(_tiled4096K, false);
}

- (void)nukeTiled4096 {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_tiled4096K, false);
    for (int t = 0; t < TILE_K; t++) {
        __fp16 *tp = p + (size_t)t * 8 * TILE_B;
        for (int i = 0; i < TILE_B; i++) {
            simd_float3 pos = {(float)tp[0*TILE_B+i], (float)tp[1*TILE_B+i], (float)tp[2*TILE_B+i]};
            float d2 = simd_dot(pos, pos) + 1.2f;
            float push = fminf(14.5f, 85.0f / d2);
            simd_float3 dir = simd_normalize(pos + simd_make_float3(0.0f, 1.8f, 0.0f));
            tp[3*TILE_B+i] = (__fp16)clampf((float)tp[3*TILE_B+i] + dir.x * push, -15.0f, 15.0f);
            tp[4*TILE_B+i] = (__fp16)clampf((float)tp[4*TILE_B+i] + dir.y * push + 4.0f, -15.0f, 15.0f);
            tp[5*TILE_B+i] = (__fp16)clampf((float)tp[5*TILE_B+i] + dir.z * push, -15.0f, 15.0f);
        }
    }
    ane_unlock_state_fp16(_tiled4096K, false);
    [self injectFloorBlastAtX:0.0f z:0.0f halfArena:8.0f power:10.0f radius:30];
    _screenShake = 0.020f;
}

- (void)resetPlayableGame {
    __fp16 *p = ane_lock_state_fp16(_gameK, false);
    memset(p, 0, ane_state_elem_count(_gameK) * sizeof(__fp16));
    BodyMeta3D *meta = (BodyMeta3D *)_gameMetaBuf.contents;
    for (int i = 0; i < GAME_N; i++) {
        p[1*GAME_N + i] = (__fp16)-50.0f;
        meta[i] = {0, 0, 0, (float)((i*59+11)%100)/100.0f, {0.5f, 0.5f, 0.5f, 1}};
    }
    auto setObj = [&](int i, float x, float y, float z, float r, float invM, float hp, float type, simd_float4 col) {
        p[0*GAME_N+i] = (__fp16)x; p[1*GAME_N+i] = (__fp16)y; p[2*GAME_N+i] = (__fp16)z;
        p[3*GAME_N+i] = (__fp16)0; p[4*GAME_N+i] = (__fp16)0; p[5*GAME_N+i] = (__fp16)0;
        p[6*GAME_N+i] = (__fp16)r; p[7*GAME_N+i] = (__fp16)invM; p[8*GAME_N+i] = (__fp16)hp; p[9*GAME_N+i] = (__fp16)0;
        meta[i].shapeType = type; meta[i].color = col; meta[i].glow = (i == 0) ? 0.55f : 0.0f;
    };

    setObj(0, 0.0f, -1.8f, +3.6f, 0.38f, 0.45f, 10.0f, 1.0f, simd_make_float4(0.15f, 0.92f, 1.0f, 1.0f));

    int slot = 1;
    const simd_float4 platCol = {0.24f, 0.34f, 0.48f, 1.0f};
    const simd_float4 wallCol = {0.32f, 0.36f, 0.44f, 1.0f};
    setObj(slot++, -2.2f, -2.05f, +2.0f, 0.55f, 0.0f, 10.0f, 2.0f, platCol);
    setObj(slot++, -2.2f, -1.55f, +0.7f, 0.55f, 0.0f, 10.0f, 2.0f, platCol);
    setObj(slot++, -1.1f, -1.15f, -0.3f, 0.62f, 0.0f, 10.0f, 2.0f, platCol);
    setObj(slot++,  0.0f, -1.15f, -0.3f, 0.62f, 0.0f, 10.0f, 2.0f, platCol);
    setObj(slot++, +1.1f, -1.15f, -0.3f, 0.62f, 0.0f, 10.0f, 2.0f, platCol);
    for (int k = 0; k < 3; k++) {
        setObj(slot++, -1.8f + k * 0.52f, -2.05f, +1.5f, 0.34f, 0.0f, 10.0f, 2.0f, wallCol);
        setObj(slot++, +1.2f + k * 0.52f, -2.05f, +1.5f, 0.34f, 0.0f, 10.0f, 2.0f, wallCol);
    }
    setObj(slot++, +3.2f, -1.85f, -1.8f, 0.60f, 0.0f, 10.0f, 2.0f, platCol);
    setObj(slot++, -3.2f, -1.85f, -1.8f, 0.60f, 0.0f, 10.0f, 2.0f, platCol);

    const simd_float4 crateA = {0.74f, 0.44f, 0.24f, 1.0f};
    const simd_float4 crateB = {0.62f, 0.38f, 0.22f, 1.0f};
    int cSlot = 32;
    for (int stack = 0; stack < 6; stack++) {
        float sx = -3.6f + stack * 1.44f;
        float sz = (stack & 1) ? -0.9f : +0.6f;
        for (int row = 0; row < 3; row++) {
            setObj(cSlot++, sx, -2.22f + row * 0.56f, sz, 0.27f, 1.0f, 2.5f, 0.0f, (row & 1) ? crateA : crateB);
        }
    }

    for (int e = 0; e < 16; e++) {
        float ex = -3.8f + (e % 8) * 1.08f;
        float ez = (e < 8) ? -2.6f : -4.0f;
        setObj(112 + e, ex, -2.05f + (e % 3) * 0.65f, ez, 0.34f, 0.9f, 1.0f, 1.0f, simd_make_float4(0.96f, 0.16f, 0.22f, 1.0f));
        meta[112 + e].glow = 0.65f;
    }

    ane_unlock_state_fp16(_gameK, false);
    _gameScore = 0; _gameEnemiesLeft = 16; _gameEnemiesSeeingPlayer = 0;
    _gameNextBulletSlot = 140; _gamePlayerGrounded = 0.0f; _gameAimHitDist = 100.0f; _gameLaserCount = 0;
}

- (void)firePlayableWeapon {
    [self flushAsyncLanesForEdit];
    __fp16 *gp = ane_lock_state_fp16(_gameK, false);
    BodyMeta3D *meta = (BodyMeta3D *)_gameMetaBuf.contents;
    simd_float3 pPos = {(float)gp[0], (float)gp[GAME_N], (float)gp[2*GAME_N]};

    const __fp16 *rp = ane_lock_state_fp16(_rayK, true);
    if ((float)rp[1*GAME_N + 0] > 0.5f) {
        simd_float3 hitPt = {(float)rp[3*GAME_N + 0], (float)rp[4*GAME_N + 0], (float)rp[5*GAME_N + 0]};
        int bestIdx = -1;
        float bestD2 = 1e9f;
        for (int i = 32; i < 136; i++) {
            float rad = (float)gp[6*GAME_N + i];
            if (rad <= 0.01f) continue;
            simd_float3 c = {(float)gp[0*GAME_N + i], (float)gp[1*GAME_N + i], (float)gp[2*GAME_N + i]};
            float d2 = simd_length_squared(c - hitPt);
            float tol = rad + 0.25f;
            if (d2 <= tol * tol && d2 < bestD2) { bestD2 = d2; bestIdx = i; }
        }
        if (bestIdx >= 0) {
            float hp = fmaxf(0.0f, (float)gp[8*GAME_N + bestIdx] - 0.60f);
            gp[8*GAME_N + bestIdx] = (__fp16)hp;
            gp[3*GAME_N + bestIdx] = (__fp16)clampf((float)gp[3*GAME_N + bestIdx] + _gameAimDir.x * 7.5f, -15.0f, 15.0f);
            gp[4*GAME_N + bestIdx] = (__fp16)clampf((float)gp[4*GAME_N + bestIdx] + 3.5f, -15.0f, 15.0f);
            gp[5*GAME_N + bestIdx] = (__fp16)clampf((float)gp[5*GAME_N + bestIdx] + _gameAimDir.z * 7.5f, -15.0f, 15.0f);
            meta[bestIdx].glow = 1.4f;
        }
    }
    ane_unlock_state_fp16(_rayK, true);

    int b = 140 + ((_gameNextBulletSlot++) % 40);
    simd_float3 sp = pPos + _gameAimDir * 0.72f + simd_make_float3(0, 0.12f, 0);
    gp[0*GAME_N+b] = (__fp16)sp.x; gp[1*GAME_N+b] = (__fp16)sp.y; gp[2*GAME_N+b] = (__fp16)sp.z;
    gp[3*GAME_N+b] = (__fp16)(_gameAimDir.x * 16.0f);
    gp[4*GAME_N+b] = (__fp16)(_gameAimDir.y * 16.0f + 0.8f);
    gp[5*GAME_N+b] = (__fp16)(_gameAimDir.z * 16.0f);
    gp[6*GAME_N+b] = (__fp16)0.24f; gp[7*GAME_N+b] = (__fp16)1.3f; gp[8*GAME_N+b] = (__fp16)1.0f;
    meta[b] = {3.0f, 1.4f, 0.0f, (float)b * 0.1f, {1.0f, 0.55f, 0.10f, 1.0f}};
    ane_unlock_state_fp16(_gameK, false);
    _screenShake = 0.008f;
}

- (void)clearBlastFloor {
    if (!_blastK) return;
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_blastK, false);
    memset(p, 0, ane_state_elem_count(_blastK) * sizeof(__fp16));
    ane_unlock_state_fp16(_blastK, false);
}

- (void)injectFloorBlastAtX:(float)wx z:(float)wz halfArena:(float)ha power:(float)power radius:(int)rad {
    if (!_blastK) return;
    [self flushAsyncLanesForEdit];
    int gx = (int)clampf(((wx + ha) / (2.0f * ha)) * WS, 4, WS - 5);
    int gy = (int)clampf(((wz + ha) / (2.0f * ha)) * WS, 4, WS - 5);
    __fp16 *p = ane_lock_state_fp16(_blastK, false);
    float inv2s2 = 1.0f / (float)(rad * rad * 0.45f);
    for (int dy = -rad; dy <= rad; dy++) for (int dx = -rad; dx <= rad; dx++) {
        int x = gx + dx, y = gy + dy;
        if (x < 4 || x >= WS - 4 || y < 4 || y >= WS - 4) continue;
        float r2 = (float)(dx*dx + dy*dy); if (r2 > (float)(rad*rad)) continue;
        float g = expf(-r2 * inv2s2); int idx = y * WS + x;
        p[0*WS*WS+idx] = (__fp16)clampf((float)p[0*WS*WS+idx] + power * g, -10.0f, 10.0f);
        p[1*WS*WS+idx] = (__fp16)clampf((float)p[1*WS*WS+idx] + power * 0.85f * g, -10.0f, 10.0f);
        p[3*WS*WS+idx] = (__fp16)clampf((float)p[3*WS*WS+idx] + power * 0.78f * g, 0.0f, 6.0f);
        p[4*WS*WS+idx] = (__fp16)clampf((float)p[4*WS*WS+idx] + power * 0.48f * g, 0.0f, 6.0f);
        p[5*WS*WS+idx] = (__fp16)clampf((float)p[5*WS*WS+idx] + power * 0.70f * g, 0.0f, 6.0f);
    }
    ane_unlock_state_fp16(_blastK, false);
}

- (void)load3DCityScene:(int)sceneId {
    [self flushAsyncLanesForEdit];
    [self clearBlastFloor];
    ANEKernel *rk = _cityK;
    __fp16 *p = ane_lock_state_fp16(rk, false);
    memset(p, 0, ane_state_elem_count(rk) * sizeof(__fp16));
    BodyMeta3D *meta = (BodyMeta3D *)_cityMetaBuf.contents;
    for (int i = 0; i < CITY_N; i++) meta[i] = {0, 0, 0, (float)((i*73+17)%100)/100.0f, {0.6f,0.4f,0.3f,1}};

    int idx = 0;
    auto addB = [&](float x, float y, float z, float vx, float vy, float vz, float r, float invM, float type, simd_float4 col) {
        if (idx >= CITY_N) return;
        p[0*CITY_N+idx] = (__fp16)x;  p[1*CITY_N+idx] = (__fp16)y;  p[2*CITY_N+idx] = (__fp16)z;
        p[3*CITY_N+idx] = (__fp16)vx; p[4*CITY_N+idx] = (__fp16)vy; p[5*CITY_N+idx] = (__fp16)vz;
        p[6*CITY_N+idx] = (__fp16)r;  p[7*CITY_N+idx] = (__fp16)invM;
        meta[idx].shapeType = type; meta[idx].color = col; meta[idx].glow = (type > 2.5f) ? 1.1f : 0.0f;
        idx++;
    };

    const simd_float4 glassA  = {0.26f, 0.56f, 0.78f, 1.0f};
    const simd_float4 steelB  = {0.38f, 0.44f, 0.52f, 1.0f};
    const simd_float4 brickA  = {0.72f, 0.36f, 0.25f, 1.0f};
    const simd_float4 brickB  = {0.58f, 0.30f, 0.22f, 1.0f};
    const simd_float4 sandA   = {0.74f, 0.64f, 0.46f, 1.0f};
    const simd_float4 stoneA  = {0.48f, 0.50f, 0.54f, 1.0f};
    const simd_float4 pillarC = {0.24f, 0.30f, 0.38f, 1.0f};
    const simd_float4 boulder = {0.44f, 0.41f, 0.39f, 1.0f};
    const simd_float4 meteor  = {1.00f, 0.42f, 0.10f, 1.0f};

    auto buildHollowTower = [&](float cx, float cz, int wX, int wZ, int floors, float br, simd_float4 c1, simd_float4 c2) {
        float st = br * 2.03f;
        for (int f = 0; f < floors; f++) {
            float y = -2.5f + br + f * st;
            for (int ix = 0; ix < wX; ix++) for (int iz = 0; iz < wZ; iz++) {
                if (ix == 0 || ix == wX - 1 || iz == 0 || iz == wZ - 1 || f == floors - 1) {
                    float x = cx + (ix - (wX - 1) * 0.5f) * st;
                    float z = cz + (iz - (wZ - 1) * 0.5f) * st;
                    addB(x, y, z, 0,0,0, br, 1.0f, 0.0f, ((f + ix + iz) & 1) ? c1 : c2);
                }
            }
        }
    };

    if (sceneId == 0) {
        float br = 0.23f;
        buildHollowTower(-3.1f, -2.7f, 4, 4, 10, br, glassA, steelB);
        buildHollowTower(+3.1f, -2.7f, 4, 4, 10, br, sandA, stoneA);
        buildHollowTower(0.0f, -0.2f, 5, 5, 7, br, brickA, stoneA);
        buildHollowTower(-3.1f, +2.6f, 4, 3, 7, br, brickA, brickB);
        buildHollowTower(+3.1f, +2.6f, 4, 3, 8, br, steelB, glassA);
        buildHollowTower(0.0f, -3.5f, 3, 3, 9, br, stoneA, sandA);
        buildHollowTower(-1.4f, +3.3f, 2, 2, 7, br, brickB, stoneA);
        buildHollowTower(+1.4f, +3.3f, 2, 2, 7, br, brickB, stoneA);
        for (int pI = -1; pI <= 1; pI += 2) {
            for (int r = 0; r < 3; r++)
                addB(pI * 0.65f, -2.5f + br + r * br * 2.03f, +3.3f, 0,0,0, br, 0.0f, 2.0f, pillarC);
        }
        for (int bx = -2; bx <= 2; bx++) {
            addB(bx * 0.46f, -2.5f + br + 3 * br * 2.03f, +3.3f, 0,0,0, br, 1.0f, 0.0f, sandA);
            addB(bx * 0.46f, -2.5f + br + 4 * br * 2.03f, +3.3f, 0,0,0, br, 1.0f, 0.0f, brickA);
        }
        for (int row = 0; row < 4; row++) {
            float y = -2.5f + br + row * br * 2.03f;
            for (int k = -2; k <= 2; k++) {
                addB(-4.7f, y, k * 0.48f, 0,0,0, br, 1.0f, 0.0f, stoneA);
                addB(+4.7f, y, k * 0.48f, 0,0,0, br, 1.0f, 0.0f, stoneA);
            }
        }
        addB(-4.8f, +0.4f, -0.2f, +10.5f, 1.0f, 0.2f, 0.58f, 0.14f, 1.0f, boulder);
        addB(+4.8f, +0.9f, -2.6f, -10.0f, 0.8f, 0.1f, 0.55f, 0.14f, 3.0f, meteor);
        [self injectFloorBlastAtX:0.0f z:-0.2f halfArena:5.5f power:7.0f radius:14];
    } else {
        for (int s = 0; s < 6; s++) {
            float z = -4.2f + s * 0.78f;
            float y = +1.9f - s * 0.62f;
            for (int lane = -4; lane <= 4; lane++) addB(lane * 0.78f, y, z, 0,0,0, 0.39f, 0.0f, 2.0f, pillarC);
        }
        float br = 0.23f;
        for (int tx = -2; tx <= 2; tx++) {
            buildHollowTower(tx * 1.75f, +2.6f, 3, 3, 7, br, (tx & 1) ? brickA : sandA, stoneA);
        }
        for (int b = 0; b < 40; b++) {
            float bx = -3.4f + (b % 8) * 0.96f;
            float by = +2.8f + (b / 8) * 0.85f;
            float bz = -4.2f + (b / 8) * 0.35f;
            addB(bx, by, bz, 0, -1.2f, +3.2f, 0.42f + (b % 3) * 0.05f, 0.18f, 1.0f, boulder);
        }
    }

    _nextCityProjectileSlot = std::min(idx, CITY_N - 96);
    ane_unlock_state_fp16(rk, false);
}

- (void)triggerCityAirstrike {
    [self flushAsyncLanesForEdit];
    ANEKernel *rk = _cityK;
    __fp16 *p = ane_lock_state_fp16(rk, false);
    BodyMeta3D *meta = (BodyMeta3D *)_cityMetaBuf.contents;
    int avail = std::max(1, CITY_N - _nextCityProjectileSlot);
    for (int k = 0; k < 16; k++) {
        int i = _nextCityProjectileSlot + ((_frameCounter * 7 + k) % avail);
        float x = -3.8f + (float)((k * 43 + _frameCounter * 11) % 76) * 0.10f;
        float z = -3.6f + (float)((k * 61 + _frameCounter * 17) % 72) * 0.10f;
        p[0*CITY_N+i] = (__fp16)x; p[1*CITY_N+i] = (__fp16)(4.2f + (k % 4) * 0.45f); p[2*CITY_N+i] = (__fp16)z;
        p[3*CITY_N+i] = (__fp16)((k & 1) ? 1.8f : -1.8f); p[4*CITY_N+i] = (__fp16)-11.5f; p[5*CITY_N+i] = (__fp16)0.5f;
        p[6*CITY_N+i] = (__fp16)(0.48f + (k % 3) * 0.06f);
        p[7*CITY_N+i] = (__fp16)0.12f;
        meta[i].shapeType = 3.0f; meta[i].color = {1.0f, 0.42f, 0.10f, 1.0f}; meta[i].glow = 1.4f;
        [self injectFloorBlastAtX:x z:z halfArena:5.5f power:6.5f radius:10];
    }
    ane_unlock_state_fp16(rk, false);
    _screenShake = 0.015f;
}

- (void)triggerCityMegaNuke {
    if (_mode == MODE_CITY_1024 && _cityK) {
        _cityCmd[2] = 0.0f; _cityCmd[3] = -1.6f; _cityCmd[4] = 0.0f;
        _cityCmd[5] = 42.0f; _cityCmd[6] = 0.5f;
        _cityPulseFrames = 2;
        ane_write_cmd_f32(_cityK, _cityCmd, 16);
        [self flushAsyncLanesForEdit];
        [self injectFloorBlastAtX:0.0f z:0.0f halfArena:5.5f power:10.0f radius:28];
        _screenShake = 0.022f;
        return;
    }
    [self flushAsyncLanesForEdit];
    ANEKernel *rk = _ragdollK;
    if (!rk) return;
    int N = RAG_N;
    __fp16 *p = ane_lock_state_fp16(rk, false);
    BodyMeta3D *meta = (BodyMeta3D *)_ragMetaBuf.contents;
    simd_float3 center = {0.0f, -1.6f, 0.0f};
    for (int i = 0; i < N; i++) {
        float r = (float)p[6*N + i], invM = (float)p[7*N + i];
        if (r < 0.01f || invM < 0.001f) continue;
        simd_float3 pos = {(float)p[0*N+i], (float)p[1*N+i], (float)p[2*N+i]};
        simd_float3 d = pos - center;
        float d2 = simd_dot(d, d) + 0.5f;
        float push = fminf(15.0f, (42.0f * (0.45f + 0.65f * invM)) / d2);
        simd_float3 dir = simd_normalize(d + simd_make_float3(0.0f, 0.85f, 0.0f));
        p[3*N+i] = (__fp16)clampf((float)p[3*N+i] + dir.x * push, -15.5f, 15.5f);
        p[4*N+i] = (__fp16)clampf((float)p[4*N+i] + dir.y * push + 3.5f, -15.5f, 15.5f);
        p[5*N+i] = (__fp16)clampf((float)p[5*N+i] + dir.z * push, -15.5f, 15.5f);
        meta[i].glow = fmaxf(meta[i].glow, clampf(4.0f / (d2 + 0.6f), 0.0f, 1.4f));
    }
    ane_unlock_state_fp16(rk, false);
    [self injectFloorBlastAtX:0.0f z:0.0f halfArena:5.5f power:10.0f radius:28];
    _screenShake = 0.022f;
}

- (void)triggerCityEarthquake {
    if (!_cityK) return;
    _cityCmd[7] = 4.5f;
    _cityCmd[8] = (float)_frameCounter * 0.5f;
    _cityPulseFrames = 2;
    ane_write_cmd_f32(_cityK, _cityCmd, 16);
    _screenShake = 0.020f;
}

- (void)fireCityCannonballAt:(NSPoint)pt {
    [self flushAsyncLanesForEdit];
    NSRect b = self.bounds;
    float ndcX = (float)(pt.x / b.size.width) * 2.0f - 1.0f;
    float ndcY = (float)(pt.y / b.size.height) * 2.0f - 1.0f;
    float aspect = (float)(b.size.width / fmax(1.0, b.size.height));
    simd_float3 camPos = {_camDist*cosf(_camPitch)*sinf(_camYaw), _camDist*sinf(_camPitch)-0.4f, _camDist*cosf(_camPitch)*cosf(_camYaw)};
    simd_float3 fwd = simd_normalize(simd_make_float3(0, -0.6f, 0) - camPos);
    simd_float3 right = simd_normalize(simd_cross(fwd, simd_make_float3(0, 1, 0)));
    simd_float3 up = simd_cross(right, fwd);
    float tanHalf = tanf(48.0f * (3.14159f / 180.0f) * 0.5f);
    simd_float3 rayDir = simd_normalize(fwd + right * (ndcX * aspect * tanHalf) + up * (ndcY * tanHalf));
    simd_float3 spawn = camPos + rayDir * fmaxf(1.8f, _camDist - 5.2f);
    spawn.x = clampf(spawn.x, -4.9f, 4.9f); spawn.y = clampf(spawn.y, -1.8f, 4.4f); spawn.z = clampf(spawn.z, -4.9f, 4.9f);

    ANEKernel *rk = _cityK;
    __fp16 *p = ane_lock_state_fp16(rk, false);
    BodyMeta3D *meta = (BodyMeta3D *)_cityMetaBuf.contents;
    int i = _nextCityProjectileSlot + (_frameCounter % std::max(1, CITY_N - _nextCityProjectileSlot));
    p[0*CITY_N+i] = (__fp16)spawn.x; p[1*CITY_N+i] = (__fp16)spawn.y; p[2*CITY_N+i] = (__fp16)spawn.z;
    p[3*CITY_N+i] = (__fp16)(rayDir.x * 14.5f); p[4*CITY_N+i] = (__fp16)(rayDir.y * 14.5f + 1.4f); p[5*CITY_N+i] = (__fp16)(rayDir.z * 14.5f);
    p[6*CITY_N+i] = (__fp16)0.54f; p[7*CITY_N+i] = (__fp16)0.12f;
    meta[i].shapeType = 3.0f; meta[i].color = {1.0f, 0.42f, 0.10f, 1.0f}; meta[i].glow = 1.4f;
    ane_unlock_state_fp16(rk, false);
    [self injectFloorBlastAtX:spawn.x z:spawn.z halfArena:5.5f power:5.0f radius:8];
}

- (void)toggleGravityMode {
    _zeroGravity = !_zeroGravity;
    _cityCmd[0] = _zeroGravity ? 0.0f : -9.8f;
    if (_cityK) {
        [self flushAsyncLanesForEdit];
        ane_write_cmd_f32(_cityK, _cityCmd, 16);
    } else {
        [self loadModeAsync:MODE_CITY_1024 then:nil];
    }
}

- (void)resetVFX262kAndHair {
    [self flushAsyncLanesForEdit];
    __fp16 *pp = ane_lock_state_fp16(_part262kK, false);
    const size_t plane = (size_t)PART_S * PART_S;
    for (int b = 0; b < PART_BATCH; b++) {
        __fp16 *bp = pp + (size_t)b * 6 * plane;
        for (size_t i = 0; i < plane; i++) {
            float ang = (float)((i + b * 509) & 2047) * (6.283185f / 2048.0f);
            float rad = 0.35f + (float)((i >> 11) & 127) * (4.4f / 128.0f);
            bp[0*plane+i] = (__fp16)(cosf(ang)*rad);
            bp[1*plane+i] = (__fp16)(-2.1f + (float)((i + b * 17) % 53)*0.09f);
            bp[2*plane+i] = (__fp16)(sinf(ang)*rad);
            bp[3*plane+i] = (__fp16)(-sinf(ang)*1.8f);
            bp[4*plane+i] = (__fp16)(0.7f + (float)(i % 13)*0.12f);
            bp[5*plane+i] = (__fp16)(cosf(ang)*1.8f);
        }
    }
    ane_unlock_state_fp16(_part262kK, false);

    __fp16 *hp = ane_lock_state_fp16(_hair512K, false);
    memset(hp, 0, ane_state_elem_count(_hair512K) * sizeof(__fp16));
    const int stride = HAIR_S * HAIR_L;
    for (int y = 0; y < HAIR_L; y++) for (int x = 0; x < HAIR_S; x++) {
        hp[6*stride + y*HAIR_S + x] = (__fp16)(y == 0 ? 0.0f : 1.0f);
        if (y > 0) {
            hp[0*stride + y*HAIR_S + x] = (__fp16)(0.35f * sinf(x * 0.15f + y * 0.14f));
            hp[2*stride + y*HAIR_S + x] = (__fp16)(0.35f * cosf(x * 0.13f - y * 0.12f));
        }
    }
    ane_unlock_state_fp16(_hair512K, false);
}

- (void)resetRagdolls3D {
    [self flushAsyncLanesForEdit];
    if (_mode == MODE_RAGDOLLS_3D) [self clearBlastFloor];
    __fp16 *p = ane_lock_state_fp16(_ragdollK, false);
    BodyMeta3D *meta = (BodyMeta3D *)_ragMetaBuf.contents;
    const simd_float3 offs[8] = {
        {0, 0.78f, 0}, {0, 0.36f, 0}, {0, -0.34f, 0},
        {-0.52f, 0.30f, 0}, {+0.52f, 0.30f, 0},
        {-0.26f, -0.96f, 0}, {+0.26f, -0.96f, 0}, {0, 0.02f, 0}
    };
    const float rads[8] = {0.20f, 0.22f, 0.20f, 0.14f, 0.14f, 0.15f, 0.15f, 0.18f};
    for (int r = 0; r < RAG_CNT; r++) {
        float cx = -3.2f + (r % 8) * 0.92f;
        float cz = -2.0f + ((r / 8) % 4) * 1.35f;
        float cy = +0.8f + (r % 4) * 0.75f;
        float hue = (float)(r % 6) / 6.0f;
        simd_float4 bodyCol = {0.35f + 0.6f * hue, 0.78f - 0.3f * hue, 0.95f - 0.5f * hue, 1.0f};
        for (int j = 0; j < 8; j++) {
            int i = r * 8 + j;
            p[0*RAG_N+i] = (__fp16)(cx + offs[j].x); p[1*RAG_N+i] = (__fp16)(cy + offs[j].y); p[2*RAG_N+i] = (__fp16)(cz + offs[j].z);
            p[3*RAG_N+i] = (__fp16)(sinf(r * 1.7f) * 1.8f); p[4*RAG_N+i] = (__fp16)-0.5f; p[5*RAG_N+i] = (__fp16)(cosf(r * 2.1f) * 1.8f);
            p[6*RAG_N+i] = (__fp16)rads[j]; p[7*RAG_N+i] = (__fp16)1.0f;
            meta[i] = {1.0f, (j == 0) ? 0.35f : 0.0f, 0.0f, (float)i * 0.11f, (j == 0) ? simd_make_float4(1.0f, 0.85f, 0.35f, 1.0f) : bodyCol};
        }
    }
    ane_unlock_state_fp16(_ragdollK, false);
}

- (void)resetNBodyGalaxies {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_nbodyK, false);
    memset(p, 0, ane_state_elem_count(_nbodyK) * sizeof(__fp16));
    for (int g = 0; g < 2; g++) {
        int base = g * 256;
        simd_float3 ctr = (g == 0) ? simd_make_float3(-2.3f, 0.35f, -0.6f) : simd_make_float3(+2.3f, -0.35f, +0.6f);
        simd_float3 bulkV = (g == 0) ? simd_make_float3(+0.75f, -0.10f, +0.42f) : simd_make_float3(-0.75f, +0.10f, -0.42f);
        p[0*NBODY_N+base] = (__fp16)ctr.x; p[1*NBODY_N+base] = (__fp16)ctr.y; p[2*NBODY_N+base] = (__fp16)ctr.z;
        p[3*NBODY_N+base] = (__fp16)bulkV.x; p[4*NBODY_N+base] = (__fp16)bulkV.y; p[5*NBODY_N+base] = (__fp16)bulkV.z;
        p[6*NBODY_N+base] = (__fp16)6.5f;
        for (int k = 1; k < 256; k++) {
            int i = base + k;
            float r = 0.35f + 2.2f * sqrtf((float)k / 256.0f);
            float ang = (float)k * 0.45f + (g ? 1.5f : 0.0f);
            float tilt = (g == 0) ? 0.35f : -0.45f;
            float lx = cosf(ang) * r, lz = sinf(ang) * r, ly = sinf(ang * 2.0f) * 0.14f + lz * tilt;
            float vOrb = sqrtf(0.95f * 6.5f / (r + 0.35f));
            float lvx = -sinf(ang) * vOrb, lvz = cosf(ang) * vOrb, lvy = lvz * tilt;
            p[0*NBODY_N+i] = (__fp16)(ctr.x + lx); p[1*NBODY_N+i] = (__fp16)(ctr.y + ly); p[2*NBODY_N+i] = (__fp16)(ctr.z + lz);
            p[3*NBODY_N+i] = (__fp16)(bulkV.x + lvx); p[4*NBODY_N+i] = (__fp16)(bulkV.y + lvy); p[5*NBODY_N+i] = (__fp16)(bulkV.z + lvz);
            p[6*NBODY_N+i] = (__fp16)0.04f;
        }
    }
    ane_unlock_state_fp16(_nbodyK, false);
}

- (void)resetFluidJets {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_fluidK, false);
    memset(p, 0, ane_state_elem_count(_fluidK) * sizeof(__fp16));
    for (int dy = -12; dy <= 12; dy++) for (int dx = -12; dx <= 12; dx++) {
        if (dx*dx + dy*dy > 144) continue;
        float g = expf(-(dx*dx + dy*dy) / 55.0f);
        int iL = (128 + dy) * WS + (64 + dx);
        p[0*WS*WS+iL] = (__fp16)(2.1f * g); p[4*WS*WS+iL] = (__fp16)(2.4f * g); p[5*WS*WS+iL] = (__fp16)(3.0f * g);
        int iR = (128 + dy) * WS + (192 + dx);
        p[0*WS*WS+iR] = (__fp16)(-2.1f * g); p[3*WS*WS+iR] = (__fp16)(3.0f * g); p[4*WS*WS+iR] = (__fp16)(0.9f * g);
    }
    ane_unlock_state_fp16(_fluidK, false);
}

- (void)dropSoftBodyJelly {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_softBodyK, false);
    memset(p, 0, ane_state_elem_count(_softBodyK) * sizeof(__fp16));
    for (int z = 0; z < 8; z++) for (int y = 0; y < 8; y++) for (int x = 0; x < 32; x++) {
        int c = y * 32 + x;
        p[(8 + z)*256 + c]  = (__fp16)(1.9f + 0.25f * sinf((float)x * 0.18f));
        p[(32 + z)*256 + c] = (__fp16)(-1.8f);
        p[(24 + z)*256 + c] = (__fp16)(0.8f * ((float)y - 3.5f) * 0.25f);
    }
    ane_unlock_state_fp16(_softBodyK, false);
}

- (void)resetCloth:(BOOL)pinned {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_clothK, false);
    memset(p, 0, ane_state_elem_count(_clothK) * sizeof(__fp16));
    for (int y = 0; y < CN; y++) for (int x = 0; x < CN; x++) {
        bool pin = pinned && (y == 0) && (x == 0 || x == CN-1 || x == CN/4 || x == CN/2 || x == (3*CN)/4);
        p[6*CN*CN + y*CN + x] = (__fp16)(pin ? 0.0f : 1.0f);
        p[2*CN*CN + y*CN + x] = (__fp16)(pin ? 0.0f : 0.25f * sinf(x*0.25f)*sinf(y*0.15f));
    }
    ane_unlock_state_fp16(_clothK, false);
}

- (void)applyWavePreset {
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_waveK, false);
    memset(p, 0, ane_state_elem_count(_waveK) * sizeof(__fp16));
    for (int y = 0; y < WS; y++) for (int x = 0; x < WS; x++) {
        bool wall = (x < 2 || x >= WS-2 || y < 2 || y >= WS-2) || ((x >= 125 && x <= 130) && !((y >= 98 && y <= 112) || (y >= 144 && y <= 158)));
        p[2*WS*WS + y*WS + x] = (__fp16)(wall ? 0.0f : 1.0f);
    }
    for (int dy = -6; dy <= 6; dy++) for (int dx = -6; dx <= 6; dx++) {
        __fp16 v = (__fp16)(2.4f * expf(-(dx*dx+dy*dy)/8.0f));
        p[0*WS*WS + (128+dy)*WS + (72+dx)] = v; p[1*WS*WS + (128+dy)*WS + (72+dx)] = v;
    }
    ane_unlock_state_fp16(_waveK, false);
}

- (void)load2DBlastPreset {
    [self flushAsyncLanesForEdit];
    if (_mode == MODE_BLAST_2D && _blastK) {
        __fp16 *p = ane_lock_state_fp16(_blastK, false);
        memset(p, 0, ane_state_elem_count(_blastK) * sizeof(__fp16));
        __fp16 *hp = p + 2 * WS * WS;
        for (int i = 0; i < WS; i++) for (int t = 0; t < 3; t++) {
            hp[t*WS+i] = (__fp16)10.0f; hp[(WS-1-t)*WS+i] = (__fp16)10.0f;
            hp[i*WS+t] = (__fp16)10.0f; hp[i*WS+(WS-1-t)] = (__fp16)10.0f;
        }
        auto rect = [&](int x0, int y0, int x1, int y1, float s) {
            for (int y = std::max(3,y0); y <= std::min(WS-4,y1); y++)
                for (int x = std::max(3,x0); x <= std::min(WS-4,x1); x++) hp[y*WS+x] = (__fp16)s;
        };
        rect(30,212,226,232,2.1f); rect(46,108,58,212,1.25f); rect(198,108,210,212,1.25f);
        rect(86,134,96,212,1.15f); rect(160,134,170,212,1.15f); rect(82,130,174,140,1.20f); rect(118,66,138,130,1.45f);
        ane_unlock_state_fp16(_blastK, false);
    }
    __fp16 *rp = ane_lock_state_fp16(_shrap2DK, false);
    float *gl = (float *)_glow2DBuf.contents;
    for (int i = 0; i < SHRAP_N; i++) {
        rp[0*SHRAP_N+i] = (__fp16)(-3.4f + (i%32)*(6.8f/31.0f)); rp[1*SHRAP_N+i] = (__fp16)(-3.6f + (i/32)*0.28f);
        rp[2*SHRAP_N+i] = (__fp16)0; rp[3*SHRAP_N+i] = (__fp16)0; gl[i] = 0;
    }
    ane_unlock_state_fp16(_shrap2DK, false);
}

- (void)resetVehiclesScene {
    if (!_vehK) return;
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_vehK, false);
    memset(p, 0, ane_state_elem_count(_vehK) * sizeof(__fp16));
    for (int i = 0; i < VEH_N; i++) {
        float row = (float)(i / 4), col = (float)(i % 4) - 1.5f;
        p[0*VEH_N+i] = (__fp16)(col * 2.8f);
        p[1*VEH_N+i] = (__fp16)-1.65f;
        p[2*VEH_N+i] = (__fp16)(4.8f - row * 2.4f);
        p[9*VEH_N+i] = (__fp16)1.0f;
        p[13*VEH_N+i] = (__fp16)((i == 0) ? 0.0f : 0.45f);
        p[14*VEH_N+i] = (__fp16)((i == 0) ? 0.0f : ((i & 1) ? 0.28f : -0.28f));
    }
    p[0*VEH_N+0] = (__fp16)0.0f; p[1*VEH_N+0] = (__fp16)-1.65f; p[2*VEH_N+0] = (__fp16)5.2f;
    p[13*VEH_N+0] = (__fp16)0.85f; p[14*VEH_N+0] = (__fp16)0.0f;
    ane_unlock_state_fp16(_vehK, false);
}

- (void)resetJointBridgeScene {
    if (!_jointK) return;
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_jointK, false);
    memset(p, 0, ane_state_elem_count(_jointK) * sizeof(__fp16));
    BodyMeta3D *meta = (BodyMeta3D *)_jointMetaBuf.contents;
    for (int i = 0; i < JNT_N; i++) {
        p[1*JNT_N+i] = (__fp16)-50.0f;
        meta[i] = {1.0f, 0.0f, 0.0f, (float)i*0.1f, {0.75f, 0.55f, 0.30f, 1}};
    }
    for (int i = 0; i < 12; i++) {
        p[0*JNT_N+i] = (__fp16)(-3.025f + i * 0.55f);
        p[1*JNT_N+i] = (__fp16)0.35f;
        p[2*JNT_N+i] = (__fp16)0.0f;
        p[6*JNT_N+i] = (__fp16)0.20f;
        p[7*JNT_N+i] = (__fp16)((i == 0 || i == 11) ? 0.0f : 1.0f);
        meta[i] = {1.0f, (i==0||i==11)?0.6f:0.15f, 0, 0, (i==0||i==11)?simd_make_float4(0.20f,0.92f,0.98f,1):simd_make_float4(0.86f,0.62f,0.28f,1)};
    }
    for (int c = 0; c < 2; c++) {
        int base = 16 + c * 8;
        float cx = (c == 0) ? -2.2f : +2.2f;
        for (int k = 0; k < 8; k++) {
            p[0*JNT_N+base+k] = (__fp16)(cx + k * 0.22f);
            p[1*JNT_N+base+k] = (__fp16)(2.4f - k * 0.35f);
            p[2*JNT_N+base+k] = (__fp16)-2.2f;
            p[6*JNT_N+base+k] = (__fp16)(k == 7 ? 0.34f : 0.16f);
            p[7*JNT_N+base+k] = (__fp16)(k == 0 ? 0.0f : 1.0f);
            meta[base+k] = {1.0f, (k==7)?0.65f:0.1f, 0, 0, (k==7)?simd_make_float4(1.0f,0.42f,0.16f,1):simd_make_float4(0.65f,0.72f,0.82f,1)};
        }
    }
    for (int b = 0; b < 6; b++) {
        int s = 36 + b;
        p[0*JNT_N+s] = (__fp16)(-1.5f + b * 0.60f); p[1*JNT_N+s] = (__fp16)(1.5f + (b%3)*0.55f); p[2*JNT_N+s] = (__fp16)0.0f;
        p[6*JNT_N+s] = (__fp16)0.30f; p[7*JNT_N+s] = (__fp16)0.8f;
        meta[s] = {1.0f, 0.45f, 0, 0, simd_make_float4(0.95f, 0.32f, 0.48f, 1)};
    }
    ane_unlock_state_fp16(_jointK, false);
}

- (void)resetNeuralSDFScene {
    if (!_nsdfK) return;
    [self flushAsyncLanesForEdit];
    _nsdfDropSeed++;
    float phase = (float)_nsdfDropSeed * 1.13f;
    __fp16 *p = ane_lock_state_fp16(_nsdfK, false);
    memset(p, 0, ane_state_elem_count(_nsdfK) * sizeof(__fp16));
    for (int i = 0; i < NSDF_N; i++) {
        float ang = (float)i * 2.39996f + phase;
        float rad = 0.7f + 3.9f * sqrtf((float)(i + 1) / (float)NSDF_N);
        float px = cosf(ang) * rad;
        float pz = sinf(ang) * rad;
        p[0*NSDF_N+i] = (__fp16)px;
        p[1*NSDF_N+i] = (__fp16)(0.9f + (float)((i + _nsdfDropSeed * 3) % 9) * 0.34f);
        p[2*NSDF_N+i] = (__fp16)pz;
        p[3*NSDF_N+i] = (__fp16)(-sinf(ang) * 1.25f - px * 0.18f);
        p[4*NSDF_N+i] = (__fp16)(-0.4f);
        p[5*NSDF_N+i] = (__fp16)(cosf(ang) * 1.25f - pz * 0.18f);
        p[6*NSDF_N+i] = (__fp16)(0.16f + (float)(i % 3) * 0.03f);
        p[7*NSDF_N+i] = (__fp16)1.0f;
    }
    ane_unlock_state_fp16(_nsdfK, false);
}

- (void)resetXPBDSkyscraper {
    if (!_xpbdK) return;
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_xpbdK, false);
    memset(p, 0, ane_state_elem_count(_xpbdK) * sizeof(__fp16));
    BodyMeta3D *meta = (BodyMeta3D *)_xpbdMetaBuf.contents;
    for (int i = 0; i < XPBD_N; i++) {
        p[1*XPBD_N+i] = (__fp16)-50.0f;
        meta[i] = {0.0f, 0.0f, 0.0f, (float)i * 0.17f, {0.55f, 0.62f, 0.72f, 1}};
    }
    const float sp = 1.05f, baseY = -2.28f;
    const float tx[2] = {-1.55f, +1.55f};
    auto nodeIdx = [](int tower, int fl, int c) { return tower * 24 + fl * 4 + c; };
    for (int t = 0; t < 2; t++) {
        for (int fl = 0; fl < 6; fl++) {
            float y = baseY + fl * sp;
            for (int c = 0; c < 4; c++) {
                int id = nodeIdx(t, fl, c);
                float x = tx[t] + ((c & 1) ? 0.5f * sp : -0.5f * sp);
                float z = ((c & 2) ? 0.5f * sp : -0.5f * sp);
                p[0*XPBD_N+id] = (__fp16)x; p[1*XPBD_N+id] = (__fp16)y; p[2*XPBD_N+id] = (__fp16)z;
                p[6*XPBD_N+id] = (__fp16)0.22f;
                p[7*XPBD_N+id] = (__fp16)(fl == 0 ? 0.0f : 1.0f);
                simd_float4 col = (fl == 0) ? simd_make_float4(0.32f, 0.85f, 0.96f, 1)
                                : (fl == 5) ? simd_make_float4(1.0f, 0.52f, 0.22f, 1)
                                : simd_make_float4(0.68f + fl * 0.04f, 0.74f, 0.84f, 1);
                meta[id] = {0.0f, (fl == 0) ? 0.35f : 0.12f, 0, 0, col};
            }
        }
    }
    int beamCount = 0;
    auto addBeam = [&](int a, int b) {
        float dx = (float)p[0*XPBD_N+a] - (float)p[0*XPBD_N+b];
        float dy = (float)p[1*XPBD_N+a] - (float)p[1*XPBD_N+b];
        float dz = (float)p[2*XPBD_N+a] - (float)p[2*XPBD_N+b];
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        p[(10 + a)*XPBD_N + b] = (__fp16)d;
        p[(10 + b)*XPBD_N + a] = (__fp16)d;
        beamCount++;
    };
    const int ring[4][2] = {{0,1},{1,3},{3,2},{2,0}};
    for (int t = 0; t < 2; t++) {
        for (int fl = 0; fl < 6; fl++) {
            for (int e = 0; e < 4; e++) addBeam(nodeIdx(t, fl, ring[e][0]), nodeIdx(t, fl, ring[e][1]));
            addBeam(nodeIdx(t, fl, 0), nodeIdx(t, fl, 3));
            addBeam(nodeIdx(t, fl, 1), nodeIdx(t, fl, 2));
            if (fl + 1 < 6) {
                for (int c = 0; c < 4; c++) addBeam(nodeIdx(t, fl, c), nodeIdx(t, fl+1, c));
                for (int e = 0; e < 4; e++) addBeam(nodeIdx(t, fl, ring[e][0]), nodeIdx(t, fl+1, ring[e][1]));
            }
        }
    }
    addBeam(nodeIdx(0, 3, 1), nodeIdx(1, 3, 0));
    addBeam(nodeIdx(0, 3, 3), nodeIdx(1, 3, 2));
    addBeam(nodeIdx(0, 4, 1), nodeIdx(1, 4, 0));
    addBeam(nodeIdx(0, 4, 3), nodeIdx(1, 4, 2));
    addBeam(nodeIdx(0, 3, 1), nodeIdx(1, 4, 0));
    addBeam(nodeIdx(0, 4, 1), nodeIdx(1, 3, 0));
    ane_unlock_state_fp16(_xpbdK, false);
    _xpbdIntactBonds = beamCount;
    _xpbdSnappedBonds = 0;
    if (_mode == MODE_XPBD_DESTR) [self clearBlastFloor];
}

- (void)detonateXPBDTower:(float)bx z:(float)bz {
    if (!_xpbdK) return;
    [self flushAsyncLanesForEdit];
    __fp16 *p = ane_lock_state_fp16(_xpbdK, false);
    BodyMeta3D *meta = (BodyMeta3D *)_xpbdMetaBuf.contents;
    for (int i = 0; i < 48; i++) {
        float invm = (float)p[7*XPBD_N+i];
        if (invm < 0.01f) continue;
        float x = (float)p[0*XPBD_N+i], y = (float)p[1*XPBD_N+i], z = (float)p[2*XPBD_N+i];
        float dx = x - bx, dy = y - (-1.2f), dz = z - bz;
        float d2 = dx*dx + dy*dy + dz*dz + 0.18f;
        if (d2 < 7.5f) {
            float imp = 15.0f / d2;
            float invD = 1.0f / sqrtf(d2);
            p[3*XPBD_N+i] = (__fp16)((float)p[3*XPBD_N+i] + dx * invD * imp);
            p[4*XPBD_N+i] = (__fp16)((float)p[4*XPBD_N+i] + (dy * invD + 0.35f) * imp * 0.7f);
            p[5*XPBD_N+i] = (__fp16)((float)p[5*XPBD_N+i] + dz * invD * imp);
            meta[i].glow = 1.0f;
            meta[i].color = simd_make_float4(1.0f, 0.38f, 0.14f, 1.0f);
        }
    }
    ane_unlock_state_fp16(_xpbdK, false);
    [self injectFloorBlastAtX:bx z:bz halfArena:6.0f power:9.5f radius:20];
    _screenShake = 0.014f;
}

- (void)stepAndPresent {
    uint64_t now = mach_absolute_time();
    double frameMs = (double)(now - _lastFrameTime) * _tb.numer / _tb.denom / 1e6;
    _lastFrameTime = now;
    if (frameMs > 1.0 && frameMs < 200.0) _smoothedFps = _smoothedFps * 0.90 + (1000.0 / frameMs) * 0.10;
    float timeSec = (float)((double)(now - _startTime) * _tb.numer / _tb.denom / 1e9);
    if (_screenShake > 0.0004f) _screenShake *= 0.86f; else _screenShake = 0.0f;

    if (![self isModeLoaded:_mode]) {
        @autoreleasepool {
            id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
            if (drawable) {
                MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = drawable.texture;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.032, 0.042, 0.072, 1.0);
                id<MTLCommandBuffer> cb = [_cmdQ commandBuffer];
                id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];
                [enc endEncoding];
                [cb presentDrawable:drawable];
                [cb commit];
            }
        }
        [CATransaction begin]; [CATransaction setDisableActions:YES];
        _overlayTop.string = @"COMPILING SOLVER DIRECTLY ONTO APPLE NEURAL ENGINE SILICON (NON-BLOCKING BACKGROUND THREAD)...";
        [CATransaction commit];
        _frameCounter++;
        return;
    }

    if (!_paused && _mode == MODE_FLUID_NS && (_frameCounter % 3 == 0)) {
        [self flushAsyncLanesForEdit];
        __fp16 *fp = ane_lock_state_fp16(_fluidK, false);
        float ph = timeSec * 1.8f;
        int cy1 = 128 + (int)(sinf(ph) * 44.0f), cy2 = 128 - (int)(sinf(ph) * 44.0f);
        for (int dy = -6; dy <= 6; dy++) for (int dx = -6; dx <= 6; dx++) {
            if (dx*dx + dy*dy > 36) continue;
            float g = expf(-(dx*dx + dy*dy) / 18.0f);
            int i1 = (cy1 + dy)*WS + (26 + dx), i2 = (cy2 + dy)*WS + (230 + dx);
            fp[0*WS*WS+i1] = (__fp16)(2.0f * g); fp[4*WS*WS+i1] = (__fp16)(2.0f * g); fp[5*WS*WS+i1] = (__fp16)(3.0f * g);
            fp[0*WS*WS+i2] = (__fp16)(-2.0f * g); fp[3*WS*WS+i2] = (__fp16)(3.0f * g); fp[4*WS*WS+i2] = (__fp16)(0.85f * g);
        }
        ane_unlock_state_fp16(_fluidK, false);
    }

    _frameWaitsLane0 = NO;
    _frameWaitsLane1 = NO;
    if (!_paused) {
        char err[128] = {0};
        double u0 = 0, u1 = 0;
        auto dispatchAsyncDual = [&](ANEKernel *k0, int s0, ANEKernel *k1, int s1) {
            uint64_t a0 = mach_absolute_time();
            void *gpuEv = (_gpuDoneSeq > 0) ? (__bridge void *)_evGpuDone : NULL;
            uint64_t gpuVal = _gpuDoneSeq;
            if (k0 && s0 > 0) {
                if (ane_step_async_chain_multi(k0, s0, (__bridge void *)_evLane0, &_evSeq0, gpuEv, gpuVal, err, sizeof(err)))
                    _frameWaitsLane0 = YES;
            }
            if (k1 && s1 > 0) {
                if (ane_step_async_chain_multi(k1, s1, (__bridge void *)_evLane1, &_evSeq1, gpuEv, gpuVal, err, sizeof(err)))
                    _frameWaitsLane1 = YES;
            }
            uint64_t a1 = mach_absolute_time();
            _lastAneUs = (double)(a1 - a0) * _tb.numer / _tb.denom / 1000.0;
            _lastDualOverlap = (k0 && k1) ? 2.0 : 1.0;
        };

        if (_mode == MODE_OBB_TORQUE) {
            dispatchAsyncDual(_obbK, 3, _blastK, 1);
        } else if (_mode == MODE_TRIMESH_CAP) {
            [self flushAsyncLanesForEdit];
            __fp16 *cp = ane_lock_state_fp16(_triCapK, false);
            simd_float3 pPos = {(float)cp[0], (float)cp[CAP_N], (float)cp[2*CAP_N]};
            float gnd = (float)cp[9*CAP_N + 0];
            _capGrounded = gnd;
            simd_float3 camFwd = simd_normalize(simd_make_float3(-sinf(_camYaw), 0, -cosf(_camYaw)));
            simd_float3 camRight = simd_make_float3(cosf(_camYaw), 0, -sinf(_camYaw));
            simd_float3 move = {0, 0, 0};
            if (_keyW) move += camFwd; if (_keyS) move -= camFwd;
            if (_keyD) move += camRight; if (_keyA) move -= camRight;
            if (simd_length(move) > 0.01f) {
                move = simd_normalize(move) * 5.2f;
                cp[3*CAP_N+0] = (__fp16)((float)cp[3*CAP_N+0] * 0.82f + move.x * 0.18f);
                cp[5*CAP_N+0] = (__fp16)((float)cp[5*CAP_N+0] * 0.82f + move.z * 0.18f);
            }
            if (_keySpace && gnd > 0.45f) { cp[4*CAP_N+0] = (__fp16)7.8f; _keySpace = NO; }
            ane_unlock_state_fp16(_triCapK, false);

            __fp16 *rp = ane_lock_state_fp16(_rayTriK, false);
            memset(rp, 0, ane_state_elem_count(_rayTriK) * sizeof(__fp16));
            simd_float3 rOrg = pPos + simd_make_float3(0, 0.25f, 0);
            rp[0*256+0]=(__fp16)rOrg.x; rp[1*256+0]=(__fp16)rOrg.y; rp[2*256+0]=(__fp16)rOrg.z;
            rp[3*256+0]=(__fp16)_gameAimDir.x; rp[4*256+0]=(__fp16)_gameAimDir.y; rp[5*256+0]=(__fp16)_gameAimDir.z;
            ane_unlock_state_fp16(_rayTriK, false);

            double wall = ane_step_dual_multi(_triCapK, 2, _rayTriK, 1, &u0, &u1);
            _lastAneUs = wall; _lastDualOverlap = (wall > 1.0) ? ((u0 + u1) / wall) : 1.0;

            struct LaserSeg3D { simd_float4 p0, p1, col; };
            LaserSeg3D *ls = (LaserSeg3D *)_laserBuf.contents;
            const __fp16 *ro = ane_lock_state_fp16(_rayTriK, true);
            float t0 = (float)ro[0], h0 = (float)ro[256];
            _triRayDist = t0; _triRayNY = (float)ro[6*256];
            simd_float3 end0 = (h0 > 0.5f && t0 < 40.0f) ? simd_make_float3((float)ro[2*256], (float)ro[3*256], (float)ro[4*256])
                                                         : (rOrg + _gameAimDir * 14.0f);
            ls[0] = {{rOrg.x, rOrg.y, rOrg.z, 1}, {end0.x, end0.y, end0.z, 1}, (h0 > 0.5f) ? simd_make_float4(0.25f, 1.0f, 0.55f, 1) : simd_make_float4(0.35f, 0.85f, 1.0f, 1)};
            int lc = 1;
            if (h0 > 0.5f && t0 < 40.0f) {
                simd_float3 nrm = {(float)ro[5*256], (float)ro[6*256], (float)ro[7*256]};
                simd_float3 nEnd = end0 + nrm * 0.9f;
                ls[lc++] = {{end0.x, end0.y, end0.z, 1}, {nEnd.x, nEnd.y, nEnd.z, 1}, {1.0f, 0.85f, 0.20f, 1}};
            }
            _gameLaserCount = lc;
            ane_unlock_state_fp16(_rayTriK, true);
        } else if (_mode == MODE_TILED_4096) {
            dispatchAsyncDual(_tiled4096K, 2, _blastK, 1);
        } else if (_mode == MODE_GAMEPLAY_3D) {
            [self flushAsyncLanesForEdit];
            __fp16 *gp = ane_lock_state_fp16(_gameK, false);
            BodyMeta3D *meta = (BodyMeta3D *)_gameMetaBuf.contents;
            simd_float3 pPos = {(float)gp[0], (float)gp[GAME_N], (float)gp[2*GAME_N]};
            float gnd = (float)gp[9*GAME_N + 0];
            _gamePlayerGrounded = gnd;

            simd_float3 camFwd = simd_normalize(simd_make_float3(-sinf(_camYaw), 0, -cosf(_camYaw)));
            simd_float3 camRight = simd_make_float3(cosf(_camYaw), 0, -sinf(_camYaw));
            simd_float3 move = {0, 0, 0};
            if (_keyW) move += camFwd; if (_keyS) move -= camFwd;
            if (_keyD) move += camRight; if (_keyA) move -= camRight;
            if (simd_length(move) > 0.01f) {
                move = simd_normalize(move) * 6.2f;
                gp[3*GAME_N+0] = (__fp16)((float)gp[3*GAME_N+0] * 0.72f + move.x * 0.28f);
                gp[5*GAME_N+0] = (__fp16)((float)gp[5*GAME_N+0] * 0.72f + move.z * 0.28f);
            }
            if (_keySpace && gnd > 0.45f) {
                gp[4*GAME_N+0] = (__fp16)8.2f;
                _keySpace = NO;
            }

            int alive = 0;
            for (int e = 112; e < 128; e++) {
                float r = (float)gp[6*GAME_N + e], hp = (float)gp[8*GAME_N + e];
                if (r > 0.01f) {
                    if (hp <= 0.05f) {
                        gp[1*GAME_N + e] = (__fp16)-50.0f; gp[6*GAME_N + e] = (__fp16)0.0f; gp[7*GAME_N + e] = (__fp16)0.0f;
                        _gameScore += 100;
                        [self injectFloorBlastAtX:(float)gp[0*GAME_N+e] z:(float)gp[2*GAME_N+e] halfArena:5.5f power:6.5f radius:10];
                    } else {
                        alive++;
                        float patrol = sinf(timeSec * 1.4f + e * 0.9f) * 1.2f;
                        gp[3*GAME_N + e] = (__fp16)((float)gp[3*GAME_N + e] * 0.94f + patrol * 0.06f);
                        meta[e].glow = 0.5f + 0.5f * (1.0f - hp);
                    }
                }
            }
            _gameEnemiesLeft = alive;

            __fp16 *rp = ane_lock_state_fp16(_rayK, false);
            memset(rp, 0, ane_state_elem_count(_rayK) * sizeof(__fp16));
            for (int i = 0; i < GAME_N; i++) {
                rp[0*GAME_N+i] = gp[0*GAME_N+i]; rp[1*GAME_N+i] = gp[1*GAME_N+i];
                rp[2*GAME_N+i] = gp[2*GAME_N+i]; rp[3*GAME_N+i] = gp[6*GAME_N+i];
            }
            simd_float3 r0Org = pPos + _gameAimDir * 0.44f;
            rp[4*GAME_N+0] = (__fp16)r0Org.x; rp[5*GAME_N+0] = (__fp16)r0Org.y; rp[6*GAME_N+0] = (__fp16)r0Org.z;
            rp[7*GAME_N+0] = (__fp16)_gameAimDir.x; rp[8*GAME_N+0] = (__fp16)_gameAimDir.y; rp[9*GAME_N+0] = (__fp16)_gameAimDir.z;

            for (int e = 0; e < 16; e++) {
                int ei = 112 + e;
                if ((float)gp[6*GAME_N + ei] < 0.01f) continue;
                simd_float3 ePos = {(float)gp[0*GAME_N+ei], (float)gp[1*GAME_N+ei], (float)gp[2*GAME_N+ei]};
                simd_float3 toP = pPos - ePos;
                float d = simd_length(toP);
                if (d < 0.1f) continue;
                simd_float3 dir = toP / d;
                simd_float3 o = ePos + dir * 0.42f;
                int rIdx = 1 + e;
                rp[4*GAME_N+rIdx] = (__fp16)o.x; rp[5*GAME_N+rIdx] = (__fp16)o.y; rp[6*GAME_N+rIdx] = (__fp16)o.z;
                rp[7*GAME_N+rIdx] = (__fp16)dir.x; rp[8*GAME_N+rIdx] = (__fp16)dir.y; rp[9*GAME_N+rIdx] = (__fp16)dir.z;
            }
            ane_unlock_state_fp16(_rayK, false);
            ane_unlock_state_fp16(_gameK, false);

            double wall = ane_step_dual_multi(_gameK, 2, _rayK, 1, &u0, &u1);
            _lastAneUs = wall; _lastDualOverlap = (wall > 1.0) ? ((u0 + u1) / wall) : 1.0;

            struct LaserSeg3D { simd_float4 p0, p1, col; };
            LaserSeg3D *ls = (LaserSeg3D *)_laserBuf.contents;
            int lc = 0;
            const __fp16 *rOut = ane_lock_state_fp16(_rayK, true);
            const __fp16 *gOut = ane_lock_state_fp16(_gameK, true);
            simd_float3 pNow = {(float)gOut[0], (float)gOut[GAME_N], (float)gOut[2*GAME_N]};
            float t0 = (float)rOut[0*GAME_N + 0], hit0 = (float)rOut[1*GAME_N + 0];
            _gameAimHitDist = t0;
            simd_float3 end0 = (hit0 > 0.5f && t0 < 30.0f) ? simd_make_float3((float)rOut[3*GAME_N+0], (float)rOut[4*GAME_N+0], (float)rOut[5*GAME_N+0])
                                                           : (pNow + _gameAimDir * 12.0f);
            ls[lc++] = {{pNow.x, pNow.y, pNow.z, 1}, {end0.x, end0.y, end0.z, 1}, (hit0 > 0.5f) ? simd_make_float4(0.2f, 1.0f, 0.55f, 1) : simd_make_float4(0.2f, 0.85f, 1.0f, 1)};

            int seeing = 0;
            for (int e = 0; e < 16 && lc < 32; e++) {
                int ei = 112 + e, rIdx = 1 + e;
                if ((float)gOut[6*GAME_N + ei] < 0.01f) continue;
                simd_float3 ePos = {(float)gOut[0*GAME_N+ei], (float)gOut[1*GAME_N+ei], (float)gOut[2*GAME_N+ei]};
                float te = (float)rOut[0*GAME_N + rIdx], he = (float)rOut[1*GAME_N + rIdx];
                simd_float3 hitPt = {(float)rOut[3*GAME_N+rIdx], (float)rOut[4*GAME_N+rIdx], (float)rOut[5*GAME_N+rIdx]};
                BOOL seesPlayer = (he > 0.5f && simd_length(hitPt - pNow) < 0.65f);
                if (seesPlayer) seeing++;
                if (he > 0.5f && te < 20.0f) {
                    ls[lc++] = {{ePos.x, ePos.y, ePos.z, 1}, {hitPt.x, hitPt.y, hitPt.z, 1},
                                seesPlayer ? simd_make_float4(1.0f, 0.22f, 0.18f, 1) : simd_make_float4(0.45f, 0.20f, 0.25f, 1)};
                }
            }
            _gameEnemiesSeeingPlayer = seeing;
            _gameLaserCount = lc;
            ane_unlock_state_fp16(_gameK, true);
            ane_unlock_state_fp16(_rayK, true);
        } else if (_mode == MODE_CITY_1024) {
            if (_cityPulseFrames > 0) {
                _cityPulseFrames--;
                if (_cityPulseFrames == 0) {
                    _cityCmd[5] = 0.0f;
                    _cityCmd[7] = 0.0f;
                    ane_write_cmd_f32(_cityK, _cityCmd, 16);
                }
            }
            dispatchAsyncDual(_cityK, 2, _blastK, 1);
        } else if (_mode == MODE_VFX_262K) {
            dispatchAsyncDual(_part262kK, 1, _hair512K, 1);
        } else if (_mode == MODE_RAGDOLLS_3D) {
            dispatchAsyncDual(_ragdollK, 2, _blastK, 1);
        } else if (_mode == MODE_NBODY_512) {
            dispatchAsyncDual(_nbodyK, 2, NULL, 0);
        } else if (_mode == MODE_FLUID_NS) {
            dispatchAsyncDual(_fluidK, 1, NULL, 0);
        } else if (_mode == MODE_SOFTBODY_3D) {
            dispatchAsyncDual(_softBodyK, 1, NULL, 0);
        } else if (_mode == MODE_CLOTH_3D) {
            dispatchAsyncDual(_clothK, 1, NULL, 0);
        } else if (_mode == MODE_WAVE_OPTICS) {
            dispatchAsyncDual(_waveK, 1, NULL, 0);
        } else if (_mode == MODE_VEHICLES_3D) {
            float thr = (_keyW ? 1.0f : (_keyS ? -0.7f : 0.0f));
            float str = (_keyA ? +0.95f : (_keyD ? -0.95f : 0.0f));
            float brk = _keySpace ? 1.0f : 0.0f;
            float ovr = (_keyW || _keyS || _keyA || _keyD || _keySpace) ? 1.0f : 0.0f;
            if (ovr > 0.5f || _vehCmd[15] > 0.5f) {
                _vehCmd[9] = thr; _vehCmd[10] = str; _vehCmd[11] = brk; _vehCmd[15] = ovr;
                ane_write_cmd_f32(_vehK, _vehCmd, 16);
            }
            dispatchAsyncDual(_vehK, 2, _blastK, 1);
        } else if (_mode == MODE_JOINTS_3D) {
            dispatchAsyncDual(_jointK, 2, _blastK, 1);
        } else if (_mode == MODE_NEURAL_SDF) {
            dispatchAsyncDual(_nsdfK, 2, NULL, 0);
        } else if (_mode == MODE_XPBD_DESTR) {
            dispatchAsyncDual(_xpbdK, 3, _blastK, 1);
        } else {
            dispatchAsyncDual(_blastK, 1, _shrap2DK, 2);
        }
    }

    uint64_t d0 = mach_absolute_time();
    @autoreleasepool {
        id<CAMetalDrawable> drawable = [_metalLayer nextDrawable];
        if (!drawable) return;
        CGSize dSize = _metalLayer.drawableSize;
        [self ensureDepthTexture:dSize];
        float aspect = (float)(dSize.width / fmax(1.0, dSize.height));

        BOOL is3D = (_mode == MODE_OBB_TORQUE || _mode == MODE_TRIMESH_CAP || _mode == MODE_TILED_4096 || _mode == MODE_GAMEPLAY_3D || _mode == MODE_CITY_1024 || _mode == MODE_VFX_262K || _mode == MODE_RAGDOLLS_3D || _mode == MODE_NBODY_512 || _mode == MODE_SOFTBODY_3D || _mode == MODE_VEHICLES_3D || _mode == MODE_JOINTS_3D || _mode == MODE_NEURAL_SDF || _mode == MODE_XPBD_DESTR);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = drawable.texture;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = (_mode == MODE_NBODY_512) ? MTLClearColorMake(0.012, 0.016, 0.032, 1.0) : MTLClearColorMake(0.032, 0.042, 0.072, 1.0);
        if (is3D) {
            rp.depthAttachment.texture = _depthTex;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            rp.depthAttachment.clearDepth = 1.0;
        }

        id<MTLCommandBuffer> cb = [_cmdQ commandBuffer];
        if (_frameWaitsLane0 && _evSeq0 > 0) [cb encodeWaitForEvent:_evLane0 value:_evSeq0];
        if (_frameWaitsLane1 && _evSeq1 > 0) [cb encodeWaitForEvent:_evLane1 value:_evSeq1];
        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rp];

        if (is3D) {
            [enc setDepthStencilState:_depthState];
            float sh = (_screenShake > 0.0004f) ? sinf(timeSec * 55.0f) * _screenShake * 12.0f : 0.0f;
            float dist = (_mode == MODE_TILED_4096) ? fmaxf(_camDist, 18.5f) : ((_mode == MODE_CITY_1024) ? _camDist : fminf(_camDist, 12.0f));
            simd_float3 camPos = {dist*cosf(_camPitch)*sinf(_camYaw) + sh, dist*sinf(_camPitch) - 0.35f + sh*0.5f, dist*cosf(_camPitch)*cosf(_camYaw)};
            simd_float4x4 vp = simd_mul(makePerspective(48.0f * (3.14159f/180.0f), aspect, 0.1f, 90.0f),
                                        makeLookAt(camPos, simd_make_float3(0, -0.55f, 0), simd_make_float3(0, 1, 0)));

            if (_mode == MODE_OBB_TORQUE) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 5.2f, timeSec, 0, 0};
                id<MTLBuffer> obbBuf = _zcOBB.current(_obbK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:obbBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                su.numBodies = OBB_N;
                [enc setRenderPipelineState:_psoOBB3D];
                [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                [enc setVertexBuffer:obbBuf offset:0 atIndex:1];
                [enc setVertexBuffer:_obbMetaBuf offset:0 atIndex:2];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:3];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:OBB_N];
            } else if (_mode == MODE_TRIMESH_CAP) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 5.5f, timeSec, CAP_N, 0};
                id<MTLBuffer> cBuf = _zcTriCap.current(_triCapK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:cBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                [enc setRenderPipelineState:_psoTriMesh3D];
                [enc setVertexBuffer:_triMeshVB offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_triMeshVertCount];

                [enc setRenderPipelineState:_psoCapsule3D];
                [enc setVertexBuffer:_boulderVB offset:0 atIndex:0];
                [enc setVertexBuffer:cBuf offset:0 atIndex:1];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:2];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_boulderVertCount instanceCount:CAP_N];

                if (_gameLaserCount > 0) {
                    [enc setRenderPipelineState:_psoLaser3D];
                    [enc setVertexBuffer:_laserBuf offset:0 atIndex:0];
                    [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                    [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:_gameLaserCount * 2];
                }
            } else if (_mode == MODE_TILED_4096) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 8.0f, timeSec, 0, WS};
                id<MTLBuffer> tBuf = _zcTiled.current(_tiled4096K);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:tBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                [enc setRenderPipelineState:_psoTiled4096];
                [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                [enc setVertexBuffer:tBuf offset:0 atIndex:1];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:2];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:TILED_N];
            } else if (_mode == MODE_GAMEPLAY_3D) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 5.5f, timeSec, GAME_N, 0};
                id<MTLBuffer> gBuf = _zcGame.current(_gameK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:gBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                int shapeCube = 0, shapeRock = 1;
                [enc setRenderPipelineState:_psoBody3D];
                [enc setVertexBuffer:gBuf offset:0 atIndex:1];
                [enc setVertexBuffer:_gameMetaBuf offset:0 atIndex:2];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:3];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                [enc setVertexBytes:&shapeCube length:sizeof(int) atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:GAME_N];
                [enc setVertexBuffer:_boulderVB offset:0 atIndex:0];
                [enc setVertexBytes:&shapeRock length:sizeof(int) atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_boulderVertCount instanceCount:GAME_N];

                if (_gameLaserCount > 0) {
                    [enc setRenderPipelineState:_psoLaser3D];
                    [enc setVertexBuffer:_laserBuf offset:0 atIndex:0];
                    [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                    [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:_gameLaserCount * 2];
                }
            } else if (_mode == MODE_CITY_1024 || _mode == MODE_RAGDOLLS_3D) {
                BOOL isRag = (_mode == MODE_RAGDOLLS_3D);
                int N = isRag ? RAG_N : CITY_N;
                float ha = isRag ? 4.8f : 5.5f;
                Scene3DUniforms su = {vp, camPos, -2.5f, ha, timeSec, N, WS};
                ANEKernel *rk = isRag ? _ragdollK : _cityK;
                id<MTLBuffer> rbBuf = isRag ? _zcRag.current(rk) : _zcCity.current(rk);
                id<MTLBuffer> metaB = isRag ? _ragMetaBuf : _cityMetaBuf;

                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:rbBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                int shapeCube = 0, shapeRock = 1;
                [enc setRenderPipelineState:_psoBody3D];
                [enc setVertexBuffer:rbBuf offset:0 atIndex:1];
                [enc setVertexBuffer:metaB offset:0 atIndex:2];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:3];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                if (!isRag) {
                    [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                    [enc setVertexBytes:&shapeCube length:sizeof(int) atIndex:4];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:N];
                }
                [enc setVertexBuffer:_boulderVB offset:0 atIndex:0];
                [enc setVertexBytes:&shapeRock length:sizeof(int) atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_boulderVertCount instanceCount:N];

                if (isRag) {
                    [enc setRenderPipelineState:_psoRagBone];
                    [enc setVertexBuffer:rbBuf offset:0 atIndex:0];
                    [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                    [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:RAG_CNT * 7 * 2];
                }
            } else if (_mode == MODE_VFX_262K) {
                Scene3DUniforms su = {vp, camPos, -2.4f, 5.0f, timeSec, 0, WS};
                [enc setRenderPipelineState:_psoHair512];
                [enc setVertexBuffer:_zcHair.current(_hair512K) offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:HAIR_S * (HAIR_L - 1) * 2];

                [enc setRenderPipelineState:_psoPart262k];
                [enc setVertexBuffer:_zcPart.current(_part262kK) offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:PART_N];
            } else if (_mode == MODE_NBODY_512) {
                Scene3DUniforms su = {vp, camPos, -4.0f, 6.0f, timeSec, NBODY_N, 0};
                [enc setRenderPipelineState:_psoNBody];
                [enc setVertexBuffer:_zcNBody.current(_nbodyK) offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:NBODY_N];
            } else if (_mode == MODE_SOFTBODY_3D) {
                Scene3DUniforms su = {vp, camPos, -2.4f, 4.5f, timeSec, 0, 0};
                id<MTLBuffer> sBuf = _zcSoft.current(_softBodyK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:sBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                [enc setRenderPipelineState:_psoSoftBody];
                [enc setVertexBuffer:sBuf offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:32 * 8 * 8];
            } else if (_mode == MODE_VEHICLES_3D) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 11.0f, timeSec, 0, WS};
                id<MTLBuffer> vBuf = _zcVeh.current(_vehK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:vBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                [enc setRenderPipelineState:_psoTriMesh3D];
                [enc setVertexBuffer:_rampVB offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_rampVertCount];

                su.numBodies = VEH_N;
                [enc setRenderPipelineState:_psoVehicle3D];
                [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                [enc setVertexBuffer:vBuf offset:0 atIndex:1];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:2];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:VEH_N];
            } else if (_mode == MODE_JOINTS_3D) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 5.5f, timeSec, JNT_N, 0};
                id<MTLBuffer> jBuf = _zcJoint.current(_jointK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:jBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                int shapeRock = 1;
                [enc setRenderPipelineState:_psoBody3D];
                [enc setVertexBuffer:_boulderVB offset:0 atIndex:0];
                [enc setVertexBuffer:jBuf offset:0 atIndex:1];
                [enc setVertexBuffer:_jointMetaBuf offset:0 atIndex:2];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:3];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc setVertexBytes:&shapeRock length:sizeof(int) atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_boulderVertCount instanceCount:JNT_N];

                [enc setRenderPipelineState:_psoJointLink];
                [enc setVertexBuffer:jBuf offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:2 instanceCount:25];
            } else if (_mode == MODE_NEURAL_SDF) {
                Scene3DUniforms su = {vp, camPos, -3.2f, 5.5f, timeSec, NSDF_N, 0};
                [enc setRenderPipelineState:_psoTriMesh3D];
                [enc setVertexBuffer:_canyonVB offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_canyonVertCount];

                [enc setRenderPipelineState:_psoNSDFBody];
                [enc setVertexBuffer:_boulderVB offset:0 atIndex:0];
                [enc setVertexBuffer:_zcNSDF.current(_nsdfK) offset:0 atIndex:1];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:2];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_boulderVertCount instanceCount:NSDF_N];
            } else if (_mode == MODE_XPBD_DESTR) {
                Scene3DUniforms su = {vp, camPos, -2.5f, 6.0f, timeSec, XPBD_N, WS};
                id<MTLBuffer> xBuf = _zcXPBD.current(_xpbdK);
                [enc setRenderPipelineState:_psoFloor3D];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:0];
                [enc setFragmentBuffer:xBuf offset:0 atIndex:0];
                [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:1];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:2];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

                int shapeCube = 0;
                [enc setRenderPipelineState:_psoBody3D];
                [enc setVertexBuffer:_cubeVB offset:0 atIndex:0];
                [enc setVertexBuffer:xBuf offset:0 atIndex:1];
                [enc setVertexBuffer:_xpbdMetaBuf offset:0 atIndex:2];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:3];
                [enc setFragmentBytes:&su length:sizeof(su) atIndex:3];
                [enc setVertexBytes:&shapeCube length:sizeof(int) atIndex:4];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:_cubeVertCount instanceCount:XPBD_N];

                [enc setRenderPipelineState:_psoXPBDGirder];
                [enc setVertexBuffer:xBuf offset:0 atIndex:0];
                [enc setVertexBytes:&su length:sizeof(su) atIndex:1];
                [enc drawPrimitives:MTLPrimitiveTypeLine vertexStart:0 vertexCount:2 instanceCount:(48 * 48)];
            }
        } else if (_mode == MODE_FLUID_NS) {
            GridUniforms gu = {0, WS, 0, 0, timeSec, 0, 0, 0};
            [enc setRenderPipelineState:_psoFluid];
            [enc setFragmentBuffer:_zcFluid.current(_fluidK) offset:0 atIndex:0];
            [enc setFragmentBytes:&gu length:sizeof(gu) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        } else if (_mode == MODE_CLOTH_3D) {
            ClothUniforms cu = {CN, aspect, timeSec, 0};
            [enc setRenderPipelineState:_psoCloth];
            [enc setVertexBuffer:_zcCloth.current(_clothK) offset:0 atIndex:0];
            [enc setVertexBytes:&cu length:sizeof(cu) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:(CN-1)*(CN-1)*6];
        } else if (_mode == MODE_WAVE_OPTICS) {
            GridUniforms gu = {1, WS, 0, 0, timeSec, 0, 0, 0};
            [enc setRenderPipelineState:_psoWave];
            [enc setFragmentBuffer:_zcWave.current(_waveK) offset:0 atIndex:0];
            [enc setFragmentBytes:&gu length:sizeof(gu) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        } else {
            GridUniforms gu = {0, WS, 0, 0, timeSec, 0, 0, 0};
            [enc setRenderPipelineState:_psoBlast];
            [enc setFragmentBuffer:_zcBlast.current(_blastK) offset:0 atIndex:0];
            [enc setFragmentBytes:&gu length:sizeof(gu) atIndex:1];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

            RockUniforms ru = {aspect, 0, 0, timeSec};
            [enc setRenderPipelineState:_psoShrap2D];
            [enc setVertexBuffer:_zcShrap.current(_shrap2DK) offset:0 atIndex:0];
            [enc setVertexBuffer:_glow2DBuf offset:0 atIndex:1];
            [enc setVertexBytes:&ru length:sizeof(ru) atIndex:2];
            [enc setFragmentBytes:&ru length:sizeof(ru) atIndex:2];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6 instanceCount:SHRAP_N];
        }

        [enc endEncoding];
        _gpuDoneSeq++;
        [cb encodeSignalEvent:_evGpuDone value:_gpuDoneSeq];
        [cb presentDrawable:drawable];
        [cb commit];
    }

    if ((_frameCounter & 15) == 0) {
        [CATransaction begin]; [CATransaction setDisableActions:YES];
        switch (_mode) {
            case MODE_OBB_TORQUE:
                _overlayTop.string = @"PHASE 1: 128 TRUE 3D ORIENTED BOXES + REAL QUATERNION ROTATION & TORQUE (131k OBB Checks/Step on ANE!) · CLICK: Shoot Spinning Cube · RIGHT-DRAG: Orbit";
                break;
            case MODE_TRIMESH_CAP:
                _overlayTop.string = [NSString stringWithFormat:@"PHASE 2+3: 1.6m 3D CAPSULE + REAL TRIANGLE-MESH LEVEL (WASD Walk Up Ramp · SPACE Jump) | GROUNDED: %s | RAY-TRI HIT: %.2fm (normal.y=%.2f)",
                                      _capGrounded > 0.45f ? "YES" : "AIR", _triRayDist < 50.0f ? _triRayDist : 0.0f, _triRayNY];
                break;
            case MODE_TILED_4096:
                _overlayTop.string = @"PHASE 4: SPATIAL-TILE BROADPHASE — 4,096 ACTIVE 3D RIGID BODIES (16 Towers x 256 in 521 us/step on ANE #0 + Blast Floor on ANE #1!) · CLICK/NUKE: Detonate!";
                break;
            case MODE_GAMEPLAY_3D:
                _overlayTop.string = [NSString stringWithFormat:@"PLAYABLE NPU GAME (WASD Move · SPACE Jump · CLICK Shoot · RIGHT-DRAG Orbit) | SCORE: %d | ENEMIES: %d | ANE GROUNDED: %s | LASER HIT: %.2fm | AI LOS ON YOU: %d",
                                      _gameScore, _gameEnemiesLeft, _gamePlayerGrounded > 0.45f ? "YES" : "AIR", _gameAimHitDist < 50.0f ? _gameAimHitDist : 0.0f, _gameEnemiesSeeingPlayer];
                break;
            case MODE_CITY_1024:   _overlayTop.string = @"1,024-BODY 3D DESTRUCTIBLE CITY (1.05M 3D PAIRS/STEP ON ANE #0 + LIVE BLAST FLOOR ON ANE #1) · CLICK: Cannonball · RIGHT-DRAG: Orbit"; break;
            case MODE_VFX_262K:    _overlayTop.string = @"1,048,576 LIVE COLLIDING 3D PARTICLES (ANE #0 vs 4 3D Spheres) + 512 HAIR STRANDS (ANE #1) · HW MTLSharedEvent SYNC · CLICK: Wind Gust"; break;
            case MODE_RAGDOLLS_3D: _overlayTop.string = @"32 ARTICULATED 8-JOINT 3D RAGDOLLS (256 JOINTED + COLLIDING BODIES ON ANE #0 + BLAST FLOOR ON ANE #1) · CLICK: Blast Ragdolls!"; break;
            case MODE_NBODY_512:   _overlayTop.string = @"512-STAR 3D NEWTONIAN N-BODY GALAXY COLLISION (262,144 EXACT 1/r^2 GRAVITY PAIRS/STEP ON ANE!) · RIGHT-DRAG: Orbit 3D"; break;
            case MODE_FLUID_NS:    _overlayTop.string = @"256x256 TURBULENT NAVIER-STOKES FLUID & RGB SMOKE (100% ANE!) · LEFT-DRAG: Inject Swirling Neon Ink Jets!"; break;
            case MODE_SOFTBODY_3D: _overlayTop.string = @"32x8x8 (2,048-NODE) 3D VOLUMETRIC SQUISHY JELLY SOFT-BODY (26-NEIGHBOR 3D SPRINGS ON ANE!) · CLICK: Bounce/Twist Jelly!"; break;
            case MODE_CLOTH_3D:    _overlayTop.string = @"64x64 (4,096-VERTEX, 24k SPRINGS) 3D ELASTIC CLOTH ON ANE · CLICK/DRAG: Poke & Gust Silk!"; break;
            case MODE_WAVE_OPTICS: _overlayTop.string = @"256x256 ISOTROPIC WAVE OPTICS + SOLID OBSTACLES ON ANE · LEFT-DRAG: Ripples · RIGHT-DRAG: Paint Solid Walls!"; break;
            case MODE_BLAST_2D:    _overlayTop.string = @"DUAL-ANE 256x256 DESTRUCTIBLE MASONRY WALLS + 256 SHRAPNEL · LEFT-CLICK: Detonate · RIGHT-DRAG: Build Walls!"; break;
            case MODE_VEHICLES_3D: _overlayTop.string = @"32 LIVE 3D 4-WHEEL SUSPENSION VEHICLES ON ANE (WASD Drive/Steer Cyan Car #0 · SPACE Brake · CLICK Reset · RIGHT-DRAG Orbit)"; break;
            case MODE_JOINTS_3D:   _overlayTop.string = @"ARBITRARY JOINT/CONSTRAINT SOLVER ON ANE: 12-Link Pinned Suspension Bridge + Twin Pendulums + Falling Boulders · CLICK: Reset"; break;
            case MODE_NEURAL_SDF:  _overlayTop.string = @"NEURAL SDF CURVED TERRAIN: Embedded 3->32->32->4 MLP Neural Network + 512 Colliding 3D Rigid Bodies on ANE! · CLICK: Drop Again"; break;
            case MODE_XPBD_DESTR:
                _overlayTop.string = [NSString stringWithFormat:@"HARD 6-ITER XPBD BREAKABLE TWIN SKYSCRAPERS (LIVE IOSurface JOINTS · 0 us RECOMPILE!) | INTACT BEAMS: %d | SNAPPED: %d · CLICK: Blast Columns (R-CLICK: Orbit)",
                                      _xpbdIntactBonds, _xpbdSnappedBonds];
                break;
        }
        [CATransaction commit];
    }

    uint64_t d1 = mach_absolute_time();
    _lastDisplayUs = (double)(d1 - d0) * _tb.numer / _tb.denom / 1000.0;
    _frameCounter++;
}

- (void)apply2DPointer:(NSPoint)pt prev:(NSPoint)prev isRight:(BOOL)isRight {
    if (![self isModeLoaded:_mode]) return;
    [self flushAsyncLanesForEdit];
    NSRect b = self.bounds;
    float nx = clampf((float)(pt.x / b.size.width), 0.0f, 0.999f);
    float ny = clampf((float)(1.0 - pt.y / b.size.height), 0.0f, 0.999f);
    int gx = (int)(nx * WS), gy = (int)(ny * WS);
    if (_mode == MODE_FLUID_NS) {
        float vx = clampf((float)(pt.x - prev.x) * 0.14f, -2.2f, 2.2f);
        float vy = clampf((float)(prev.y - pt.y) * 0.14f, -2.2f, 2.2f);
        float t = _frameCounter * 0.05f;
        float cr = 1.6f + 1.4f * sinf(t), cg = 1.6f + 1.4f * sinf(t + 2.1f), cb = 1.6f + 1.4f * sinf(t + 4.2f);
        __fp16 *fp = ane_lock_state_fp16(_fluidK, false);
        for (int dy = -9; dy <= 9; dy++) for (int dx = -9; dx <= 9; dx++) {
            int x = gx + dx, y = gy + dy;
            if (x < 3 || x >= WS-3 || y < 3 || y >= WS-3 || dx*dx+dy*dy > 81) continue;
            float g = expf(-(dx*dx+dy*dy) / 28.0f); int idx = y * WS + x;
            fp[0*WS*WS+idx] = (__fp16)clampf((float)fp[0*WS*WS+idx] + vx * g, -2.3f, 2.3f);
            fp[1*WS*WS+idx] = (__fp16)clampf((float)fp[1*WS*WS+idx] + vy * g, -2.3f, 2.3f);
            fp[3*WS*WS+idx] = (__fp16)clampf((float)fp[3*WS*WS+idx] + cr * g, 0.0f, 3.8f);
            fp[4*WS*WS+idx] = (__fp16)clampf((float)fp[4*WS*WS+idx] + cg * g, 0.0f, 3.8f);
            fp[5*WS*WS+idx] = (__fp16)clampf((float)fp[5*WS*WS+idx] + cb * g, 0.0f, 3.8f);
        }
        ane_unlock_state_fp16(_fluidK, false);
    } else if (_mode == MODE_WAVE_OPTICS) {
        __fp16 *p = ane_lock_state_fp16(_waveK, false);
        for (int dy = -4; dy <= 4; dy++) for (int dx = -4; dx <= 4; dx++) {
            int x = gx+dx, y = gy+dy;
            if (x < 2 || x >= WS-2 || y < 2 || y >= WS-2 || dx*dx+dy*dy > 16) continue;
            if (isRight) { p[2*WS*WS+y*WS+x]=(__fp16)0; p[y*WS+x]=(__fp16)0; p[WS*WS+y*WS+x]=(__fp16)0; }
            else if ((float)p[2*WS*WS+y*WS+x] > 0.5f) {
                __fp16 v = (__fp16)(2.2f * expf(-(dx*dx+dy*dy)/6.0f));
                p[y*WS+x] = v; p[WS*WS+y*WS+x] = v;
            }
        }
        ane_unlock_state_fp16(_waveK, false);
    } else if (_mode == MODE_CLOTH_3D) {
        int cx = (int)(clampf((nx - 0.15f)/0.70f, 0.0f, 0.99f)*CN), cy = (int)(clampf((ny - 0.12f)/0.76f, 0.0f, 0.99f)*CN);
        __fp16 *p = ane_lock_state_fp16(_clothK, false);
        for (int dy = -5; dy <= 5; dy++) for (int dx = -5; dx <= 5; dx++) {
            int x = cx+dx, y = cy+dy; if (x < 0 || x >= CN || y < 0 || y >= CN) continue;
            float m = (float)p[6*CN*CN+y*CN+x];
            p[5*CN*CN+y*CN+x] = (__fp16)((float)p[5*CN*CN+y*CN+x] + (isRight ? -8.5f : 8.5f)*expf(-(dx*dx+dy*dy)/10.0f)*m);
        }
        ane_unlock_state_fp16(_clothK, false);
    } else if (_mode == MODE_BLAST_2D) {
        if (isRight) {
            __fp16 *p = ane_lock_state_fp16(_blastK, false);
            for (int dy = -7; dy <= 7; dy++) for (int dx = -7; dx <= 7; dx++) {
                int x = gx+dx, y = gy+dy;
                if (x >= 4 && x < WS-4 && y >= 4 && y < WS-4 && dx*dx+dy*dy <= 49) p[2*WS*WS+y*WS+x] = (__fp16)1.65f;
            }
            ane_unlock_state_fp16(_blastK, false);
        } else {
            [self injectFloorBlastAtX:(nx*8.0f-4.0f) z:(ny*8.0f-4.0f) halfArena:4.0f power:9.2f radius:12];
        }
    }
}

- (BOOL)acceptsFirstResponder { return YES; }

- (void)keyDown:(NSEvent *)event {
    NSString *ch = event.charactersIgnoringModifiers.lowercaseString;
    if ([ch isEqualToString:@"w"] || event.keyCode == 126) _keyW = YES;
    if ([ch isEqualToString:@"s"] || event.keyCode == 125) _keyS = YES;
    if ([ch isEqualToString:@"a"] || event.keyCode == 123) _keyA = YES;
    if ([ch isEqualToString:@"d"] || event.keyCode == 124) _keyD = YES;
    if ([ch isEqualToString:@" "] || event.keyCode == 49)  _keySpace = YES;
}
- (void)keyUp:(NSEvent *)event {
    NSString *ch = event.charactersIgnoringModifiers.lowercaseString;
    if ([ch isEqualToString:@"w"] || event.keyCode == 126) _keyW = NO;
    if ([ch isEqualToString:@"s"] || event.keyCode == 125) _keyS = NO;
    if ([ch isEqualToString:@"a"] || event.keyCode == 123) _keyA = NO;
    if ([ch isEqualToString:@"d"] || event.keyCode == 124) _keyD = NO;
    if ([ch isEqualToString:@" "] || event.keyCode == 49)  _keySpace = NO;
}

- (void)updateAimRayFromPt:(NSPoint)pt {
    NSRect b = self.bounds;
    float ndcX = (float)(pt.x / fmax(1.0, b.size.width)) * 2.0f - 1.0f;
    float ndcY = (float)(pt.y / fmax(1.0, b.size.height)) * 2.0f - 1.0f;
    float aspect = (float)(b.size.width / fmax(1.0, b.size.height));
    float dist = fminf(_camDist, 12.0f);
    simd_float3 camPos = {dist*cosf(_camPitch)*sinf(_camYaw), dist*sinf(_camPitch)-0.35f, dist*cosf(_camPitch)*cosf(_camYaw)};
    simd_float3 fwd = simd_normalize(simd_make_float3(0, -0.55f, 0) - camPos);
    simd_float3 right = simd_normalize(simd_cross(fwd, simd_make_float3(0, 1, 0)));
    simd_float3 up = simd_cross(right, fwd);
    float tanHalf = tanf(48.0f * (3.14159f/180.0f) * 0.5f);
    simd_float3 rayD = simd_normalize(fwd + right * (ndcX * aspect * tanHalf) + up * (ndcY * tanHalf));
    ANEKernel *pk = (_mode == MODE_TRIMESH_CAP) ? _triCapK : _gameK;
    int pStride   = (_mode == MODE_TRIMESH_CAP) ? CAP_N    : GAME_N;
    const __fp16 *gp = ane_lock_state_fp16(pk, true);
    simd_float3 pPos = {(float)gp[0], (float)gp[pStride], (float)gp[2*pStride]};
    ane_unlock_state_fp16(pk, true);
    float tPlane = (fabsf(rayD.y) > 0.05f) ? ((pPos.y - camPos.y) / rayD.y) : 10.0f;
    if (tPlane < 1.0f || tPlane > 40.0f) tPlane = 12.0f;
    simd_float3 aimTarget = camPos + rayD * tPlane;
    simd_float3 d = aimTarget - pPos;
    if (simd_length(d) > 0.1f) _gameAimDir = simd_normalize(d);
}

- (void)mouseMoved:(NSEvent *)event {
    if (![self isModeLoaded:_mode]) return;
    if (_mode == MODE_GAMEPLAY_3D || _mode == MODE_TRIMESH_CAP) {
        _hoverPt = [self convertPoint:event.locationInWindow fromView:nil];
        [self updateAimRayFromPt:_hoverPt];
    }
}

- (void)mouseDown:(NSEvent *)event {
    [self.window makeFirstResponder:self];
    if (![self isModeLoaded:_mode]) return;
    _dragging = YES;
    _dragPt = _prevDragPt = [self convertPoint:event.locationInWindow fromView:nil];
    if (_mode == MODE_OBB_TORQUE) [self fireOBBCubeAt:_dragPt];
    else if (_mode == MODE_TRIMESH_CAP) { [self updateAimRayFromPt:_dragPt]; }
    else if (_mode == MODE_TILED_4096) [self nukeTiled4096];
    else if (_mode == MODE_GAMEPLAY_3D) { [self updateAimRayFromPt:_dragPt]; [self firePlayableWeapon]; }
    else if (_mode == MODE_CITY_1024) [self fireCityCannonballAt:_dragPt];
    else if (_mode == MODE_RAGDOLLS_3D) [self triggerCityMegaNuke];
    else if (_mode == MODE_SOFTBODY_3D) {
        [self flushAsyncLanesForEdit];
        __fp16 *p = ane_lock_state_fp16(_softBodyK, false);
        for (int z = 0; z < 8; z++) for (int y = 0; y < 8; y++) for (int x = 0; x < 32; x++) {
            int c = y*32 + x;
            p[(32+z)*256+c] = (__fp16)((float)p[(32+z)*256+c] + 5.5f + 2.5f * sinf(x * 0.25f));
            p[(24+z)*256+c] = (__fp16)((float)p[(24+z)*256+c] + 2.0f * ((float)y - 3.5f) * 0.3f);
        }
        ane_unlock_state_fp16(_softBodyK, false);
    } else if (_mode == MODE_VFX_262K) {
        [self flushAsyncLanesForEdit];
        __fp16 *hp = ane_lock_state_fp16(_hair512K, false);
        const int stride = HAIR_S * HAIR_L;
        for (int y = 1; y < HAIR_L; y++) for (int x = 0; x < HAIR_S; x++) {
            float m = (float)hp[6*stride + y*HAIR_S + x];
            hp[3*stride + y*HAIR_S + x] = (__fp16)((float)hp[3*stride + y*HAIR_S + x] + 5.8f * m);
            hp[5*stride + y*HAIR_S + x] = (__fp16)((float)hp[5*stride + y*HAIR_S + x] + 3.6f * sinf(x * 0.15f) * m);
        }
        ane_unlock_state_fp16(_hair512K, false);
    } else if (_mode == MODE_NBODY_512) {
        [self resetNBodyGalaxies];
    } else if (_mode == MODE_VEHICLES_3D) {
        [self resetVehiclesScene];
    } else if (_mode == MODE_JOINTS_3D) {
        [self resetJointBridgeScene];
    } else if (_mode == MODE_NEURAL_SDF) {
        [self resetNeuralSDFScene];
    } else if (_mode == MODE_XPBD_DESTR) {
        if (_xpbdIntactBonds < 30) {
            [self resetXPBDSkyscraper];
        } else {
            float nx = (float)(_dragPt.x / fmax(1.0, self.bounds.size.width));
            float bx = (nx < 0.5f) ? -1.55f : +1.55f;
            [self detonateXPBDTower:bx z:0.0f];
        }
    } else {
        [self apply2DPointer:_dragPt prev:_prevDragPt isRight:NO];
    }
}

- (void)mouseDragged:(NSEvent *)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    if (_mode == MODE_FLUID_NS || _mode == MODE_WAVE_OPTICS || _mode == MODE_CLOTH_3D) {
        [self apply2DPointer:p prev:_prevDragPt isRight:NO];
    }
    _prevDragPt = _dragPt = p;
}
- (void)mouseUp:(NSEvent *)event { _dragging = NO; }

- (void)rightMouseDown:(NSEvent *)event {
    _rightDragging = YES;
    _dragPt = _lastOrbitPt = _prevDragPt = [self convertPoint:event.locationInWindow fromView:nil];
    if (_mode == MODE_WAVE_OPTICS || _mode == MODE_BLAST_2D || _mode == MODE_CLOTH_3D) [self apply2DPointer:_dragPt prev:_dragPt isRight:YES];
}
- (void)rightMouseDragged:(NSEvent *)event {
    NSPoint p = [self convertPoint:event.locationInWindow fromView:nil];
    BOOL is3D = (_mode == MODE_OBB_TORQUE || _mode == MODE_TRIMESH_CAP || _mode == MODE_TILED_4096 || _mode == MODE_GAMEPLAY_3D || _mode == MODE_CITY_1024 || _mode == MODE_VFX_262K || _mode == MODE_RAGDOLLS_3D || _mode == MODE_NBODY_512 || _mode == MODE_SOFTBODY_3D || _mode == MODE_VEHICLES_3D || _mode == MODE_JOINTS_3D || _mode == MODE_NEURAL_SDF || _mode == MODE_XPBD_DESTR);
    if (is3D) {
        _camYaw  -= (float)(p.x - _lastOrbitPt.x) * 0.008f;
        _camPitch = clampf(_camPitch - (float)(p.y - _lastOrbitPt.y) * 0.007f, 0.06f, 1.40f);
        _lastOrbitPt = p;
    } else {
        [self apply2DPointer:p prev:_prevDragPt isRight:YES];
        _prevDragPt = p;
    }
}
- (void)rightMouseUp:(NSEvent *)event { _rightDragging = NO; }
- (void)scrollWheel:(NSEvent *)event { _camDist = clampf(_camDist - (float)event.scrollingDeltaY * 0.14f, 6.0f, 22.0f); }

- (void)currentPowerStates:(int *)p0 ane1:(int *)p1 {
    if (p0) *p0 = _ane0Power.load(std::memory_order_relaxed);
    if (p1) *p1 = _ane1Power.load(std::memory_order_relaxed);
}

- (NSString *)telemetrySummary {
    if (![self isModeLoaded:_mode]) {
        return [NSString stringWithFormat:@"Compiling Direct-ANE MIL solver on background thread (0 ms UI stall)... · %.0f FPS", _smoothedFps];
    }
    if (_mode == MODE_OBB_TORQUE) {
        return [NSString stringWithFormat:@"Phase 1 OBB+Torque (128 Boxes x 3 substeps): %.0f µs (%.2fx Dual-ANE · Real Quaternions · Zero-Copy) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_TRIMESH_CAP) {
        return [NSString stringWithFormat:@"Phase 2+3 TriMesh+Capsule + 256 Ray-Tri: %.0f µs (%.2fx Dual-ANE · Zero-Copy) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_TILED_4096) {
        return [NSString stringWithFormat:@"Phase 4 Spatial-Tiled 4,096 3D Bodies (16x256): %.0f µs (%.2fx Dual-ANE · Zero-Copy) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_GAMEPLAY_3D) {
        return [NSString stringWithFormat:@"Dual-ANE Gameplay Tick: %.0f µs (%.2fx Overlap · World + 256 Raycasts · Bit-Exact Deterministic!) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_VFX_262K) {
        return [NSString stringWithFormat:@"Async ANE Submit: %.0f µs (HW MTLSharedEvent · 1,048,576 Colliding Particles + 512 Hair · 0 CPU Wait) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_VEHICLES_3D) {
        return [NSString stringWithFormat:@"32 3D 4-Wheel Suspension Vehicles (2 substeps): %.0f µs (%.2fx Dual-ANE · Zero-Copy) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_JOINTS_3D) {
        return [NSString stringWithFormat:@"Arbitrary Joint/Constraint Bridge + Pendulums: %.0f µs (%.2fx Dual-ANE · Zero-Copy) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDualOverlap, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_NEURAL_SDF) {
        return [NSString stringWithFormat:@"Embedded Neural SDF MLP (3->32->32->4) + 512 Bodies: %.0f µs (100%% Direct ANE) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_XPBD_DESTR) {
        uint64_t ch = 0, cm = 0; ane_get_cache_stats(&ch, &cm);
        return [NSString stringWithFormat:@"Async XPBD Skyscrapers (GPU Vertex-Pull Girders · 0 CPU Wait · Cache %llu hits): %.0f µs submit · Draw: %.0f µs · %.0f FPS",
                (unsigned long long)ch, _lastAneUs, _lastDisplayUs, _smoothedFps];
    }
    if (_mode == MODE_CITY_1024 || _mode == MODE_RAGDOLLS_3D || _mode == MODE_BLAST_2D) {
        uint64_t ch = 0, cm = 0; ane_get_cache_stats(&ch, &cm);
        return [NSString stringWithFormat:@"Async Dual-ANE Submit: %.0f µs (HW MTLSharedEvent · 0 CPU Wait · Cache %llu hits) · Draw: %.0f µs · %.0f FPS",
                _lastAneUs, (unsigned long long)ch, _lastDisplayUs, _smoothedFps];
    }
    uint64_t ch = 0, cm = 0; ane_get_cache_stats(&ch, &cm);
    return [NSString stringWithFormat:@"Async Direct-ANE Submit: %.0f µs (HW MTLSharedEvent · 0 CPU Wait · Cache %llu hits) · Draw: %.0f µs · %.0f FPS",
            _lastAneUs, (unsigned long long)ch, _lastDisplayUs, _smoothedFps];
}
@end

@interface AppController : NSObject <NSApplicationDelegate>
@end

@implementation AppController {
    NSWindow *_window; FullSuiteView *_canvas;
    NSTextField *_hwLabel, *_ane0Badge, *_ane1Badge, *_telemetryLabel, *_statusLabel;
    NSSegmentedControl *_modeSeg; NSButton *_gravBtn;
    NSTimer *_timer; int _hudTick;
}

- (NSTextField *)makeLabel:(NSString *)txt frame:(NSRect)f size:(CGFloat)sz bold:(BOOL)bold color:(NSColor *)col {
    NSTextField *tf = [[NSTextField alloc] initWithFrame:f];
    tf.stringValue = txt; tf.editable = NO; tf.bezeled = NO; tf.drawsBackground = NO;
    tf.font = [NSFont monospacedSystemFontOfSize:sz weight:bold ? NSFontWeightBold : NSFontWeightRegular];
    tf.textColor = col; return tf;
}

- (NSButton *)makeBtn:(NSString *)title frame:(NSRect)f action:(SEL)act {
    NSButton *b = [[NSButton alloc] initWithFrame:f];
    b.title = title; b.bezelStyle = NSBezelStyleRounded; b.target = self; b.action = act; return b;
}

- (void)applicationDidFinishLaunching:(NSNotification *)note {
    ANEHardwareInfo hw = ane_query_hardware_info();
    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(40, 40, 1440, 860)
                                          styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable)
                                            backing:NSBackingStoreBuffered defer:NO];
    _window.title = @"Star Physics v10 — Direct-to-Silicon Dual-NPU Physics Engine (Hard Breakable XPBD · Mach-2 CCD · Live TriMesh · 1M+ Particles · Vehicles · Neural SDF · OBBs · 4,096 Tiled)";
    _window.backgroundColor = [NSColor colorWithRed:0.05 green:0.07 blue:0.11 alpha:1.0];

    NSView *root = _window.contentView;
    _hwLabel = [self makeLabel:[NSString stringWithFormat:@"PHYSICS: 100%% DIRECT ANE (%s · %d ANEs · %d Cores · ZERO-COPY IOSurface · HW MTLSharedEvent · LAZY LOAD)  |  DISPLAY: 3D RETINA METAL",
                                hw.architecture, hw.numANEs, hw.numANECores]
                         frame:NSMakeRect(16, 824, 960, 22) size:11.5 bold:YES
                         color:[NSColor colorWithRed:0.42 green:0.96 blue:0.86 alpha:1.0]];
    _hwLabel.autoresizingMask = NSViewMinYMargin | NSViewMaxXMargin;
    [root addSubview:_hwLabel];

    _ane0Badge = [self makeLabel:@"ANE 0 (H11ANE): IDLE" frame:NSMakeRect(995, 824, 205, 22) size:12 bold:YES color:[NSColor grayColor]];
    _ane1Badge = [self makeLabel:@"ANE 1 (H11ANE1): IDLE" frame:NSMakeRect(1210, 824, 220, 22) size:12 bold:YES color:[NSColor grayColor]];
    _ane0Badge.autoresizingMask = NSViewMinYMargin | NSViewMinXMargin;
    _ane1Badge.autoresizingMask = NSViewMinYMargin | NSViewMinXMargin;
    [root addSubview:_ane0Badge]; [root addSubview:_ane1Badge];

    _telemetryLabel = [self makeLabel:@"Initializing Star Physics Direct-to-Silicon ANE Engine (Lazy On-Demand Loading)..."
                                frame:NSMakeRect(16, 796, 1408, 20) size:11.5 bold:NO
                                color:[NSColor colorWithRed:0.82 green:0.88 blue:0.96 alpha:1.0]];
    _telemetryLabel.autoresizingMask = NSViewMinYMargin | NSViewWidthSizable;
    [root addSubview:_telemetryLabel];

    _modeSeg = [NSSegmentedControl segmentedControlWithLabels:@[
        @"0.OBB", @"1.TriMesh", @"2.4096", @"3.Game", @"4.City", @"5.1M VFX", @"6.Ragdoll", @"7.NBody",
        @"8.Fluid", @"9.Jelly", @"10.Cloth", @"11.Wave", @"12.Blast", @"13.Cars", @"14.Bridge", @"15.Neural", @"16.Demolish"
    ] trackingMode:NSSegmentSwitchTrackingSelectOne target:self action:@selector(modeChanged:)];
    _modeSeg.frame = NSMakeRect(16, 760, 1408, 28);
    _modeSeg.autoresizingMask = NSViewMinYMargin | NSViewWidthSizable;
    _modeSeg.selectedSegment = 0;
    [root addSubview:_modeSeg];

    _canvas = [[FullSuiteView alloc] initWithFrame:NSMakeRect(16, 86, 1408, 666)];
    _canvas.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
    [root addSubview:_canvas];

    int bx = 16;
    [root addSubview:[self makeBtn:@"OBB Dominoes"   frame:NSMakeRect(bx, 46, 108, 28) action:@selector(actOBBDom)]]; bx += 114;
    [root addSubview:[self makeBtn:@"OBB Towers"     frame:NSMakeRect(bx, 46, 92, 28)  action:@selector(actOBBTowers)]]; bx += 98;
    [root addSubview:[self makeBtn:@"TriMesh Ramp"   frame:NSMakeRect(bx, 46, 108, 28) action:@selector(actTriMesh)]]; bx += 114;
    [root addSubview:[self makeBtn:@"4,096 Towers"   frame:NSMakeRect(bx, 46, 104, 28) action:@selector(actTiled)]]; bx += 110;
    [root addSubview:[self makeBtn:@"4,096 NUKE"     frame:NSMakeRect(bx, 46, 96, 28)  action:@selector(actTiledNuke)]]; bx += 102;
    [root addSubview:[self makeBtn:@"3D City"        frame:NSMakeRect(bx, 46, 74, 28)  action:@selector(actCity)]]; bx += 80;
    [root addSubview:[self makeBtn:@"Airstrike"      frame:NSMakeRect(bx, 46, 82, 28)  action:@selector(actAirstrike)]]; bx += 88;
    [root addSubview:[self makeBtn:@"Mega Nuke"      frame:NSMakeRect(bx, 46, 88, 28)  action:@selector(actNuke)]]; bx += 94;
    _gravBtn = [self makeBtn:@"Gravity: ON" frame:NSMakeRect(bx, 46, 94, 28) action:@selector(actGrav)];
    [root addSubview:_gravBtn]; bx += 100;
    [root addSubview:[self makeBtn:@"NPU Game"       frame:NSMakeRect(bx, 46, 86, 28)  action:@selector(actGame)]]; bx += 92;
    [root addSubview:[self makeBtn:@"Ragdolls"       frame:NSMakeRect(bx, 46, 78, 28)  action:@selector(actRagdolls)]]; bx += 84;
    [root addSubview:[self makeBtn:@"Galaxies"       frame:NSMakeRect(bx, 46, 78, 28)  action:@selector(actGalaxies)]]; bx += 84;
    [root addSubview:[self makeBtn:@"Fail-Closed"    frame:NSMakeRect(bx, 46, 96, 28)  action:@selector(actFailClosed)]]; bx += 102;
    [root addSubview:[self makeBtn:@"Pause"          frame:NSMakeRect(bx, 46, 60, 28)  action:@selector(actPause)]];

    _statusLabel = [self makeLabel:@"STAR PHYSICS v10 (25 DIRECT-ANE SOLVERS · PURE-C11 SDK): Hard Breakable XPBD Demolition · Mach-2 Swept CCD · Zero-Recompile Dynamic TriMesh · 1M–8.4M Particles · 8,192 Tiled · Vehicles · Neural SDF!"
                             frame:NSMakeRect(16, 14, 1408, 20) size:11.5 bold:NO
                             color:[NSColor colorWithRed:1.0 green:0.80 blue:0.46 alpha:1.0]];
    [root addSubview:_statusLabel];

    _window.acceptsMouseMovedEvents = YES;

    char err[512] = {0};
    if (![_canvas initAllSolversAndDisplay:err errSize:sizeof(err)]) {
        _statusLabel.stringValue = [NSString stringWithFormat:@"STARTUP FAILED: %s", err];
        _statusLabel.textColor = [NSColor systemRedColor];
    } else {
        _timer = [NSTimer timerWithTimeInterval:(1.0 / 120.0) target:self selector:@selector(tick) userInfo:nil repeats:YES];
        [[NSRunLoop mainRunLoop] addTimer:_timer forMode:NSRunLoopCommonModes];
    }

    [_window makeKeyAndOrderFront:nil];
    [_window makeFirstResponder:_canvas];
    [NSApp activateIgnoringOtherApps:YES];
}

- (void)tick {
    [_canvas stepAndPresent];
    if ((++_hudTick & 7) == 0) {
        _telemetryLabel.stringValue = [_canvas telemetrySummary];
        int p0 = 0, p1 = 0; [_canvas currentPowerStates:&p0 ane1:&p1];
        _ane0Badge.stringValue = p0 == 1 ? @"ANE 0 (H11ANE): ACTIVE" : @"ANE 0 (H11ANE): IDLE";
        _ane0Badge.textColor = p0 == 1 ? [NSColor colorWithRed:0.25 green:0.98 blue:0.55 alpha:1.0] : [NSColor grayColor];
        _ane1Badge.stringValue = p1 == 1 ? @"ANE 1 (H11ANE1): ACTIVE" : @"ANE 1 (H11ANE1): IDLE";
        _ane1Badge.textColor = p1 == 1 ? [NSColor colorWithRed:0.25 green:0.98 blue:0.55 alpha:1.0] : [NSColor grayColor];
    }
}

- (void)modeChanged:(NSSegmentedControl *)seg {
    SimMode m = (SimMode)seg.selectedSegment;
    [_canvas switchToMode:m then:^{
        if (m == MODE_BLAST_2D) [self->_canvas load2DBlastPreset];
        if (m == MODE_CITY_1024) [self->_canvas clearBlastFloor];
    }];
    if (m == MODE_TRIMESH_CAP || m == MODE_GAMEPLAY_3D || m == MODE_VEHICLES_3D) {
        [_window makeFirstResponder:_canvas];
    }
}
- (void)actOBBDom    { _modeSeg.selectedSegment = 0; [_canvas switchToMode:MODE_OBB_TORQUE  then:^{ [self->_canvas resetOBBScene:0]; }]; }
- (void)actOBBTowers { _modeSeg.selectedSegment = 0; [_canvas switchToMode:MODE_OBB_TORQUE  then:^{ [self->_canvas resetOBBScene:1]; }]; }
- (void)actTriMesh   { _modeSeg.selectedSegment = 1; [_canvas switchToMode:MODE_TRIMESH_CAP then:^{ [self->_canvas resetTriMeshCapsuleScene]; }]; [_window makeFirstResponder:_canvas]; }
- (void)actTiled     { _modeSeg.selectedSegment = 2; [_canvas switchToMode:MODE_TILED_4096  then:^{ [self->_canvas resetTiled4096Scene]; }]; }
- (void)actTiledNuke { _modeSeg.selectedSegment = 2; [_canvas switchToMode:MODE_TILED_4096  then:^{ [self->_canvas nukeTiled4096]; }]; }
- (void)actGame      { _modeSeg.selectedSegment = 3; [_canvas switchToMode:MODE_GAMEPLAY_3D then:^{ [self->_canvas resetPlayableGame]; }]; [_window makeFirstResponder:_canvas]; }
- (void)actCity      { _modeSeg.selectedSegment = 4; [_canvas switchToMode:MODE_CITY_1024   then:^{ [self->_canvas load3DCityScene:0]; }]; }
- (void)actAvalanche { _modeSeg.selectedSegment = 4; [_canvas switchToMode:MODE_CITY_1024   then:^{ [self->_canvas load3DCityScene:1]; }]; }
- (void)actAirstrike { _modeSeg.selectedSegment = 4; [_canvas switchToMode:MODE_CITY_1024   then:^{ [self->_canvas triggerCityAirstrike]; }]; }
- (void)actNuke      {
    if (_canvas.mode == MODE_TILED_4096) { [_canvas switchToMode:MODE_TILED_4096 then:^{ [self->_canvas nukeTiled4096]; }]; return; }
    if (_canvas.mode == MODE_XPBD_DESTR) { [_canvas switchToMode:MODE_XPBD_DESTR then:^{ [self->_canvas detonateXPBDTower:-1.55f z:0.0f]; [self->_canvas detonateXPBDTower:+1.55f z:0.0f]; }]; return; }
    if (_canvas.mode != MODE_RAGDOLLS_3D) { _modeSeg.selectedSegment = 4; [_canvas switchToMode:MODE_CITY_1024 then:^{ [self->_canvas triggerCityMegaNuke]; }]; return; }
    [_canvas switchToMode:MODE_RAGDOLLS_3D then:^{ [self->_canvas triggerCityMegaNuke]; }];
}
- (void)actQuake     { _modeSeg.selectedSegment = 4; [_canvas switchToMode:MODE_CITY_1024   then:^{ [self->_canvas triggerCityEarthquake]; }]; }
- (void)actGrav      { [_canvas toggleGravityMode]; _gravBtn.title = _canvas.zeroGravity ? @"Gravity: ZERO-G" : @"Gravity: ON"; }
- (void)actRagdolls  { _modeSeg.selectedSegment = 6; [_canvas switchToMode:MODE_RAGDOLLS_3D then:^{ [self->_canvas resetRagdolls3D]; }]; }
- (void)actGalaxies  { _modeSeg.selectedSegment = 7; [_canvas switchToMode:MODE_NBODY_512   then:^{ [self->_canvas resetNBodyGalaxies]; }]; }
- (void)actFluid     { _modeSeg.selectedSegment = 8; [_canvas switchToMode:MODE_FLUID_NS    then:^{ [self->_canvas resetFluidJets]; }]; }
- (void)actJelly     { _modeSeg.selectedSegment = 9; [_canvas switchToMode:MODE_SOFTBODY_3D then:^{ [self->_canvas dropSoftBodyJelly]; }]; }
- (void)actPause     { _canvas.paused = !_canvas.paused; }
- (void)actFailClosed {
    _statusLabel.stringValue = @"Running async fail-closed ANE compiler probe...";
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        char msg[512] = {0}; BOOL ok = ane_verify_fail_closed(msg, sizeof(msg));
        NSString *res = [NSString stringWithUTF8String:msg];
        dispatch_async(dispatch_get_main_queue(), ^{
            self->_statusLabel.stringValue = res;
            self->_statusLabel.textColor = ok ? [NSColor colorWithRed:0.35 green:0.98 blue:0.65 alpha:1.0] : [NSColor systemRedColor];
        });
    });
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication *)sender { return YES; }
- (void)applicationWillTerminate:(NSNotification *)note { [_timer invalidate]; [_canvas shutdownEngines]; }
@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSApplication *app = [NSApplication sharedApplication];
        [app setActivationPolicy:NSApplicationActivationPolicyRegular];
        AppController *ctrl = [[AppController alloc] init];
        app.delegate = ctrl;
        [app run];
    }
    return 0;
}

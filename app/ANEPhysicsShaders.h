#pragma once
#import <Foundation/Foundation.h>

static NSString *const kFullSuiteShadersMSL = @R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Vertex3D { float3 pos; float3 norm; };
struct BodyMeta3D { float shapeType; float glow; float spinAngle; float seed; float4 color; };
struct Scene3DUniforms {
    float4x4 viewProj; float3 camPos; float floorY; float halfArena; float timeSec; int numBodies; int gridSize;
};

static inline float sampleANE(const device half *buf, int ch, float2 uv, int S) {
    float maxC = max(0.0, float(S - 1) - 0.001);
    float2 fc = clamp(uv * float(S) - 0.5, float2(0.0), float2(maxC));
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
        Body3DVSOut empty = {}; empty.pos = float4(0, 0, -2.0, 1.0); return empty;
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
    float nL = length(in.worldNorm);
    float3 N = (nL > 1e-5) ? (in.worldNorm / nL) : float3(0.0, 1.0, 0.0);
    float3 toCam = u.camPos - in.worldPos;
    float vL = length(toCam);
    float3 V = (vL > 1e-5) ? (toCam / vL) : float3(0.0, 0.0, 1.0);
    float3 L1 = normalize(float3(-0.55, 0.85, 0.45)), L2 = normalize(float3(0.70, 0.30, -0.65));
    float diff1 = max(0.0, dot(N, L1)), diff2 = max(0.0, dot(N, L2));
    float spec = pow(max(0.0, dot(reflect(-L1, N), V)), in.shapeType > 2.5 ? 36.0 : 18.0);
    float rim  = pow(clamp(1.0 - max(0.0, dot(N, V)), 0.0, 1.0), 3.0);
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
        Body3DVSOut empty = {}; empty.pos = float4(0, 0, -2.0, 1.0); return empty;
    }
    float3 center = float3(float(aneOBB[0*N+iid]), float(aneOBB[1*N+iid]), float(aneOBB[2*N+iid]));
    float3 vel    = float3(float(aneOBB[3*N+iid]), float(aneOBB[4*N+iid]), float(aneOBB[5*N+iid]));
    float4 q = float4(float(aneOBB[6*N+iid]), float(aneOBB[7*N+iid]), float(aneOBB[8*N+iid]), float(aneOBB[9*N+iid]));
    float qLen = length(q);
    q = (qLen > 1e-4) ? (q / qLen) : float4(0.0, 0.0, 0.0, 1.0);
    float qx = q.x, qy = q.y, qz = q.z, qw = q.w;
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
    if (rad < 0.01) { Body3DVSOut e = {}; e.pos = float4(0,0,-2.0,1.0); return e; }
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
    if (rad < 0.01) { Body3DVSOut e = {}; e.pos = float4(0,0,-2.0,1.0); return e; }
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
    if (rad < 0.01) { Body3DVSOut e = {}; e.pos = float4(0,0,-2.0,1.0); return e; }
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
    float3 P = gp(gx, gy);
    float3 cr = cross(gp(gx+1,gy)-gp(gx-1,gy), gp(gx,gy+1)-gp(gx,gy-1));
    float crL = length(cr);
    float3 Nrm = (crL > 1e-5) ? (cr / crL) : float3(0.0, 0.0, 1.0);
    if (Nrm.z < 0.0) Nrm = -Nrm;
    float persp = 2.4 / max(0.25, 2.4 - P.z * 0.55);
    ClothVSOut o; o.pos = float4((P.x*persp)/max(u.aspect*0.72, 0.5), P.y*persp*1.05, 0.5 - P.z*0.1, 1.0);
    o.normal = Nrm; o.uv = float2(float(gx)/(N-1), float(gy)/(N-1)); o.pinned = 1.0 - float(clothBuf[6*stride + gy*N + gx]);
    return o;
}

fragment float4 clothFS(ClothVSOut in [[stage_in]]) {
    float nL = length(in.normal);
    float3 n = (nL > 1e-5) ? (in.normal / nL) : float3(0.0, 0.0, 1.0);
    float3 l1 = normalize(float3(-0.45, 0.55, 0.70));
    float spec = pow(max(0.0, dot(reflect(-l1, n), float3(0,0,1))), 24.0);
    float2 g = abs(fract(in.uv * 16.0) - 0.5);
    float3 silk = mix(float3(0.10, 0.52, 0.78), float3(0.28, 0.78, 0.72), in.uv.x * 0.6 + in.uv.y * 0.4);
    silk = mix(silk, silk * 1.28, smoothstep(0.42, 0.49, max(g.x, g.y)) * 0.5);
    float3 col = silk * (0.30 + 0.80 * max(0.0, dot(n, l1))) + float3(0.85, 0.95, 1.0) * spec * 0.65;
    if (in.pinned > 0.35) col = mix(col, float3(1.0, 0.82, 0.25), smoothstep(0.35, 0.85, in.pinned));
    return float4(clamp(col, 0.0, 1.0), 1.0);
}
)MSL";

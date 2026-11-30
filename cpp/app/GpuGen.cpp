#include "GpuGen.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cmdr {

namespace {

constexpr int kMaxRuns = 16;
constexpr int K = 8;

const char* kInner = R"GLSL(
#version 430
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer TgB { float tg[]; };
layout(std430, binding = 1) readonly buffer BaB { float ba[]; };
layout(std430, binding = 2) readonly buffer T2B { int t2e[]; };
layout(std430, binding = 3) readonly buffer TmB { float tm[]; };
layout(std430, binding = 4) readonly buffer TiB { int ti[]; };
layout(std430, binding = 17) writeonly buffer SqB { float sqv[]; };
uniform int nTask;
uniform int T;
uniform int baseOff[16];
uniform float maxDistSq[16];
uniform int keepFar;
void main() {
    int i = int(gl_GlobalInvocationID.x), k = int(gl_GlobalInvocationID.y);
    if (i >= T || k >= nTask) return;
    int run = ti[k * 2];
    int j = t2e[run * T + i];
    float outv = -1.0;
    if (j >= 0) {
        int mb = k * 16, b = (baseOff[run] + j) * 3;
        vec4 m0 = vec4(tm[mb + 0], tm[mb + 1], tm[mb + 2], tm[mb + 3]);
        vec4 m1 = vec4(tm[mb + 4], tm[mb + 5], tm[mb + 6], tm[mb + 7]);
        vec4 m2 = vec4(tm[mb + 8], tm[mb + 9], tm[mb + 10], tm[mb + 11]);
        vec4 m3 = vec4(tm[mb + 12], tm[mb + 13], tm[mb + 14], tm[mb + 15]);
        float x = ba[b], y = ba[b + 1], z = ba[b + 2];

        precise vec4 a0 = m0 * x + m1 * y;
        precise vec4 a1 = m2 * z + m3 * 1.0;
        precise vec4 tp = a0 + a1;
        precise float dx = tp.x - tg[i * 3], dy = tp.y - tg[i * 3 + 1], dz = tp.z - tg[i * 3 + 2];
        precise float sq = dx * dx + dy * dy + dz * dz;
        if (sq < maxDistSq[run] || keepFar != 0) outv = sq;
    }
    sqv[k * T + i] = outv;
}
)GLSL";

const char* kInnerSum = R"GLSL(
#version 430
layout(local_size_x = 32) in;
layout(std430, binding = 17) readonly buffer SqB { float sqv[]; };
layout(std430, binding = 5) writeonly buffer IoB { uint io[]; };
uniform int T;
shared float sh[256];
void main() {
    int k = int(gl_WorkGroupID.x), lid = int(gl_LocalInvocationID.x);
    precise float sum = 0.0;
    int count = 0;
    for (int b = 0; b < T; b += 256) {
        for (int j = lid; j < 256; j += 32) sh[j] = (b + j < T) ? sqv[k * T + b + j] : -1.0;
        barrier();
        if (lid == 0) {
            int n = min(256, T - b);
            for (int j = 0; j < n; ++j) { float v = sh[j]; if (v >= 0.0) { sum = sum + v; count++; } }
        }
        barrier();
    }
    if (lid == 0) { io[k * 2] = floatBitsToUint(sum); io[k * 2 + 1] = uint(count); }
}
)GLSL";

const char* kFilt = R"GLSL(
#version 430
#define GS 128
#extension GL_ARB_gpu_shader_int64 : require
#define EXPDIV divRN(num, L2)
layout(local_size_x = GS) in;
layout(std430, binding = 7) readonly buffer TcB { float tc[]; };
layout(std430, binding = 8) readonly buffer VcB { float vc[]; };
layout(std430, binding = 11) readonly buffer FpB { float fp[]; };
layout(std430, binding = 6) readonly buffer LtB { float lt[]; };
layout(std430, binding = 9) readonly buffer VdB { double vd[]; };
layout(std430, binding = 10) readonly buffer PnB { int pn[]; };
layout(std430, binding = 12) readonly buffer DpB { double dp[]; };
layout(std430, binding = 14) writeonly buffer DoB { double dout[]; };
layout(std430, binding = 15) buffer FbB { uint fb[]; };
layout(std430, binding = 28) readonly buffer SgB { double sg[]; };
layout(std430, binding = 4) readonly buffer TiB { int ti[]; };
layout(std430, binding = 19) readonly buffer PmB { int pm[]; };
uniform int nTask;
uniform int perPose;
uniform int nL;
uniform int tOff[4];
uniform int vOff[4];
const float U = 5.9604645e-8;
const int K = 8;
const int TILE = 256;
const int COARSE = 16;
shared float kx[TILE], ky[TILE], kz[TILE]; shared int kv[TILE]; shared int kcount;
shared float rmn0[GS], rmn1[GS], rmn2[GS], rmx0[GS], rmx1[GS], rmx2[GS], rub[GS], rdl[GS];
shared float csx[64], csy[64], csz[64];
shared float bmn[3], bmx[3], ubS, dlS;
float ebound(float d2, float dl) { return 2.0 * (3.4641016 * sqrt(max(d2, 0.0)) * dl + 3.0 * dl * dl + 4.0 * U * d2) + 1e-9 * (d2 + 1.0); }
double nextUp(double x) {
    if (x == 0.0LF) return uint64BitsToDouble(1ul);
    uint64_t b = doubleBitsToUint64(x);
    return uint64BitsToDouble(x > 0.0LF ? b + 1ul : b - 1ul);
}
double nextDown(double x) { return -nextUp(-x); }

bool exactOk = true;
bool isEven(double x) { return (doubleBitsToUint64(x) & 1ul) == 0ul; }
double divRN(double a, double b) {
    precise double q = a / b;
    double qm = nextDown(q), qp = nextUp(q);
    precise double r0 = abs(fma(-q, b, a)), rm = abs(fma(-qm, b, a)), rp = abs(fma(-qp, b, a));
    double best = q; double rb = r0;
    if (rm < rb || (rm == rb && isEven(qm))) { best = qm; rb = rm; }
    if (rp < rb || (rp == rb && isEven(qp))) { best = qp; rb = rp; }

    double bm = nextDown(best), bp = nextUp(best);
    precise double sm = abs(fma(-bm, b, a)), sp = abs(fma(-bp, b, a));
    if (!((rb < sm || (rb == sm && isEven(best))) && (rb < sp || (rb == sp && isEven(best))))) exactOk = false;
    return best;
}

double sqrtRN(double x) {
    if (x <= 0.0LF) return sqrt(x);
    double y = sqrt(x);
    for (int it = 0; it < 4; ++it) {
        double yl = nextDown(y), yh = nextUp(y);
        precise double lo = fma(yl, y, -x), hi = fma(y, yh, -x);
        if (lo < 0.0LF && hi >= 0.0LF) return y;
        y = (lo >= 0.0LF) ? yl : yh;
    }
    exactOk = false;
    return y;
}
double d2pt(dvec3 a, dvec3 b) {
    precise double x = a.x - b.x, y = a.y - b.y, z = a.z - b.z;
    precise double r = x * x + y * y + z * z;
    return r;
}

double minSeg(double best, dvec3 q, dvec3 a, dvec3 aq, int sb) {
    double ab0 = sg[sb], ab1 = sg[sb + 1], ab2 = sg[sb + 2], L2 = sg[sb + 3];
    precise double num = ab0 * aq.x + ab1 * aq.y + ab2 * aq.z;
    if (L2 > 0.0LF && num <= 0.0LF) return best;
    double t = L2 > 0.0LF ? (EXPDIV) : 0.0LF;
    t = (t < 1.0LF) ? t : 1.0LF;
    t = (0.0LF < t) ? t : 0.0LF;
    precise double p0 = a.x + t * ab0, p1 = a.y + t * ab1, p2 = a.z + t * ab2;
    double s2 = d2pt(q, dvec3(p0, p1, p2));
    return (s2 < best) ? s2 : best;
}
dvec3 vtx(int v) { return dvec3(vd[v * 3], vd[v * 3 + 1], vd[v * 3 + 2]); }
void main() {
    int slot = int(gl_WorkGroupID.y) % nL, task = int(gl_WorkGroupID.y) / nL;
    int lid = int(gl_LocalInvocationID.x);
    int nT = tOff[slot + 1] - tOff[slot];
    int li = int(gl_WorkGroupID.x) * GS + lid;
    bool act = li < nT && ti[task * 2 + 1] != 0;
    int q = tOff[slot] + pm[tOff[slot] + (li < nT ? li : 0)];
    int pb = (task * nL + slot) * 16;
    precise float qx = tc[q * 3] - fp[pb + 9], qy = tc[q * 3 + 1] - fp[pb + 10], qz = tc[q * 3 + 2] - fp[pb + 11];
    precise float px = fp[pb + 0] * qx + fp[pb + 1] * qy + fp[pb + 2] * qz;
    precise float py = fp[pb + 3] * qx + fp[pb + 4] * qy + fp[pb + 5] * qz;
    precise float pz = fp[pb + 6] * qx + fp[pb + 7] * qy + fp[pb + 8] * qz;
    float pinf = max(abs(px), max(abs(py), abs(pz)));
    float dl = 2.0 * (fp[pb + 12] + U * (2.0 * fp[pb + 13] + pinf)) + 1e-9;
    int v0 = vOff[slot], v1 = vOff[slot + 1];

    int nv = v1 - v0;
    int stride = max(COARSE, (nv + 63) / 64);
    int ncs = (nv + stride - 1) / stride;
    for (int j = lid; j < ncs; j += GS) { int v = v0 + j * stride; csx[j] = vc[v * 3]; csy[j] = vc[v * 3 + 1]; csz[j] = vc[v * 3 + 2]; }
    barrier();
    float m1c = 3.0e38;
    if (act) for (int j = 0; j < ncs; ++j) {
        precise float dx = px - csx[j], dy = py - csy[j], dz = pz - csz[j];
        precise float d2 = dx * dx + dy * dy + dz * dz;
        m1c = min(m1c, d2);
    }

    rmn0[lid] = act ? px : 3.0e38; rmn1[lid] = act ? py : 3.0e38; rmn2[lid] = act ? pz : 3.0e38;
    rmx0[lid] = act ? px : -3.0e38; rmx1[lid] = act ? py : -3.0e38; rmx2[lid] = act ? pz : -3.0e38;
    rub[lid] = act ? m1c + ebound(m1c, dl) : -1.0; rdl[lid] = act ? dl : 0.0;
    barrier();
    for (int st = GS / 2; st > 0; st >>= 1) {
        if (lid < st) {
            rmn0[lid] = min(rmn0[lid], rmn0[lid + st]); rmn1[lid] = min(rmn1[lid], rmn1[lid + st]); rmn2[lid] = min(rmn2[lid], rmn2[lid + st]);
            rmx0[lid] = max(rmx0[lid], rmx0[lid + st]); rmx1[lid] = max(rmx1[lid], rmx1[lid + st]); rmx2[lid] = max(rmx2[lid], rmx2[lid + st]);
            rub[lid] = max(rub[lid], rub[lid + st]); rdl[lid] = max(rdl[lid], rdl[lid + st]);
        }
        barrier();
    }
    if (lid == 0) { bmn[0] = rmn0[0]; bmn[1] = rmn1[0]; bmn[2] = rmn2[0]; bmx[0] = rmx0[0]; bmx[1] = rmx1[0]; bmx[2] = rmx2[0]; ubS = rub[0]; dlS = rdl[0]; }
    barrier();
    float ub = ubS, dlm = dlS;
    float m1 = 3.0e38, lim = 3.0e38, quick = 3.0e38;
    float cd[K]; int ci[K]; int nc = 0; bool over = false;
    for (int base = v0; base < v1 && ub >= 0.0; base += TILE) {
        if (lid == 0) kcount = 0;
        barrier();
        for (int j = lid; j < TILE; j += GS) {
            int v = base + j;
            if (v < v1) {
                float x = vc[v * 3], y = vc[v * 3 + 1], z = vc[v * 3 + 2];
                float gx = max(max(bmn[0] - x, x - bmx[0]), 0.0), gy = max(max(bmn[1] - y, y - bmx[1]), 0.0), gz = max(max(bmn[2] - z, z - bmx[2]), 0.0);
                float lb = gx * gx + gy * gy + gz * gz;

                if (lb * (1.0 - 1e-5) - ebound(lb, dlm) <= ub) { int at = atomicAdd(kcount, 1); kx[at] = x; ky[at] = y; kz[at] = z; kv[at] = v; }
            }
        }
        barrier();
        if (act) {
            int cnt = kcount;
            for (int c2 = 0; c2 < cnt; ++c2) {
                precise float dx = px - kx[c2], dy = py - ky[c2], dz = pz - kz[c2];
                precise float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > quick) continue;
                if (d2 < m1) { m1 = d2; lim = m1 + ebound(m1, dl); quick = (dl < 0.05) ? lim + ebound(2.0 * lim + 1.0, dl) : 3.0e38; }
                if (d2 - ebound(d2, dl) <= lim) {
                    if (nc == K) {
                        int w = 0;
                        for (int c = 0; c < K; ++c) if (cd[c] - ebound(cd[c], dl) <= lim) { cd[w] = cd[c]; ci[w] = ci[c]; ++w; }
                        nc = w;
                    }
                    if (nc < K) { cd[nc] = d2; ci[nc] = kv[c2]; ++nc; } else over = true;
                }
            }
        }
        barrier();
    }
    if (!act) return;
    int w = 0;
    for (int c = 0; c < nc; ++c) if (cd[c] - ebound(cd[c], dl) <= lim) { cd[w] = cd[c]; ci[w] = ci[c]; ++w; }

    int id = task * perPose + q;
    int g = task * 16;
    precise double q0 = double(lt[q * 3]) - dp[g + 9], q1 = double(lt[q * 3 + 1]) - dp[g + 10], q2 = double(lt[q * 3 + 2]) - dp[g + 11];
    precise double p0 = dp[g + 0] * q0 + dp[g + 1] * q1 + dp[g + 2] * q2;
    precise double p1 = dp[g + 3] * q0 + dp[g + 4] * q1 + dp[g + 5] * q2;
    precise double p2 = dp[g + 6] * q0 + dp[g + 7] * q1 + dp[g + 8] * q2;
    dvec3 p = dvec3(p0, p1, p2);
    int bi = -1; double best = 0.0LF; int ties = 0;
    if (!over && w == 1) { bi = ci[0]; best = d2pt(p, vtx(bi)); ties = 1; }
    else if (!over && w > 1) {
        for (int c = 0; c < w; ++c) { int v = ci[c]; double d2 = d2pt(p, vtx(v)); if (bi < 0 || d2 < best) { best = d2; bi = v; ties = 1; } else if (d2 == best) ++ties; }
    } else {
        for (int v = v0; v < v1; ++v) { double d2 = d2pt(p, vtx(v)); if (bi < 0 || d2 < best) { best = d2; bi = v; ties = 1; } else if (d2 == best) ++ties; }
    }
    if (ties != 1) { atomicOr(fb[task], 1u); dout[id] = 0.0LF; return; }
    dvec3 v = vtx(bi);
    int pv = pn[bi * 2], nx = pn[bi * 2 + 1];
    precise double aq0 = p.x - v.x, aq1 = p.y - v.y, aq2 = p.z - v.z;
    dvec3 aq = dvec3(aq0, aq1, aq2);
    if (pv >= 0) best = minSeg(best, p, v, aq, bi * 8);
    if (nx >= 0) best = minSeg(best, p, v, aq, bi * 8 + 4);
    precise double d = dp[g + 12] * sqrtRN(best);
    precise double dd = d * d;
    if (!exactOk) { atomicOr(fb[task], 1u); dout[id] = 0.0LF; return; }
    dout[id] = dd;
}
)GLSL";

const char* kSum = R"GLSL(
#version 430
layout(local_size_x = 32) in;
layout(std430, binding = 14) readonly buffer DoB { double dout[]; };
layout(std430, binding = 16) writeonly buffer LsB { double ls[]; };
layout(std430, binding = 4) readonly buffer TiB { int ti[]; };
uniform int nTask;
uniform int perPose;
uniform int nL;
uniform int tOff[4];
uniform int slotLayer[4];
shared double sh[256];
void main() {
    int id = int(gl_WorkGroupID.x), lid = int(gl_LocalInvocationID.x);
    int task = id / nL, slot = id - task * nL;
    if (ti[task * 2 + 1] == 0) return;
    precise double sum = 0.0LF;
    int q0 = tOff[slot], q1 = tOff[slot + 1];
    for (int b = q0; b < q1; b += 256) {
        for (int j = lid; j < 256; j += 32) sh[j] = (b + j < q1) ? dout[task * perPose + b + j] : 0.0LF;
        barrier();
        if (lid == 0) {
            int n = min(256, q1 - b);
            int j = 0;
            for (; j + 8 <= n; j += 8) {
                double a0 = sh[j], a1 = sh[j + 1], a2 = sh[j + 2], a3 = sh[j + 3], a4 = sh[j + 4], a5 = sh[j + 5], a6 = sh[j + 6], a7 = sh[j + 7];
                sum = sum + a0; sum = sum + a1; sum = sum + a2; sum = sum + a3; sum = sum + a4; sum = sum + a5; sum = sum + a6; sum = sum + a7;
            }
            for (; j < n; ++j) sum = sum + sh[j];
        }
        barrier();
    }
    if (lid == 0) ls[task * 3 + slotLayer[slot]] = sum;
}
)GLSL";

const char* kCell = R"GLSL(
#version 430
layout(local_size_x = 64) in;
layout(std430, binding = 20) readonly buffer BpB { float bp[]; };
layout(std430, binding = 21) buffer CcB { int cc[]; };
layout(std430, binding = 22) readonly buffer CoB { int co[]; };
layout(std430, binding = 23) writeonly buffer ClB { int cl[]; };
uniform int nP;
uniform ivec3 dims;
uniform vec3 org;
uniform float h;
uniform float mg;
uniform float R;
uniform int pass;
void main() {
    int c = int(gl_GlobalInvocationID.x);
    if (c >= dims.x * dims.y * dims.z) return;
    int cz = c / (dims.x * dims.y), r = c - cz * dims.x * dims.y, cy = r / dims.x, cx = r - cy * dims.x;
    vec3 bmin = org + vec3(cx, cy, cz) * h - vec3(mg), bmax = org + vec3(cx + 1, cy + 1, cz + 1) * h + vec3(mg);
    float U = 3.0e38;
    for (int i = 0; i < nP; ++i) {
        vec3 p = vec3(bp[i * 3], bp[i * 3 + 1], bp[i * 3 + 2]);
        vec3 f = max(abs(p - bmin), abs(p - bmax));
        U = min(U, dot(f, f));
    }
    float thr = min(sqrt(U), R) * (1.0 + 1e-5) + 1e-3;
    float thr2 = thr * thr;
    int n = 0, o = (pass == 1) ? co[c] : 0;
    for (int i = 0; i < nP; ++i) {
        vec3 p = vec3(bp[i * 3], bp[i * 3 + 1], bp[i * 3 + 2]);
        vec3 g = max(max(bmin - p, p - bmax), vec3(0.0));
        if (dot(g, g) * (1.0 - 1e-5) <= thr2) { if (pass == 1) cl[o + n] = i; n++; }
    }
    if (pass == 0) cc[c] = n;
}
)GLSL";

const char* kNn = R"GLSL(
#version 430
layout(local_size_x = 128) in;
layout(std430, binding = 24) readonly buffer QbB { float qb[]; };
layout(std430, binding = 25) readonly buffer ApB { float ap[]; };
layout(std430, binding = 22) readonly buffer CoB { int co[]; };
layout(std430, binding = 21) readonly buffer CcB { int cc[]; };
layout(std430, binding = 23) readonly buffer ClB { int cl[]; };
layout(std430, binding = 26) writeonly buffer DqB { float dq[]; };
uniform int nQ;
uniform ivec3 dims;
uniform vec3 org;
uniform float h;
uniform mat4 toBase;
uniform float maxDistSq;
void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= nQ) return;
    vec3 q = vec3(qb[i * 3], qb[i * 3 + 1], qb[i * 3 + 2]);
    vec3 b = (toBase * vec4(q, 1.0)).xyz;
    ivec3 ci = ivec3(floor((b - org) / h));
    float res = uintBitsToFloat(0x7f800000u);
    if (all(greaterThanEqual(ci, ivec3(0))) && all(lessThan(ci, dims))) {
        int c = (ci.z * dims.y + ci.y) * dims.x + ci.x;
        int o = co[c], n = cc[c];
        float best = uintBitsToFloat(0x7f800000u);
        for (int k = 0; k < n; ++k) {
            int j = cl[o + k];
            precise float dx = q.x - ap[j * 3], dy = q.y - ap[j * 3 + 1], dz = q.z - ap[j * 3 + 2];
            precise float d2 = dx * dx + dy * dy + dz * dz;
            best = min(best, d2);
        }
        if (best < maxDistSq) res = best;
    }
    dq[i] = res;
}
)GLSL";
}

struct GpuGen::Impl {
    GLFWwindow* win = nullptr;
    GLuint pInner = 0, pInnerSum = 0, pFilt = 0, pSum = 0;
    GLuint buf[29] = {};
    size_t cap[29] = {};
    GLuint pCell = 0, pNn = 0;
    int nQ = 0, nB = 0; int dims[3] = {0, 0, 0}; float org[3] = {0, 0, 0}; float h = 1.0f;

    int T = 0; std::vector<float> baseAll; int baseOff[kMaxRuns] = {}; int baseN[kMaxRuns] = {}; float maxDistSq[kMaxRuns] = {};
    int keepFar = 0; std::vector<int> t2e; bool baseDirty = true, t2eDirty = true; int maxBase = 0;

    int nL = 0, perPose = 0, maxSlotT = 0, gs = 128;
    int tOff[4] = {}, vOff[4] = {}, slotLayer[4] = {};
    std::array<std::array<double, 3>, 3> c{}, tc{}, tmax{}; std::array<double, 3> B{};
};

GpuGen::GpuGen() : d_(new Impl) {}
GpuGen::~GpuGen()
{
    if (!d_) return;
    if (d_->win) {
        glfwMakeContextCurrent(d_->win);
        for (GLuint p : {d_->pInner, d_->pInnerSum, d_->pFilt, d_->pSum}) if (p) glDeleteProgram(p);
        glDeleteBuffers(29, d_->buf); if (d_->pCell) glDeleteProgram(d_->pCell); if (d_->pNn) glDeleteProgram(d_->pNn);
        glfwDestroyWindow(d_->win);
    }
    delete d_;
}

bool GpuGen::init()
{
#ifndef _WIN32
    const char* noNv = std::getenv("CM_NO_NVIDIA");
    if (!(noNv && std::strcmp(noNv, "1") == 0)) { setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 0); setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 0); }
#endif
    if (!glfwInit()) { info_ = "glfwInit failed"; return false; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    d_->win = glfwCreateWindow(16, 16, "gpu-gen", nullptr, nullptr);
    if (!d_->win) { info_ = "glfwCreateWindow (GL 4.3) failed"; return false; }
    glfwMakeContextCurrent(d_->win);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { info_ = "glewInit failed"; return false; }
    glGetError();
    auto build = [&](const char* src, GLuint& prog, const char* name) -> bool {
        const GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(sh, 1, &src, nullptr); glCompileShader(sh);
        GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) { char log[8192]; glGetShaderInfoLog(sh, sizeof log, nullptr, log); info_ = std::string(name) + ": " + log; return false; }
        prog = glCreateProgram(); glAttachShader(prog, sh); glLinkProgram(prog); glDeleteShader(sh);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) { char log[8192]; glGetProgramInfoLog(prog, sizeof log, nullptr, log); info_ = std::string(name) + " link: " + log; return false; }
        return true;
    };
    { const char* g = std::getenv("CMDR_GPU_GS"); const int v = g ? std::atoi(g) : 128; d_->gs = (v == 32 || v == 64 || v == 128 || v == 256) ? v : 128; }
    std::string filtSrc = kFilt;
    { const std::string from = "#define GS 128", to = "#define GS " + std::to_string(d_->gs); const size_t at = filtSrc.find(from); if (at != std::string::npos) filtSrc.replace(at, from.size(), to); }
    if (!build(kInner, d_->pInner, "inner") || !build(kInnerSum, d_->pInnerSum, "inner-sum") || !build(filtSrc.c_str(), d_->pFilt, "filter") || !build(kSum, d_->pSum, "sum") || !build(kCell, d_->pCell, "cell") || !build(kNn, d_->pNn, "nn")) return false;
    {
        GLint maxBind = 0, maxBlocks = 0;
        glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxBind); glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxBlocks);
        if (maxBind < 29 || maxBlocks < 12) { info_ = "SSBO limits too small (bindings " + std::to_string(maxBind) + ", compute blocks " + std::to_string(maxBlocks) + ")"; return false; }
    }
    glGenBuffers(29, d_->buf);
    info_ = std::string((const char*)glGetString(GL_RENDERER)) + " / " + (const char*)glGetString(GL_VERSION);
    return true;
}

namespace {
void upload(GLuint b, size_t& cap, size_t bytes, const void* data, GLenum usage)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    if (bytes == 0) bytes = 4;
    if (bytes > cap) { cap = bytes; glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, nullptr, usage); }
    if (data) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, data);
}
}

bool GpuGen::setLine(const line3d::Line3dTerm& term)
{
    Impl& I = *d_; glfwMakeContextCurrent(I.win);
    std::vector<float> lt, ltc, lvc; std::vector<double> lvd, lsg; std::vector<int> lpn;
    I.nL = 0; I.perPose = 0; I.maxSlotT = 0;
    for (int l = 0; l < line3d::kLayers; ++l) {
        if (!term.layerPresent(l)) continue;
        const int k = I.nL++;
        I.slotLayer[k] = l; I.tOff[k] = I.perPose; const int vbase = (int)(lvd.size() / 3); I.vOff[k] = vbase;
        const std::vector<double>& V = term.kdPts(l); const std::vector<int>& pv = term.kdPrev(l); const std::vector<int>& nx = term.kdNext(l);
        const size_t nv = V.size() / 3;
        double cc[3] = {0, 0, 0};
        for (size_t i = 0; i < nv; ++i) for (int a = 0; a < 3; ++a) cc[a] += V[i * 3 + a];
        for (int a = 0; a < 3; ++a) { cc[a] = nv ? cc[a] / (double)nv : 0.0; I.c[(size_t)l][(size_t)a] = cc[a]; }
        double b = 0;
        for (size_t i = 0; i < nv; ++i) {
            for (int a = 0; a < 3; ++a) { const double w = V[i * 3 + a] - cc[a]; lvc.push_back((float)w); b = std::max(b, std::fabs(w)); lvd.push_back(V[i * 3 + a]); }
            lpn.push_back(pv[i] >= 0 ? vbase + pv[i] : -1); lpn.push_back(nx[i] >= 0 ? vbase + nx[i] : -1);
            for (int side = 0; side < 2; ++side) {
                const int o = side == 0 ? pv[i] : nx[i];
                if (o < 0) { for (int e = 0; e < 4; ++e) lsg.push_back(0.0); continue; }
                const double ab[3] = {V[(size_t)o * 3] - V[i * 3], V[(size_t)o * 3 + 1] - V[i * 3 + 1], V[(size_t)o * 3 + 2] - V[i * 3 + 2]};
                const double L2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
                lsg.push_back(ab[0]); lsg.push_back(ab[1]); lsg.push_back(ab[2]); lsg.push_back(L2);
            }
        }
        I.B[(size_t)l] = b * (1.0 + 1e-6) + 1e-9;
        const std::vector<float>& Tg = term.targets(l);
        const size_t nt = Tg.size() / 3;
        for (int a = 0; a < 3; ++a) { double sa = 0; for (size_t i = 0; i < nt; ++i) sa += Tg[i * 3 + a]; I.tc[(size_t)l][(size_t)a] = nt ? sa / (double)nt : 0.0; I.tmax[(size_t)l][(size_t)a] = 0; }
        for (size_t i = 0; i < Tg.size(); ++i) {
            lt.push_back(Tg[i]);
            const double w = (double)Tg[i] - I.tc[(size_t)l][i % 3]; ltc.push_back((float)w); I.tmax[(size_t)l][i % 3] = std::max(I.tmax[(size_t)l][i % 3], std::fabs(w));
        }
        I.maxSlotT = std::max(I.maxSlotT, (int)nt);
        I.perPose += (int)nt;
    }
    if (I.nL == 0) { info_ += "  (line term has no layer)"; return false; }
    I.tOff[I.nL] = I.perPose; I.vOff[I.nL] = (int)(lvd.size() / 3);
    for (int k = I.nL + 1; k < 4; ++k) { I.tOff[k] = I.perPose; I.vOff[k] = I.vOff[I.nL]; }

    std::vector<int> pm((size_t)I.perPose);
    for (int k = 0; k < I.nL; ++k) {
        const int a = I.tOff[k], n = I.tOff[k + 1] - a;
        float lo[3] = {1e30f, 1e30f, 1e30f}, hi[3] = {-1e30f, -1e30f, -1e30f};
        for (int i = 0; i < n; ++i) for (int c = 0; c < 3; ++c) { lo[c] = std::min(lo[c], ltc[(size_t)(a + i) * 3 + c]); hi[c] = std::max(hi[c], ltc[(size_t)(a + i) * 3 + c]); }
        std::vector<std::pair<uint32_t, int>> key((size_t)n);
        for (int i = 0; i < n; ++i) {
            uint32_t m = 0; uint32_t g[3];
            for (int c = 0; c < 3; ++c) { const float w = hi[c] > lo[c] ? (ltc[(size_t)(a + i) * 3 + c] - lo[c]) / (hi[c] - lo[c]) : 0.0f; g[c] = (uint32_t)std::min(1023.0f, std::max(0.0f, w * 1023.0f)); }
            for (int b = 9; b >= 0; --b) for (int c = 0; c < 3; ++c) m = (m << 1) | ((g[c] >> b) & 1u);
            key[(size_t)i] = {m, i};
        }
        std::sort(key.begin(), key.end());
        for (int i = 0; i < n; ++i) pm[(size_t)(a + i)] = key[(size_t)i].second;
    }
    upload(I.buf[19], I.cap[19], pm.size() * 4, pm.data(), GL_STATIC_DRAW);
    upload(I.buf[6], I.cap[6], lt.size() * 4, lt.data(), GL_STATIC_DRAW);
    upload(I.buf[7], I.cap[7], ltc.size() * 4, ltc.data(), GL_STATIC_DRAW);
    upload(I.buf[8], I.cap[8], lvc.size() * 4, lvc.data(), GL_STATIC_DRAW);
    upload(I.buf[9], I.cap[9], lvd.size() * 8, lvd.data(), GL_STATIC_DRAW);
    upload(I.buf[10], I.cap[10], lpn.size() * 4, lpn.data(), GL_STATIC_DRAW);
    upload(I.buf[28], I.cap[28], lsg.size() * 8, lsg.data(), GL_STATIC_DRAW);
    return glGetError() == GL_NO_ERROR;
}

bool GpuGen::setTargets(const std::vector<float>& tg)
{
    Impl& I = *d_; glfwMakeContextCurrent(I.win);
    I.T = (int)(tg.size() / 3);
    upload(I.buf[0], I.cap[0], tg.size() * 4, tg.data(), GL_STATIC_DRAW);
    I.t2e.assign((size_t)kMaxRuns * I.T, -1); I.t2eDirty = true;
    return true;
}

bool GpuGen::setRun(int run, const std::vector<float>& base, float maxDistSq, bool keepFar)
{
    Impl& I = *d_;
    if (run < 0 || run >= kMaxRuns) return false;
    const int n = (int)(base.size() / 3);

    if (n > I.maxBase) {
        std::vector<float> nb((size_t)kMaxRuns * n * 3, 0.0f);
        for (int r = 0; r < kMaxRuns; ++r) if (I.baseN[r]) std::copy(I.baseAll.begin() + (size_t)r * I.maxBase * 3, I.baseAll.begin() + ((size_t)r * I.maxBase + I.baseN[r]) * 3, nb.begin() + (size_t)r * n * 3);
        I.baseAll.swap(nb); I.maxBase = n;
    }
    std::copy(base.begin(), base.end(), I.baseAll.begin() + (size_t)run * I.maxBase * 3);
    I.baseN[run] = n; I.maxDistSq[run] = maxDistSq; I.keepFar = keepFar ? 1 : 0;
    for (int r = 0; r < kMaxRuns; ++r) I.baseOff[r] = r * I.maxBase;
    I.baseDirty = true;
    return true;
}

bool GpuGen::setTgtToEval(int run, const std::vector<int>& t2e)
{
    Impl& I = *d_;
    if (run < 0 || run >= kMaxRuns || (int)t2e.size() != I.T) return false;
    std::copy(t2e.begin(), t2e.end(), I.t2e.begin() + (size_t)run * I.T);
    I.t2eDirty = true;
    return true;
}

bool GpuGen::evaluate(const std::vector<mm::GenTask>& tasks, std::vector<mm::GenResult>& out)
{
    Impl& I = *d_;
    glfwMakeContextCurrent(I.win);
    {
        static const long failAfter = std::getenv("CMDR_GPU_FAIL_AFTER") ? std::atol(std::getenv("CMDR_GPU_FAIL_AFTER")) : -1;
        if (failAfter >= 0 && calls >= failAfter) { out.assign(tasks.size(), mm::GenResult()); return false; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int nT = (int)tasks.size();
    out.assign((size_t)nT, mm::GenResult());
    if (nT == 0) return true;
    if (I.baseDirty) { upload(I.buf[1], I.cap[1], I.baseAll.size() * 4, I.baseAll.data(), GL_DYNAMIC_DRAW); I.baseDirty = false; }
    if (I.t2eDirty) { upload(I.buf[2], I.cap[2], I.t2e.size() * 4, I.t2e.data(), GL_DYNAMIC_DRAW); I.t2eDirty = false; }
    std::vector<float> tm((size_t)nT * 16); std::vector<int> ti((size_t)nT * 2);
    std::vector<float> fp((size_t)nT * I.nL * 16, 0.0f); std::vector<double> dp((size_t)nT * 16, 0.0);
    const double u = std::ldexp(1.0, -24);
    for (int k = 0; k < nT; ++k) {
        const mm::GenTask& g = tasks[(size_t)k];
        for (int e = 0; e < 16; ++e) tm[(size_t)k * 16 + e] = g.M[(size_t)e];
        ti[(size_t)k * 2] = g.run; ti[(size_t)k * 2 + 1] = g.line ? 1 : 0;
        if (!g.line) continue;
        const double* Ai = g.Ai.data(); const double* t = g.t.data();
        for (int e = 0; e < 9; ++e) dp[(size_t)k * 16 + e] = Ai[e];
        for (int r = 0; r < 3; ++r) dp[(size_t)k * 16 + 9 + r] = t[r];
        dp[(size_t)k * 16 + 12] = g.s;
        const double det = Ai[0] * (Ai[4] * Ai[8] - Ai[5] * Ai[7]) - Ai[1] * (Ai[3] * Ai[8] - Ai[5] * Ai[6]) + Ai[2] * (Ai[3] * Ai[7] - Ai[4] * Ai[6]);
        double A[9];
        A[0] = (Ai[4] * Ai[8] - Ai[5] * Ai[7]) / det; A[1] = (Ai[2] * Ai[7] - Ai[1] * Ai[8]) / det; A[2] = (Ai[1] * Ai[5] - Ai[2] * Ai[4]) / det;
        A[3] = (Ai[5] * Ai[6] - Ai[3] * Ai[8]) / det; A[4] = (Ai[0] * Ai[8] - Ai[2] * Ai[6]) / det; A[5] = (Ai[2] * Ai[3] - Ai[0] * Ai[5]) / det;
        A[6] = (Ai[3] * Ai[7] - Ai[4] * Ai[6]) / det; A[7] = (Ai[1] * Ai[6] - Ai[0] * Ai[7]) / det; A[8] = (Ai[0] * Ai[4] - Ai[1] * Ai[3]) / det;
        for (int sl = 0; sl < I.nL; ++sl) {
            const int l = I.slotLayer[sl];
            double tp[3];
            for (int r = 0; r < 3; ++r) tp[r] = t[r] + A[r * 3] * I.c[(size_t)l][0] + A[r * 3 + 1] * I.c[(size_t)l][1] + A[r * 3 + 2] * I.c[(size_t)l][2] - I.tc[(size_t)l][(size_t)r];
            float* o = &fp[((size_t)k * I.nL + sl) * 16];
            for (int e = 0; e < 9; ++e) o[e] = (float)Ai[e];
            for (int r = 0; r < 3; ++r) o[9 + r] = (float)tp[r];
            double dpm = 0;
            for (int r = 0; r < 3; ++r) { double sr = 0; for (int cc = 0; cc < 3; ++cc) sr += std::fabs(Ai[r * 3 + cc]) * (I.tmax[(size_t)l][(size_t)cc] + std::fabs(tp[cc])); dpm = std::max(dpm, sr); }
            o[12] = (float)(8.0 * u * dpm + 1e-9);
            o[13] = (float)I.B[(size_t)l];
        }
    }
    upload(I.buf[3], I.cap[3], tm.size() * 4, tm.data(), GL_DYNAMIC_DRAW);
    upload(I.buf[4], I.cap[4], ti.size() * 4, ti.data(), GL_DYNAMIC_DRAW);
    upload(I.buf[5], I.cap[5], (size_t)nT * 8, nullptr, GL_DYNAMIC_READ);
    upload(I.buf[11], I.cap[11], fp.size() * 4, fp.data(), GL_DYNAMIC_DRAW);
    upload(I.buf[12], I.cap[12], dp.size() * 8, dp.data(), GL_DYNAMIC_DRAW);
    const size_t nQ = (size_t)nT * I.perPose;
    upload(I.buf[14], I.cap[14], nQ * 8, nullptr, GL_DYNAMIC_COPY);
    { std::vector<unsigned> z((size_t)nT, 0u); upload(I.buf[15], I.cap[15], z.size() * 4, z.data(), GL_DYNAMIC_COPY); }
    { std::vector<double> z((size_t)nT * 3, 0.0); upload(I.buf[16], I.cap[16], z.size() * 8, z.data(), GL_DYNAMIC_COPY); }
    upload(I.buf[17], I.cap[17], (size_t)nT * std::max(1, I.T) * 4, nullptr, GL_DYNAMIC_COPY);
    for (int b = 0; b < 20; ++b) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 27, I.buf[27]);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 28, I.buf[28]);
    const auto t1 = std::chrono::steady_clock::now();
    if (profile) glFinish();
    auto tk = std::chrono::steady_clock::now();
    auto uni = [](GLuint p, const char* n) { return glGetUniformLocation(p, n); };

    glUseProgram(I.pInner);
    glUniform1i(uni(I.pInner, "nTask"), nT); glUniform1i(uni(I.pInner, "T"), I.T);
    glUniform1iv(uni(I.pInner, "baseOff"), kMaxRuns, I.baseOff); glUniform1fv(uni(I.pInner, "maxDistSq"), kMaxRuns, I.maxDistSq);
    glUniform1i(uni(I.pInner, "keepFar"), I.keepFar);
    glDispatchCompute((GLuint)((I.T + 127) / 128), (GLuint)nT, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glUseProgram(I.pInnerSum);
    glUniform1i(uni(I.pInnerSum, "T"), I.T);
    glDispatchCompute((GLuint)nT, 1, 1);
    if (profile) { glFinish(); const auto tn = std::chrono::steady_clock::now(); tK[0] += std::chrono::duration<double>(tn - tk).count(); tk = tn; }

    glUseProgram(I.pFilt);
    glUniform1i(uni(I.pFilt, "nTask"), nT); glUniform1i(uni(I.pFilt, "perPose"), I.perPose); glUniform1i(uni(I.pFilt, "nL"), I.nL);
    glUniform1iv(uni(I.pFilt, "tOff"), 4, I.tOff); glUniform1iv(uni(I.pFilt, "vOff"), 4, I.vOff);
    glDispatchCompute((GLuint)((I.maxSlotT + I.gs - 1) / I.gs), (GLuint)(nT * I.nL), 1);
    if (profile) { glFinish(); const auto tn = std::chrono::steady_clock::now(); tK[1] += std::chrono::duration<double>(tn - tk).count(); tk = tn; }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glUseProgram(I.pSum);
    glUniform1i(uni(I.pSum, "nTask"), nT); glUniform1i(uni(I.pSum, "perPose"), I.perPose); glUniform1i(uni(I.pSum, "nL"), I.nL);
    glUniform1iv(uni(I.pSum, "tOff"), 4, I.tOff); glUniform1iv(uni(I.pSum, "slotLayer"), 4, I.slotLayer);
    glDispatchCompute((GLuint)(nT * I.nL), 1, 1);
    if (profile) { glFinish(); const auto tn = std::chrono::steady_clock::now(); tK[3] += std::chrono::duration<double>(tn - tk).count(); tk = tn; }
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    if (glGetError() != GL_NO_ERROR) return false;

    {
        static const char* wm = std::getenv("CMDR_GPU_WAIT");
        const std::string w = wm ? wm : "none";
        if (w == "finish") glFinish();
        else if (w == "fence") {
            GLsync fs = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            glFlush();
            while (glClientWaitSync(fs, 0, 200000) == GL_TIMEOUT_EXPIRED) {}
            glDeleteSync(fs);
        }
    }
    std::vector<unsigned> io((size_t)nT * 2), fb((size_t)nT); std::vector<double> ls((size_t)nT * 3);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[5]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(io.size() * 4), io.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[15]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(fb.size() * 4), fb.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[16]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(ls.size() * 8), ls.data());
    for (int k = 0; k < nT; ++k) {
        mm::GenResult& r = out[(size_t)k];
        std::memcpy(&r.sumSq, &io[(size_t)k * 2], 4); r.count = (int)io[(size_t)k * 2 + 1];
        for (int l = 0; l < 3; ++l) r.lineSum[(size_t)l] = ls[(size_t)k * 3 + l];
        r.lineFallback = fb[(size_t)k] != 0;
    }
    const auto t2 = std::chrono::steady_clock::now();
    tPrep += std::chrono::duration<double>(t1 - t0).count(); tGpu += std::chrono::duration<double>(t2 - t1).count();
    calls++; this->tasks += nT;
    return glGetError() == GL_NO_ERROR;
}

bool GpuGen::nnSetCloud(const std::vector<float>& xyz)
{
    Impl& I = *d_; glfwMakeContextCurrent(I.win);
    I.nQ = (int)(xyz.size() / 3);
    upload(I.buf[24], I.cap[24], xyz.size() * 4, xyz.data(), GL_STATIC_DRAW);
    upload(I.buf[26], I.cap[26], xyz.size() / 3 * 4, nullptr, GL_DYNAMIC_READ);
    return glGetError() == GL_NO_ERROR;
}

bool GpuGen::nnSetBase(const std::vector<float>& bp, double R)
{
    Impl& I = *d_; glfwMakeContextCurrent(I.win);
    const auto t0 = std::chrono::steady_clock::now();
    I.nB = (int)(bp.size() / 3);
    if (I.nB == 0) return false;
    double mn[3] = {1e300, 1e300, 1e300}, mx[3] = {-1e300, -1e300, -1e300};
    for (int i = 0; i < I.nB; ++i) for (int a = 0; a < 3; ++a) { mn[a] = std::min(mn[a], (double)bp[(size_t)i * 3 + a]); mx[a] = std::max(mx[a], (double)bp[(size_t)i * 3 + a]); }
    const double ext = R * 1.001 + 0.05;
    double sz[3]; for (int a = 0; a < 3; ++a) { mn[a] -= ext; mx[a] += ext; sz[a] = mx[a] - mn[a]; }
    const char* ec = std::getenv("CMDR_NN_CELLS");
    const double cells = ec ? std::atof(ec) : 32768.0;
    double h = std::cbrt(sz[0] * sz[1] * sz[2] / cells); h = std::max(h, 1.0);
    for (int a = 0; a < 3; ++a) { I.dims[a] = std::max(1, (int)std::ceil(sz[a] / h)); I.org[a] = (float)mn[a]; }
    I.h = (float)h;
    const int nc = I.dims[0] * I.dims[1] * I.dims[2];
    upload(I.buf[20], I.cap[20], bp.size() * 4, bp.data(), GL_DYNAMIC_DRAW);
    upload(I.buf[21], I.cap[21], (size_t)nc * 4, nullptr, GL_DYNAMIC_COPY);
    upload(I.buf[22], I.cap[22], (size_t)nc * 4, nullptr, GL_DYNAMIC_COPY);
    for (int b : {20, 21, 22}) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    glUseProgram(I.pCell);
    auto uni = [&](const char* n) { return glGetUniformLocation(I.pCell, n); };
    glUniform1i(uni("nP"), I.nB); glUniform3i(uni("dims"), I.dims[0], I.dims[1], I.dims[2]);
    glUniform3f(uni("org"), I.org[0], I.org[1], I.org[2]); glUniform1f(uni("h"), I.h);
    glUniform1f(uni("mg"), 0.01f); glUniform1f(uni("R"), (float)(R * 1.001 + 0.01));
    glUniform1i(uni("pass"), 0);
    glDispatchCompute((GLuint)((nc + 63) / 64), 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    std::vector<int> cnt((size_t)nc), off((size_t)nc);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[21]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)nc * 4, cnt.data());
    long long tot = 0; for (int c = 0; c < nc; ++c) { off[(size_t)c] = (int)tot; tot += cnt[(size_t)c]; if (tot > 0x7fffffffLL) return false; }
    upload(I.buf[22], I.cap[22], (size_t)nc * 4, off.data(), GL_DYNAMIC_COPY);
    upload(I.buf[23], I.cap[23], (size_t)std::max<long long>(tot, 1) * 4, nullptr, GL_DYNAMIC_COPY);
    for (int b : {20, 21, 22, 23}) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    glUseProgram(I.pCell); glUniform1i(uni("pass"), 1);
    glDispatchCompute((GLuint)((nc + 63) / 64), 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    tNnBuild += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); nnBuilds++;
    nnAvgCand = (double)tot / nc;
    return glGetError() == GL_NO_ERROR;
}

bool GpuGen::nnQuery(const std::array<double, 16>& toBase, const std::vector<float>& ap, float maxDistSq, std::vector<float>& d2)
{
    Impl& I = *d_; glfwMakeContextCurrent(I.win);
    const auto t0 = std::chrono::steady_clock::now();
    if ((int)(ap.size() / 3) != I.nB) return false;
    upload(I.buf[25], I.cap[25], ap.size() * 4, ap.data(), GL_DYNAMIC_DRAW);
    for (int b : {21, 22, 23, 24, 25, 26}) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    glUseProgram(I.pNn);
    auto uni = [&](const char* n) { return glGetUniformLocation(I.pNn, n); };
    float m[16]; for (int e = 0; e < 16; ++e) m[e] = (float)toBase[(size_t)e];
    glUniform1i(uni("nQ"), I.nQ); glUniform3i(uni("dims"), I.dims[0], I.dims[1], I.dims[2]);
    glUniform3f(uni("org"), I.org[0], I.org[1], I.org[2]); glUniform1f(uni("h"), I.h);
    glUniformMatrix4fv(uni("toBase"), 1, GL_FALSE, m); glUniform1f(uni("maxDistSq"), maxDistSq);
    glDispatchCompute((GLuint)((I.nQ + 127) / 128), 1, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    d2.resize((size_t)I.nQ);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[26]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)I.nQ * 4, d2.data());
    tNnQuery += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); nnQueries++;
    return glGetError() == GL_NO_ERROR;
}

}

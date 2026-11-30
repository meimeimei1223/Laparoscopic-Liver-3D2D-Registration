#include "GpuOutline.h"
#include "Sil3dOutline.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <omp.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace cmdr {
namespace gpuv3 {

namespace {

const char* kHead = R"GLSL(
#version 450
#extension GL_ARB_gpu_shader_int64 : require
bool exactOk = true;
double nextUp(double x) {
    if (x == 0.0LF) return uint64BitsToDouble(1ul);
    uint64_t b = doubleBitsToUint64(x);
    return uint64BitsToDouble(x > 0.0LF ? b + 1ul : b - 1ul);
}
double nextDown(double x) { return -nextUp(-x); }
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
double dmin(double a, double b) { return (b < a) ? b : a; }
double dmax(double a, double b) { return (a < b) ? b : a; }
layout(std430, binding = 0) readonly buffer VdB { double vd[]; };
layout(std430, binding = 1) readonly buffer FiB { int fi[]; };
layout(std430, binding = 2) readonly buffer PoB { double po[]; };
layout(std430, binding = 4) coherent buffer FlB { uint fl[]; };
uniform int nV, nF, nP, W, H, WW, TW, TH, NT, nS;
uniform uint nQl;
uniform double off, fx, fy, cx, cy;
uniform double nearZ;
bool skipPose(int p) { return fl[p * 4] != 0u || fl[p * 4 + 3] != 0u; }
)GLSL";

const char* kProj = R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 3) writeonly buffer VpB { double vp[]; };
void main() {
    int i = int(gl_GlobalInvocationID.x), p = int(gl_GlobalInvocationID.y);
    if (i >= nV || fl[p * 4 + 3] != 0u) return;
    double p0 = vd[i * 3], p1 = vd[i * 3 + 1], p2 = vd[i * 3 + 2];
    int b = p * 12;
    precise double q0 = po[b + 0] * p0 + po[b + 1] * p1 + po[b + 2] * p2 + po[b + 9];
    precise double q1 = po[b + 3] * p0 + po[b + 4] * p1 + po[b + 5] * p2 + po[b + 10];
    precise double q2 = po[b + 6] * p0 + po[b + 7] * p1 + po[b + 8] * p2 + po[b + 11];
    if (!(q2 >= nearZ)) { atomicOr(fl[p * 4], 1u); return; }
    precise double n0 = fx * q0;
    precise double n1 = fy * q1;
    double u = divRN(n0, q2), v = divRN(n1, q2);
    precise double uu = u + cx;
    precise double vv = v + cy;
    double iz = divRN(1.0LF, q2);
    if (!exactOk) atomicOr(fl[p * 4 + 1], 1u);
    int o = (p * nV + i) * 4;
    vp[o] = uu; vp[o + 1] = vv; vp[o + 2] = iz; vp[o + 3] = q2;
}
)GLSL";

const char* kFace = R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 3) readonly buffer VpB { double vp[]; };
layout(std430, binding = 5) writeonly buffer FrB { ivec4 fr[]; };
layout(std430, binding = 6) buffer TcB { uint tc[]; };
void pixRange(double lo, double hi, int n, out int a, out int b) {
    precise double fa = dmax(lo - off, -1.0LF);
    precise double fb = dmin(hi - off, double(n));
    a = int(ceil(fa)); b = int(floor(fb)); a = max(a, 0); b = min(b, n - 1);
}
void main() {
    int f = int(gl_GlobalInvocationID.x), p = int(gl_GlobalInvocationID.y);
    if (f >= nF || skipPose(p)) return;
    int i0 = fi[f * 3], i1 = fi[f * 3 + 1], i2 = fi[f * 3 + 2];
    int o0 = (p * nV + i0) * 4, o1 = (p * nV + i1) * 4, o2 = (p * nV + i2) * 4;
    double u0 = vp[o0], v0 = vp[o0 + 1], u1 = vp[o1], v1 = vp[o1 + 1], u2 = vp[o2], v2 = vp[o2 + 1];
    precise double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
    ivec4 r = ivec4(1, 0, 1, 0);
    if (area != 0.0LF) {
        int x0, x1, y0, y1;
        pixRange(dmin(u0, dmin(u1, u2)), dmax(u0, dmax(u1, u2)), W, x0, x1);
        pixRange(dmin(v0, dmin(v1, v2)), dmax(v0, dmax(v1, v2)), H, y0, y1);
        if (x0 <= x1 && y0 <= y1) r = ivec4(x0, x1, y0, y1);
    }
    fr[p * nF + f] = r;
    if (r.x > r.y) return;
    for (int ty = r.z >> 4; ty <= (r.w >> 4); ++ty) for (int tx = r.x >> 4; tx <= (r.y >> 4); ++tx) atomicAdd(tc[p * NT + ty * TW + tx], 1u);
}
)GLSL";

const char* kScanA = R"GLSL(
#version 450
layout(local_size_x = 1024) in;
layout(std430, binding = 6) readonly buffer TcB { uint tc[]; };
layout(std430, binding = 7) writeonly buffer TsB { uint ts[]; };
layout(std430, binding = 15) writeonly buffer PaB { uint part[]; };
uniform int N;
shared uint s[1024];
void main() {
    uint l = gl_LocalInvocationID.x, i = gl_WorkGroupID.x * 1024u + l;
    uint v = i < uint(N) ? tc[i] : 0u;
    s[l] = v; barrier();
    for (uint o = 1u; o < 1024u; o <<= 1) { uint a = l >= o ? s[l - o] : 0u; barrier(); s[l] += a; barrier(); }
    if (i < uint(N)) ts[i] = s[l] - v;
    if (l == 1023u) part[gl_WorkGroupID.x] = s[l];
}
)GLSL";
const char* kScanB = R"GLSL(
#version 450
layout(local_size_x = 1024) in;
layout(std430, binding = 7) buffer TsB { uint ts[]; };
layout(std430, binding = 15) buffer PaB { uint part[]; };
uniform int N, nB;
shared uint s[1024]; shared uint carry;
void main() {
    uint l = gl_LocalInvocationID.x;
    if (l == 0u) {
        carry = 0u;

        uint lo = 0u, hi = 0u;
        for (uint b = 0u; b < uint(nB); ++b) { uint cy; lo = uaddCarry(lo, part[b], cy); hi += cy; }
        part[uint(nB)] = lo; part[uint(nB) + 1u] = hi;
    }
    barrier();
    for (uint b0 = 0u; b0 < uint(nB); b0 += 1024u) {
        uint i = b0 + l; uint v = i < uint(nB) ? part[i] : 0u;
        s[l] = v; barrier();
        for (uint o = 1u; o < 1024u; o <<= 1) { uint a = l >= o ? s[l - o] : 0u; barrier(); s[l] += a; barrier(); }
        uint ex = s[l] - v + carry;
        barrier();
        if (i < uint(nB)) part[i] = ex;
        if (l == 1023u) carry += s[1023];
        barrier();
    }
    if (l == 0u) ts[N] = carry;
}
)GLSL";
const char* kScanC = R"GLSL(
#version 450
layout(local_size_x = 1024) in;
layout(std430, binding = 7) buffer TsB { uint ts[]; };
layout(std430, binding = 15) readonly buffer PaB { uint part[]; };
uniform int N;
void main() { uint i = gl_WorkGroupID.x * 1024u + gl_LocalInvocationID.x; if (i < uint(N)) ts[i] += part[gl_WorkGroupID.x]; }
)GLSL";

const char* kFill = R"GLSL(
layout(local_size_x = 256) in;
layout(std430, binding = 5) readonly buffer FrB { ivec4 fr[]; };
layout(std430, binding = 7) readonly buffer TsB { uint ts[]; };
layout(std430, binding = 8) buffer TuB { uint tcur[]; };
layout(std430, binding = 9) writeonly buffer TlB { int tl[]; };
void main() {
    int f = int(gl_GlobalInvocationID.x), p = int(gl_GlobalInvocationID.y);
    if (f >= nF || skipPose(p)) return;
    ivec4 r = fr[p * nF + f];
    if (r.x > r.y) return;
    for (int ty = r.z >> 4; ty <= (r.w >> 4); ++ty) for (int tx = r.x >> 4; tx <= (r.y >> 4); ++tx) {
        int t = p * NT + ty * TW + tx;
        uint at = atomicAdd(tcur[t], 1u);
        tl[ts[t] + at] = f;
    }
}
)GLSL";

const char* kCover = R"GLSL(
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 3) readonly buffer VpB { double vp[]; };
layout(std430, binding = 5) readonly buffer FrB { ivec4 fr[]; };
layout(std430, binding = 7) readonly buffer TsB { uint ts[]; };
layout(std430, binding = 9) readonly buffer TlB { int tl[]; };
layout(std430, binding = 10) buffer CvB { uint cv[]; };
const int CH = 128;
shared ivec4 sR[CH];
shared float sA0[CH], sA1[CH], sA2[CH], sB0[CH], sB1[CH], sB2[CH], sE[CH], sS[CH];
shared double sU0[CH], sU1[CH], sU2[CH], sV0[CH], sV1[CH], sV2[CH];
shared uint rowbits[16];
void main() {
    int t = int(gl_WorkGroupID.x), p = int(gl_WorkGroupID.y);
    uint beg = ts[p * NT + t], end = ts[p * NT + t + 1];
    if (beg == end || skipPose(p)) return;
    int tx = t % TW, ty = t / TW;
    int lx = int(gl_LocalInvocationID.x), ly = int(gl_LocalInvocationID.y), lid = ly * 16 + lx;
    int x = tx * 16 + lx, y = ty * 16 + ly;
    double ox = double(tx * 16) + off, oy = double(ty * 16) + off;
    double sx = double(x) + off, sy = double(y) + off;
    float fx0 = float(lx), fy0 = float(ly);
    if (lid < 16) rowbits[lid] = 0u;
    bool cov = false;
    for (uint c = beg; c < end; c += uint(CH)) {
        barrier();
        if (lid < CH && c + uint(lid) < end) {
            int f = tl[c + uint(lid)];
            sR[lid] = fr[p * nF + f];
            int o0 = (p * nV + fi[f * 3]) * 4, o1 = (p * nV + fi[f * 3 + 1]) * 4, o2 = (p * nV + fi[f * 3 + 2]) * 4;
            double u0 = vp[o0], v0 = vp[o0 + 1], u1 = vp[o1], v1 = vp[o1 + 1], u2 = vp[o2], v2 = vp[o2 + 1];
            sU0[lid] = u0; sU1[lid] = u1; sU2[lid] = u2; sV0[lid] = v0; sV1[lid] = v1; sV2[lid] = v2;
            precise double a0 = u0 - ox, a1 = u1 - ox, a2 = u2 - ox, b0 = v0 - oy, b1 = v1 - oy, b2 = v2 - oy;
            sA0[lid] = float(a0); sA1[lid] = float(a1); sA2[lid] = float(a2); sB0[lid] = float(b0); sB1[lid] = float(b1); sB2[lid] = float(b2);
            double m = max(max(max(abs(a0), abs(a1)), max(abs(a2), abs(b0))), max(abs(b1), abs(b2)));
            precise double md = m + 17.0LF;
            float Mf = float(md) * 1.001;
            sE[lid] = Mf * Mf * (1.0 / 262144.0);
            precise double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
            sS[lid] = area > 0.0LF ? 1.0 : -1.0;
        }
        barrier();
        int n = int(min(uint(CH), end - c));
        if (!cov) for (int k = 0; k < n; ++k) {
            ivec4 r = sR[k];
            if (x < r.x || x > r.y || y < r.z || y > r.w) continue;
            precise float d0x = sA0[k] - fx0, d1x = sA1[k] - fx0, d2x = sA2[k] - fx0;
            precise float d0y = sB0[k] - fy0, d1y = sB1[k] - fy0, d2y = sB2[k] - fy0;
            precise float w0 = d1x * d2y - d2x * d1y;
            precise float w1 = d2x * d0y - d0x * d2y;
            precise float w2 = d0x * d1y - d1x * d0y;
            float s = sS[k], E = sE[k];
            float s0 = w0 * s, s1 = w1 * s, s2 = w2 * s;
            if (s0 < -E || s1 < -E || s2 < -E) continue;
            if (s0 > E && s1 > E && s2 > E) { cov = true; break; }
            double u0 = sU0[k], u1 = sU1[k], u2 = sU2[k], v0 = sV0[k], v1 = sV1[k], v2 = sV2[k];
            precise double e0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
            precise double e1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
            precise double e2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
            double sg = double(s);
            if (e0 * sg < 0.0LF || e1 * sg < 0.0LF || e2 * sg < 0.0LF) continue;
            if (e0 == 0.0LF && e1 == 0.0LF && e2 == 0.0LF) continue;
            cov = true; break;
        }
    }
    barrier();
    if (cov) atomicOr(rowbits[ly], 1u << uint(lx));
    barrier();
    if (lx == 0 && y < H && rowbits[ly] != 0u) atomicOr(cv[(p * H + y) * WW + ((tx * 16) >> 5)], rowbits[ly] << uint((tx * 16) & 31));
}
)GLSL";

const char* kCand = R"GLSL(
layout(local_size_x = 64) in;
layout(std430, binding = 10) readonly buffer CvB { uint cv[]; };
layout(std430, binding = 11) writeonly buffer QuB { uint qu[]; };
layout(std430, binding = 14) buffer CnB { uint cn[]; };
uniform uint cap;
void main() {
    int idx = int(gl_GlobalInvocationID.x), p = int(gl_GlobalInvocationID.y);
    if (idx >= H * WW || skipPose(p)) return;
    int y = idx / WW, w = idx % WW;
    int base = p * H * WW;
    uint c = cv[base + y * WW + w];
    if (c == 0u) return;
    uint L = (c << 1) | (w > 0 ? (cv[base + y * WW + w - 1] >> 31) : 0u);
    uint R = (c >> 1) | (w + 1 < WW ? (cv[base + y * WW + w + 1] << 31) : 0u);
    uint U = y > 0 ? cv[base + (y - 1) * WW + w] : 0u;
    uint D = y + 1 < H ? cv[base + (y + 1) * WW + w] : 0u;
    uint cand = c & ~(L & R & U & D);
    if (y == 0 || y == H - 1) cand = 0u;
    if (w == 0) cand &= ~1u;
    if (((W - 1) >> 5) == w) cand &= ~(1u << uint((W - 1) & 31));
    if (cand == 0u) return;
    uint n = uint(bitCount(cand));
    atomicAdd(fl[p * 4 + 2], n);
    uint at = atomicAdd(cn[0], n);
    if (at + n > cap) { atomicOr(cn[1], 1u); return; }
    while (cand != 0u) {
        int b = findLSB(cand); cand &= cand - 1u;
        qu[at * 2u] = uint(p); qu[at * 2u + 1u] = uint(y * W + w * 32 + b);
        ++at;
    }
}
)GLSL";
const char* kArgs = R"GLSL(
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 14) readonly buffer CnB { uint cn[]; };
layout(std430, binding = 16) writeonly buffer DiB { uint di[]; };
uniform uint cap, nQl;
void main() {
    uint n = min(cn[0], cap);
    di[0] = max((n + 127u) / 128u, 1u); di[1] = 1u; di[2] = 1u; di[3] = 0u;
    uint nc = n > nQl ? n - nQl : 0u;
    di[4] = max((nc + 63u) / 64u, 1u); di[5] = 1u; di[6] = 1u; di[7] = 0u;
}
)GLSL";

const char* kExact = R"GLSL(
layout(local_size_x = 128) in;
layout(std430, binding = 3) readonly buffer VpB { double vp[]; };
layout(std430, binding = 5) readonly buffer FrB { ivec4 fr[]; };
layout(std430, binding = 7) readonly buffer TsB { uint ts[]; };
layout(std430, binding = 9) readonly buffer TlB { int tl[]; };
layout(std430, binding = 11) readonly buffer QuB { uint qu[]; };
layout(std430, binding = 12) writeonly buffer ZrB { double zr[]; };
layout(std430, binding = 13) writeonly buffer TrB { int tr[]; };
layout(std430, binding = 14) readonly buffer CnB { uint cn[]; };
layout(std430, binding = 18) writeonly buffer PfB { float pf[]; };
uniform uint cap;
uniform int wantPf;
void main() {
    uint q = gl_GlobalInvocationID.x;
    if (q >= min(cn[0], cap)) return;
    int p = int(qu[q * 2u]), pix = int(qu[q * 2u + 1u]);
    if (skipPose(p)) { zr[q] = 0.0LF; tr[q] = -1; return; }
    int x = pix % W, y = pix / W;
    int t = p * NT + (y >> 4) * TW + (x >> 4);
    uint beg = ts[t], end = ts[t + 1];
    double sx = double(x) + off, sy = double(y) + off;
    double best = 0.0LF; int tri = -1;
    for (uint k = beg; k < end; ++k) {
        int f = tl[k];
        ivec4 r = fr[p * nF + f];
        if (x < r.x || x > r.y || y < r.z || y > r.w) continue;
        int o0 = (p * nV + fi[f * 3]) * 4, o1 = (p * nV + fi[f * 3 + 1]) * 4, o2 = (p * nV + fi[f * 3 + 2]) * 4;
        double u0 = vp[o0], v0 = vp[o0 + 1], iz0 = vp[o0 + 2], u1 = vp[o1], v1 = vp[o1 + 1], iz1 = vp[o1 + 2], u2 = vp[o2], v2 = vp[o2 + 1], iz2 = vp[o2 + 2];
        precise double w0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
        precise double w1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
        precise double w2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
        precise double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        double sg = area > 0.0LF ? 1.0LF : -1.0LF;
        if (w0 * sg < 0.0LF || w1 * sg < 0.0LF || w2 * sg < 0.0LF) continue;
        double ia = divRN(1.0LF, area);
        precise double iz = (w0 * iz0 + w1 * iz1 + w2 * iz2) * ia;
        if (iz > best || (iz == best && best > 0.0LF && f < tri)) { best = iz; tri = f; }
    }

    bool okZ = exactOk;
    if (wantPf != 0 && q >= nQl) {
        uint c = (q - nQl) * 3u;
        if (tri >= 0) {
            int i0 = fi[tri * 3], i1 = fi[tri * 3 + 1], i2 = fi[tri * 3 + 2];
            int o0 = (p * nV + i0) * 4, o1 = (p * nV + i1) * 4, o2 = (p * nV + i2) * 4;
            double u0 = vp[o0], v0 = vp[o0 + 1], z0 = vp[o0 + 3], u1 = vp[o1], v1 = vp[o1 + 1], z1 = vp[o1 + 3], u2 = vp[o2], v2 = vp[o2 + 1], z2 = vp[o2 + 3];
            precise double w0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
            precise double w1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
            precise double w2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
            double c0 = divRN(w0, z0), c1 = divRN(w1, z1), c2 = divRN(w2, z2);
            precise double sum = c0 + c1 + c2;
            double b0 = divRN(c0, sum), b1 = divRN(c1, sum), b2 = divRN(c2, sum);
            for (int r = 0; r < 3; ++r) {
                precise double X = b0 * vd[i0 * 3 + r] + b1 * vd[i1 * 3 + r] + b2 * vd[i2 * 3 + r];
                pf[c + uint(r)] = float(X);
            }
        } else { pf[c] = 0.0; pf[c + 1u] = 0.0; pf[c + 2u] = 0.0; }
    }
    exactOk = okZ;
    if (!exactOk) atomicOr(fl[p * 4 + 1], 1u);
    zr[q] = best; tr[q] = tri;
}
)GLSL";

const char* kRayLib = R"GLSL(
layout(std430, binding = 21) readonly buffer NbB { float nb[]; };
layout(std430, binding = 22) readonly buffer NiB { int ni[]; };
layout(std430, binding = 23) readonly buffer TvB { float tv[]; };
layout(std430, binding = 25) readonly buffer CaB { float ca[]; };
uniform float tolF, eps8, eps4, eps9, fltMax;
bool uns = false;
float nextUpF(float x) { if (x == 0.0) return uintBitsToFloat(1u); uint b = floatBitsToUint(x); return uintBitsToFloat(x > 0.0 ? b + 1u : b - 1u); }
float nextDownF(float x) { return -nextUpF(-x); }
bool isEvenF(float x) { return (floatBitsToUint(x) & 1u) == 0u; }
bool tinyF(float x) { return x != 0.0 && abs(x) < 7.8886091e-31; }
float divF(float a, float b) {
    if (b == 0.0 || isinf(a) || isinf(b) || isnan(a) || isnan(b) || tinyF(a) || abs(b) < 7.8886091e-31) { uns = true; return 0.0; }
    if (a == 0.0) return a / b;
    precise float q = a / b;
    float qm = nextDownF(q), qp = nextUpF(q);
    precise float r0 = abs(fma(-q, b, a)), rm = abs(fma(-qm, b, a)), rp = abs(fma(-qp, b, a));
    float best = q; float rb = r0;
    if (rm < rb || (rm == rb && isEvenF(qm))) { best = qm; rb = rm; }
    if (rp < rb || (rp == rb && isEvenF(qp))) { best = qp; rb = rp; }
    float bm = nextDownF(best), bp = nextUpF(best);
    precise float sm = abs(fma(-bm, b, a)), sp = abs(fma(-bp, b, a));
    if (!((rb < sm || (rb == sm && isEvenF(best))) && (rb < sp || (rb == sp && isEvenF(best))))) uns = true;
    if (isinf(best) || isnan(best) || tinyF(best)) uns = true;
    return best;
}
float sqrtF(float x) {
    if (!(x > 0.0) || isinf(x) || tinyF(x)) { uns = true; return sqrt(abs(x)); }
    float y = sqrt(x);
    for (int it = 0; it < 4; ++it) {
        float yl = nextDownF(y), yh = nextUpF(y);
        precise float lo = fma(yl, y, -x), hi = fma(y, yh, -x);
        if (lo < 0.0 && hi >= 0.0) return y;
        y = (lo >= 0.0) ? yl : yh;
    }
    uns = true; return y;
}
float gmin(float x, float y) { return (y < x) ? y : x; }
float gmax(float x, float y) { return (x < y) ? y : x; }

uint rayVis(vec3 cam, vec3 p) {
    uns = false;
    precise float dx = p.x - cam.x, dy = p.y - cam.y, dz = p.z - cam.z;
    precise float d2 = dx * dx + dy * dy + dz * dz;
    float dist = sqrtF(d2);
    if (uns || !(dist >= eps9)) return 2u;
    float rx = divF(dx, dist), ry = divF(dy, dist), rz = divF(dz, dist);
    if (uns || rx == 0.0 || ry == 0.0 || rz == 0.0) return 2u;
    float ix = divF(1.0, rx), iy = divF(1.0, ry), iz = divF(1.0, rz);
    if (uns) return 2u;
    precise float lim = dist - tolF;
    float closest = fltMax;
    int st[64]; int sp = 0; st[sp++] = 0;
    while (sp > 0) {
        int n = st[--sp];
        precise float t0x = (nb[n * 6 + 0] - cam.x) * ix, t0y = (nb[n * 6 + 1] - cam.y) * iy, t0z = (nb[n * 6 + 2] - cam.z) * iz;
        precise float t1x = (nb[n * 6 + 3] - cam.x) * ix, t1y = (nb[n * 6 + 4] - cam.y) * iy, t1z = (nb[n * 6 + 5] - cam.z) * iz;
        float tNear = gmax(gmax(gmin(t0x, t1x), gmin(t0y, t1y)), gmin(t0z, t1z));
        float tFar = gmin(gmin(gmax(t0x, t1x), gmax(t0y, t1y)), gmax(t0z, t1z));
        if (!(tNear <= tFar && tFar >= 0.0)) continue;
        int l = ni[n * 4], r = ni[n * 4 + 1];
        if (l == -1 && r == -1) {
            int s0 = ni[n * 4 + 2], cnt = ni[n * 4 + 3];
            for (int k = 0; k < cnt; ++k) {
                int b = (s0 + k) * 9;
                float v0x = tv[b], v0y = tv[b + 1], v0z = tv[b + 2];
                precise float e1x = tv[b + 3] - v0x, e1y = tv[b + 4] - v0y, e1z = tv[b + 5] - v0z;
                precise float e2x = tv[b + 6] - v0x, e2y = tv[b + 7] - v0y, e2z = tv[b + 8] - v0z;
                precise float hx = ry * e2z - e2y * rz;
                precise float hy = rz * e2x - e2z * rx;
                precise float hz = rx * e2y - e2x * ry;
                precise float a = e1x * hx + e1y * hy + e1z * hz;
                if (tinyF(hx) || tinyF(hy) || tinyF(hz) || tinyF(a)) uns = true;
                if (abs(a) < eps8) continue;
                float fInv = divF(1.0, a);
                precise float sx = cam.x - v0x, sy = cam.y - v0y, sz = cam.z - v0z;
                precise float dsh = sx * hx + sy * hy + sz * hz;
                precise float u = fInv * dsh;
                if (tinyF(dsh) || tinyF(u)) uns = true;
                if (u < 0.0 || u > 1.0) continue;
                precise float qx = sy * e1z - e1y * sz;
                precise float qy = sz * e1x - e1z * sx;
                precise float qz = sx * e1y - e1x * sy;
                precise float ddq = rx * qx + ry * qy + rz * qz;
                precise float vv = fInv * ddq;
                if (tinyF(qx) || tinyF(qy) || tinyF(qz) || tinyF(ddq) || tinyF(vv)) uns = true;
                precise float uvv = u + vv;
                if (vv < 0.0 || uvv > 1.0) continue;
                precise float deq = e2x * qx + e2y * qy + e2z * qz;
                precise float tt = fInv * deq;
                if (tinyF(deq) || tinyF(tt)) uns = true;
                if (tt > eps4 && tt < closest) { closest = tt; if (!uns && closest < lim) return 0u; }
            }
        } else {
            if (sp + 2 > 64) return 2u;
            if (l >= 0) st[sp++] = l;
            if (r >= 0) st[sp++] = r;
        }
    }
    if (uns) return 2u;
    return closest >= lim ? 1u : 0u;
}
)GLSL";
const char* kRayLine = R"GLSL(
layout(local_size_x = 64) in;
layout(std430, binding = 24) readonly buffer SmB { float sm[]; };
layout(std430, binding = 19) writeonly buffer LvB { uint lv[]; };
void main() {
    int s = int(gl_GlobalInvocationID.x), p = int(gl_GlobalInvocationID.y);
    if (s >= nS) return;
    if (skipPose(p)) { lv[p * nS + s] = 2u; return; }
    lv[p * nS + s] = rayVis(vec3(ca[p * 3], ca[p * 3 + 1], ca[p * 3 + 2]), vec3(sm[s * 3], sm[s * 3 + 1], sm[s * 3 + 2]));
}
)GLSL";
const char* kRayCand = R"GLSL(
layout(local_size_x = 64) in;
layout(std430, binding = 11) readonly buffer QuB { uint qu[]; };
layout(std430, binding = 13) readonly buffer TrB { int tr[]; };
layout(std430, binding = 14) readonly buffer CnB { uint cn[]; };
layout(std430, binding = 18) readonly buffer PfB { float pf[]; };
layout(std430, binding = 20) writeonly buffer CvsB { uint cvs[]; };
uniform uint cap;
void main() {
    uint c = gl_GlobalInvocationID.x;
    uint n = min(cn[0], cap);
    if (c + nQl >= n) return;
    uint q = c + nQl;
    int p = int(qu[q * 2u]);
    if (skipPose(p) || tr[q] < 0) { cvs[c] = 2u; return; }
    cvs[c] = rayVis(vec3(ca[p * 3], ca[p * 3 + 1], ca[p * 3 + 2]), vec3(pf[c * 3u], pf[c * 3u + 1u], pf[c * 3u + 2u]));
}
)GLSL";

constexpr int kBuf = 26;
}

struct GpuZbuf::Impl {
    GLFWwindow* win = nullptr;
    GLuint pProj = 0, pFace = 0, pScanA = 0, pScanB = 0, pScanC = 0, pFill = 0, pCover = 0, pCand = 0, pArgs = 0, pExact = 0, pRayLine = 0, pRayCand = 0;
    GLuint buf[kBuf] = {};
    size_t cap[kBuf] = {};
    int nV = 0, nF = 0;
    GLuint stage = 0; size_t stageCap = 0; uint8_t* stagePtr = nullptr;
    void ensure(int b, size_t bytes)
    {
        if (bytes == 0) bytes = 16;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[b]);
        if (bytes > cap[b]) { const size_t nb = std::max(bytes, cap[b] + cap[b] / 4); glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)nb, nullptr, GL_DYNAMIC_DRAW); cap[b] = nb; }
    }
    void upload(int b, size_t bytes, const void* data)
    {
        ensure(b, bytes);
        if (data && bytes) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, data);
    }
    void zero(int b, size_t bytes)
    {
        ensure(b, bytes);
        const GLuint z = 0;
        glClearBufferSubData(GL_SHADER_STORAGE_BUFFER, GL_R32UI, 0, (GLsizeiptr)((bytes + 3) / 4 * 4), GL_RED_INTEGER, GL_UNSIGNED_INT, &z);
    }
    void read(int b, size_t off, size_t bytes, void* dst)
    {
        if (!bytes) return;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buf[b]);
        glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, (GLintptr)off, (GLsizeiptr)bytes, dst);
    }
    bool ensureStage(size_t bytes)
    {
        if (bytes <= stageCap && stage) return true;
        if (stage) { glBindBuffer(GL_COPY_WRITE_BUFFER, stage); glUnmapBuffer(GL_COPY_WRITE_BUFFER); glDeleteBuffers(1, &stage); stage = 0; stagePtr = nullptr; stageCap = 0; }
        const size_t nb = std::max(bytes + bytes / 4, (size_t)1 << 20);
        glGenBuffers(1, &stage);
        glBindBuffer(GL_COPY_WRITE_BUFFER, stage);
        const GLbitfield fl = GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT | GL_MAP_COHERENT_BIT;
        glBufferStorage(GL_COPY_WRITE_BUFFER, (GLsizeiptr)nb, nullptr, fl | GL_CLIENT_STORAGE_BIT);
        stagePtr = (uint8_t*)glMapBufferRange(GL_COPY_WRITE_BUFFER, 0, (GLsizeiptr)nb, fl);
        if (!stagePtr) return false;
        stageCap = nb;
        return true;
    }
    void copyToStage(int b, size_t srcOff, size_t dstOff, size_t bytes)
    {
        if (!bytes) return;
        glBindBuffer(GL_COPY_READ_BUFFER, buf[b]); glBindBuffer(GL_COPY_WRITE_BUFFER, stage);
        glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, (GLintptr)srcOff, (GLintptr)dstOff, (GLsizeiptr)bytes);
    }
};

GpuZbuf::GpuZbuf() : d_(new Impl) {}
GpuZbuf::~GpuZbuf()
{
    if (!d_) return;
    if (d_->win) {
        glfwMakeContextCurrent(d_->win);
        for (GLuint p : {d_->pProj, d_->pFace, d_->pScanA, d_->pScanB, d_->pScanC, d_->pFill, d_->pCover, d_->pCand, d_->pArgs, d_->pExact, d_->pRayLine, d_->pRayCand}) if (p) glDeleteProgram(p);
        if (d_->stage) { glBindBuffer(GL_COPY_WRITE_BUFFER, d_->stage); glUnmapBuffer(GL_COPY_WRITE_BUFFER); glDeleteBuffers(1, &d_->stage); }
        glDeleteBuffers(kBuf, d_->buf);
        glfwDestroyWindow(d_->win);
    }
    delete d_;
}

bool GpuZbuf::init()
{
#ifndef _WIN32
    const char* noNv = std::getenv("CM_NO_NVIDIA");
    if (!(noNv && std::strcmp(noNv, "1") == 0)) { setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 0); setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 0); }
#endif
    if (!glfwInit()) { info_ = "glfwInit failed"; return false; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    d_->win = glfwCreateWindow(16, 16, "gpu-outline", nullptr, nullptr);
    if (!d_->win) { info_ = "glfwCreateWindow (GL 4.5) failed"; return false; }
    glfwMakeContextCurrent(d_->win);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { info_ = "glewInit failed"; return false; }
    glGetError();
    auto build = [&](const std::string& src, GLuint& prog, const char* name) -> bool {
        const char* sp = src.c_str();
        const GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(sh, 1, &sp, nullptr); glCompileShader(sh);
        GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) { char log[8192]; glGetShaderInfoLog(sh, sizeof log, nullptr, log); info_ = std::string(name) + ": " + log; glDeleteShader(sh); return false; }
        prog = glCreateProgram(); glAttachShader(prog, sh); glLinkProgram(prog); glDeleteShader(sh);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) { char log[8192]; glGetProgramInfoLog(prog, sizeof log, nullptr, log); info_ = std::string(name) + " link: " + log; return false; }
        return true;
    };
    const std::string H = kHead, R = kRayLib;
    if (!build(H + kProj, d_->pProj, "outline-proj") || !build(H + kFace, d_->pFace, "outline-face") || !build(kScanA, d_->pScanA, "outline-scanA")
        || !build(kScanB, d_->pScanB, "outline-scanB") || !build(kScanC, d_->pScanC, "outline-scanC") || !build(H + kFill, d_->pFill, "outline-fill")
        || !build(H + kCover, d_->pCover, "outline-cover") || !build(H + kCand, d_->pCand, "outline-cand") || !build(kArgs, d_->pArgs, "outline-args")
        || !build(H + kExact, d_->pExact, "outline-exact") || !build(H + R + kRayLine, d_->pRayLine, "outline-rayline") || !build(H + R + kRayCand, d_->pRayCand, "outline-raycand")) return false;
    {
        GLint maxBind = 0, maxBlocks = 0;
        glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxBind); glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxBlocks);
        if (maxBind < kBuf || maxBlocks < 13) { info_ = "SSBO limits too small"; return false; }
    }
    glGenBuffers(kBuf, d_->buf);
    if (glGetError() != GL_NO_ERROR) { info_ = "GL error in init"; return false; }
    info_ = std::string((const char*)glGetString(GL_RENDERER)) + " / " + (const char*)glGetString(GL_VERSION);
    return true;
}

bool GpuZbuf::setMesh(const std::vector<double>& V, const std::vector<uint32_t>& F, const ZCam& cam)
{
    Impl& I = *d_;
    if (!I.win || V.empty() || V.size() % 3 || F.empty() || F.size() % 3 || cam.W <= 0 || cam.H <= 0) return false;
    glfwMakeContextCurrent(I.win);
    if (F.size() / 3 >= ((size_t)1 << 22)) return false;
    I.nV = (int)(V.size() / 3); I.nF = (int)(F.size() / 3); cam_ = cam;
    hostV_ = V; hostF_ = F;
    std::vector<int> fi(F.begin(), F.end());
    I.upload(0, V.size() * 8, V.data());
    I.upload(1, fi.size() * 4, fi.data());
    return glGetError() == GL_NO_ERROR;
}

bool GpuZbuf::setBvh(const aaa::BVHTree& bvh, float diag)
{
    Impl& I = *d_;
    if (!I.win || bvh.nodes.empty()) return false;
    glfwMakeContextCurrent(I.win);
    std::vector<float> nb(bvh.nodes.size() * 6), tv(bvh.triangles.size() * 9); std::vector<int> ni(bvh.nodes.size() * 4);
    for (size_t n = 0; n < bvh.nodes.size(); ++n) {
        const aaa::BVHNode& N = bvh.nodes[n];
        for (int k = 0; k < 3; ++k) { nb[n * 6 + k] = N.bbox.min[k]; nb[n * 6 + 3 + k] = N.bbox.max[k]; }
        ni[n * 4] = N.leftChild; ni[n * 4 + 1] = N.rightChild; ni[n * 4 + 2] = N.triangleStart; ni[n * 4 + 3] = N.triangleCount;
    }
    for (size_t t = 0; t < bvh.triangles.size(); ++t) {
        const aaa::Triangle& T = bvh.triangles[t];
        for (int k = 0; k < 3; ++k) { tv[t * 9 + k] = T.v0[k]; tv[t * 9 + 3 + k] = T.v1[k]; tv[t * 9 + 6 + k] = T.v2[k]; }
    }
    I.upload(21, nb.size() * 4, nb.data()); I.upload(22, ni.size() * 4, ni.data()); I.upload(23, tv.size() * 4, tv.data());
    const float tol = 1e-3f * diag;
    const float e8 = 1e-8f, e4 = 1e-4f, e9 = 1e-9f, fm = FLT_MAX;
    for (GLuint pr : {I.pRayLine, I.pRayCand}) {
        glUseProgram(pr);
        glUniform1f(glGetUniformLocation(pr, "tolF"), tol); glUniform1f(glGetUniformLocation(pr, "eps8"), e8); glUniform1f(glGetUniformLocation(pr, "eps4"), e4);
        glUniform1f(glGetUniformLocation(pr, "eps9"), e9); glUniform1f(glGetUniformLocation(pr, "fltMax"), fm);
    }
    bvhSet_ = glGetError() == GL_NO_ERROR;
    return bvhSet_;
}

bool GpuZbuf::setSamples(const std::vector<float>& xyz)
{
    Impl& I = *d_;
    if (!I.win || xyz.size() % 3) return false;
    glfwMakeContextCurrent(I.win);
    I.upload(24, std::max<size_t>(xyz.size(), 3) * 4, xyz.empty() ? nullptr : xyz.data());
    nS_ = (int)(xyz.size() / 3);
    return glGetError() == GL_NO_ERROR;
}

bool GpuZbuf::run(const std::vector<Job>& jobs, bool wantOutline, bool rays, std::vector<Res>& res)
{
    using clk = std::chrono::steady_clock;
    Impl& I = *d_;
    const int nP = (int)jobs.size();
    res.assign((size_t)nP, Res());
    if (nP == 0) return true;
    if (!I.win || I.nV == 0 || nP > 65535) return false;
    rays = rays && bvhSet_;
    const bool doLine = rays && nS_ > 0;
    glfwMakeContextCurrent(I.win);
    const auto t0 = clk::now();
    const int W = cam_.W, H = cam_.H, WW = (W + 31) / 32, TW = (W + 15) / 16, TH = (H + 15) / 16, NT = TW * TH;
    const size_t N = (size_t)nP * NT;
    if (N + 1 > 0xFFFFFFFFull / 2) return false;
    const int nB = (int)((N + 1023) / 1024);

    std::vector<double> po((size_t)nP * 12, 0.0); std::vector<uint32_t> fl((size_t)nP * 4, 0u); std::vector<float> ca((size_t)nP * 3, 0.0f);
    std::vector<uint32_t> qu; std::vector<size_t> qOff((size_t)nP + 1, 0);
    for (int p = 0; p < nP; ++p) {
        const Job& J = jobs[(size_t)p];
        for (int k = 0; k < 9; ++k) po[(size_t)p * 12 + k] = J.A[k];
        for (int k = 0; k < 3; ++k) { po[(size_t)p * 12 + 9 + k] = J.t[k]; ca[(size_t)p * 3 + k] = J.cam[k]; }
        fl[(size_t)p * 4 + 3] = J.active ? 0u : 1u;
        qOff[(size_t)p] = qu.size() / 2;
        if (J.active && J.linePix) for (int px : *J.linePix) { qu.push_back((uint32_t)p); qu.push_back((uint32_t)px); }
    }
    qOff[(size_t)nP] = qu.size() / 2;
    const size_t nQl = qu.size() / 2;
    const size_t candCap = wantOutline ? (size_t)nP * 24000 : 0;
    const size_t cap = nQl + candCap;
    if (cap > 0x7FFFFFFFull) return false;
    I.upload(2, po.size() * 8, po.data());
    I.upload(4, fl.size() * 4, fl.data());
    I.upload(25, ca.size() * 4, ca.data());
    I.ensure(3, (size_t)nP * I.nV * 4 * 8);
    I.ensure(5, (size_t)nP * I.nF * 16);
    I.zero(6, N * 4);
    I.ensure(7, (N + 1) * 4);
    I.zero(8, N * 4);
    I.ensure(15, (size_t)nB * 4 + 16);
    I.ensure(11, std::max<size_t>(cap, 1) * 8);
    if (nQl) { glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[11]); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nQl * 8), qu.data()); }
    I.ensure(12, std::max<size_t>(cap, 1) * 8);
    I.ensure(13, std::max<size_t>(cap, 1) * 4);
    { const uint32_t cn[4] = {(uint32_t)nQl, 0u, 0u, 0u}; I.upload(14, 16, cn); }
    I.ensure(16, 32);
    I.ensure(18, std::max<size_t>(candCap, 1) * 12);
    I.ensure(19, std::max<size_t>((size_t)nP * nS_, 1) * 4);
    I.ensure(20, std::max<size_t>(candCap, 1) * 4);
    if (wantOutline) I.zero(10, (size_t)nP * H * WW * 4);
    for (int b : {21, 22, 23, 24}) I.ensure(b, 16);
    for (int b = 0; b < kBuf; ++b) if (b != 9) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    auto setU = [&](GLuint pr) {
        glUseProgram(pr);
        auto i1 = [&](const char* n, int v) { const GLint l = glGetUniformLocation(pr, n); if (l >= 0) glUniform1i(l, v); };
        auto d1 = [&](const char* n, double v) { const GLint l = glGetUniformLocation(pr, n); if (l >= 0) glUniform1d(l, v); };
        auto u1 = [&](const char* n, uint32_t v) { const GLint l = glGetUniformLocation(pr, n); if (l >= 0) glUniform1ui(l, v); };
        i1("nV", I.nV); i1("nF", I.nF); i1("nP", nP); i1("W", W); i1("H", H); i1("WW", WW); i1("TW", TW); i1("TH", TH); i1("NT", NT); i1("nS", nS_);
        i1("N", (int)N); i1("nB", nB); u1("cap", (uint32_t)cap); u1("nQl", (uint32_t)nQl); i1("wantPf", wantOutline && rays ? 1 : 0);
        d1("nearZ", sil3d::kOutlineNearMm); d1("off", cam_.off); d1("fx", cam_.fx); d1("fy", cam_.fy); d1("cx", cam_.cx); d1("cy", cam_.cy);
    };
    const auto t1 = clk::now();
    auto tk = clk::now();
    auto lapK = [&](int k) { if (!profile) return; glFinish(); const auto n = clk::now(); tK[k] += std::chrono::duration<double>(n - tk).count(); tk = n; };
    if (profile) { glFinish(); tk = clk::now(); }
    const GLbitfield SB = GL_SHADER_STORAGE_BARRIER_BIT;
    setU(I.pProj); glDispatchCompute((GLuint)((I.nV + 255) / 256), (GLuint)nP, 1); glMemoryBarrier(SB);
    lapK(0);

    if (doLine) { setU(I.pRayLine); glDispatchCompute((GLuint)((nS_ + 63) / 64), (GLuint)nP, 1); }
    setU(I.pFace); glDispatchCompute((GLuint)((I.nF + 255) / 256), (GLuint)nP, 1); glMemoryBarrier(SB);
    setU(I.pScanA); glDispatchCompute((GLuint)nB, 1, 1); glMemoryBarrier(SB);
    setU(I.pScanB); glDispatchCompute(1, 1, 1); glMemoryBarrier(SB);
    setU(I.pScanC); glDispatchCompute((GLuint)nB, 1, 1); glMemoryBarrier(SB | GL_BUFFER_UPDATE_BARRIER_BIT);
    uint32_t tot2[2] = {0u, 0u}; I.read(15, (size_t)nB * 4, 8, tot2);
    const uint64_t total = (uint64_t)tot2[0] | ((uint64_t)tot2[1] << 32);
    lapK(1);
    tileEntries += (long long)std::min<uint64_t>(total, (uint64_t)LLONG_MAX); maxTileList = std::max(maxTileList, (long)std::min<uint64_t>(total, (uint64_t)LONG_MAX));
    static const size_t kMaxList = [] { const char* e = std::getenv("CMDR_GPU_OUTLINE_MAXLIST"); return e ? (size_t)std::atoll(e) : (size_t)64 * 1024 * 1024; }();

    const bool blockWrap = (uint64_t)I.nF * 1024u > 0xFFFFFFFFull;
    bool overflow = blockWrap || total > (uint64_t)kMaxList || total > 0xFFFFFFFFull;
    if (!overflow) {
        I.ensure(9, (size_t)std::max<uint64_t>(total, 1) * 4);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 9, I.buf[9]);
        setU(I.pFill); glDispatchCompute((GLuint)((I.nF + 255) / 256), (GLuint)nP, 1); glMemoryBarrier(SB);
        lapK(2);
        if (wantOutline) {
            setU(I.pCover); glDispatchCompute((GLuint)NT, (GLuint)nP, 1); glMemoryBarrier(SB);
            lapK(3);
            setU(I.pCand); glDispatchCompute((GLuint)((H * WW + 63) / 64), (GLuint)nP, 1); glMemoryBarrier(SB);
            lapK(4);
        }
        setU(I.pArgs); glDispatchCompute(1, 1, 1); glMemoryBarrier(SB | GL_COMMAND_BARRIER_BIT);
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, I.buf[16]);
        setU(I.pExact); glDispatchComputeIndirect(0); glMemoryBarrier(SB);
        lapK(5);
        if (wantOutline && rays) { setU(I.pRayCand); glDispatchComputeIndirect(16); }
        glMemoryBarrier(SB | GL_BUFFER_UPDATE_BARRIER_BIT);
        lapK(6);
    }
    if (glGetError() != GL_NO_ERROR) return false;

    uint32_t cn[4] = {0, 0, 0, 0}; I.read(14, 0, 16, cn);
    const auto t2 = clk::now();
    if (cn[1]) overflow = true;
    const size_t nQ = overflow ? 0 : std::min<size_t>(cn[0], cap);
    const size_t nC = nQ > nQl ? nQ - nQl : 0;
    const size_t covWords = (wantOutline && !overflow) ? (size_t)nP * H * WW : 0;
    const size_t nLv = doLine ? (size_t)nP * nS_ : 0;
    const bool rc = wantOutline && rays && !overflow;
    size_t o = 0;
    const size_t oFl = o; o += fl.size() * 4;
    const size_t oQu = o; o += nC * 8;
    const size_t oZr = o; o += nQ * 8;
    const size_t oTr = o; o += nQ * 4;
    const size_t oPf = o; o += rc ? nC * 12 : 0;
    const size_t oCv = o; o += rc ? nC * 4 : 0;
    const size_t oLv = o; o += nLv * 4;
    const size_t oCov = o; o += covWords * 4;
    if (!I.ensureStage(o)) return false;
    I.copyToStage(4, 0, oFl, fl.size() * 4);
    I.copyToStage(11, nQl * 8, oQu, nC * 8);
    I.copyToStage(12, 0, oZr, nQ * 8);
    I.copyToStage(13, 0, oTr, nQ * 4);
    if (rc) { I.copyToStage(18, 0, oPf, nC * 12); I.copyToStage(20, 0, oCv, nC * 4); }
    I.copyToStage(19, 0, oLv, nLv * 4);
    I.copyToStage(10, 0, oCov, covWords * 4);
    glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT);
    {
        GLsync fs = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        glFlush();
        while (glClientWaitSync(fs, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000) == GL_TIMEOUT_EXPIRED) {}
        glDeleteSync(fs);
    }
    if (glGetError() != GL_NO_ERROR) return false;
    const auto t3 = clk::now();
    const uint8_t* S = I.stagePtr;
    std::memcpy(fl.data(), S + oFl, fl.size() * 4);
    const uint32_t* qC = (const uint32_t*)(S + oQu);
    const double* zAll = (const double*)(S + oZr);
    const int* tAll = (const int*)(S + oTr);
    const float* pfAll = (const float*)(S + oPf);
    const uint32_t* cvAll = (const uint32_t*)(S + oCv);
    const uint32_t* lvAll = (const uint32_t*)(S + oLv);
    const uint32_t* covAll = (const uint32_t*)(S + oCov);
    if (overflow) ++overflowCalls;

    std::vector<size_t> cStart((size_t)nP + 1, 0);
    for (size_t c = 0; c < nC; ++c) { const uint32_t p = qC[c * 2]; if (p < (uint32_t)nP) ++cStart[(size_t)p + 1]; }
    for (int p = 0; p < nP; ++p) cStart[(size_t)p + 1] += cStart[(size_t)p];
    std::vector<uint64_t> cand(cStart[(size_t)nP]);
    { std::vector<size_t> cur(cStart.begin(), cStart.end() - 1);
      for (size_t c = 0; c < nC; ++c) { const uint32_t p = qC[c * 2]; if (p < (uint32_t)nP) cand[cur[p]++] = ((uint64_t)qC[c * 2 + 1] << 32) | (uint64_t)c; } }
    long long rUns = 0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(+:rUns)
    for (int p = 0; p < nP; ++p) {
        Res& R = res[(size_t)p];
        const Job& J = jobs[(size_t)p];
        if (!J.active) { R.status = PS_INACTIVE; continue; }
        if (fl[(size_t)p * 4]) { R.status = PS_NEAR; continue; }
        if (overflow) { R.status = PS_OVERFLOW; continue; }
        if (fl[(size_t)p * 4 + 1]) { R.status = PS_UNSURE; continue; }
        R.status = PS_OK;
        if (covWords) R.cov = covAll + (size_t)p * H * WW;
        std::sort(cand.begin() + (long)cStart[(size_t)p], cand.begin() + (long)cStart[(size_t)p + 1]);
        const size_t n = cStart[(size_t)p + 1] - cStart[(size_t)p];
        R.candPix.resize(n); R.candTri.resize(n);
        if (rc) { R.candPf.resize(n * 3); R.candVis.resize(n); }
        for (size_t k = 0; k < n; ++k) {
            const uint64_t e = cand[cStart[(size_t)p] + k]; const size_t c = (size_t)(e & 0xFFFFFFFFu);
            R.candPix[k] = (uint32_t)(e >> 32); R.candTri[k] = tAll[nQl + c];
            if (rc) { R.candPf[k * 3] = pfAll[c * 3]; R.candPf[k * 3 + 1] = pfAll[c * 3 + 1]; R.candPf[k * 3 + 2] = pfAll[c * 3 + 2]; R.candVis[k] = (uint8_t)cvAll[c]; rUns += cvAll[c] > 1u ? 1 : 0; }
        }
        const size_t a = qOff[(size_t)p], b = qOff[(size_t)p + 1];
        R.lineZ.assign(zAll + a, zAll + b);
        if (doLine) { R.lineVis.resize((size_t)nS_); for (int s = 0; s < nS_; ++s) { const uint32_t v = lvAll[(size_t)p * nS_ + s]; R.lineVis[(size_t)s] = (uint8_t)v; rUns += v > 1u ? 1 : 0; } }
    }
    for (int p = 0; p < nP; ++p) {
        const uint8_t s = res[(size_t)p].status;
        nearPoses += s == PS_NEAR; unsurePoses += s == PS_UNSURE;
    }
    calls++; poses += nP; queries += (long long)nQ; cands += (long long)nC;
    raysCand += rc ? (long long)nC : 0; raysLine += (long long)nLv; raysUnsure += rUns;
    tUp += std::chrono::duration<double>(t1 - t0).count();
    tGpu += std::chrono::duration<double>(t2 - t1).count();
    tRead += std::chrono::duration<double>(t3 - t2).count();
    tSort += std::chrono::duration<double>(clk::now() - t3).count();
    return true;
}

bool Shared::shareBvh(const aaa::BVHTree& bvh, float diag)
{
    std::vector<float> nb(bvh.nodes.size() * 6), tv(bvh.triangles.size() * 9); std::vector<int> ni(bvh.nodes.size() * 4);
    for (size_t n = 0; n < bvh.nodes.size(); ++n) {
        const aaa::BVHNode& N = bvh.nodes[n];
        for (int k = 0; k < 3; ++k) { nb[n * 6 + k] = N.bbox.min[k]; nb[n * 6 + 3 + k] = N.bbox.max[k]; }
        ni[n * 4] = N.leftChild; ni[n * 4 + 1] = N.rightChild; ni[n * 4 + 2] = N.triangleStart; ni[n * 4 + 3] = N.triangleCount;
    }
    for (size_t t = 0; t < bvh.triangles.size(); ++t) {
        const aaa::Triangle& T = bvh.triangles[t];
        for (int k = 0; k < 3; ++k) { tv[t * 9 + k] = T.v0[k]; tv[t * 9 + 3 + k] = T.v1[k]; tv[t * 9 + 6 + k] = T.v2[k]; }
    }
    if (bvhHave_) {
        return nb.size() == bvhNodes_.size() && tv.size() == bvhTris_.size() && ni == bvhIdx_ && std::memcmp(&diag, &bvhDiag_, 4) == 0
            && std::memcmp(nb.data(), bvhNodes_.data(), nb.size() * 4) == 0 && std::memcmp(tv.data(), bvhTris_.data(), tv.size() * 4) == 0;
    }
    if (!gpu || !gpu->setBvh(bvh, diag)) return false;
    bvhNodes_ = std::move(nb); bvhTris_ = std::move(tv); bvhIdx_ = std::move(ni); bvhDiag_ = diag; bvhHave_ = true;
    return true;
}

bool Shared::ensure(const std::vector<mm::Mat4f>& M)
{
    using clk = std::chrono::steady_clock;
    ++ensureCalls;
    if (have_ && key_.size() == M.size() && (M.empty() || std::memcmp(key_.data(), M.data(), M.size() * sizeof(mm::Mat4f)) == 0)) { ++cacheHits; return lastOk_; }
    have_ = true; key_ = M; lastOk_ = false;
    if (failAfter >= 0 && (long)gpu->calls >= failAfter) { ++failures; return false; }
    const auto t0 = clk::now();
    const size_t nP = M.size();
    jobs_.assign(nP, GpuZbuf::Job());
    pix_.assign(nP, std::vector<int>());
    #pragma omp parallel for schedule(dynamic, 2)
    for (long p = 0; p < (long)nP; ++p) {
        GpuZbuf::Job& J = jobs_[(size_t)p];
        double A[3][3], t[3];
        for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) A[r][c] = M[(size_t)p].at(r, c); t[r] = M[(size_t)p].at(r, 3); }

        const double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        J.active = std::fabs(det) > 1e-300;
        for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) J.A[r * 3 + c] = A[r][c]; J.t[r] = t[r]; }
        if (J.active) {
            double Ai[3][3];
            Ai[0][0] = (A[1][1] * A[2][2] - A[1][2] * A[2][1]) / det; Ai[0][1] = (A[0][2] * A[2][1] - A[0][1] * A[2][2]) / det; Ai[0][2] = (A[0][1] * A[1][2] - A[0][2] * A[1][1]) / det;
            Ai[1][0] = (A[1][2] * A[2][0] - A[1][0] * A[2][2]) / det; Ai[1][1] = (A[0][0] * A[2][2] - A[0][2] * A[2][0]) / det; Ai[1][2] = (A[0][2] * A[1][0] - A[0][0] * A[1][2]) / det;
            Ai[2][0] = (A[1][0] * A[2][1] - A[1][1] * A[2][0]) / det; Ai[2][1] = (A[0][1] * A[2][0] - A[0][0] * A[2][1]) / det; Ai[2][2] = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) / det;
            for (int r = 0; r < 3; ++r) { const double c = -(Ai[r][0] * t[0] + Ai[r][1] * t[1] + Ai[r][2] * t[2]); J.cam[r] = (float)c; }
        }
        if (J.active && linePix) { if (!linePix(M[(size_t)p], pix_[(size_t)p])) pix_[(size_t)p].clear(); }
        J.linePix = &pix_[(size_t)p];
    }
    tPrep += std::chrono::duration<double>(clk::now() - t0).count();
    if (!gpu->run(jobs_, wantOutline, rays, res_)) { ++failures; return false; }
    lastOk_ = true;
    return true;
}

namespace {
const int kDX[8] = {1, 0, -1, 0, 1, -1, -1, 1};
const int kDY[8] = {0, 1, 0, -1, 1, 1, -1, -1};
struct FinScratch {
    std::vector<double> u, v, z;
    std::vector<int> rowStart, runX0, runX1, parent; std::vector<uint8_t> runOuter;
    std::vector<int> bvhStack, deg, visited;
    std::vector<uint32_t> keys;
    std::vector<sil3d::OutlinePoint> pts;
};
FinScratch& finScratch() { thread_local FinScratch s; return s; }
inline int ctz32(uint32_t v)
{
#ifdef _MSC_VER
    unsigned long i; _BitScanForward(&i, v); return (int)i;
#else
    return __builtin_ctz(v);
#endif
}

inline int nextBit(const uint32_t* row, int WW, int x, bool want)
{
    int w = x >> 5;
    if (w >= WW) return WW * 32;
    uint32_t m = (want ? row[w] : ~row[w]) & (~0u << (x & 31));
    while (m == 0u) { if (++w >= WW) return WW * 32; m = want ? row[w] : ~row[w]; }
    return w * 32 + ctz32(m);
}
int findRoot(std::vector<int>& par, int i) { while (par[(size_t)i] != i) { par[(size_t)i] = par[(size_t)par[(size_t)i]]; i = par[(size_t)i]; } return i; }
}

bool finishOutline(const sil3d::OutlineModel& m, const double A[3][3], const double t[3], const double c[3],
                   const uint32_t* cov, const std::vector<uint32_t>& candPix, const std::vector<int>& candTri,
                   const float* candPf, const uint8_t* candVis, const float* camG,
                   std::vector<double>& seg, std::vector<sil3d::OutlinePoint>* allPts, long* rayCpu, long* rayGpu, long* rayChk, long* rayBad,
                   std::vector<uint8_t>* segSide)
{
    using namespace sil3d;
    seg.clear(); if (allPts) allPts->clear(); if (segSide) segSide->clear();
    if (!m.ok || !cov) return false;
    FinScratch& S = finScratch();
    const OutlineCam& K = m.cam;
    const int W = K.W, H = K.H, WW = (W + 31) / 32; const double off = K.off;
    const size_t nV = m.V.size() / 3, nF = m.F.size() / 3;

    S.u.resize(nV); S.v.resize(nV); S.z.resize(nV);
    for (size_t i = 0; i < nV; ++i) {
        const double* p = &m.V[i * 3];
        double q[3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * p[0] + A[r][1] * p[1] + A[r][2] * p[2] + t[r];
        S.z[i] = q[2];
        if (q[2] > 1e-6) { S.u[i] = K.fx * q[0] / q[2] + K.cx; S.v[i] = K.fy * q[1] / q[2] + K.cy; }
        else { S.u[i] = S.v[i] = 0; }
        if (!(q[2] >= kOutlineNearMm)) return false;
    }

    S.rowStart.assign((size_t)H + 1, 0); S.runX0.clear(); S.runX1.clear();
    for (int y = 0; y < H; ++y) {
        S.rowStart[(size_t)y] = (int)S.runX0.size();
        const uint32_t* row = cov + (size_t)y * WW;
        int x = 0;
        while (x < W) {
            x = nextBit(row, WW, x, false); if (x >= W) break;
            int e = nextBit(row, WW, x, true); if (e > W) e = W;
            S.runX0.push_back(x); S.runX1.push_back(e - 1); x = e;
        }
    }
    S.rowStart[(size_t)H] = (int)S.runX0.size();
    const int nR = (int)S.runX0.size();
    S.parent.resize((size_t)nR); S.runOuter.assign((size_t)nR, 0);
    for (int i = 0; i < nR; ++i) S.parent[(size_t)i] = i;
    for (int y = 0; y + 1 < H; ++y) {
        int i = S.rowStart[(size_t)y], j = S.rowStart[(size_t)y + 1];
        const int ie = S.rowStart[(size_t)y + 1], je = S.rowStart[(size_t)y + 2];
        while (i < ie && j < je) {
            if (S.runX0[(size_t)i] <= S.runX1[(size_t)j] && S.runX0[(size_t)j] <= S.runX1[(size_t)i]) {
                const int a = findRoot(S.parent, i), b = findRoot(S.parent, j); if (a != b) S.parent[(size_t)std::max(a, b)] = std::min(a, b);
            }
            if (S.runX1[(size_t)i] < S.runX1[(size_t)j]) ++i; else ++j;
        }
    }
    for (int y = 0; y < H; ++y) for (int i = S.rowStart[(size_t)y]; i < S.rowStart[(size_t)y + 1]; ++i)
        if (y == 0 || y == H - 1 || S.runX0[(size_t)i] == 0 || S.runX1[(size_t)i] == W - 1) S.runOuter[(size_t)findRoot(S.parent, i)] = 1;
    auto covered = [&](int x, int y) -> bool { return ((cov[(size_t)y * WW + (size_t)(x >> 5)] >> (x & 31)) & 1u) != 0u; };
    auto outerAt = [&](int x, int y) -> bool {
        const int a = S.rowStart[(size_t)y], b = S.rowStart[(size_t)y + 1];
        const int* p = std::upper_bound(S.runX0.data() + a, S.runX0.data() + b, x);
        const int i = (int)(p - S.runX0.data()) - 1;
        if (i < a || x > S.runX1[(size_t)i]) return false;
        return S.runOuter[(size_t)findRoot(S.parent, i)] != 0;
    };

    const glm::vec3 cam((float)c[0], (float)c[1], (float)c[2]);
    const bool camSame = camG && std::memcmp(&cam[0], camG, 4) == 0 && std::memcmp(&cam[1], camG + 1, 4) == 0 && std::memcmp(&cam[2], camG + 2, 4) == 0;
    auto pointOf = [&](int x, int y, int f, OutlinePoint& P) {
        const uint32_t i0 = m.F[(size_t)f * 3], i1 = m.F[(size_t)f * 3 + 1], i2 = m.F[(size_t)f * 3 + 2];
        const double sx = x + off, sy = y + off;
        const uint32_t iv[3] = {i0, i1, i2};
        P.px = x; P.py = y; P.tri = f;
        const double u0 = S.u[i0], u1 = S.u[i1], u2 = S.u[i2], v0 = S.v[i0], v1 = S.v[i1], v2 = S.v[i2];
        const double w[3] = {(u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy), (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy), (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy)};
        const double cz[3] = {w[0] / S.z[i0], w[1] / S.z[i1], w[2] / S.z[i2]};
        const double sum = cz[0] + cz[1] + cz[2];
        for (int k = 0; k < 3; ++k) P.b[k] = cz[k] / sum;
        for (int r = 0; r < 3; ++r) P.X[r] = P.b[0] * m.V[(size_t)iv[0] * 3 + r] + P.b[1] * m.V[(size_t)iv[1] * 3 + r] + P.b[2] * m.V[(size_t)iv[2] * 3 + r];
    };
    S.pts.clear(); S.keys.clear();
    long nCpu = 0, nGpu = 0, nChk = 0, nBad = 0;
    for (size_t k = 0; k < candPix.size(); ++k) {
        const int x = (int)(candPix[k] % (uint32_t)W), y = (int)(candPix[k] / (uint32_t)W);
        const int f = candTri[k];
        if (!covered(x, y)) return false;
        if (f < 0 || (size_t)f >= nF) return false;
        bool outerN = false;
        for (int d = 0; d < 4; ++d) { const int xx = x + kDX[d], yy = y + kDY[d];
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) { outerN = true; continue; }
            if (!covered(xx, yy) && outerAt(xx, yy)) outerN = true; }
        if (!outerN) continue;
        if (x == 0 || y == 0 || x == W - 1 || y == H - 1) continue;
        OutlinePoint P; pointOf(x, y, f, P);
        const glm::vec3 pf((float)P.X[0], (float)P.X[1], (float)P.X[2]);
        bool vis;
        if (camSame && candVis && candPf && candVis[k] <= 1u && std::memcmp(&pf[0], candPf + k * 3, 4) == 0 && std::memcmp(&pf[1], candPf + k * 3 + 1, 4) == 0 && std::memcmp(&pf[2], candPf + k * 3 + 2, 4) == 0) {
            vis = candVis[k] == 1u; ++nGpu;
            if (rayChk) { ++nChk; if (aaa::raycastPointVisible(m.bvh, cam, pf, m.diag, S.bvhStack) != vis) ++nBad; }
        } else {
            vis = aaa::raycastPointVisible(m.bvh, cam, pf, m.diag, S.bvhStack, &P.tHit, &P.dist, &P.hitTri);
            ++nCpu;
        }
        if (!vis) P.status = OL_HIDDEN;
        else {
            if (m.nearRim(f, P.X)) P.status = OL_RIM;
            else if (m.ex.back && isBackRegion(m.regionOf(f, P.X))) P.status = OL_BACK;
            else { P.status = OL_KEPT; if (m.ex.hand) P.side = sideOfRegion(m.regionOf(f, P.X)); }
        }
        if (allPts) allPts->push_back(P);
        if (P.status != OL_KEPT) continue;
        S.keys.push_back(candPix[k]);
        S.pts.push_back(P);
    }
    if (rayCpu) *rayCpu += nCpu;
    if (rayGpu) *rayGpu += nGpu;
    if (rayChk) *rayChk += nChk;
    if (rayBad) *rayBad += nBad;

    std::vector<std::vector<int>> polylines;
    {
        const std::vector<OutlinePoint>& pts = S.pts;
        const size_t n = pts.size();
        S.deg.assign(n, 0); S.visited.assign(n, 0);
        auto nb = [&](int i, int d) -> int {
            const OutlinePoint& p = pts[(size_t)i];
            const int xx = p.px + kDX[d], yy = p.py + kDY[d];
            if (xx < 0 || yy < 0 || xx >= W || yy >= H) return -1;
            const uint32_t key = (uint32_t)yy * (uint32_t)W + (uint32_t)xx;
            const auto it = std::lower_bound(S.keys.begin(), S.keys.end(), key);
            return (it != S.keys.end() && *it == key) ? (int)(it - S.keys.begin()) : -1;
        };
        for (size_t i = 0; i < n; ++i) for (int d = 0; d < 8; ++d) if (nb((int)i, d) >= 0) ++S.deg[i];
        std::vector<int> poly; int walkNo = 0;
        auto walk = [&](int s) {
            const int wid = ++walkNo;
            poly.clear(); poly.push_back(s); S.visited[(size_t)s] = wid;
            int cur = s;
            for (;;) {
                int nx = -1;
                for (int d = 0; d < 8 && nx < 0; ++d) { const int j = nb(cur, d); if (j >= 0 && !S.visited[(size_t)j]) nx = j; }
                if (nx < 0) break;
                S.visited[(size_t)nx] = wid; poly.push_back(nx); cur = nx;
            }
            auto nearG = [&](int i, int j) { const double* p = pts[(size_t)i].X; const double* q = pts[(size_t)j].X;
                return (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]) <= kOutlineGapMm * kOutlineGapMm; };
            {
                int j0 = -1;
                for (int d = 0; d < 8 && j0 < 0; ++d) { const int j = nb(s, d); if (j >= 0 && S.visited[(size_t)j] && S.visited[(size_t)j] != wid && nearG(s, j)) j0 = j; }
                if (j0 >= 0) poly.insert(poly.begin(), j0);
            }
            {
                const size_t L = poly.size(); const int last = poly[L - 1];
                const int prev = L >= 2 ? poly[L - 2] : -1;
                int j1 = -1;
                if (L >= 3) for (int d = 0; d < 8 && j1 < 0; ++d) { if (nb(last, d) == poly[0] && nearG(last, poly[0])) j1 = poly[0]; }
                for (int d = 0; d < 8 && j1 < 0; ++d) {
                    const int j = nb(last, d);
                    if (j >= 0 && j != prev && S.visited[(size_t)j] && S.visited[(size_t)j] != wid && !(L < 3 && j == poly[0]) && nearG(last, j)) j1 = j;
                }
                if (j1 >= 0) poly.push_back(j1);
            }
            size_t a = 0;
            for (size_t k = 1; k <= poly.size(); ++k) {
                bool cut = k == poly.size();
                if (!cut) {
                    const double* p = pts[(size_t)poly[k - 1]].X; const double* q = pts[(size_t)poly[k]].X;
                    const double d2 = (p[0] - q[0]) * (p[0] - q[0]) + (p[1] - q[1]) * (p[1] - q[1]) + (p[2] - q[2]) * (p[2] - q[2]);
                    if (d2 > kOutlineGapMm * kOutlineGapMm) cut = true;
                }
                if (cut) { polylines.emplace_back(poly.begin() + (long)a, poly.begin() + (long)k); a = k; }
            }
        };
        for (int pass = 0; pass < 2; ++pass)
            for (size_t i = 0; i < n; ++i) {
                if (S.visited[i]) continue;
                if (pass == 0 && S.deg[i] > 1) continue;
                walk((int)i);
            }
    }

    auto poseP = [&](const double* X, double* q) { for (int r = 0; r < 3; ++r) q[r] = A[r][0] * X[0] + A[r][1] * X[1] + A[r][2] * X[2] + t[r]; };
    for (size_t pi = 0; pi < polylines.size(); ++pi) {
        const auto& pl = polylines[pi];
        if (pl.size() == 1) { double q[3]; poseP(S.pts[(size_t)pl[0]].X, q); seg.insert(seg.end(), {q[0], q[1], q[2], q[0], q[1], q[2]});
                              if (segSide) segSide->push_back(S.pts[(size_t)pl[0]].side); continue; }
        for (size_t k = 1; k < pl.size(); ++k) {
            double q0[3], q1[3]; poseP(S.pts[(size_t)pl[k - 1]].X, q0); poseP(S.pts[(size_t)pl[k]].X, q1);
            seg.insert(seg.end(), {q0[0], q0[1], q0[2], q1[0], q1[1], q1[2]});
            if (segSide) segSide->push_back(S.pts[(size_t)pl[k - 1]].side);
        }
    }
    return true;
}

void cpuZbufferTri(const sil3d::OutlineModel& m, const double A[3][3], const double t[3], std::vector<int>& tri)
{
    using namespace sil3d;
    const OutlineCam& K = m.cam;
    const int W = K.W, H = K.H; const double off = K.off;
    const size_t nV = m.V.size() / 3, nF = m.F.size() / 3;
    std::vector<double> u(nV), v(nV), z(nV), zinv((size_t)W * H, 0.0);
    tri.assign((size_t)W * H, -1);
    for (size_t i = 0; i < nV; ++i) {
        const double* p = &m.V[i * 3];
        double q[3]; for (int r = 0; r < 3; ++r) q[r] = A[r][0] * p[0] + A[r][1] * p[1] + A[r][2] * p[2] + t[r];
        z[i] = q[2];
        if (q[2] > 1e-6) { u[i] = K.fx * q[0] / q[2] + K.cx; v[i] = K.fy * q[1] / q[2] + K.cy; } else { u[i] = v[i] = 0; }
    }
    auto pixRange = [&](double lo, double hi, int n, int& a, int& b) {
        const double fa = std::max(lo - off, -1.0), fb = std::min(hi - off, (double)n);
        a = (int)std::ceil(fa); b = (int)std::floor(fb); a = std::max(a, 0); b = std::min(b, n - 1);
    };
    for (size_t f = 0; f < nF; ++f) {
        const uint32_t i0 = m.F[f * 3], i1 = m.F[f * 3 + 1], i2 = m.F[f * 3 + 2];
        if (!(z[i0] >= kOutlineNearMm && z[i1] >= kOutlineNearMm && z[i2] >= kOutlineNearMm)) continue;
        const double u0 = u[i0], u1 = u[i1], u2 = u[i2], v0 = v[i0], v1 = v[i1], v2 = v[i2];
        const double iz0 = 1.0 / z[i0], iz1 = 1.0 / z[i1], iz2 = 1.0 / z[i2];
        const double area = (u1 - u0) * (v2 - v0) - (u2 - u0) * (v1 - v0);
        if (area == 0.0) continue;
        int x0, x1, y0, y1;
        pixRange(std::min(u0, std::min(u1, u2)), std::max(u0, std::max(u1, u2)), W, x0, x1);
        pixRange(std::min(v0, std::min(v1, v2)), std::max(v0, std::max(v1, v2)), H, y0, y1);
        if (x0 > x1 || y0 > y1) continue;
        const double sg = area > 0 ? 1.0 : -1.0, ia = 1.0 / area;
        for (int y = y0; y <= y1; ++y) {
            const double sy = y + off;
            for (int x = x0; x <= x1; ++x) {
                const double sx = x + off;
                const double w0 = (u1 - sx) * (v2 - sy) - (u2 - sx) * (v1 - sy);
                const double w1 = (u2 - sx) * (v0 - sy) - (u0 - sx) * (v2 - sy);
                const double w2 = (u0 - sx) * (v1 - sy) - (u1 - sx) * (v0 - sy);
                if (w0 * sg < 0 || w1 * sg < 0 || w2 * sg < 0) continue;
                const double iz = (w0 * iz0 + w1 * iz1 + w2 * iz2) * ia;
                const size_t k = (size_t)y * W + x;
                if (iz > zinv[k]) { zinv[k] = iz; tri[k] = (int)f; }
            }
        }
    }
}

}
}

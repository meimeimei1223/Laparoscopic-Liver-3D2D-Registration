#include "Line3dGpu.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cmdr {
namespace line3d {

namespace {

const char* kSrc = R"GLSL(
#version 430
layout(local_size_x = 128) in;
layout(std430, binding = 0) readonly buffer TgB { float tg[]; };
layout(std430, binding = 1) readonly buffer VxB { float vx[]; };
layout(std430, binding = 2) readonly buffer PsB { float ps[]; };
layout(std430, binding = 3) writeonly buffer OutB { int outIdx[]; };
layout(std430, binding = 4) readonly buffer TrB { float tr[]; };
layout(std430, binding = 5) readonly buffer VdB { double vd[]; };
layout(std430, binding = 6) readonly buffer PdB { double pd[]; };
layout(std430, binding = 7) buffer RcB { uint rcount; };
layout(std430, binding = 8) writeonly buffer RlB { int rlist[]; };
uniform int rcap;
uniform int nPose;
uniform int perPose;
uniform int nL;
uniform int tOff[4];
uniform int vOff[4];
uniform int useDouble;
const float U = 5.9604645e-8;
const int K = 8;
const int TILE = 256;
shared float sx[TILE], sy[TILE], sz[TILE];
float ebound(float d2, float dl) { return 2.0 * (3.4641016 * sqrt(max(d2, 0.0)) * dl + 3.0 * dl * dl + 4.0 * U * d2) + 1e-9 * (d2 + 1.0); }
void main() {
    int slot = int(gl_WorkGroupID.y) % nL, pose = int(gl_WorkGroupID.y) / nL;
    int nT = tOff[slot + 1] - tOff[slot];
    int li = int(gl_WorkGroupID.x) * 128 + int(gl_LocalInvocationID.x);
    bool act = li < nT;
    int ti = tOff[slot] + (act ? li : 0);
    int pb = (pose * nL + slot) * 16;
    precise float qx = tg[ti * 3] - ps[pb + 9], qy = tg[ti * 3 + 1] - ps[pb + 10], qz = tg[ti * 3 + 2] - ps[pb + 11];
    precise float px = ps[pb + 0] * qx + ps[pb + 1] * qy + ps[pb + 2] * qz;
    precise float py = ps[pb + 3] * qx + ps[pb + 4] * qy + ps[pb + 5] * qz;
    precise float pz = ps[pb + 6] * qx + ps[pb + 7] * qy + ps[pb + 8] * qz;
    float pinf = max(abs(px), max(abs(py), abs(pz)));
    float dl = 2.0 * (ps[pb + 12] + U * (2.0 * ps[pb + 13] + pinf)) + 1e-9;
    int v0 = vOff[slot], v1 = vOff[slot + 1];

    float m1 = 3.0e38, lim = 3.0e38, quick = 3.0e38;
    float cd[K]; int ci[K]; int nc = 0; bool over = false;
    for (int base = v0; base < v1; base += TILE) {
        barrier();
        for (int j = int(gl_LocalInvocationID.x); j < TILE; j += 128) {
            int v = base + j;
            if (v < v1) { sx[j] = vx[v * 3]; sy[j] = vx[v * 3 + 1]; sz[j] = vx[v * 3 + 2]; }
        }
        barrier();
        if (act) {
            int cnt = min(TILE, v1 - base);
            for (int j = 0; j < cnt; ++j) {
                precise float dx = px - sx[j], dy = py - sy[j], dz = pz - sz[j];
                precise float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > quick) continue;
                if (d2 < m1) { m1 = d2; lim = m1 + ebound(m1, dl); quick = (dl < 0.05) ? lim + ebound(2.0 * lim + 1.0, dl) : 3.0e38; }
                if (d2 - ebound(d2, dl) <= lim) {
                    if (nc == K) {
                        int w = 0;
                        for (int c = 0; c < K; ++c) if (cd[c] - ebound(cd[c], dl) <= lim) { cd[w] = cd[c]; ci[w] = ci[c]; ++w; }
                        nc = w;
                    }
                    if (nc < K) { cd[nc] = d2; ci[nc] = base + j; ++nc; } else over = true;
                }
            }
        }
    }
    if (!act) return;
    int w = 0;
    for (int c = 0; c < nc; ++c) if (cd[c] - ebound(cd[c], dl) <= lim) { cd[w] = cd[c]; ci[w] = ci[c]; ++w; }
    nc = w;
    int res = -1;
    if (!over && nc == 1) res = ci[0] - v0;
    else if (!over && nc > 1 && useDouble != 0) {

        uint at = atomicAdd(rcount, 1u);
        if (at < uint(rcap)) {
            int b = int(at) * (K + 3);
            rlist[b] = pose; rlist[b + 1] = ti; rlist[b + 2] = nc;
            for (int c = 0; c < nc; ++c) rlist[b + 3 + c] = ci[c];
            res = -2;
        }
    }
    outIdx[pose * perPose + ti] = res;
}
)GLSL";

const char* kSrc2 = R"GLSL(
#version 430
layout(local_size_x = 64) in;
layout(std430, binding = 3) buffer OutB { int outIdx[]; };
layout(std430, binding = 4) readonly buffer TrB { float tr[]; };
layout(std430, binding = 5) readonly buffer VdB { double vd[]; };
layout(std430, binding = 6) readonly buffer PdB { double pd[]; };
layout(std430, binding = 7) readonly buffer RcB { uint rcount; };
layout(std430, binding = 8) readonly buffer RlB { int rlist[]; };
uniform int perPose;
uniform int rcap;
uniform int nL;
uniform int tOff[4];
uniform int vOff[4];
const int K = 8;
void main() {
    uint e = gl_GlobalInvocationID.x;
    if (e >= min(rcount, uint(rcap))) return;
    int b = int(e) * (K + 3);
    int pose = rlist[b], ti = rlist[b + 1], nc = rlist[b + 2];
    int slot = 0;
    for (int k = 1; k < nL; ++k) if (ti >= tOff[k]) slot = k;
    int v0 = vOff[slot];

    int gb = pose * 12;
    precise double q0 = double(tr[ti * 3]) - pd[gb + 9], q1 = double(tr[ti * 3 + 1]) - pd[gb + 10], q2 = double(tr[ti * 3 + 2]) - pd[gb + 11];
    precise double p0 = pd[gb + 0] * q0 + pd[gb + 1] * q1 + pd[gb + 2] * q2;
    precise double p1 = pd[gb + 3] * q0 + pd[gb + 4] * q1 + pd[gb + 5] * q2;
    precise double p2 = pd[gb + 6] * q0 + pd[gb + 7] * q1 + pd[gb + 8] * q2;
    double best = 0.0; int bi = -1; int ties = 0;
    for (int c = 0; c < nc; ++c) {
        int v = rlist[b + 3 + c];
        precise double x = p0 - vd[v * 3], y = p1 - vd[v * 3 + 1], z = p2 - vd[v * 3 + 2];
        precise double d2 = x * x + y * y + z * z;
        if (bi < 0 || d2 < best) { best = d2; bi = v; ties = 1; } else if (d2 == best) ++ties;
    }
    outIdx[pose * perPose + ti] = (ties == 1) ? (bi - v0) : -1;
}
)GLSL";

}

struct Line3dGpu::Impl {
    GLFWwindow* win = nullptr;
    GLuint prog = 0, prog2 = 0, buf[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int nL = 0, perPose = 0;
    int tOff[4] = {0, 0, 0, 0}, vOff[4] = {0, 0, 0, 0};
    std::array<double, kLayers> cx{}, cy{}, cz{}, B{};
    std::array<std::array<double, 3>, kLayers> tmax{};
    std::array<std::array<double, 3>, kLayers> tc{};
    std::vector<int> slotLayer;
    size_t cap[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    int maxSlotT = 0; bool useDouble = true;
};

Line3dGpu::Line3dGpu() : d_(new Impl) {}
Line3dGpu::~Line3dGpu()
{
    if (d_) {
        if (d_->win) {
            glfwMakeContextCurrent(d_->win);
            if (d_->prog) glDeleteProgram(d_->prog);
            glDeleteBuffers(9, d_->buf); if (d_->prog2) glDeleteProgram(d_->prog2);
            glfwDestroyWindow(d_->win);
        }
        delete d_;
    }
}

bool Line3dGpu::init()
{
#ifndef _WIN32

    const char* noNv = std::getenv("CM_NO_NVIDIA");
    if (!(noNv && std::strcmp(noNv, "1") == 0)) { setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 0); setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 0); }
#endif
    if (!glfwInit()) { info_ = "glfwInit failed"; return false; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    d_->win = glfwCreateWindow(16, 16, "line3d-gpu", nullptr, nullptr);
    if (!d_->win) { info_ = "glfwCreateWindow (GL 4.3) failed"; return false; }
    glfwMakeContextCurrent(d_->win);
    glewExperimental = GL_TRUE;
    if (glewInit() != GLEW_OK) { info_ = "glewInit failed"; return false; }
    glGetError();
    auto build = [&](const char* src, GLuint& prog) -> bool {
        const GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
        glShaderSource(sh, 1, &src, nullptr); glCompileShader(sh);
        GLint ok = 0; glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
        if (!ok) { char log[4096]; glGetShaderInfoLog(sh, sizeof log, nullptr, log); info_ = std::string("compute shader: ") + log; return false; }
        prog = glCreateProgram(); glAttachShader(prog, sh); glLinkProgram(prog); glDeleteShader(sh);
        glGetProgramiv(prog, GL_LINK_STATUS, &ok);
        if (!ok) { char log[4096]; glGetProgramInfoLog(prog, sizeof log, nullptr, log); info_ = std::string("link: ") + log; return false; }
        return true;
    };
    if (!build(kSrc, d_->prog) || !build(kSrc2, d_->prog2)) return false;
    glGenBuffers(9, d_->buf);
    info_ = std::string((const char*)glGetString(GL_RENDERER)) + " / " + (const char*)glGetString(GL_VERSION);
    return true;
}

bool Line3dGpu::setup(const std::array<std::vector<double>, kLayers>& verts, const std::array<std::vector<float>, kLayers>& targets,
                      const std::array<bool, kLayers>& present)
{
    if (!d_->win) return false;
    glfwMakeContextCurrent(d_->win);
    Impl& I = *d_;
    I.slotLayer.clear(); I.nL = 0; I.perPose = 0;
    std::vector<float> tg, vx, tr; std::vector<double> vd; I.maxSlotT = 0;
    for (int l = 0; l < kLayers; ++l) {
        if (!present[(size_t)l]) continue;
        const int k = I.nL++;
        I.slotLayer.push_back(l);
        I.tOff[k] = I.perPose; I.vOff[k] = (int)(vx.size() / 3);
        const std::vector<double>& V = verts[(size_t)l];
        const size_t nv = V.size() / 3;
        double c[3] = {0, 0, 0};
        for (size_t i = 0; i < nv; ++i) for (int a = 0; a < 3; ++a) c[a] += V[i * 3 + a];
        for (int a = 0; a < 3; ++a) c[a] = nv ? c[a] / (double)nv : 0.0;
        I.cx[(size_t)l] = c[0]; I.cy[(size_t)l] = c[1]; I.cz[(size_t)l] = c[2];
        double b = 0;
        for (size_t i = 0; i < nv; ++i) for (int a = 0; a < 3; ++a) { const double w = V[i * 3 + a] - c[a]; vx.push_back((float)w); b = std::max(b, std::fabs(w)); vd.push_back(V[i * 3 + a]); }
        I.B[(size_t)l] = b * (1.0 + 1e-6) + 1e-9;
        const std::vector<float>& T = targets[(size_t)l];
        const size_t nt = T.size() / 3;
        for (int a = 0; a < 3; ++a) { double sa = 0; for (size_t i = 0; i < nt; ++i) sa += T[i * 3 + a]; I.tc[(size_t)l][(size_t)a] = nt ? sa / (double)nt : 0.0; I.tmax[(size_t)l][(size_t)a] = 0; }

        for (size_t i = 0; i < T.size(); ++i) { const double w = (double)T[i] - I.tc[(size_t)l][i % 3]; tg.push_back((float)w); I.tmax[(size_t)l][i % 3] = std::max(I.tmax[(size_t)l][i % 3], std::fabs(w)); }
        tr.insert(tr.end(), T.begin(), T.end());
        I.maxSlotT = std::max(I.maxSlotT, (int)nt);
        I.perPose += (int)(T.size() / 3);
    }
    if (I.nL == 0 || I.nL > 3) return false;
    I.tOff[I.nL] = I.perPose; I.vOff[I.nL] = (int)(vx.size() / 3);
    for (int k = I.nL + 1; k < 4; ++k) { I.tOff[k] = I.perPose; I.vOff[k] = I.vOff[I.nL]; }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[0]); glBufferData(GL_SHADER_STORAGE_BUFFER, tg.size() * 4, tg.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[1]); glBufferData(GL_SHADER_STORAGE_BUFFER, vx.size() * 4, vx.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[4]); glBufferData(GL_SHADER_STORAGE_BUFFER, tr.size() * 4, tr.data(), GL_STATIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[5]); glBufferData(GL_SHADER_STORAGE_BUFFER, vd.size() * 8, vd.data(), GL_STATIC_DRAW);
    I.cap[2] = I.cap[3] = I.cap[6] = 0;
    { const char* e = std::getenv("CMDR_GPU_DOUBLE"); I.useDouble = !(e && std::strcmp(e, "0") == 0); }
    return glGetError() == GL_NO_ERROR;
}

bool Line3dGpu::run(const std::vector<PoseInv>& P, std::vector<int>& idx)
{
    Impl& I = *d_;
    if (!I.win || I.nL == 0) return false;
    glfwMakeContextCurrent(I.win);
    const auto t0 = std::chrono::steady_clock::now();
    const int nP = (int)P.size();
    const double u = std::ldexp(1.0, -24);
    std::vector<float> ps((size_t)nP * I.nL * 16, 0.0f);
    for (int i = 0; i < nP; ++i) {
        const double* Ai = P[(size_t)i].Ai; const double* t = P[(size_t)i].t;

        const double det = Ai[0] * (Ai[4] * Ai[8] - Ai[5] * Ai[7]) - Ai[1] * (Ai[3] * Ai[8] - Ai[5] * Ai[6]) + Ai[2] * (Ai[3] * Ai[7] - Ai[4] * Ai[6]);
        double A[9];
        A[0] = (Ai[4] * Ai[8] - Ai[5] * Ai[7]) / det; A[1] = (Ai[2] * Ai[7] - Ai[1] * Ai[8]) / det; A[2] = (Ai[1] * Ai[5] - Ai[2] * Ai[4]) / det;
        A[3] = (Ai[5] * Ai[6] - Ai[3] * Ai[8]) / det; A[4] = (Ai[0] * Ai[8] - Ai[2] * Ai[6]) / det; A[5] = (Ai[2] * Ai[3] - Ai[0] * Ai[5]) / det;
        A[6] = (Ai[3] * Ai[7] - Ai[4] * Ai[6]) / det; A[7] = (Ai[1] * Ai[6] - Ai[0] * Ai[7]) / det; A[8] = (Ai[0] * Ai[4] - Ai[1] * Ai[3]) / det;
        for (int k = 0; k < I.nL; ++k) {
            const int l = I.slotLayer[(size_t)k];
            const double c[3] = {I.cx[(size_t)l], I.cy[(size_t)l], I.cz[(size_t)l]};
            double tp[3];

            for (int r = 0; r < 3; ++r) tp[r] = t[r] + A[r * 3] * c[0] + A[r * 3 + 1] * c[1] + A[r * 3 + 2] * c[2] - I.tc[(size_t)l][(size_t)r];
            float* o = &ps[((size_t)i * I.nL + k) * 16];
            for (int e = 0; e < 9; ++e) o[e] = (float)Ai[e];
            for (int r = 0; r < 3; ++r) o[9 + r] = (float)tp[r];

            double dp = 0;
            for (int r = 0; r < 3; ++r) {
                double sr = 0;
                for (int cc = 0; cc < 3; ++cc) sr += std::fabs(Ai[r * 3 + cc]) * (I.tmax[(size_t)l][(size_t)cc] + std::fabs(tp[cc]));
                dp = std::max(dp, sr);
            }
            o[12] = (float)(8.0 * u * dp + 1e-9);
            o[13] = (float)I.B[(size_t)l];
        }
    }
    std::vector<double> pdv((size_t)nP * 12);
    for (int i = 0; i < nP; ++i) { for (int e = 0; e < 9; ++e) pdv[(size_t)i * 12 + e] = P[(size_t)i].Ai[e]; for (int r = 0; r < 3; ++r) pdv[(size_t)i * 12 + 9 + r] = P[(size_t)i].t[r]; }
    const size_t nQ = (size_t)nP * I.perPose;
    auto ensure = [&](int b, size_t bytes, GLenum usage) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[b]);
        if (bytes > I.cap[b]) { I.cap[b] = bytes; glBufferData(GL_SHADER_STORAGE_BUFFER, bytes, nullptr, usage); }
    };
    ensure(2, ps.size() * 4, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, ps.size() * 4, ps.data());
    ensure(6, pdv.size() * 8, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, pdv.size() * 8, pdv.data());
    ensure(3, nQ * 4, GL_DYNAMIC_READ);
    const int rcap = (int)std::max<size_t>(1024, nQ / 4);
    ensure(8, (size_t)rcap * (8 + 3) * 4, GL_DYNAMIC_COPY);
    { const GLuint zero = 0; ensure(7, 4, GL_DYNAMIC_COPY); glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, 4, &zero); }
    const auto t1 = std::chrono::steady_clock::now();
    glUseProgram(I.prog);
    for (int b = 0; b < 9; ++b) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    glUniform1i(glGetUniformLocation(I.prog, "useDouble"), I.useDouble ? 1 : 0);
    glUniform1i(glGetUniformLocation(I.prog, "rcap"), rcap);
    glUniform1i(glGetUniformLocation(I.prog, "nPose"), nP);
    glUniform1i(glGetUniformLocation(I.prog, "perPose"), I.perPose);
    glUniform1i(glGetUniformLocation(I.prog, "nL"), I.nL);
    glUniform1iv(glGetUniformLocation(I.prog, "tOff"), 4, I.tOff);
    glUniform1iv(glGetUniformLocation(I.prog, "vOff"), 4, I.vOff);
    glDispatchCompute((GLuint)((I.maxSlotT + 127) / 128), (GLuint)(nP * I.nL), 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    if (I.useDouble) {
        glUseProgram(I.prog2);
        glUniform1i(glGetUniformLocation(I.prog2, "perPose"), I.perPose);
        glUniform1i(glGetUniformLocation(I.prog2, "rcap"), rcap);
        glUniform1i(glGetUniformLocation(I.prog2, "nL"), I.nL);
        glUniform1iv(glGetUniformLocation(I.prog2, "tOff"), 4, I.tOff);
        glUniform1iv(glGetUniformLocation(I.prog2, "vOff"), 4, I.vOff);
        glDispatchCompute((GLuint)((rcap + 63) / 64), 1, 1);
    }
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    if (profile) { glFinish(); tCompute += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(); }
    idx.resize(nQ);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[3]);
    glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, nQ * 4, idx.data());
    const auto t2 = std::chrono::steady_clock::now();
    const bool ok = glGetError() == GL_NO_ERROR;
    tUp += std::chrono::duration<double>(t1 - t0).count(); tGpu += std::chrono::duration<double>(t2 - t1).count();
    calls++; poses += nP;
    return ok;
}

}
}

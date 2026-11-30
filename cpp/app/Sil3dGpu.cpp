#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include "AppState.h"
#include "Sil3dGpu.h"
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>

namespace cmdr {
namespace sil3d {

namespace {

const char* kFront = R"GLSL(
#version 430
layout(local_size_x = 256) in;
layout(std430, binding = 0) readonly buffer FnB { double fn[]; };
layout(std430, binding = 1) readonly buffer FdB { double fd[]; };
layout(std430, binding = 2) readonly buffer PoB { double po[]; };
layout(std430, binding = 3) readonly buffer AcB { int act[]; };
layout(std430, binding = 4) writeonly buffer FrB { uint fr[]; };
layout(std430, binding = 5) buffer UsB { uint us[]; };
uniform int nF;
void main() {
    const int f = int(gl_GlobalInvocationID.x), p = int(gl_WorkGroupID.y);
    if (f >= nF || act[p] == 0) return;
    const double c0 = po[p * 18 + 12], c1 = po[p * 18 + 13], c2 = po[p * 18 + 14];

    precise double x0 = fn[f * 3] * c0;
    precise double x1 = fn[f * 3 + 1] * c1;
    precise double x2 = fn[f * 3 + 2] * c2;
    precise double s01 = x0 + x1;
    precise double s012 = s01 + x2;
    precise double v = s012 - fd[f];
    fr[p * nF + f] = v > 0.0lf ? 1u : 0u;

    if (abs(v) <= 1e-9lf * (abs(x0) + abs(x1) + abs(x2) + abs(fd[f]))) atomicAdd(us[p * 2], 1u);
}
)GLSL";

const char* kCompact = R"GLSL(
#version 430
layout(local_size_x = 1024) in;
layout(std430, binding = 2) readonly buffer PoB { double po[]; };
layout(std430, binding = 3) readonly buffer AcB { int act[]; };
layout(std430, binding = 4) readonly buffer FrB { uint fr[]; };
layout(std430, binding = 6) readonly buffer EdB { uint ed[]; };
layout(std430, binding = 7) readonly buffer VdB { double vd[]; };
layout(std430, binding = 8) writeonly buffer SgB { float sg[]; };
layout(std430, binding = 9) writeonly buffer EiB { int ei[]; };
layout(std430, binding = 10) writeonly buffer CnB { int cn[]; };
layout(std430, binding = 5) buffer UsB { uint us[]; };
uniform int nF; uniform int nE;
shared uint sc[1024];
void main() {
    const int p = int(gl_WorkGroupID.x), lid = int(gl_LocalInvocationID.x);
    if (act[p] == 0) { if (lid == 0) cn[p] = 0; return; }
    const int pb = p * 18;
    const dvec3 A0 = dvec3(po[pb], po[pb + 1], po[pb + 2]), A1 = dvec3(po[pb + 3], po[pb + 4], po[pb + 5]), A2 = dvec3(po[pb + 6], po[pb + 7], po[pb + 8]);
    const dvec3 tc = dvec3(po[pb + 9] - po[pb + 15], po[pb + 10] - po[pb + 16], po[pb + 11] - po[pb + 17]);
    uint base = 0u; float amax = 0.0;
    for (int e0 = 0; e0 < nE; e0 += 1024) {
        const int e = e0 + lid;
        uint fl = 0u;
        if (e < nE) fl = fr[p * nF + int(ed[e * 4 + 2])] != fr[p * nF + int(ed[e * 4 + 3])] ? 1u : 0u;
        sc[lid] = fl;
        barrier();
        for (int off = 1; off < 1024; off <<= 1) {
            const uint v = lid >= off ? sc[lid - off] : 0u;
            barrier();
            sc[lid] += v;
            barrier();
        }
        const uint incl = sc[lid], total = sc[1023];
        if (fl == 1u) {
            const int o = p * nE + int(base + incl - 1u);
            ei[o] = e;
            const int va = int(ed[e * 4]), vb = int(ed[e * 4 + 1]);
            const dvec3 va3 = dvec3(vd[va * 3], vd[va * 3 + 1], vd[va * 3 + 2]), vb3 = dvec3(vd[vb * 3], vd[vb * 3 + 1], vd[vb * 3 + 2]);
            const dvec3 a = dvec3(dot(A0, va3), dot(A1, va3), dot(A2, va3)) + tc;
            const dvec3 b = dvec3(dot(A0, vb3), dot(A1, vb3), dot(A2, vb3)) + tc;
            sg[o * 6] = float(a.x); sg[o * 6 + 1] = float(a.y); sg[o * 6 + 2] = float(a.z);
            sg[o * 6 + 3] = float(b.x); sg[o * 6 + 4] = float(b.y); sg[o * 6 + 5] = float(b.z);
            amax = max(amax, max(max(abs(float(a.x)), abs(float(a.y))), max(abs(float(a.z)), max(max(abs(float(b.x)), abs(float(b.y))), abs(float(b.z))))));
        }
        base += total;
        barrier();
    }
    atomicMax(us[p * 2 + 1], floatBitsToUint(amax));
    if (lid == 0) cn[p] = int(base);
}
)GLSL";

const char* kNear = R"GLSL(
#version 430
#define K 4
layout(local_size_x = 128) in;
layout(std430, binding = 11) readonly buffer PtB { float pt[]; };
layout(std430, binding = 8) readonly buffer SgB { float sg[]; };
layout(std430, binding = 9) readonly buffer EiB { int ei[]; };
layout(std430, binding = 10) readonly buffer CnB { int cn[]; };
layout(std430, binding = 12) readonly buffer WnB { float wn[]; };
layout(std430, binding = 5) readonly buffer UsB { uint us[]; };
layout(std430, binding = 13) writeonly buffer RsB { uint rs[]; };
uniform int n; uniform int nE;
shared float ss[128 * 7];
shared int se[128];
void main() {
    const int pose = int(gl_WorkGroupID.y);
    const int lid = int(gl_LocalInvocationID.x);
    const int i = int(gl_WorkGroupID.x) * 128 + lid;
    const bool act = i < n;
    vec3 q = vec3(0.0);
    if (act) q = vec3(pt[i * 3], pt[i * 3 + 1], pt[i * 3 + 2]);
    const int so = pose * nE, sc = cn[pose];

    const float M = max(wn[pose], uintBitsToFloat(us[pose * 2 + 1]));
    const float w = 1.03 * 2.0 * (160.0 * M * 5.9604645e-8 + 1e-6);

    float best2 = 3.0e38, thr2 = 3.0e38, drop = 3.0e38;
    int ci[K]; float cd[K]; int nc = 0;
    for (int c = 0; c < K; ++c) { ci[c] = 0; cd[c] = 3.0e38; }
    for (int b0 = 0; b0 < sc; b0 += 128) {
        const int j = b0 + lid;
        if (j < sc) {
            const int g = (so + j) * 6;
            const vec3 a = vec3(sg[g], sg[g + 1], sg[g + 2]);
            const vec3 ab = vec3(sg[g + 3], sg[g + 4], sg[g + 5]) - a;
            const float L2 = dot(ab, ab);
            ss[lid * 7] = a.x; ss[lid * 7 + 1] = a.y; ss[lid * 7 + 2] = a.z;
            ss[lid * 7 + 3] = ab.x; ss[lid * 7 + 4] = ab.y; ss[lid * 7 + 5] = ab.z;
            ss[lid * 7 + 6] = L2 > 0.0 ? 1.0 / L2 : 0.0;
            se[lid] = ei[so + j];
        }
        barrier();
        const int m = min(128, sc - b0);
        if (act) {
            for (int k = 0; k < m; ++k) {
                const vec3 aq = q - vec3(ss[k * 7], ss[k * 7 + 1], ss[k * 7 + 2]);
                const vec3 ab = vec3(ss[k * 7 + 3], ss[k * 7 + 4], ss[k * 7 + 5]);
                const float t = clamp(dot(ab, aq) * ss[k * 7 + 6], 0.0, 1.0);
                const vec3 p = t * ab - aq;
                const float d2 = dot(p, p);
                if (d2 <= thr2) {
                    if (d2 < best2) {
                        best2 = d2;
                        const float th = sqrt(best2) + w; thr2 = th * th;
                        int nn = 0;
                        for (int c = 0; c < nc; ++c) if (cd[c] <= thr2) { ci[nn] = ci[c]; cd[nn] = cd[c]; ++nn; }
                        nc = nn;
                    }
                    if (nc < K) { ci[nc] = se[k]; cd[nc] = d2; ++nc; }
                    else {
                        int mi = 0; for (int c = 1; c < K; ++c) if (cd[c] > cd[mi]) mi = c;
                        if (d2 < cd[mi]) { drop = min(drop, cd[mi]); ci[mi] = se[k]; cd[mi] = d2; }
                        else drop = min(drop, d2);
                    }
                }
            }
        }
        barrier();
    }
    if (act) {
        uint idx[4] = uint[4](0u, 0u, 0u, 0u);
        int nn = 0;
        for (int c = 0; c < nc; ++c) if (cd[c] <= thr2) { idx[nn] = uint(ci[c]); ++nn; }
        const uint code = (drop <= thr2 || sc == 0) ? 0u : uint(nn + 1);
        const int o = (pose * n + i) * 2;
        rs[o] = code | (idx[0] << 3) | ((idx[1] & 0x3FFFu) << 18);
        rs[o + 1] = (idx[1] >> 14) | (idx[2] << 1) | (idx[3] << 16);
    }
}
)GLSL";

void upload(GLuint b, size_t& cap, size_t bytes, const void* data)
{
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    if (bytes == 0) bytes = 4;
    if (bytes > cap) { cap = bytes; glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)bytes, nullptr, GL_DYNAMIC_DRAW); }
    if (data) glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)bytes, data);
}
}

struct Sil3dGpu::Impl {
    GLFWwindow* win = nullptr;
    GLuint pFront = 0, pCompact = 0, pNear = 0;
    static constexpr int kBuf = 14;
    GLuint buf[kBuf] = {};
    size_t cap[kBuf] = {};
    int n = 0, nF = 0, nE = 0;
};

Sil3dGpu::Sil3dGpu() : d_(new Impl) {}
Sil3dGpu::~Sil3dGpu()
{
    if (!d_) return;
    if (d_->win) {
        glfwMakeContextCurrent(d_->win);
        for (GLuint p : {d_->pFront, d_->pCompact, d_->pNear}) if (p) glDeleteProgram(p);
        glDeleteBuffers(Impl::kBuf, d_->buf);
        glfwDestroyWindow(d_->win);
    }
    delete d_;
}

bool Sil3dGpu::init()
{
#ifndef _WIN32
    const char* noNv = std::getenv("CM_NO_NVIDIA");
    if (!(noNv && std::strcmp(noNv, "1") == 0)) { setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 0); setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 0); }
#endif
    if (!glfwInit()) { info_ = "glfwInit failed"; return false; }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    d_->win = glfwCreateWindow(16, 16, "gpu-sil3d", nullptr, nullptr);
    if (!d_->win) { info_ = "glfwCreateWindow (GL 4.3) failed"; return false; }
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
    std::string nearSrc = kNear;
    { const std::string from = "#define K 4", to = "#define K " + std::to_string(kSilCand); const size_t at = nearSrc.find(from); if (at != std::string::npos) nearSrc.replace(at, from.size(), to); }
    if (!build(kFront, d_->pFront, "sil3d-front") || !build(kCompact, d_->pCompact, "sil3d-compact") || !build(nearSrc, d_->pNear, "sil3d-near")) return false;
    {
        GLint maxBind = 0, maxBlocks = 0;
        glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &maxBind); glGetIntegerv(GL_MAX_COMPUTE_SHADER_STORAGE_BLOCKS, &maxBlocks);
        if (maxBind < Impl::kBuf || maxBlocks < 9) { info_ = "SSBO limits too small"; return false; }
    }
    glGenBuffers(Impl::kBuf, d_->buf);
    if (glGetError() != GL_NO_ERROR) { info_ = "GL error in init"; return false; }
    info_ = std::string((const char*)glGetString(GL_RENDERER)) + " / " + (const char*)glGetString(GL_VERSION);
    return true;
}

bool Sil3dGpu::setPoints(const std::vector<float>& p)
{
    Impl& I = *d_;
    if (!I.win || p.empty() || p.size() % 3) return false;
    glfwMakeContextCurrent(I.win);
    I.n = (int)(p.size() / 3);
    upload(I.buf[11], I.cap[11], p.size() * 4, p.data());
    return glGetError() == GL_NO_ERROR;
}

bool Sil3dGpu::setMesh(const std::vector<double>& V, const std::vector<double>& fn, const std::vector<double>& fd, const std::vector<uint32_t>& edges)
{
    Impl& I = *d_;
    if (!I.win || fd.empty() || fn.size() != fd.size() * 3 || edges.empty() || edges.size() % 4 || V.empty()) return false;
    glfwMakeContextCurrent(I.win);
    I.nF = (int)fd.size(); I.nE = (int)(edges.size() / 4);
    upload(I.buf[0], I.cap[0], fn.size() * 8, fn.data());
    upload(I.buf[1], I.cap[1], fd.size() * 8, fd.data());
    upload(I.buf[6], I.cap[6], edges.size() * 4, edges.data());
    upload(I.buf[7], I.cap[7], V.size() * 8, V.data());
    return glGetError() == GL_NO_ERROR;
}

bool Sil3dGpu::run(const std::vector<double>& pose, const std::vector<float>& win, const std::vector<int>& active,
                   std::vector<int>& cnt, std::vector<int>& unsure, std::vector<uint32_t>& res)
{
    Impl& I = *d_;
    const int nP = (int)active.size();
    if (!I.win || I.n == 0 || I.nE == 0 || nP == 0 || nP > 65535 || pose.size() != (size_t)nP * 18 || win.size() != (size_t)nP) return false;
    glfwMakeContextCurrent(I.win);
    const auto t0 = std::chrono::steady_clock::now();
    const size_t nOut = (size_t)nP * I.n * 2;
    upload(I.buf[2], I.cap[2], pose.size() * 8, pose.data());
    upload(I.buf[3], I.cap[3], active.size() * 4, active.data());
    upload(I.buf[4], I.cap[4], (size_t)nP * I.nF * 4, nullptr);
    { std::vector<uint32_t> z((size_t)nP * 2, 0u); upload(I.buf[5], I.cap[5], z.size() * 4, z.data()); }
    upload(I.buf[8], I.cap[8], (size_t)nP * I.nE * 6 * 4, nullptr);
    upload(I.buf[9], I.cap[9], (size_t)nP * I.nE * 4, nullptr);
    upload(I.buf[10], I.cap[10], (size_t)nP * 4, nullptr);
    upload(I.buf[12], I.cap[12], win.size() * 4, win.data());
    upload(I.buf[13], I.cap[13], nOut * 4, nullptr);
    for (int b = 0; b < Impl::kBuf; ++b) glBindBufferBase(GL_SHADER_STORAGE_BUFFER, b, I.buf[b]);
    const auto t1 = std::chrono::steady_clock::now();
    glUseProgram(I.pFront);
    glUniform1i(glGetUniformLocation(I.pFront, "nF"), I.nF);
    glDispatchCompute((GLuint)((I.nF + 255) / 256), (GLuint)nP, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glUseProgram(I.pCompact);
    glUniform1i(glGetUniformLocation(I.pCompact, "nF"), I.nF); glUniform1i(glGetUniformLocation(I.pCompact, "nE"), I.nE);
    glDispatchCompute((GLuint)nP, 1, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    glUseProgram(I.pNear);
    glUniform1i(glGetUniformLocation(I.pNear, "n"), I.n); glUniform1i(glGetUniformLocation(I.pNear, "nE"), I.nE);
    glDispatchCompute((GLuint)((I.n + 127) / 128), (GLuint)nP, 1);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    if (glGetError() != GL_NO_ERROR) return false;

    {
        static const char* wm = std::getenv("CMDR_SIL3D_WAIT");
        static const std::string w = wm ? wm : "finish";
        if (w == "finish" || profile) glFinish();
        else if (w == "fence") {
            GLsync fs = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
            glFlush();
            while (glClientWaitSync(fs, 0, 200000) == GL_TIMEOUT_EXPIRED) {}
            glDeleteSync(fs);
        }
    }
    tCompute += std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    res.resize(nOut); cnt.resize((size_t)nP); unsure.resize((size_t)nP);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[13]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nOut * 4), res.data());
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[10]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(nP * 4), cnt.data());
    { std::vector<uint32_t> us((size_t)nP * 2); glBindBuffer(GL_SHADER_STORAGE_BUFFER, I.buf[5]); glGetBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, (GLsizeiptr)(us.size() * 4), us.data());
      for (int p = 0; p < nP; ++p) unsure[(size_t)p] = (int)us[(size_t)p * 2]; }
    const auto t2 = std::chrono::steady_clock::now();
    tUp += std::chrono::duration<double>(t1 - t0).count(); tGpu += std::chrono::duration<double>(t2 - t1).count();
    calls++; poses += nP;
    return glGetError() == GL_NO_ERROR;
}

}
}

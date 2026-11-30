#include "../init/src/p2init_core.h"
#include "pyjson.h"
#include "stb_image.h"

#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

extern "C" __declspec(dllimport) int p2init_main(int argc, char** argv);

namespace {
using namespace p2init;

const char* kVS = R"GLSL(
#version 450
layout(location = 0) in vec3 P;
uniform mat3 R;
uniform vec3 T;
uniform vec4 K;
uniform vec2 S;
uniform vec2 NF;
void main() {
    vec3 X = R * P + T;
    float cxw = K.x * X.x + (K.z + 0.5) * X.z;
    float cyw = K.y * X.y + (K.w + 0.5) * X.z;
    float n = NF.x, f = NF.y;
    gl_Position = vec4(2.0 * cxw / S.x - X.z, 2.0 * cyw / S.y - X.z, (f + n) / (f - n) * X.z - 2.0 * f * n / (f - n), X.z);
}
)GLSL";
const char* kFS = R"GLSL(
#version 450
layout(location = 0) out int fid;
void main() { fid = gl_PrimitiveID + 1; }
)GLSL";

GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type); glShaderSource(s, 1, &src, nullptr); glCompileShader(s);
    GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[4096]; glGetShaderInfoLog(s, 4096, nullptr, log); std::fprintf(stderr, "shader: %s\n", log); return 0; }
    return s;
}

struct Renderer {
    GLFWwindow* win = nullptr; GLuint prog = 0, fbo = 0, rbC = 0, rbD = 0, vao = 0, vbo = 0, ebo = 0; int W = 0, H = 0, nF = 0;
    GLint uR = -1, uT = -1, uK = -1, uS = -1, uNF = -1;
    std::string err;
    bool init(const Model6& M, int W_, int H_) {
        W = W_; H = H_; nF = M.nF;
        if (!glfwInit()) { err = "glfwInit failed"; return false; }
        glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 5);
        glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        win = glfwCreateWindow(16, 16, "init-render", nullptr, nullptr); if (!win) { err = "glfwCreateWindow (GL 4.5) failed"; return false; }
        glfwMakeContextCurrent(win); glewExperimental = GL_TRUE; if (glewInit() != GLEW_OK) { err = "glewInit failed"; return false; }
        const GLuint vs = compile(GL_VERTEX_SHADER, kVS), fs = compile(GL_FRAGMENT_SHADER, kFS); if (!vs || !fs) { err = "shader compile failed"; return false; }
        prog = glCreateProgram(); glAttachShader(prog, vs); glAttachShader(prog, fs); glLinkProgram(prog);
        GLint ok = 0; glGetProgramiv(prog, GL_LINK_STATUS, &ok); if (!ok) { err = "program link failed"; return false; }
        uR = glGetUniformLocation(prog, "R"); uT = glGetUniformLocation(prog, "T"); uK = glGetUniformLocation(prog, "K"); uS = glGetUniformLocation(prog, "S"); uNF = glGetUniformLocation(prog, "NF");
        glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenRenderbuffers(1, &rbC); glBindRenderbuffer(GL_RENDERBUFFER, rbC); glRenderbufferStorage(GL_RENDERBUFFER, GL_R32I, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, rbC);
        glGenRenderbuffers(1, &rbD); glBindRenderbuffer(GL_RENDERBUFFER, rbD); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT32F, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, rbD);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) { err = "framebuffer incomplete"; return false; }
        const GLenum db = GL_COLOR_ATTACHMENT0; glDrawBuffers(1, &db); glReadBuffer(GL_COLOR_ATTACHMENT0);
        std::vector<float> P(M.Vc.size()); for (size_t i = 0; i < P.size(); ++i) P[i] = (float)M.Vc[i];
        std::vector<GLuint> I(M.F.size()); for (size_t i = 0; i < I.size(); ++i) I[i] = (GLuint)M.F[i];
        glGenVertexArrays(1, &vao); glBindVertexArray(vao);
        glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo); glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(P.size() * sizeof(float)), P.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0); glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glGenBuffers(1, &ebo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo); glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)(I.size() * sizeof(GLuint)), I.data(), GL_STATIC_DRAW);
        glViewport(0, 0, W, H); glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDisable(GL_CULL_FACE); glDisable(GL_BLEND); glDisable(GL_MULTISAMPLE); glDisable(GL_DITHER);
        return glGetError() == GL_NO_ERROR || (err = "GL error after init", false);
    }

    void draw(const double* R, const double* t, const double* K4, std::vector<int32_t>& ids) {
        glUseProgram(prog);
        float Rf[9]; for (int i = 0; i < 9; ++i) Rf[i] = (float)R[i];
        glUniformMatrix3fv(uR, 1, GL_TRUE, Rf); glUniform3f(uT, (float)t[0], (float)t[1], (float)t[2]);
        glUniform4f(uK, (float)K4[0], (float)K4[1], (float)K4[2], (float)K4[3]); glUniform2f(uS, (float)W, (float)H); glUniform2f(uNF, 1.0f, 20000.0f);
        const GLint zero[4] = {0, 0, 0, 0}; glClearBufferiv(GL_COLOR, 0, zero); const GLfloat one = 1.0f; glClearBufferfv(GL_DEPTH, 0, &one);
        glBindVertexArray(vao); glDrawElements(GL_TRIANGLES, (GLsizei)(3 * nF), GL_UNSIGNED_INT, nullptr);
        ids.resize((size_t)W * H); glPixelStorei(GL_PACK_ALIGNMENT, 4);
        glReadPixels(0, 0, W, H, GL_RED_INTEGER, GL_INT, ids.data());
    }
    ~Renderer() { if (win) { glfwDestroyWindow(win); } glfwTerminate(); }
};

void to_bytes(const Model6& M, const std::vector<int32_t>& ids, std::vector<uint8_t>& map) {
    map.resize(ids.size());
    for (size_t p = 0; p < ids.size(); ++p) { const int f = ids[p] - 1; map[p] = (f < 0 || f >= M.nF) ? (uint8_t)7 : (uint8_t)(M.fz[(size_t)f] | (M.fp[(size_t)f] << 3)); }
}

int render_main(int argc, char** argv) {
    std::map<std::string, std::string> kv;
    for (int i = 2; i < argc; ++i) { std::string k = argv[i]; if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", k.c_str()); return 2; } kv[k] = argv[++i]; }
    try {
        const Model6 M = read_model(kv["--model"]); const std::string out = kv["--out"];
        struct Item { double R[9], t[3], Z, u, v; int id, dx, dy, inp, fi, pi; };
        std::vector<Item> items; int scale = 1;
        scale = DIV;
        for (int id = 0; id < NTPL; ++id) { Item it{}; grid_pose(M, id, it.R, it.t, it.Z, it.u, it.v); const GridItem g = grid_item(id); it.id = id; it.dx = g.dx; it.dy = g.dy; it.inp = g.inp; it.fi = g.fi; it.pi = g.pi; items.push_back(it); }
        const int W = M.W / scale, H = M.H / scale; const double d = (scale - 1) / 2.0;
        const double K4[4] = {M.fx / scale, M.fy / scale, (M.cx - d) / scale, (M.cy - d) / scale};
        Renderer G; if (!G.init(M, W, H)) { std::fprintf(stderr, "init render: %s\n", G.err.c_str()); return 1; }
        std::FILE* f = std::fopen(out.c_str(), "wbx"); if (!f) { std::fprintf(stderr, "cannot create (exists?): %s\n", out.c_str()); return 1; }
        TplFileHead fh{}; std::memcpy(fh.magic, TPL_MAGIC, 8); fh.n = (int32_t)items.size(); fh.W = W; fh.H = H; fh.scale = scale; fh.fx = M.fx; fh.fy = M.fy; fh.cx = M.cx; fh.cy = M.cy;
        std::snprintf(fh.pt, sizeof fh.pt, "%s", M.pt.c_str()); wr(f, &fh, 1);
        std::vector<int32_t> ids; std::vector<uint8_t> map((size_t)W * H, 7); int made = 0, near = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (const Item& it : items) {
            TplHead h{}; h.id = it.id; h.dx = it.dx; h.dy = it.dy; h.inp = it.inp; h.fi = it.fi; h.pi = it.pi; h.Z = it.Z; h.u = it.u; h.v = it.v;
            std::memcpy(h.R, it.R, sizeof h.R); std::memcpy(h.t, it.t, sizeof h.t); h.zmin = zmin_of(M, it.R, it.t);
            if (h.zmin < ZNEAR) { h.status = 1; std::fill(map.begin(), map.end(), (uint8_t)7); ++near; }
            else { G.draw(it.R, it.t, K4, ids); to_bytes(M, ids, map); ++made; }
            wr(f, &h, 1); wr(f, map.data(), map.size());
        }
        std::fclose(f);
        const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("init render %s: %zu items (%dx%d, scale %d): made %d, not made (vertex z < %.0f mm) %d, %.1f s; GL %s / %s\n", M.pt.c_str(), items.size(), W, H, scale, made, ZNEAR, near, sec,
                    (const char*)glGetString(GL_RENDERER), (const char*)glGetString(GL_VERSION));
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "init render ERROR: %s\n", e.what()); return 1; }
}
}


int p2_init_main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "p2reg init model|render|view|score|select ...\n"); return 2; }
    const std::string sub = argv[1];
    if (sub == "render") return render_main(argc, argv);
    std::string name = "init-" + sub; std::vector<char*> a; a.push_back(argv[0]); a.push_back(&name[0]);
    for (int i = 2; i < argc; ++i) a.push_back(argv[i]);
    a.push_back(nullptr);
    return p2init_main(argc, a.data());
}

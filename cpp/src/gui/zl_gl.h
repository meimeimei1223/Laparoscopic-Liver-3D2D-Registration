#pragma once
// OpenGL 3.3 helpers of the zlreg GUI: an off-screen view (FBO) that draws in the camera model of the dataset (OpenCV pinhole K,
// x right, y down, z forward, mm), with the RGB frame as background, the depth point cloud, the liver model and thick lines.
// Image row 0 is drawn at the top when the FBO texture is shown with ImGui::Image (default uv), as in the template renderer.
#include <GL/glew.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace zlgl {

struct Mat3 { double m[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1}; };
inline Mat3 mul(const Mat3& A, const Mat3& B) { Mat3 C; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { double s = 0; for (int k = 0; k < 3; ++k) s += A.m[3 * i + k] * B.m[3 * k + j]; C.m[3 * i + j] = s; } return C; }
inline std::array<double, 3> mulv(const Mat3& A, const double* v) { return {A.m[0] * v[0] + A.m[1] * v[1] + A.m[2] * v[2], A.m[3] * v[0] + A.m[4] * v[1] + A.m[5] * v[2], A.m[6] * v[0] + A.m[7] * v[1] + A.m[8] * v[2]}; }
inline Mat3 rotX(double a) { Mat3 R; const double c = std::cos(a), s = std::sin(a); R.m[4] = c; R.m[5] = -s; R.m[7] = s; R.m[8] = c; return R; }
inline Mat3 rotY(double a) { Mat3 R; const double c = std::cos(a), s = std::sin(a); R.m[0] = c; R.m[2] = s; R.m[6] = -s; R.m[8] = c; return R; }

// A similarity pose p_cam = s R p + t (OpenCV camera mm). The initial poses are rigid (s = 1).
struct Pose { Mat3 R; double t[3] = {0, 0, 0}; double s = 1.0; };

// The view: camera intrinsics and the viewer's extrinsic. With ar = true the viewer is the dataset camera itself; otherwise the
// viewer orbits the target: q = Rv (p - target) + target + shift (Rv from yaw and pitch, shift = pan and dolly).
struct View {
    double fx = 1, fy = 1, cx = 0, cy = 0; int W = 1, H = 1;
    bool ar = true; double yaw = 0, pitch = 0, target[3] = {0, 0, 0}, shift[3] = {0, 0, 0};
    double nearMm = 1.0, farMm = 20000.0;
    Mat3 Rv() const { return ar ? Mat3() : mul(rotX(pitch), rotY(yaw)); }
    // camera point -> viewer point
    std::array<double, 3> toViewer(const double* p) const {
        if (ar) return {p[0], p[1], p[2]};
        const double d[3] = {p[0] - target[0], p[1] - target[1], p[2] - target[2]}; auto q = mulv(Rv(), d);
        return {q[0] + target[0] + shift[0], q[1] + target[1] + shift[1], q[2] + target[2] + shift[2]};
    }
    // viewer point -> NDC (x, y, z); false behind the near plane
    bool ndc(const std::array<double, 3>& q, float* o) const {
        if (q[2] <= nearMm) return false;
        const double u = fx * q[0] / q[2] + cx, v = fy * q[1] / q[2] + cy;
        o[0] = (float)(2.0 * (u + 0.5) / W - 1.0); o[1] = (float)(2.0 * (v + 0.5) / H - 1.0);
        o[2] = (float)(((farMm + nearMm) / (farMm - nearMm) * q[2] - 2.0 * farMm * nearMm / (farMm - nearMm)) / q[2]);
        return true;
    }
};

inline GLuint compileShader(GLenum type, const char* src) {
    GLuint s = glCreateShader(type); glShaderSource(s, 1, &src, nullptr); glCompileShader(s);
    GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[4096]; glGetShaderInfoLog(s, 4096, nullptr, log); std::fprintf(stderr, "[gui] shader: %s\n", log); }
    return s;
}
inline GLuint linkProgram(const char* vs, const char* fs) {
    GLuint p = glCreateProgram(), a = compileShader(GL_VERTEX_SHADER, vs), b = compileShader(GL_FRAGMENT_SHADER, fs);
    glAttachShader(p, a); glAttachShader(p, b); glLinkProgram(p); glDeleteShader(a); glDeleteShader(b);
    GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[4096]; glGetProgramInfoLog(p, 4096, nullptr, log); std::fprintf(stderr, "[gui] link: %s\n", log); }
    return p;
}

// Projection of a viewer point with K (the same formula as the template renderer): uniforms K = (fx, fy, cx, cy), S = (W, H), NF.
static const char* kProj = R"GLSL(
uniform vec4 K; uniform vec2 S; uniform vec2 NF;
vec4 projectK(vec3 X) {
    float n = NF.x, f = NF.y;
    return vec4(2.0 * (K.x * X.x + (K.z + 0.5) * X.z) / S.x - X.z, 2.0 * (K.y * X.y + (K.w + 0.5) * X.z) / S.y - X.z,
                (f + n) / (f - n) * X.z - 2.0 * f * n / (f - n), X.z);
}
)GLSL";

struct Tex {
    GLuint id = 0; int w = 0, h = 0;
    void upload(int W, int H, const unsigned char* rgba) {
        if (!id) glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id); glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, rgba); w = W; h = H;
    }
    void nearest() { if (!id) return; glBindTexture(GL_TEXTURE_2D, id); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST); }
    void free() { if (id) glDeleteTextures(1, &id); id = 0; w = h = 0; }
};

struct Fbo {
    GLuint fbo = 0, col = 0, dep = 0; int w = 0, h = 0;
    void ensure(int W, int H) {
        if (W == w && H == h && fbo) return;
        if (!fbo) { glGenFramebuffers(1, &fbo); glGenTextures(1, &col); glGenRenderbuffers(1, &dep); }
        w = W; h = H;
        glBindTexture(GL_TEXTURE_2D, col); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, W, H, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glBindRenderbuffer(GL_RENDERBUFFER, dep); glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, W, H);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, col, 0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, dep);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
    }
};

// Vertex: position (3), colour (4). Meshes add a face normal (3) for shading.
struct Renderer {
    GLuint pPts = 0, pMesh = 0, pFlat = 0, pTex = 0, pTex3 = 0, vao = 0, vbo = 0;
    void init() {
        const std::string head = "#version 330 core\n";
        const std::string vsPts = head + kProj + R"GLSL(
layout(location = 0) in vec3 P; layout(location = 1) in vec4 C;
uniform mat3 RV; uniform vec3 TV; uniform float PS; out vec4 col;
void main() { gl_Position = projectK(RV * P + TV); gl_PointSize = PS; col = C; }
)GLSL";
        const std::string fsCol = head + R"GLSL(
in vec4 col; out vec4 o; void main() { o = col; }
)GLSL";
        const std::string vsMesh = head + kProj + R"GLSL(
layout(location = 0) in vec3 P; layout(location = 1) in vec4 C; layout(location = 2) in vec3 N;
uniform mat3 RM; uniform vec3 TM; uniform float SM; uniform mat3 RV; uniform vec3 TV; uniform float PS; uniform float AM; out vec4 col;
void main() {
    vec3 X = RV * (SM * (RM * P) + TM) + TV; vec3 n = normalize(RV * (RM * N));
    float sh = 0.35 + 0.65 * abs(dot(n, normalize(X)));
    gl_Position = projectK(X); gl_PointSize = PS; col = vec4(C.rgb * sh, C.a * AM);
}
)GLSL";
        const std::string vsFlat = head + R"GLSL(
layout(location = 0) in vec3 P; layout(location = 1) in vec4 C; out vec4 col;
void main() { gl_Position = vec4(P, 1.0); col = C; }
)GLSL";
        const std::string vsTex = head + R"GLSL(
layout(location = 0) in vec3 P; layout(location = 1) in vec4 C; out vec2 uv;
void main() { gl_Position = vec4(P.xy, 0.999, 1.0); uv = C.xy; }
)GLSL";
        const std::string fsTex = head + R"GLSL(
in vec2 uv; uniform sampler2D T; uniform float A; out vec4 o; void main() { vec4 c = texture(T, uv); o = vec4(c.rgb, c.a * A); }
)GLSL";
        const std::string vsTex3 = head + kProj + R"GLSL(
layout(location = 0) in vec3 P; layout(location = 1) in vec4 C; uniform mat3 RV; uniform vec3 TV; out vec2 uv;
void main() { gl_Position = projectK(RV * P + TV); uv = C.xy; }
)GLSL";
        pTex3 = linkProgram(vsTex3.c_str(), fsTex.c_str());
        pPts = linkProgram(vsPts.c_str(), fsCol.c_str()); pMesh = linkProgram(vsMesh.c_str(), fsCol.c_str());
        pFlat = linkProgram(vsFlat.c_str(), fsCol.c_str()); pTex = linkProgram(vsTex.c_str(), fsTex.c_str());
        glGenVertexArrays(1, &vao); glGenBuffers(1, &vbo);
    }
    void setView(GLuint p, const View& v) {
        glUniform4f(glGetUniformLocation(p, "K"), (float)v.fx, (float)v.fy, (float)v.cx, (float)v.cy);
        glUniform2f(glGetUniformLocation(p, "S"), (float)v.W, (float)v.H);
        glUniform2f(glGetUniformLocation(p, "NF"), (float)v.nearMm, (float)v.farMm);
        const Mat3 R = v.Rv(); float r[9]; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r[3 * j + i] = (float)R.m[3 * i + j];   // column major
        glUniformMatrix3fv(glGetUniformLocation(p, "RV"), 1, GL_FALSE, r);
        double tv[3] = {0, 0, 0};
        if (!v.ar) { auto q = mulv(R, v.target); for (int k = 0; k < 3; ++k) tv[k] = -q[k] + v.target[k] + v.shift[k]; }
        glUniform3f(glGetUniformLocation(p, "TV"), (float)tv[0], (float)tv[1], (float)tv[2]);
    }
    void draw(GLenum mode, const std::vector<float>& data, int stride, int nAttr) {
        if (data.empty()) return;
        glBindVertexArray(vao); glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(data.size() * sizeof(float)), data.data(), GL_STREAM_DRAW);
        const int sz[3] = {3, 4, 3}; size_t off = 0;
        for (int a = 0; a < 3; ++a) {
            if (a < nAttr) { glEnableVertexAttribArray(a); glVertexAttribPointer(a, sz[a], GL_FLOAT, GL_FALSE, stride * (int)sizeof(float), (void*)(off * sizeof(float))); off += sz[a]; }
            else glDisableVertexAttribArray(a);
        }
        glDrawArrays(mode, 0, (GLsizei)(data.size() / stride));
        glBindVertexArray(0);
    }
    // points: x y z r g b a (camera mm)
    void points(const View& v, const std::vector<float>& xyzrgba, float size) {
        glUseProgram(pPts); setView(pPts, v); glUniform1f(glGetUniformLocation(pPts, "PS"), size);
        glEnable(GL_PROGRAM_POINT_SIZE); draw(GL_POINTS, xyzrgba, 7, 2);
    }
    // triangles (or points): x y z r g b a nx ny nz (model mm), drawn at the pose, shaded by the normal, alpha x am
    void mesh(const View& v, const Pose& P, const std::vector<float>& tri, float am = 1.f, GLenum mode = GL_TRIANGLES, float ps = 1.f) {
        glUseProgram(pMesh); setView(pMesh, v);
        glUniform1f(glGetUniformLocation(pMesh, "AM"), am); glUniform1f(glGetUniformLocation(pMesh, "PS"), ps); glEnable(GL_PROGRAM_POINT_SIZE);
        float r[9]; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) r[3 * j + i] = (float)P.R.m[3 * i + j];
        glUniformMatrix3fv(glGetUniformLocation(pMesh, "RM"), 1, GL_FALSE, r);
        glUniform3f(glGetUniformLocation(pMesh, "TM"), (float)P.t[0], (float)P.t[1], (float)P.t[2]);
        glUniform1f(glGetUniformLocation(pMesh, "SM"), (float)P.s);
        draw(mode, tri, 10, 3);
    }
    // triangles already in NDC: x y z r g b a
    void flat(const std::vector<float>& tri) { glUseProgram(pFlat); draw(GL_TRIANGLES, tri, 7, 2); }
    // the image as a quad in camera mm (corners c[4] = top-left, top-right, bottom-right, bottom-left of the image)
    void imageQuad(const View& v, const Tex& t, const double c[4][3], float a) {
        if (!t.id) return;
        glUseProgram(pTex3); setView(pTex3, v); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t.id);
        glUniform1i(glGetUniformLocation(pTex3, "T"), 0); glUniform1f(glGetUniformLocation(pTex3, "A"), a);
        const float uv[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}}; std::vector<float> q;
        for (int i : {0, 1, 2, 0, 2, 3}) { q.insert(q.end(), {(float)c[i][0], (float)c[i][1], (float)c[i][2], uv[i][0], uv[i][1], 0, 0}); }
        draw(GL_TRIANGLES, q, 7, 2);
    }
    // the image as background, full viewport (alpha a)
    void image(const Tex& t, float a) {
        if (!t.id) return;
        glUseProgram(pTex); glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, t.id);
        glUniform1i(glGetUniformLocation(pTex, "T"), 0); glUniform1f(glGetUniformLocation(pTex, "A"), a);
        const std::vector<float> q = {-1, -1, 0, 0, 0, 0, 0, 1, -1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0,
                                      -1, -1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0, -1, 1, 0, 0, 1, 0, 0};
        draw(GL_TRIANGLES, q, 7, 2);
    }
};

// A polyline of viewer-space points drawn with a pixel width, as screen-space quads that keep their depth.
inline void addThickLine(std::vector<float>& out, const View& v, const std::vector<std::array<double, 3>>& pts, float widthPx, const float* rgba) {
    std::vector<std::array<float, 3>> n(pts.size()); std::vector<char> ok(pts.size());
    for (size_t i = 0; i < pts.size(); ++i) ok[i] = v.ndc(pts[i], n[i].data());
    const float hx = widthPx / v.W, hy = widthPx / v.H;
    for (size_t i = 0; i + 1 < pts.size(); ++i) {
        if (!ok[i] || !ok[i + 1]) continue;
        const float dx = (n[i + 1][0] - n[i][0]) * v.W, dy = (n[i + 1][1] - n[i][1]) * v.H, L = std::sqrt(dx * dx + dy * dy);
        if (L < 1e-6f) continue;
        const float px = -dy / L * hx, py = dx / L * hy;
        const float a[3] = {n[i][0] + px, n[i][1] + py, n[i][2]}, b[3] = {n[i][0] - px, n[i][1] - py, n[i][2]};
        const float c[3] = {n[i + 1][0] + px, n[i + 1][1] + py, n[i + 1][2]}, d[3] = {n[i + 1][0] - px, n[i + 1][1] - py, n[i + 1][2]};
        for (const float* q : {a, b, c, b, d, c}) { out.insert(out.end(), q, q + 3); out.insert(out.end(), rgba, rgba + 4); }
    }
}

}

// zlreg gui: the interactive window. Right sidebar (frame, workflow, registration, view, info), main view on the left, floating
// Pose Library (key Q). Part 1: the initial pose step by step (input with the depth point cloud, template matching, placement,
// rotation with the view ray). The paper's computation is not changed: the window reads the files of the paper's steps, and the
// buttons run the same zlreg commands as the command line, into a session folder of the window.
// Scripted input (--script <file>) feeds key presses and clicks into the same event path as the mouse and keyboard and saves
// screenshots; see docs/GUI.md.
#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <windows.h>
#include <shobjidl.h>

#include "imgui.h"
#include "imgui_internal.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "AppImGuiBoot.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include "../pyjson.h"
#include "../WorkRoot.h"
#include "zl_gl.h"
#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <chrono>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

extern "C" __declspec(dllimport) int p2init_template_view(const char* modelPath, const char* tplPath, int id, const char* frameDir, int8_t* reg128,
                                                          uint8_t* bits128, double* box3, int* status, uint8_t* map, int mapCap, int* W, int* H,
                                                          double* head15, char* err, int errCap);

namespace fs = std::filesystem;

namespace zlgui {
using pj::V;
using zlgl::Pose;

// ------------------------------------------------------------------------------------------------ small helpers
static std::string readFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::ostringstream ss; ss << f.rdbuf(); return ss.str(); }
static bool exists(const std::string& p) { std::error_code ec; return fs::exists(p, ec); }
static std::string selfExe() { char b[MAX_PATH * 4]; const DWORD n = GetModuleFileNameA(nullptr, b, (DWORD)sizeof b); return std::string(b, n); }
static std::string stamp(const char* f) { std::time_t t = std::time(nullptr); char b[64]; std::strftime(b, sizeof b, f, std::localtime(&t)); return b; }
template <class... A> static std::string fmt(const char* f, A... a) { char b[1024]; std::snprintf(b, sizeof b, f, a...); return b; }
static const double kNaN = std::nan("");

static std::mutex g_runLk; static std::string g_runCmd, g_runConsole; static std::chrono::steady_clock::time_point g_runT0;   // the command running now
static int runCli(const std::vector<std::string>& args, const std::string& console) {
    std::string cl; for (auto& x : args) { if (!cl.empty()) cl += ' '; cl += (x.find(' ') != std::string::npos ? "\"" + x + "\"" : x); }
    struct Clear { ~Clear() { std::lock_guard<std::mutex> g(g_runLk); g_runCmd.clear(); } } clear;
    { std::lock_guard<std::mutex> g(g_runLk); g_runCmd = cl; g_runConsole = console; g_runT0 = std::chrono::steady_clock::now(); }
    fs::create_directories(fs::path(console).parent_path());
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE h = CreateFileA(console.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE; si.hStdOutput = h; si.hStdError = h;
    PROCESS_INFORMATION pi{}; std::vector<char> b(cl.begin(), cl.end()); b.push_back(0); const std::string wr = p2WorkRoot();
    if (!CreateProcessA(nullptr, b.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, wr.c_str(), &si, &pi)) { if (h != INVALID_HANDLE_VALUE) CloseHandle(h); return -1; }
    WaitForSingleObject(pi.hProcess, INFINITE); DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
    return (int)code;
}

// colours (RGB 0-1): the zones come from labels.json "colors"; the 2D line layers and the model lines are fixed
struct Col { float r, g, b; };
static Col hexCol(const std::string& h) { unsigned v = h.size() >= 7 ? (unsigned)std::strtoul(h.c_str() + 1, nullptr, 16) : 0x808080u; return {((v >> 16) & 255) / 255.f, ((v >> 8) & 255) / 255.f, (v & 255) / 255.f}; }
static const char* LKEYS[5] = {"sil_R", "sil_L", "lig", "rim_R", "rim_L"};
static const char* LNAMES[5] = {"right silhouette", "left silhouette", "falciform ligament", "right ridge", "left ridge"};
static const Col LCOL[5] = {{1.0f, 0.31f, 0.31f}, {0.24f, 0.55f, 1.0f}, {1.0f, 0.86f, 0.24f}, {0.78f, 0.16f, 0.16f}, {0.08f, 0.35f, 0.78f}};
static const Col PCOL[3] = {{1.0f, 0.24f, 0.24f}, {0.16f, 0.47f, 1.0f}, {1.0f, 0.86f, 0.24f}};   // model paths: rim R, rim L, falciform
static const char* ZNAMES[6] = {"right ventral", "left ventral", "right dorsal", "central dorsal", "left dorsal", "caudate lobe"};   // labels 0-5
static ImU32 imcol(const Col& c, float a = 1.f) { return ImGui::ColorConvertFloat4ToU32(ImVec4(c.r, c.g, c.b, a)); }

// ------------------------------------------------------------------------------------------------ data of a frame
struct Frame {
    bool ok = false; std::string err, key, pt, f6, dir;
    double fx = 0, fy = 0, cx = 0, cy = 0; int W = 0, H = 0;
    std::vector<unsigned char> rgb, label, mask;
    std::vector<std::vector<std::array<double, 2>>> lines[5]; bool absent[5] = {true, true, true, true, true};
    std::vector<float> depth; int dW = 0, dH = 0; float dmin = 0, dmax = 0; long nCloud = 0; std::string depthFile;
    std::vector<float> cloud; double cen[3] = {0, 0, 0};
    long zonePx[7] = {0, 0, 0, 0, 0, 0, 0};
    zlgl::Tex texRgb, texZones, texDepth;
};
struct Model {
    bool ok = false; std::string err;
    std::vector<double> V; std::vector<int> F; std::vector<int> region; std::vector<Col> col; std::vector<std::vector<int>> paths[3];
    std::vector<float> tri; double c0[3] = {0, 0, 0};
};
struct Cand { int rank = 0, id = 0, dx = 0, dy = 0, inp = 0, pi = 0; double fill = 0, mean = 0; float regU = 0, bandF = 0, total = 0; int status = -1;
              std::vector<int8_t> reg; std::vector<uint8_t> bits; double box[3] = {0, 0, 0}; double head[15]; zlgl::Tex tex; };
struct Init {
    bool ok = false; std::string err, group, selectFile, posesFile, modelFile, tplFile, scoreDir;
    std::vector<std::string> groupFrames; V select; std::vector<Cand> top; int sel = 0;
    zlgl::Tex texQuery, texMap; int mapW = 0, mapH = 0; std::vector<int8_t> qreg; std::vector<uint8_t> qbits;
    double Z = 0, Zp = 0, Zf = 0, push = 0, up = 0, vp = 0, tplBox[3] = {0, 0, 0}, qBox[3] = {0, 0, 0}, angle = 0, tPrime[3] = {0, 0, 0};
    double tTpl[3] = {0, 0, 0}, tplU = 0, tplV = 0;
    Pose before, after; bool havePose = false;
};
struct Thumb { std::string frame; zlgl::Tex tex; bool reg = false; };   // a frame of the loaded group: a small picture, registered or not
struct Entry { std::string name, kind, time; double E = kNaN, scale = 1.0; Pose pose; std::string note; };
// one search of the registration (zlreg reg --search-log): search 0 = the initial pose with the depth at a0 (= a_g of the group)
// E = the value of the keep decision: with the line term (arm V) the cloud term + the line term; the cloud term alone is eAcc*
struct Search { int k = 0; bool hasPose = false, accepted = false, improved = false; double eBefore = kNaN, eAfter = kNaN, eKept = kNaN, a = kNaN, sigma = kNaN, seconds = 0;
                double accBefore = kNaN, accAfter = kNaN, accKept = kNaN, lineBefore = kNaN, lineKept = kNaN; Pose pose; };

// ------------------------------------------------------------------------------------------------ scripted input
struct Script {
    std::vector<std::string> lines; size_t pc = 0; int wait = 0; std::string shotDir; bool active = false; bool mouseSet = false; ImVec2 mouse;
    std::deque<std::function<void()>> queue;   // one event per frame (mouse moves, presses, releases)
};

struct App {
    GLFWwindow* win = nullptr;
    std::string exe, pathsFile, session, tplDir; V paths;
    std::vector<std::string> frames, inputs, depths, groups;
    std::string group, groupSel, thumbSet; std::vector<Thumb> thumbs;   // the loaded group of frames (one template and one a_g per group)
    std::string frame = "echoPt1/000000", input = "hand", depth = "raw", arm = "V"; int seed = 20260420;
    int step = 1, stepSeen = 0; bool wantLoad = true;
    int phase = 0;       // the open section: 0 input, 1 initial pose, 2 registration, 3 manual
    int initStage = 0;   // the initial pose, done by the buttons: 1 template matching, 2 placed, 3 rotated with the view ray (= the initial pose)
    // own initial pose: "Generate templates" gives the session its own init folder (<session>/init) and settings (<session>/config/paths.json);
    // the template matching, the placement, the poses, a_g and the registration then use only them. workPaths = the settings of the work root.
    bool ownInit = false; V workPaths; std::string tplMsg, refDir; std::vector<std::string> results;
    bool askSaved = false; std::string savedFile, savedSummary;   // the popup after "Save the results"
    std::deque<std::string> logLines; bool showLog = true; double jobT0 = 0; std::vector<std::string> conTail; double conT = 0; std::string conFile;   // the log panel
    std::string tplFolder; int tplMode = 0; bool askTpl = false;   // the templates: their folder (a cache); 0 = make them, 1 = use the ones there
    std::vector<std::string> drops;                                  // files and folders dropped onto the window
    // INPUT from your own files (zlreg source): the camera, the model and its 3D annotation, and per frame the image, the 2D annotation and the depth
    std::string rectsFile; long frameNo = 0;   // --rects: the place of every button and view, for driving the window with the real mouse from outside
    int srcMode = 0; std::string srcCamera, srcModel, srcLabels, srcPt = "myPt1", srcMsg; std::vector<std::string> srcImages, srcAnns, srcDepths;
    Frame fd; Model md; Init in;
    zlgl::Renderer R; zlgl::View view; zlgl::Fbo fbMain, fbBefore, fbAfter;
    bool showZones = true, showLines = true, showCloud = true, showModel = true, depthMap = false, showModelLines = true; float pointSize = 2.f, modelAlpha = 0.55f;
    bool showCamera = true, showCorr = true; std::string domLayers;
    // step 6, manual (not the paper's settings): a pose moved with the mouse or computed from point pairs (Umeyama), and runs from it
    Pose manPose; double manScale = kNaN; bool manValid = false, mouseMovesModel = true, runManual = false; int manMode = 0;
    std::vector<std::array<double, 3>> pickImg, pickModel; zlgl::View mview; zlgl::Fbo fbModel, fbPick; std::string manMsg, manInitFile, manScaleArg; double pickRms = kNaN;   // 3D view: camera frustum and image, the lifted lines and their correspondences
    std::vector<Entry> lib; int libSel = -1; bool showLib = false; double viewScale = 1.0;
    // registration, step 5: runMode 3 = all 20 searches at once, 5 = one search per Ctrl+G; the searches arrive as files while the run goes on
    std::vector<Search> searches; int runMode = 0, pressed = 0, shown = -1; bool follow = true, playing = false; double playT = 0;
    std::string runDir, searchDir, gateDir; int sessionsN = 20; double agGroup = kNaN, a0Frame = kNaN; std::string agFile; bool queuedPress = false;
    std::atomic<int> running{0}; std::thread worker; std::mutex lk; std::string msg, initCheck, regMsg; V regSum; bool haveReg = false;
    std::map<std::string, ImRect> rects; Script sc; bool quit = false; std::string pendingShot;
    struct Pending { zlgl::Fbo* fb; zlgl::View v; bool model; Pose pose; bool cloud, zones, lines2d, mlines; double cloudScale = 1.0; };
    std::vector<Pending> pending;
};
static App* g_app = nullptr;

static void track(App& a, const std::string& label) { a.rects[label] = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax()); }
static bool Btn(App& a, const std::string& label, const ImVec2& size = ImVec2(0, 0)) { const bool r = ImGui::Button(label.c_str(), size); track(a, label); return r; }

// ------------------------------------------------------------------------------------------------ the look: dark panels, one colour per part of the work
// input (teal), initial pose (blue), registration (orange), manual (purple); a button is a dark fill of its colour
static const ImVec4 C_INPUT(0.055f, 0.83f, 0.66f, 1), C_INIT(0.23f, 0.51f, 0.96f, 1), C_REG(0.94f, 0.56f, 0.19f, 1), C_MAN(0.66f, 0.33f, 0.97f, 1);
static const ImVec4 C_GREEN(0.13f, 0.77f, 0.37f, 1), C_RED(0.94f, 0.27f, 0.27f, 1), C_YELLOW(0.92f, 0.70f, 0.03f, 1), C_DIM(0.35f, 0.38f, 0.44f, 1),
    C_MUTED(0.22f, 0.24f, 0.29f, 1), C_VIS(0.85f, 0.55f, 0.15f, 1), C_TEXT(0.82f, 0.84f, 0.88f, 1), C_GREY(0.75f, 0.75f, 0.78f, 1);
static const ImVec4 BG_SIDE(0.067f, 0.075f, 0.094f, 1), BG_DARK(0.05f, 0.055f, 0.07f, 1), BG_PANEL(0.03f, 0.04f, 0.08f, 0.92f), BG_PILL(0.f, 0.05f, 0.15f, 0.85f);
static ImVec4 mulc(const ImVec4& c, float k) { return ImVec4(c.x * k, c.y * k, c.z * k, 1); }
static ImU32 u32(const ImVec4& c, float al = 1.f) { return ImGui::ColorConvertFloat4ToU32(ImVec4(c.x, c.y, c.z, c.w * al)); }
static void pushBtn(const ImVec4& b, const ImVec4& h, const ImVec4& ac, const ImVec4& t) {
    ImGui::PushStyleColor(ImGuiCol_Button, b); ImGui::PushStyleColor(ImGuiCol_ButtonHovered, h); ImGui::PushStyleColor(ImGuiCol_ButtonActive, ac); ImGui::PushStyleColor(ImGuiCol_Text, t);
}
// icons: small line drawings on a black square at the left of a button
enum Ico { IC_NONE, IC_IMAGES, IC_LAYERS, IC_GRID, IC_PLACE, IC_ROTATE, IC_SCALE, IC_AXES, IC_STEP, IC_PLOT, IC_MOVE, IC_PAIRS, IC_CUBE, IC_LOG };
static void dashed(ImDrawList* dl, const ImVec2& a0, const ImVec2& a1, ImU32 c, float th, float dash) {
    const float L = std::sqrt((a1.x - a0.x) * (a1.x - a0.x) + (a1.y - a0.y) * (a1.y - a0.y)); const int n = std::max(1, (int)(L / dash));
    for (int i = 0; i < n; i += 2) { const float s0 = (float)i / n, s1 = std::min(1.f, (float)(i + 1) / n);
        dl->AddLine(ImVec2(a0.x + (a1.x - a0.x) * s0, a0.y + (a1.y - a0.y) * s0), ImVec2(a0.x + (a1.x - a0.x) * s1, a0.y + (a1.y - a0.y) * s1), c, th); }
}
static void drawIcon(ImDrawList* dl, const ImVec2& p, float s, Ico ic, const ImVec4& col, bool off) {
    const float al = off ? 0.3f : 1.f; const ImU32 c = u32(col, al), y = u32(C_YELLOW, al), w = IM_COL32(235, 235, 240, (int)(235 * al)), k = IM_COL32(0, 0, 0, 255);
    dl->AddRectFilled(p, ImVec2(p.x + s, p.y + s), k, 4.f);
    const float u = s / 32.f, th = std::max(1.5f, 2.f * u);
    auto P = [&](float x, float yy) { return ImVec2(p.x + x * u, p.y + yy * u); };
    auto head = [&](ImVec2 tip, float dx, float dy, ImU32 cc) {   // an arrow head at tip, pointing along (dx, dy)
        const float L = std::sqrt(dx * dx + dy * dy) + 1e-6f; dx /= L; dy /= L; const float a = 4.5f * u;
        dl->AddTriangleFilled(tip, ImVec2(tip.x - a * dx - 0.7f * a * dy, tip.y - a * dy + 0.7f * a * dx), ImVec2(tip.x - a * dx + 0.7f * a * dy, tip.y - a * dy - 0.7f * a * dx), cc); };
    switch (ic) {
    case IC_IMAGES:   // a group of frames: two pictures
        dl->AddRect(P(11, 4), P(29, 18), c, 2.f, 0, th);
        dl->AddRectFilled(P(3, 10), P(21, 27), k); dl->AddRect(P(3, 10), P(21, 27), c, 2.f, 0, th);
        dl->AddTriangleFilled(P(5, 25), P(10, 17), P(15, 25), c); dl->AddTriangleFilled(P(11, 25), P(15, 20), P(19, 25), c); dl->AddCircleFilled(P(16, 14.5f), 1.8f * u, y); break;
    case IC_LAYERS:   // depth: three layers and a z arrow
        for (int i = 0; i < 3; ++i) { const float yy = 8 + i * 7.f; dl->AddQuad(P(3, yy + 4), P(9, yy), P(21, yy), P(15, yy + 4), c, th); }
        dl->AddLine(P(27, 28), P(27, 7), y, th); head(P(27, 4), 0, -1, y); break;
    case IC_GRID:     // template matching: a 3 x 3 grid, one chosen
        for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) { const ImVec2 a0 = P(4 + j * 8.5f, 4 + i * 8.5f), a1 = P(11 + j * 8.5f, 11 + i * 8.5f);
            if (i == 0 && j == 0) dl->AddRectFilled(a0, a1, y, 1.f); else dl->AddRect(a0, a1, c, 1.f, 0, th * 0.75f); }
        break;
    case IC_PLACE:    // placement: the frame's square, the template's square, their centres
        dashed(dl, P(3, 3), P(29, 3), c, th, 3 * u); dashed(dl, P(29, 3), P(29, 29), c, th, 3 * u); dashed(dl, P(29, 29), P(3, 29), c, th, 3 * u); dashed(dl, P(3, 29), P(3, 3), c, th, 3 * u);
        dl->AddRect(P(9, 9), P(23, 23), y, 1.f, 0, th); dl->AddCircleFilled(P(16, 16), 2.2f * u, w); break;
    case IC_ROTATE:   // rotation with the view ray: an arc with an arrow around the ray
        dl->PathArcTo(P(16, 16), 10 * u, 0.9f, 5.6f, 24); dl->PathStroke(c, 0, th);
        head(ImVec2(p.x + (16 + 10 * std::cos(5.6f)) * u, p.y + (16 + 10 * std::sin(5.6f)) * u), -std::sin(5.6f), std::cos(5.6f), c);
        dl->AddLine(P(16, 16), P(30, 2), y, th); dl->AddCircleFilled(P(16, 16), 2.2f * u, w); break;
    case IC_SCALE:    // the depth scale a: a ruler and a double arrow
        dl->AddRect(P(3, 18), P(29, 27), c, 1.f, 0, th); for (int i = 1; i < 8; ++i) dl->AddLine(P(3 + i * 3.25f, 18), P(3 + i * 3.25f, i % 2 ? 21 : 23), c, th * 0.7f);
        dl->AddLine(P(7, 10), P(25, 10), y, th); head(P(3, 10), -1, 0, y); head(P(29, 10), 1, 0, y); break;
    case IC_AXES:     // rigid registration: three axes and an ellipse
        dl->AddEllipse(P(15, 20), ImVec2(12 * u, 5 * u), u32(C_RED, 0.55f * al), -0.25f, 24, th * 0.7f);
        dl->AddLine(P(15, 20), P(15, 7), u32(C_GREEN, al), th); head(P(15, 4), 0, -1, u32(C_GREEN, al));
        dl->AddLine(P(15, 20), P(26, 20), u32(ImVec4(0.95f, 0.45f, 0.40f, 1), al), th); head(P(29, 20), 1, 0, u32(ImVec4(0.95f, 0.45f, 0.40f, 1), al));
        dl->AddLine(P(15, 20), P(6, 27), u32(ImVec4(0.30f, 0.60f, 1.f, 1), al), th); break;
    case IC_STEP:     // one search at a time: a triangle and a bar
        dl->AddTriangleFilled(P(6, 6), P(6, 26), P(20, 16), c); dl->AddRectFilled(P(23, 6), P(27, 26), y, 1.f); break;
    case IC_PLOT:     // the searches: E going down, step by step
        dl->AddLine(P(4, 4), P(4, 28), w, th * 0.8f); dl->AddLine(P(4, 28), P(29, 28), w, th * 0.8f);
        { const ImVec2 q[7] = {P(7, 7), P(12, 7), P(12, 15), P(18, 15), P(18, 20), P(27, 20), P(27, 21)}; for (int i = 0; i + 1 < 6; ++i) dl->AddLine(q[i], q[i + 1], c, th); }
        dl->AddCircleFilled(P(12, 15), 2 * u, u32(C_GREEN, al)); dl->AddCircleFilled(P(18, 20), 2 * u, u32(C_GREEN, al)); dl->AddCircle(P(24, 20), 2 * u, u32(C_RED, al), 0, th * 0.7f); break;
    case IC_MOVE:     // move by hand: four arrows
        dl->AddLine(P(16, 6), P(16, 26), c, th); dl->AddLine(P(6, 16), P(26, 16), c, th);
        head(P(16, 3), 0, -1, c); head(P(16, 29), 0, 1, c); head(P(3, 16), -1, 0, c); head(P(29, 16), 1, 0, c); dl->AddCircleFilled(P(16, 16), 2.5f * u, y); break;
    case IC_PAIRS:    // point pairs: two panels, the dots joined by dashed lines
        dl->AddRect(P(2, 4), P(30, 28), c, 3.f, 0, th); dl->AddLine(P(16, 4), P(16, 28), w, th * 0.8f);
        for (int i = 0; i < 3; ++i) { const float yy = 10 + i * 6.f, y2 = 9 + ((i + 1) % 3) * 6.f; dashed(dl, P(7, yy), P(25, y2), y, th * 0.7f, 2 * u);
            dl->AddCircleFilled(P(7, yy), 2.2f * u, c); dl->AddCircleFilled(P(25, y2), 2.2f * u, u32(ImVec4(0.95f, 0.45f, 0.65f, 1), al)); }
        break;
    case IC_CUBE:     // templates: a model seen from many directions (a cube and its views)
        dl->AddQuad(P(6, 11), P(18, 6), P(28, 11), P(16, 16), c, th); dl->AddLine(P(6, 11), P(6, 23), c, th); dl->AddLine(P(28, 11), P(28, 23), c, th);
        dl->AddLine(P(16, 16), P(16, 28), c, th); dl->AddLine(P(6, 23), P(16, 28), c, th); dl->AddLine(P(28, 23), P(16, 28), c, th);
        dashed(dl, P(2, 4), P(9, 8), y, th * 0.7f, 2 * u); dashed(dl, P(30, 4), P(25, 8), y, th * 0.7f, 2 * u); break;
    case IC_LOG:      // the results: a sheet with lines
        dl->AddRect(P(6, 3), P(26, 29), c, 2.f, 0, th); for (int i = 0; i < 4; ++i) dl->AddLine(P(10, 9 + i * 5.f), P(22, 9 + i * 5.f), i == 3 ? y : c, th * 0.8f); break;
    default: break;
    }
}
static void buttonIcon(Ico ic, const ImVec4& c, bool off) {   // on the last button, at its left (the label is moved right by spaces)
    if (ic == IC_NONE) return;
    const ImVec2 p0 = ImGui::GetItemRectMin(); const float bh = ImGui::GetItemRectSize().y, s = std::max(24.f, std::min(bh - 6, bh * 0.85f));
    drawIcon(ImGui::GetWindowDrawList(), ImVec2(p0.x + 5, p0.y + (bh - s) * 0.5f), s, ic, c, off);
}
static std::string keyOf(const std::string& label) { const size_t k = label.find("###"); return k == std::string::npos ? label : label.substr(k + 3); }
static std::string shownOf(const std::string& label) { const size_t k = label.find("###"); return k == std::string::npos ? label : label.substr(0, k); }
static std::string withIcon(const std::string& label, Ico ic) { return ic == IC_NONE ? label : "       " + shownOf(label) + "###" + keyOf(label); }
static void tip(const std::string& s) {   // a help text when the pointer rests on the last item
    if (s.empty() || !ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) return;
    ImGui::BeginTooltip(); ImGui::PushTextWrapPos(ImGui::GetFontSize() * 26); ImGui::TextUnformatted(s.c_str()); ImGui::PopTextWrapPos(); ImGui::EndTooltip();
}
static void pushOff() { const ImVec4 b(0.06f, 0.065f, 0.08f, 1); pushBtn(b, b, b, ImVec4(0.18f, 0.19f, 0.22f, 1)); }
// a main action: filled with its colour, white label, 6 px corners, tall
static bool glowBtn(App& a, const std::string& label, const ImVec4& c, bool off = false, float w = -1, float h = 38, Ico ic = IC_NONE) {
    if (off) pushOff(); else pushBtn(mulc(c, 0.20f), mulc(c, 0.30f), mulc(c, 0.40f), ImVec4(1, 1, 1, 0.95f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 6.f); ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(8, (h - ImGui::GetFontSize()) * 0.5f));
    const bool r = ImGui::Button(withIcon(label, ic).c_str(), ImVec2(w, 0)); track(a, keyOf(label)); buttonIcon(ic, c, off);
    ImGui::PopStyleVar(2); ImGui::PopStyleColor(4); return r && !off;
}
// a tinted button: dark fill of its colour and the label in the colour, 4 px corners; active = a little brighter
static bool colorBtn(App& a, const std::string& label, const ImVec4& c, bool active = false, bool off = false, float w = -1, float h = 0, Ico ic = IC_NONE) {
    if (off) pushOff(); else if (active) pushBtn(mulc(c, 0.18f), mulc(c, 0.25f), mulc(c, 0.32f), c); else pushBtn(mulc(c, 0.10f), mulc(c, 0.18f), mulc(c, 0.25f), c);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.f);
    const bool r = ImGui::Button(withIcon(label, ic).c_str(), ImVec2(w, h)); track(a, keyOf(label)); buttonIcon(ic, c, off);
    ImGui::PopStyleVar(); ImGui::PopStyleColor(4); return r && !off;
}
// a step of the work: 36 px, 5 px corners; the current one is lit
static bool stepBtn(App& a, const std::string& label, const ImVec4& c, bool cur, bool off = false, float w = -1, Ico ic = IC_NONE) {
    if (off) pushOff(); else if (cur) pushBtn(mulc(c, 0.18f), mulc(c, 0.25f), mulc(c, 0.32f), c); else pushBtn(mulc(c, 0.07f), mulc(c, 0.14f), mulc(c, 0.22f), mulc(c, 0.92f));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 5.f);
    const bool r = ImGui::Button(withIcon(label, ic).c_str(), ImVec2(w, 40)); track(a, keyOf(label)); buttonIcon(ic, c, off);
    ImGui::PopStyleVar(); ImGui::PopStyleColor(4); return r && !off;
}
// a show/hide switch: the label in its colour with ON, or grey with OFF
static bool toggleBtn(App& a, const char* label, const ImVec4& c, bool& v, float w, float h = 34) {
    if (v) pushBtn(mulc(c, 0.14f), mulc(c, 0.22f), mulc(c, 0.30f), c);
    else pushBtn(ImVec4(0.05f, 0.055f, 0.07f, 1), ImVec4(0.08f, 0.085f, 0.11f, 1), ImVec4(0.11f, 0.12f, 0.15f, 1), ImVec4(0.40f, 0.42f, 0.48f, 1));
    ImGui::PushStyleVar(ImGuiStyleVar_FrameRounding, 4.f);
    const std::string l = std::string(label) + (v ? "  ON" : "  OFF") + "###" + label;
    const bool r = ImGui::Button(l.c_str(), ImVec2(w, h)); track(a, label);
    ImGui::PopStyleVar(); ImGui::PopStyleColor(4);
    if (r) v = !v;
    return r;
}
// a section of the sidebar: a 4 px bar in its colour on the left (bright = current, half = done), the title in the colour
static bool section(App& a, const char* label, const ImVec4& c, bool done, bool open, bool busy, const char* sub = nullptr, const char* alias = nullptr) {
    ImGui::Spacing();
    const ImVec2 p = ImGui::GetCursorScreenPos(); ImDrawList* dl = ImGui::GetWindowDrawList(); const float bh = ImGui::GetFontSize() + 12, ww = ImGui::GetContentRegionAvail().x;
    const bool clicked = ImGui::InvisibleButton((std::string("##sec_") + label).c_str(), ImVec2(ww, bh));
    track(a, std::string("section:") + label); if (alias) track(a, alias);
    const bool hov = ImGui::IsItemHovered(); if (hov && !open) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
    dl->AddRectFilled(p, ImVec2(p.x + 4, p.y + bh), u32(c, open ? 1.f : done ? 0.5f : 0.25f), 2.f);
    if (open || hov) dl->AddRectFilled(ImVec2(p.x + 4, p.y), ImVec2(p.x + ww, p.y + bh), u32(c, open ? 0.06f : 0.10f));
    const std::string head = busy ? std::string("> ") + label + " ..." : (done && !open) ? std::string(">> ") + label : std::string("  ") + label;
    const ImVec2 tp(p.x + 16, p.y + 6); dl->AddText(tp, (open || done || busy || hov) ? u32(c) : u32(C_DIM), head.c_str());
    float x = tp.x + ImGui::CalcTextSize(head.c_str()).x;
    if (done && !open && !busy) { dl->AddText(ImVec2(x + 10, tp.y), u32(c), "DONE"); x += 10 + ImGui::CalcTextSize("DONE").x; }
    if (sub) dl->AddText(ImVec2(x + 14, tp.y), u32(C_DIM), sub);
    const ImVec2 m(p.x + ww - 18, p.y + bh * 0.5f); const ImU32 mc = open ? u32(c) : u32(C_DIM);   // open: pointing down; closed: pointing right
    if (open) dl->AddTriangleFilled(ImVec2(m.x - 5, m.y - 3), ImVec2(m.x + 5, m.y - 3), ImVec2(m.x, m.y + 4), mc);
    else dl->AddTriangleFilled(ImVec2(m.x - 3, m.y - 5), ImVec2(m.x - 3, m.y + 5), ImVec2(m.x + 4, m.y), mc);
    ImGui::Spacing();
    return clicked;
}
static void sectionEnd() { ImGui::Spacing(); ImGui::Separator(); }
// a row "name ............ value" (name dim, value right-aligned)
static void infoRow(const char* k, const std::string& v, const ImVec4& vc = C_TEXT) {
    const float x0 = ImGui::GetCursorPosX(), avail = ImGui::GetContentRegionAvail().x;
    ImGui::TextColored(C_DIM, "%s", k); ImGui::SameLine(std::max(x0 + ImGui::CalcTextSize(k).x + 12, x0 + avail - ImGui::CalcTextSize(v.c_str()).x - 16));
    ImGui::TextColored(vc, "%s", v.c_str());
}
static void progressRow(const char* label, int cur, int total, const ImVec4& c) {
    infoRow(label, fmt("%d / %d", cur, total), c);
    ImGui::PushStyleColor(ImGuiCol_PlotHistogram, c); ImGui::PushStyleColor(ImGuiCol_FrameBg, ImVec4(0.1f, 0.1f, 0.13f, 1));
    ImGui::ProgressBar(total > 0 ? (float)cur / total : 0.f, ImVec2(-16, 4), ""); ImGui::PopStyleColor(2);
}
// a label on a view: text on a dark rounded tag
static void tag(ImDrawList* dl, const ImVec2& p, ImU32 col, const std::string& s) {
    const ImVec2 ts = ImGui::CalcTextSize(s.c_str());
    dl->AddRectFilled(ImVec2(p.x - 8, p.y - 4), ImVec2(p.x + ts.x + 8, p.y + ts.y + 4), IM_COL32(0, 0, 0, 140), 8.f); dl->AddText(p, col, s.c_str());
}
// the colours of picked points (1 red, 2 green, 3 blue, 4 yellow, 5 magenta, 6 cyan, then again)
static ImVec4 pointColor(size_t i) { static const ImVec4 c[6] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 1, 0, 1}, {1, 0, 1, 1}, {0, 1, 1, 1}}; return c[i % 6]; }
static void pointDot(ImDrawList* dl, const ImVec2& q, size_t i, float r = 10.f) {
    const ImVec4 c = pointColor(i); dl->AddCircleFilled(q, r, u32(c)); dl->AddCircle(q, r + 1, IM_COL32((int)(c.x * 200), (int)(c.y * 200), (int)(c.z * 200), 120), 0, 2.f);
    const std::string n = std::to_string(i + 1); const ImVec2 ts = ImGui::CalcTextSize(n.c_str()); dl->AddText(ImVec2(q.x - ts.x * 0.5f, q.y - ts.y * 0.5f), IM_COL32(255, 255, 255, 230), n.c_str());
}
// a row of numbered dots: filled = picked, pulsing ring = the next one
static void pointProgress(const char* label, size_t cur, bool next, const ImVec4& lc) {
    ImDrawList* dl = ImGui::GetWindowDrawList(); const ImVec2 p = ImGui::GetCursorScreenPos(); const size_t total = std::max<size_t>(6, cur + (next ? 1 : 0));
    const float r = 10, sp = 8, x0 = p.x + 150, cy = p.y + r + 2;
    ImGui::TextColored(lc, "%s", label);
    for (size_t i = 0; i < total; ++i) {
        const ImVec2 q(x0 + i * (2 * r + sp) + r, cy); const ImVec4 c = pointColor(i);
        if (i < cur) pointDot(dl, q, i, r);
        else {
            dl->AddCircleFilled(q, r, IM_COL32((int)(c.x * 40), (int)(c.y * 40), (int)(c.z * 40), 255));
            if (next && i == cur) dl->AddCircle(q, r + 2, u32(c, 0.4f + 0.3f * std::sin((float)ImGui::GetTime() * 4.f)), 0, 2.f);
            else dl->AddCircle(q, r, IM_COL32((int)(c.x * 80), (int)(c.y * 80), (int)(c.z * 80), 180));
            const std::string n = std::to_string(i + 1); const ImVec2 ts = ImGui::CalcTextSize(n.c_str()); dl->AddText(ImVec2(q.x - ts.x * 0.5f, q.y - ts.y * 0.5f), IM_COL32(255, 255, 255, 60), n.c_str());
        }
    }
    ImGui::Dummy(ImVec2(1, 6));
}
// the title of a step over the main view: a rounded dark-blue panel with the step in its colour and what the step shows
static void stepHeader(const char* chip, const ImVec4& c, const char* title, const std::string& right, const std::string& text) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, BG_PILL); ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 12.f); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(18, 10));
    ImGui::BeginChild("##stephead", ImVec2(-1, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    ImGui::SetWindowFontScale(1.25f); ImGui::TextColored(c, "%s", chip); ImGui::SameLine(0, 14); ImGui::TextColored(ImVec4(0.95f, 0.96f, 0.98f, 1), "%s", title); ImGui::SetWindowFontScale(1.f);
    if (!right.empty()) { ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 20, ImGui::GetWindowWidth() - ImGui::CalcTextSize(right.c_str()).x - 18)); ImGui::SetCursorPosY(ImGui::GetCursorPosY() + 3); ImGui::TextColored(C_DIM, "%s", right.c_str()); }
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.70f, 0.74f, 0.80f, 1)); ImGui::TextWrapped("%s", text.c_str()); ImGui::PopStyleColor();
    ImGui::EndChild(); ImGui::PopStyleVar(2); ImGui::PopStyleColor();
    ImGui::Dummy(ImVec2(1, 4));
}
// a banner: rounded, tinted with its colour, the text in the colour
static void banner(const char* id, const ImVec4& c, const std::string& text) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(c.x * 0.16f, c.y * 0.16f, c.z * 0.16f, 1)); ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 8.f); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 6));
    ImGui::BeginChild(id, ImVec2(-1, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
    ImGui::TextColored(c, "%s", text.c_str()); ImGui::EndChild(); ImGui::PopStyleVar(2); ImGui::PopStyleColor();
}
// a panel on the main view: rounded, very dark
static bool beginPanel(const char* id, const ImVec2& size) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, BG_PANEL); ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 12.f); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 12));
    return ImGui::BeginChild(id, size, ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
}
static void endPanel() { ImGui::EndChild(); ImGui::PopStyleVar(2); ImGui::PopStyleColor(); }
static void logMsg(App& a, const std::string& s) {
    { std::lock_guard<std::mutex> g(a.lk); a.msg = s; if (s.rfind("script: ", 0) != 0) { a.logLines.push_back(stamp("%H:%M:%S") + "  " + s); while (a.logLines.size() > 400) a.logLines.pop_front(); } }
    fs::create_directories(p2WorkRoot() + "/" + a.session);
    std::ofstream f(p2WorkRoot() + "/" + a.session + "/gui_log.txt", std::ios::app); f << stamp("%Y-%m-%d %H:%M:%S") << "  " << s << "\n";
}
static std::string ptOf(const std::string& fr) { return fr.substr(0, fr.find('/')); }
static std::string f6Of(const std::string& fr) { return fr.substr(fr.find('/') + 1); }
static std::string groupOf(const App& a, const std::string& fr) {
    const std::string pt = ptOf(fr); const int i = std::stoi(f6Of(fr));
    auto has = [&](const V& g) { return g.a.size() >= 3 && g.a[0].s == pt && i >= g.a[1].i && i < g.a[2].i; };
    if (const V* g = a.paths.get("groups")->get(a.groupSel)) if (has(*g)) return a.groupSel;   // the group chosen, when it holds the frame
    for (const auto& kv : a.paths.get("groups")->o) if (has(kv.second)) return kv.first;
    return "?";
}
static std::string str(const V* v, const std::string& d = "") { return v && v->t == V::Str ? v->s : d; }
static std::string dsOf(const App& a) { return str(a.paths.get("inputs")->get(a.input)); }
static std::string linesOf(const App& a) { return str(a.paths.get("lines")->get(a.input)); }
static std::string initPosesDir(const App& a) { return str(a.paths.get("init")->get(a.input)); }
static std::string initRoot(const App& a) { const std::string p = initPosesDir(a); return fs::path(p).parent_path().parent_path().generic_string(); }
static std::string depthDirOf(const App& a) {
    if (const V* d = a.paths.get("depth_by_input")) if (const V* di = d->get(a.input)) if (const V* x = di->get(a.depth)) return x->s;
    return str(a.paths.get("depth")->get(a.depth));
}
static std::string rowName(const App& a) { return a.input + "_" + a.arm + "_" + a.depth; }
static std::string sesInit(const App& a) { return a.session + "/init"; }
static std::string sesPaths(const App& a) { return a.session + "/config/paths.json"; }
static std::string tplFolderOf(const App& a) { return a.tplFolder.empty() ? sesInit(a) + "/tpl" : a.tplFolder; }
static std::string absPath(const std::string& p) { return fs::path(p).is_absolute() ? p : p2WorkRoot() + "/" + p; }
static std::string tplOwn(const App& a) { return tplFolderOf(a) + "/tpl_" + ptOf(a.frame) + ".bin"; }
static std::string modelOwn(const App& a) { return sesInit(a) + "/model/model_" + ptOf(a.frame) + ".bin"; }
static bool tplReady(const App& a) { return a.ownInit && exists(absPath(tplOwn(a))); }
static bool tmReady(const App& a) { return a.ownInit && exists(p2WorkRoot() + "/" + sesInit(a) + "/place/" + a.input + "/select_" + a.input + "_" + groupOf(a, a.frame) + ".json"); }
// the paper's initial poses of the input set (your own input: those of the hand set, compared when the patient has the same name)
static std::string workInitOf(const App& a) { const V* i = a.workPaths.get("init"); if (!i) return ""; std::string p = str(i->get(a.input)); if (p.empty()) p = str(i->get("hand")); return p; }
static std::string workInitRoot(const App& a) { return fs::path(workInitOf(a)).parent_path().parent_path().generic_string(); }   // <root>/poses/<input> -> <root>
static std::string paperPoses(const App& a) { return workInitOf(a) + "/refinecand_" + ptOf(a.frame) + "_outline_poses.json"; }
static std::string rowDir(const App& a) { return a.session + "/" + rowName(a); }

// ------------------------------------------------------------------------------------------------ loading
static bool loadImg(const std::string& p, int ch, std::vector<unsigned char>& out, int& w, int& h) {
    int n = 0; unsigned char* d = stbi_load(p.c_str(), &w, &h, &n, ch); if (!d) return false;
    out.assign(d, d + (size_t)w * h * ch); stbi_image_free(d); return true;
}
static void turbo(float x, unsigned char* o) {   // a perceptual colour map for the depth (blue near -> red far)
    x = std::max(0.f, std::min(1.f, x));
    const float r = 0.1357f + x * (4.5974f - x * (42.3277f - x * (130.5887f - x * (150.5666f - x * 58.1375f))));
    const float g = 0.0914f + x * (2.1856f + x * (4.8052f - x * (14.0195f - x * (4.2109f + x * 2.7747f))));
    const float b = 0.1067f + x * (12.5925f - x * (60.1097f - x * (109.0745f - x * (88.5066f - x * 26.8183f))));
    o[0] = (unsigned char)(255 * std::max(0.f, std::min(1.f, r))); o[1] = (unsigned char)(255 * std::max(0.f, std::min(1.f, g))); o[2] = (unsigned char)(255 * std::max(0.f, std::min(1.f, b))); o[3] = 255;
}
static void loadModel(App& a) {
    Model& m = a.md; m = Model();
    const std::string base = p2WorkRoot() + "/" + dsOf(a) + "/" + ptOf(a.frame) + "/model/";
    std::ifstream f(base + "liver.obj"); if (!f) { m.err = "no model/liver.obj"; return; }
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("v ", 0) == 0) { std::istringstream is(line.substr(2)); double x, y, z; is >> x >> y >> z; m.V.insert(m.V.end(), {x, y, z}); }
        else if (line.rfind("f ", 0) == 0) { std::istringstream is(line.substr(2)); std::string t; std::vector<int> id; while (is >> t) id.push_back(std::atoi(t.substr(0, t.find('/')).c_str()) - 1);
            for (size_t k = 1; k + 1 < id.size(); ++k) m.F.insert(m.F.end(), {id[0], id[k], id[k + 1]}); }
    }
    const size_t nV = m.V.size() / 3; for (size_t i = 0; i < nV; ++i) for (int k = 0; k < 3; ++k) m.c0[k] += m.V[3 * i + k] / (double)nV;
    try {
        const V J = pj::parse(readFile(base + "labels.json"));
        for (const V& x : J.get("labels_region")->a) m.region.push_back((int)x.num());
        if (const V* c = J.get("colors")) for (const V& x : c->a) m.col.push_back(hexCol(x.s));
        auto paths = [](const V* v, std::vector<std::vector<int>>& out) { if (!v) return; for (const V& p : v->a) { std::vector<int> q; for (const V& x : p.a) q.push_back((int)x.num()); out.push_back(q); } };
        if (const V* rp = J.get("rim_paths")) { paths(rp->get("R"), m.paths[0]); paths(rp->get("L"), m.paths[1]); }
        paths(J.get("falc_paths"), m.paths[2]);
    } catch (const std::exception& e) { m.err = std::string("labels.json: ") + e.what(); return; }
    while (m.col.size() < 8) m.col.push_back({0.5f, 0.5f, 0.5f});
    for (size_t f3 = 0; f3 + 2 < m.F.size(); f3 += 3) {
        const int i0 = m.F[f3], i1 = m.F[f3 + 1], i2 = m.F[f3 + 2];
        const int r0 = m.region.size() == nV ? m.region[i0] : 0, r1 = m.region.size() == nV ? m.region[i1] : 0, r2 = m.region.size() == nV ? m.region[i2] : 0;
        const int z = (r1 == r2) ? r1 : r0; const Col c = (z >= 0 && z < (int)m.col.size()) ? m.col[z] : Col{0.6f, 0.6f, 0.6f};
        const double* A = &m.V[3 * (size_t)i0]; const double* B = &m.V[3 * (size_t)i1]; const double* C = &m.V[3 * (size_t)i2];
        const double u[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, w[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]}; const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) + 1e-12;
        for (const double* P : {A, B, C}) m.tri.insert(m.tri.end(), {(float)P[0], (float)P[1], (float)P[2], c.r, c.g, c.b, 1.f, (float)(n[0] / nn), (float)(n[1] / nn), (float)(n[2] / nn)});
    }
    m.ok = true;
}
static void loadFrame(App& a) {
    Frame& fd = a.fd; fd.texRgb.free(); fd.texZones.free(); fd.texDepth.free(); fd = Frame();
    fd.key = a.frame; fd.pt = ptOf(a.frame); fd.f6 = f6Of(a.frame); fd.dir = p2WorkRoot() + "/" + dsOf(a) + "/" + a.frame;
    { std::istringstream is(readFile(fd.dir + "/K.txt")); double w = 0, h = 0; is >> fd.fx >> fd.fy >> fd.cx >> fd.cy >> w >> h; fd.W = (int)w; fd.H = (int)h; }
    int w = 0, h = 0;
    if (!loadImg(fd.dir + "/rgb.png", 4, fd.rgb, w, h) || fd.W <= 0) { fd.err = "no rgb.png / K.txt in " + fd.dir + " (input set " + a.input + ")"; return; }
    if (!loadImg(fd.dir + "/label_gt.png", 1, fd.label, w, h)) fd.label.assign((size_t)fd.W * fd.H, 255);
    if (!loadImg(fd.dir + "/mask.png", 1, fd.mask, w, h)) fd.mask.assign((size_t)fd.W * fd.H, 0);
    fd.texRgb.upload(fd.W, fd.H, fd.rgb.data());
    std::vector<unsigned char> z((size_t)fd.W * fd.H * 4, 0);
    for (size_t p = 0; p < fd.label.size(); ++p) {
        const int k = fd.label[p]; if (k == 255) { ++fd.zonePx[6]; continue; }
        ++fd.zonePx[std::min(k, 5)];
        const Col c = k < (int)a.md.col.size() ? a.md.col[k] : Col{0.6f, 0.6f, 0.6f};
        z[4 * p] = (unsigned char)(255 * c.r); z[4 * p + 1] = (unsigned char)(255 * c.g); z[4 * p + 2] = (unsigned char)(255 * c.b); z[4 * p + 3] = 255;
    }
    fd.texZones.upload(fd.W, fd.H, z.data());
    try {
        const V J = pj::parse(readFile(p2WorkRoot() + "/" + linesOf(a)));
        const V* e = J.get("frames") ? J.get("frames")->get(a.frame) : nullptr;
        if (e) for (int k = 0; k < 5; ++k) if (const V* x = e->get(LKEYS[k])) {
            fd.absent[k] = x->get("absent") && x->get("absent")->t == V::Bool && x->get("absent")->b;
            if (const V* ls = x->get("lines")) for (const V& l : ls->a) { std::vector<std::array<double, 2>> q; for (const V& p : l.a) if (p.a.size() >= 2) q.push_back({p.a[0].num(), p.a[1].num()}); if (q.size() >= 2) fd.lines[k].push_back(q); }
        }
    } catch (...) {}
    fd.depthFile = depthDirOf(a) + "/" + a.frame + "/depth_metric.bin";
    std::ifstream df(p2WorkRoot() + "/" + fd.depthFile, std::ios::binary); uint32_t hd[4] = {0, 0, 0, 0};
    if (df && df.read((char*)hd, 16) && hd[0] == 0x44455054u) {
        fd.dW = (int)hd[1]; fd.dH = (int)hd[2]; fd.depth.resize((size_t)fd.dW * fd.dH); df.read((char*)fd.depth.data(), (std::streamsize)(fd.depth.size() * 4));
        float lo = FLT_MAX, hi = 0; for (size_t p = 0; p < fd.depth.size(); ++p) if (fd.mask.size() == fd.depth.size() && fd.mask[p] > 127 && std::isfinite(fd.depth[p]) && fd.depth[p] > 0) { lo = std::min(lo, fd.depth[p]); hi = std::max(hi, fd.depth[p]); }
        if (hi <= lo) { lo = 0; hi = 1; } fd.dmin = lo; fd.dmax = hi;
        std::vector<unsigned char> dm(fd.depth.size() * 4, 0);
        for (size_t p = 0; p < fd.depth.size(); ++p) { const float d = fd.depth[p]; if (std::isfinite(d) && d > 0) turbo((d - lo) / (hi - lo), &dm[4 * p]); }
        fd.texDepth.upload(fd.dW, fd.dH, dm.data());
        // the depth point cloud inside the liver mask (camera mm = metres x 1000 as predicted; every 2nd pixel), coloured by zone
        double s[3] = {0, 0, 0};
        for (int y = 0; y < fd.dH; y += 2) for (int x = 0; x < fd.dW; x += 2) {
            const size_t p = (size_t)y * fd.dW + x; const float d = fd.depth[p];
            if (!(std::isfinite(d) && d > 0) || p >= fd.mask.size() || fd.mask[p] <= 127) continue;
            const double zz = d * 1000.0, X = (x - fd.cx) / fd.fx * zz, Y = (y - fd.cy) / fd.fy * zz;
            const int k = fd.label[p]; const Col c = k < (int)a.md.col.size() ? a.md.col[k] : Col{0.75f, 0.75f, 0.75f};
            auto P3 = [&](int xx, int yy, double* o) { xx = std::max(0, std::min(fd.dW - 1, xx)); yy = std::max(0, std::min(fd.dH - 1, yy)); float dd = fd.depth[(size_t)yy * fd.dW + xx];
                if (!(std::isfinite(dd) && dd > 0)) dd = d; const double z2 = dd * 1000.0; o[0] = (xx - fd.cx) / fd.fx * z2; o[1] = (yy - fd.cy) / fd.fy * z2; o[2] = z2; };
            double ax[3], bx[3], ay[3], by[3]; P3(x + 2, y, ax); P3(x - 2, y, bx); P3(x, y + 2, ay); P3(x, y - 2, by);
            const double u[3] = {ax[0] - bx[0], ax[1] - bx[1], ax[2] - bx[2]}, w[3] = {ay[0] - by[0], ay[1] - by[1], ay[2] - by[2]};
            double n[3] = {u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]}; const double nn = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) + 1e-12;
            fd.cloud.insert(fd.cloud.end(), {(float)X, (float)Y, (float)zz, c.r, c.g, c.b, 1.f, (float)(n[0] / nn), (float)(n[1] / nn), (float)(n[2] / nn)}); s[0] += X; s[1] += Y; s[2] += zz; ++fd.nCloud;
        }
        if (fd.nCloud) for (int k = 0; k < 3; ++k) fd.cen[k] = s[k] / fd.nCloud;
    }
    fd.ok = true;
}
// the frames of a group, all at once: a small picture of each (the frame itself is loaded when it is chosen)
static void refreshThumbs(App& a) {
    for (Thumb& t : a.thumbs) t.reg = exists(p2WorkRoot() + "/" + rowDir(a) + "/frame_" + ptOf(t.frame) + "_" + f6Of(t.frame) + ".json");
}
static void loadGroup(App& a, const std::string& g) {
    for (Thumb& t : a.thumbs) t.tex.free(); a.thumbs.clear(); a.group = g; a.groupSel = g; a.thumbSet = a.input;
    const V* gv = a.paths.get("groups")->get(g); if (!gv) return;
    for (long long i = gv->a[1].i; i < gv->a[2].i; ++i) {
        Thumb t; t.frame = fmt("%s/%06lld", gv->a[0].s.c_str(), i);
        std::vector<unsigned char> px; int w = 0, h = 0;
        if (loadImg(p2WorkRoot() + "/" + dsOf(a) + "/" + t.frame + "/rgb.png", 4, px, w, h) && w > 0 && h > 0) {
            const int tw = 192, th = std::max(1, h * tw / w); std::vector<unsigned char> sm((size_t)tw * th * 4);
            for (int y = 0; y < th; ++y) for (int x = 0; x < tw; ++x) {   // the mean of the block of pixels
                const int x0 = x * w / tw, x1 = std::max(x0 + 1, (x + 1) * w / tw), y0 = y * h / th, y1 = std::max(y0 + 1, (y + 1) * h / th); unsigned s[4] = {0, 0, 0, 0};
                for (int yy = y0; yy < y1; ++yy) for (int xx = x0; xx < x1; ++xx) for (int c = 0; c < 4; ++c) s[c] += px[((size_t)yy * w + xx) * 4 + c];
                const unsigned n = (unsigned)((x1 - x0) * (y1 - y0)); for (int c = 0; c < 4; ++c) sm[((size_t)y * tw + x) * 4 + c] = (unsigned char)(s[c] / n);
            }
            t.tex.upload(tw, th, sm.data());
        }
        a.thumbs.push_back(t);
    }
    refreshThumbs(a);
    logMsg(a, "group " + g + ": " + std::to_string(a.thumbs.size()) + " frames loaded");
}
// the session's own settings: a copy of the work root's with the initial poses from <session>/init/poses/<input>
static void useOwnInit(App& a) {
    if (a.ownInit) return;
    V p = a.paths; V ini = V::obj(); for (const auto& s : a.inputs) ini.set(s, V::str(sesInit(a) + "/poses/" + s)); p.set("init", ini);
    p.set("note", V::str("settings of a zlreg gui session: those of the work root, with the initial poses made in the session (" + sesInit(a) + ")"));
    fs::create_directories(p2WorkRoot() + "/" + a.session + "/config");
    { std::ofstream f(p2WorkRoot() + "/" + sesPaths(a), std::ios::binary); f << pj::dump(p, 1, false) << "\n"; }
    a.pathsFile = sesPaths(a); a.paths = p; a.ownInit = true;
    logMsg(a, "the session uses its own initial poses: " + sesPaths(a));
}
// a folder chosen in the Windows dialog ("" when cancelled)
static std::string pickFolder() {
    std::string out; const HRESULT hi = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* d = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&d)))) {
        DWORD o = 0; d->GetOptions(&o); d->SetOptions(o | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM);
        if (SUCCEEDED(d->Show(GetActiveWindow()))) { IShellItem* it = nullptr;
            if (SUCCEEDED(d->GetResult(&it))) { PWSTR w = nullptr;
                if (SUCCEEDED(it->GetDisplayName(SIGDN_FILESYSPATH, &w))) { const int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
                    if (n > 1) { out.assign((size_t)n - 1, '\0'); WideCharToMultiByte(CP_UTF8, 0, w, -1, &out[0], n, nullptr, nullptr); } CoTaskMemFree(w); }
                it->Release(); } }
        d->Release();
    }
    if (SUCCEEDED(hi)) CoUninitialize();
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
}
// the lists of the window from the settings (input sets, depths, groups, frames)
static void reloadLists(App& a) {
    a.inputs.clear(); a.depths.clear(); a.groups.clear(); a.frames.clear();
    for (const auto& kv : a.paths.get("inputs")->o) a.inputs.push_back(kv.first);
    for (const auto& kv : a.paths.get("depth")->o) a.depths.push_back(kv.first);
    for (const auto& kv : a.paths.get("groups")->o) { a.groups.push_back(kv.first); for (long long i = kv.second.a[1].i; i < kv.second.a[2].i; ++i) a.frames.push_back(fmt("%s/%06lld", kv.second.a[0].s.c_str(), i)); }
}
// the input set "own" built by zlreg source in <session>/source, added to the session's settings (its group = the patient)
static void addOwnInput(App& a, const std::string& pt, int n) {
    useOwnInit(a);
    const std::string root = a.session + "/source";
    V p = a.paths;
    auto setIn = [&](const char* k, const std::string& sub, const V& val) { V o = p.get(k) ? *p.get(k) : V::obj(); o.set(sub, val); p.set(k, o); };
    setIn("inputs", "own", V::str(root + "/inputs/own/DatasetEchoLiver")); setIn("lines", "own", V::str(root + "/inputs/own/lines.json"));
    setIn("input_names", "own", V::str("own")); setIn("init", "own", V::str(sesInit(a) + "/poses/own")); setIn("dom", "own", V::str(root + "/rules/dom_own.json"));
    setIn("depth", "own", V::str(root + "/depth/own"));
    { V dbi = p.get("depth_by_input") ? *p.get("depth_by_input") : V::obj(); V o = dbi.get("own") ? *dbi.get("own") : V::obj(); o.set("own", V::str(root + "/depth/own")); dbi.set("own", o); p.set("depth_by_input", dbi); }
    // the group of the patient: one group per patient in the session, so that the window and zlreg row find the same one. A group of the
    // work folder with the same patient and the same frames keeps its name; other groups of that patient are left out of the session.
    std::string gname = pt;
    { V g = *p.get("groups"); V kept = V::obj(); bool same = false;
      for (const auto& kv : g.o) {
          const bool mine = kv.second.a.size() >= 3 && kv.second.a[0].s == pt;
          if (mine && kv.second.a[1].i == 0 && kv.second.a[2].i == n && !same) { same = true; gname = kv.first; kept.o.push_back(kv); }
          else if (!mine) kept.o.push_back(kv);
          else logMsg(a, "group " + kv.first + " of patient " + pt + " is left out of this session (the patient's frames are now the input set own)");
      }
      if (!same) { V arr = V::arr(); arr.a.push_back(V::str(pt)); arr.a.push_back(V::integer(0)); arr.a.push_back(V::integer(n)); kept.set(pt, arr); }
      p.set("groups", kept); }
    { std::ofstream f(p2WorkRoot() + "/" + sesPaths(a), std::ios::binary); f << pj::dump(p, 1, false) << "\n"; }
    a.paths = p; reloadLists(a);
    a.input = "own"; a.depth = "own"; a.frame = pt + "/000000"; a.group.clear(); a.groupSel = gname; a.wantLoad = true;
    logMsg(a, fmt("input set own, patient %s: %d frames added to the session (group %s)", pt.c_str(), n, gname.c_str()));
}
// files chosen in the Windows dialog (several when multi)
static std::vector<std::string> pickFiles(bool multi, const wchar_t* name, const wchar_t* spec) {
    std::vector<std::string> out; const HRESULT hi = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    IFileOpenDialog* d = nullptr;
    if (SUCCEEDED(CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&d)))) {
        DWORD o = 0; d->GetOptions(&o); d->SetOptions(o | FOS_FORCEFILESYSTEM | (multi ? FOS_ALLOWMULTISELECT : 0));
        const COMDLG_FILTERSPEC fs2[2] = {{name, spec}, {L"all files", L"*.*"}}; d->SetFileTypes(2, fs2);
        if (SUCCEEDED(d->Show(GetActiveWindow()))) { IShellItemArray* arr = nullptr;
            if (SUCCEEDED(d->GetResults(&arr))) { DWORD n = 0; arr->GetCount(&n);
                for (DWORD i = 0; i < n; ++i) { IShellItem* it = nullptr; if (FAILED(arr->GetItemAt(i, &it))) continue; PWSTR w = nullptr;
                    if (SUCCEEDED(it->GetDisplayName(SIGDN_FILESYSPATH, &w))) { const int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
                        std::string s((size_t)std::max(0, k - 1), '\0'); if (k > 1) WideCharToMultiByte(CP_UTF8, 0, w, -1, &s[0], k, nullptr, nullptr); std::replace(s.begin(), s.end(), char(92), char(47)); out.push_back(s); CoTaskMemFree(w); }
                    it->Release(); }
                arr->Release(); } }
        d->Release();
    }
    if (SUCCEEDED(hi)) CoUninitialize();
    std::sort(out.begin(), out.end());
    return out;
}
// a dropped file (or every file of a dropped folder) into its slot of the SOURCE by its type
static void dropToSource(App& a, const fs::path& q, int depth = 0) {
    std::error_code ec; std::string n = q.filename().string(), ext = q.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return (char)std::tolower(c); });
    const std::string g = q.generic_string();
    if (fs::is_directory(q, ec)) {
        if (depth > 3) return;
        std::vector<fs::path> fl; for (auto it = fs::directory_iterator(q, ec); it != fs::directory_iterator(); it.increment(ec)) fl.push_back(it->path());
        std::sort(fl.begin(), fl.end()); for (const fs::path& f : fl) dropToSource(a, f, depth + 1); return;
    }
    auto add = [&](std::vector<std::string>& v) { if (std::find(v.begin(), v.end(), g) == v.end()) { v.push_back(g); std::sort(v.begin(), v.end()); } };
    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".bmp" || ext == ".tif" || ext == ".tiff") { if (n != "label_gt.png" && n != "mask.png" && n.find("_zone") == std::string::npos) add(a.srcImages); }
    else if (n == "CameraParameters" || ext == ".xml" || n == "K.txt") a.srcCamera = g;
    else if (ext == ".obj") a.srcModel = g;
    else if (ext == ".json") { const std::string s = readFile(g); if (s.find("\"zone_rle\"") != std::string::npos) add(a.srcAnns); else if (s.find("\"labels_region\"") != std::string::npos) a.srcLabels = g; }
    else if (ext == ".bin") { std::ifstream f(g, std::ios::binary); uint32_t m = 0; f.read((char*)&m, 4); if (m == 0x44455054u) add(a.srcDepths); }
}
// byte comparison of two files: 1 equal, 0 different, -1 one is missing
static int sameBytes(const std::string& x, const std::string& y) {
    std::ifstream f(x, std::ios::binary), g(y, std::ios::binary); if (!f || !g) return -1;
    std::vector<char> b1(1 << 22), b2(1 << 22);
    for (;;) { f.read(b1.data(), (std::streamsize)b1.size()); g.read(b2.data(), (std::streamsize)b2.size());
        if (f.gcount() != g.gcount() || std::memcmp(b1.data(), b2.data(), (size_t)f.gcount()) != 0) return 0; if (!f || !g) return (!f && !g) ? 1 : 0; }
}
static void readPose(const V& e, Pose& P) {
    for (int i = 0; i < 3; ++i) { P.t[i] = e.get("t")->a[(size_t)i].num(); for (int j = 0; j < 3; ++j) P.R.m[3 * i + j] = e.get("R")->a[(size_t)i].a[(size_t)j].num(); }
    P.s = 1.0;
}
static void candTexture(Cand& c, const std::vector<Col>& zc) {
    std::vector<unsigned char> px(128 * 128 * 4);
    for (int p = 0; p < 128 * 128; ++p) {
        const int z = c.reg.empty() ? -1 : c.reg[p]; Col k = z >= 0 && z < (int)zc.size() ? zc[z] : Col{0.08f, 0.09f, 0.11f};
        const uint8_t b = c.bits.empty() ? 0 : c.bits[p];
        for (int l = 0; l < 5; ++l) if (b & (1u << l)) k = LCOL[l];
        px[4 * p] = (unsigned char)(255 * k.r); px[4 * p + 1] = (unsigned char)(255 * k.g); px[4 * p + 2] = (unsigned char)(255 * k.b); px[4 * p + 3] = 255;
    }
    c.tex.upload(128, 128, px.data()); c.tex.nearest();
}
static void loadInit(App& a) {
    for (auto& c : a.in.top) c.tex.free(); a.in.texQuery.free(); a.in.texMap.free();
    Init& I = a.in; I = Init();
    const std::string R = p2WorkRoot() + "/", pt = ptOf(a.frame), f6 = f6Of(a.frame), set = a.input, root = initRoot(a);
    I.group = groupOf(a, a.frame);
    if (const V* g = a.paths.get("groups")->get(I.group)) for (long long i = g->a[1].i; i < g->a[2].i; ++i) I.groupFrames.push_back(fmt("%06lld", i));
    I.selectFile = root + "/place/" + set + "/select_" + set + "_" + I.group + ".json";
    I.posesFile = initPosesDir(a) + "/refinecand_" + pt + "_outline_poses.json";
    I.modelFile = root + "/model/model_" + pt + ".bin";
    I.tplFile = (a.tplDir.empty() ? root + "/tpl" : a.tplDir) + "/tpl_" + pt + ".bin";   // the templates: the TEMPLATES folder first, then --tpl-dir, then the work folder
    if (a.ownInit) I.tplFile = tplOwn(a);
    else for (const std::string& d : {a.tplFolder, a.tplDir, root + "/tpl"}) if (!d.empty() && exists(absPath(d + "/tpl_" + pt + ".bin"))) { I.tplFile = d + "/tpl_" + pt + ".bin"; break; }
    I.scoreDir = root + "/score/" + set;
    try { I.select = pj::parse(readFile(R + I.selectFile)); } catch (...) { I.err = a.ownInit ? "press Generate templates, then Template matching" : "no template-matching result " + I.selectFile; return; }
    try {
        const V P = pj::parse(readFile(R + I.posesFile)); readPose(P.get("frames")->get(f6)->a[0], I.after); I.havePose = true;
    } catch (...) { I.err = "no initial pose in " + I.posesFile; return; }
    const V* pl = I.select.get("frames") ? I.select.get("frames")->get(f6) : nullptr; if (pl) pl = pl->get("placement");
    if (pl) {
        I.Z = pl->get("Z")->num(); I.Zp = pl->get("Z_prime")->num(); I.Zf = pl->get("Z_final")->num(); I.push = pl->get("push_mm")->num();
        I.up = pl->get("u_prime")->num(); I.vp = pl->get("v_prime")->num();
        for (int k = 0; k < 3; ++k) { I.tplBox[k] = pl->get("tpl_box_full")->a[(size_t)k].num(); I.qBox[k] = pl->get("query_box")->a[(size_t)k].num();
            I.tPrime[k] = pl->get("t_prime")->a[(size_t)k].num(); I.tTpl[k] = pl->get("t_template")->a[(size_t)k].num(); }
        const V* rr = pl->get("rotate_with_ray"); I.angle = rr->get("angle_deg")->num();
        Pose B; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) B.R.m[3 * i + j] = rr->get("R_template")->a[(size_t)i].a[(size_t)j].num();
        auto Rc0 = zlgl::mulv(B.R, a.md.c0); for (int k = 0; k < 3; ++k) B.t[k] = I.tPrime[k] - Rc0[k];   // the template rotation at the placed centre t'
        I.before = B;
    }
    // the query crop of this frame, as scored
    {
        std::vector<unsigned char> r1, lb; int w = 0, h = 0;
        const std::string q = R + I.scoreDir + "/query_" + set + "_" + pt + "_" + f6;
        if (loadImg(q + "_reg_plus1.png", 1, r1, w, h) && loadImg(q + "_linebits.png", 1, lb, w, h) && w == 128) {
            Cand qc; qc.reg.resize(128 * 128); qc.bits.assign(lb.begin(), lb.end()); for (int p = 0; p < 128 * 128; ++p) qc.reg[p] = (int8_t)((int)r1[p] - 1);
            candTexture(qc, a.md.col); I.texQuery = qc.tex; I.qreg = qc.reg; I.qbits = qc.bits; qc.tex.id = 0;
        }
    }
    // the group's top 20 templates (select file), with the scores of this frame (score file) and the crop as scored (template file)
    std::vector<unsigned char> sb; { std::ifstream sf(R + I.scoreDir + "/scores_" + set + "_" + pt + "_" + f6 + ".bin", std::ios::binary); std::ostringstream ss; ss << sf.rdbuf(); const std::string s = ss.str(); sb.assign(s.begin(), s.end()); }
    const std::string tplAbs = fs::path(I.tplFile).is_absolute() ? I.tplFile : R + I.tplFile;
    const bool haveTpl = exists(tplAbs);
    int rank = 0;
    if (const V* top = I.select.get("group_top20")) for (const V& t : top->a) {
        Cand c; c.rank = ++rank; c.id = (int)t.get("template")->i; c.dx = (int)t.get("dx")->i; c.dy = (int)t.get("dy")->i; c.inp = (int)t.get("inp")->i;
        c.pi = (int)t.get("pi")->i; c.fill = t.get("fill")->num(); c.mean = t.get("mean_total")->num();
        const size_t off = 12 + 32 * (size_t)c.id;
        if (sb.size() >= off + 32) { float f[6]; int32_t st[2]; std::memcpy(f, &sb[off], 24); std::memcpy(st, &sb[off + 24], 8); c.regU = f[0]; c.bandF = f[1]; c.total = f[2]; c.status = st[0]; }
        if (haveTpl) {
            c.reg.resize(128 * 128); c.bits.resize(128 * 128); int st = 0, W = 0, H = 0; char err[512] = {0};
            std::vector<uint8_t> map(rank == 1 ? 640 * 400 : 0);
            if (p2init_template_view((R + I.modelFile).c_str(), tplAbs.c_str(), c.id, (fs::path(R + dsOf(a)) / pt / f6).generic_string().c_str(), c.reg.data(), c.bits.data(), c.box, &st,
                                     map.empty() ? nullptr : map.data(), (int)map.size(), &W, &H, c.head, err, (int)sizeof err) == 0) {
                if (rank == 1 && W * H <= (int)map.size()) {   // the chosen template's own render (grid of DIV px): zones, and the model lines in bits 3-5
                    std::vector<unsigned char> px((size_t)W * H * 4);
                    for (int p = 0; p < W * H; ++p) { const int z = map[p] & 7; Col k = z <= 5 && z < (int)a.md.col.size() ? a.md.col[z] : Col{0.08f, 0.09f, 0.11f};
                        for (int l = 0; l < 3; ++l) if (z != 7 && ((map[p] >> (3 + l)) & 1)) k = PCOL[l];
                        px[4 * p] = (unsigned char)(255 * k.r); px[4 * p + 1] = (unsigned char)(255 * k.g); px[4 * p + 2] = (unsigned char)(255 * k.b); px[4 * p + 3] = 255; }
                    I.texMap.upload(W, H, px.data()); I.texMap.nearest(); I.mapW = W; I.mapH = H; I.tplU = c.head[13]; I.tplV = c.head[14];
                }
            } else { c.reg.clear(); c.bits.clear(); if (I.err.empty()) I.err = std::string("template view: ") + err; }
        }
        candTexture(c, a.md.col); I.top.push_back(std::move(c));
    }
    if (!haveTpl && I.err.empty()) I.err = "no template file tpl_" + pt + ".bin: choose the TEMPLATES folder (INITIAL POSE) or press Generate templates; the pictures show the scores only";
    I.ok = true;
}
static void defaultOrbit(App& a);
static void loadInit(App& a);
static std::string stepText(App& a, int page);
static void manualUmeyama(App& a);
static void startManualRun(App& a);
static void doTemplate(App& a);
static void doPlace(App& a);
static void doRotate(App& a);
static void jobDone(App& a, int what);
static void addInitialEntry(App& a);
static void readAg(App& a);
static void pollSearches(App& a);
static void startRun(App& a, int mode);
static void loadAll(App& a) {
    if (a.group != groupOf(a, a.frame) || a.thumbSet != a.input) loadGroup(a, groupOf(a, a.frame));
    loadModel(a); loadFrame(a); loadInit(a);
    a.view = zlgl::View(); a.view.fx = a.fd.fx; a.view.fy = a.fd.fy; a.view.cx = a.fd.cx; a.view.cy = a.fd.cy; a.view.W = a.fd.W; a.view.H = a.fd.H;
    for (int k = 0; k < 3; ++k) a.view.target[k] = a.fd.cen[k];
    a.view.ar = false; defaultOrbit(a); a.viewScale = 1.0;
    a.stepSeen = 0; a.initStage = 0; a.lib.clear(); a.libSel = -1; a.haveReg = false; a.regMsg.clear(); a.initCheck.clear();
    // a result of this frame already in the row folder of the session: the initial pose and the result go to the Pose Library
    a.domLayers.clear();
    try { const V d = pj::parse(readFile(p2WorkRoot() + "/" + str(a.paths.get("dom")->get(a.input)))); a.domLayers = d.get("frames")->get(a.frame)->get("layers")->s; } catch (...) {}
    a.searches.clear(); a.searchDir.clear(); a.runDir.clear(); a.runMode = 0; a.pressed = 0; a.shown = -1; readAg(a);
    if (exists(p2WorkRoot() + "/" + rowDir(a) + "/frame_" + ptOf(a.frame) + "_" + f6Of(a.frame) + ".json")) {
        addInitialEntry(a); a.initStage = 3; a.runDir = rowDir(a); a.searchDir = a.runDir + "/searches/" + ptOf(a.frame) + "_" + f6Of(a.frame); a.runMode = 3; pollSearches(a); jobDone(a, 3); }
}

// ------------------------------------------------------------------------------------------------ the Pose Library
static void addEntry(App& a, const Entry& e) { a.lib.push_back(e); a.libSel = (int)a.lib.size() - 1; logMsg(a, "Pose Library: added #" + std::to_string(a.lib.size()) + " " + e.name); }
static void saveLibrary(App& a) {
    V arr = V::arr(); int i = 0;
    for (const Entry& e : a.lib) {
        V o = V::obj(); o.set("id", V::integer(++i)); o.set("name", V::str(e.name)); o.set("kind", V::str(e.kind)); o.set("time", V::str(e.time));
        o.set("E_mm", std::isnan(e.E) ? V::null() : V::number(e.E)); o.set("scale", V::number(e.scale)); o.set("note", V::str(e.note));
        V Rj = V::arr(); for (int r = 0; r < 3; ++r) { V row = V::arr(); for (int c = 0; c < 3; ++c) row.a.push_back(V::number(e.pose.R.m[3 * r + c])); Rj.a.push_back(row); }
        V tj = V::arr(); for (int k = 0; k < 3; ++k) tj.a.push_back(V::number(e.pose.t[k]));
        o.set("R", Rj); o.set("t", tj); o.set("s", V::number(e.pose.s)); arr.a.push_back(o);
    }
    V doc = V::obj(); doc.set("format", V::str("zlreg-pose-library")); doc.set("version", V::integer(1)); doc.set("frame", V::str(a.frame));
    doc.set("input", V::str(a.input)); doc.set("depth", V::str(a.depth)); doc.set("selected", V::integer(a.libSel + 1));
    doc.set("convention", V::str("p_cam = s R p_model + t (OpenCV camera, mm)")); doc.set("entries", arr);
    const std::string p = a.session + "/pose_library_" + ptOf(a.frame) + "_" + f6Of(a.frame) + ".json";
    fs::create_directories(p2WorkRoot() + "/" + a.session);
    std::ofstream f(p2WorkRoot() + "/" + p, std::ios::binary); f << pj::dump(doc, 1, false) << "\n";
    logMsg(a, "Pose Library saved: " + p);
}
static void startJob(App& a, int what);
// the popup after "Save the results": where, how many, the same as the reference or not; open the file or the folder
static void savedPopup(App& a) {
    if (a.askSaved) { ImGui::OpenPopup("Results saved"); a.askSaved = false; }
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ImVec4(0.06f, 0.07f, 0.09f, 1)); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22, 16)); ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.f);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Results saved", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        ImGui::TextColored(C_GREEN, "Saved."); ImGui::TextColored(C_TEXT, "%s", a.savedFile.c_str());
        ImGui::TextColored(a.savedSummary.find("reference: ") != std::string::npos && a.savedSummary.find(" 0 / ") == std::string::npos ? C_GREEN : C_DIM, "%s", a.savedSummary.c_str());
        ImGui::Spacing();
        for (const auto& r : a.results) ImGui::TextColored(r.find("differs") != std::string::npos ? C_RED : r.find("= reference") != std::string::npos ? C_GREEN : C_TEXT, "  %s", r.c_str());
        ImGui::Spacing();
        if (colorBtn(a, "Open results.csv", C_REG, false, false, 200, 40)) ShellExecuteA(nullptr, "open", a.savedFile.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        ImGui::SameLine(0, 8); if (colorBtn(a, "Open the folder", C_GREY, false, false, 200, 40)) { std::string d = fs::path(a.savedFile).parent_path().string(); ShellExecuteA(nullptr, "open", d.c_str(), nullptr, nullptr, SW_SHOWNORMAL); }
        ImGui::SameLine(0, 8); if (glowBtn(a, "OK", C_REG, false, 120, 40)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2); ImGui::PopStyleColor();
}
// the question when the templates of the patient are already in the folder
static void templatesPopup(App& a) {
    if (a.askTpl) { ImGui::OpenPopup("Templates found"); a.askTpl = false; }
    ImGui::PushStyleColor(ImGuiCol_PopupBg, ImVec4(0.06f, 0.07f, 0.09f, 1)); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(22, 16)); ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 10.f);
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("Templates found", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
        const std::string f = absPath(tplOwn(a)); std::error_code ec; const double gb = (double)fs::file_size(f, ec) / 1e9;
        std::string when = "?"; { const auto ft = fs::last_write_time(f, ec); if (!ec) { const auto sc = std::chrono::time_point_cast<std::chrono::system_clock::duration>(ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
            const std::time_t tt = std::chrono::system_clock::to_time_t(sc); char b[64]; std::strftime(b, sizeof b, "%Y-%m-%d %H:%M", std::localtime(&tt)); when = b; } }
        ImGui::TextColored(C_INIT, "The templates of %s are already made.", ptOf(a.frame).c_str());
        ImGui::TextColored(C_DIM, "%s", tplOwn(a).c_str()); ImGui::TextColored(C_DIM, "%.2f GB, %s", gb, when.c_str());
        ImGui::Spacing();
        if (glowBtn(a, "Use them", C_INIT, false, 200, 44)) { useOwnInit(a); a.tplMode = 1; startJob(a, 8); ImGui::CloseCurrentPopup(); }
        tip("no rendering: the template matching reads these templates (the model file of the session is made and compared)");
        ImGui::SameLine(0, 8); if (colorBtn(a, "Make them again", C_INIT, false, false, 200, 44)) { useOwnInit(a); a.tplMode = 0; startJob(a, 8); ImGui::CloseCurrentPopup(); }
        tip("rendered again into a new folder of the session and compared byte by byte with these; the ones in the folder are not changed");
        ImGui::SameLine(0, 8); if (colorBtn(a, "Cancel", C_GREY, false, false, 120, 44)) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    }
    ImGui::PopStyleVar(2); ImGui::PopStyleColor();
}
static void libraryWindow(App& a) {
    if (!a.showLib) return;
    ImGui::SetNextWindowSize(ImVec2(760, 320), ImGuiCond_FirstUseEver); ImGui::SetNextWindowPos(ImVec2(40, 120), ImGuiCond_FirstUseEver);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0.06f, 0.06f, 0.08f, 0.95f)); ImGui::PushStyleColor(ImGuiCol_TitleBg, ImVec4(0.12f, 0.10f, 0.18f, 1));
    ImGui::PushStyleColor(ImGuiCol_TitleBgActive, ImVec4(0.20f, 0.15f, 0.30f, 1));
    const bool open = ImGui::Begin("Pose Library  [Q]", &a.showLib);
    ImGui::PopStyleColor(3);
    if (!open) { ImGui::End(); return; }
    ImGui::Text("Entries: %zu", a.lib.size()); ImGui::SameLine(); ImGui::TextColored(C_DIM, "   frame %s   selected: %s", a.frame.c_str(), a.libSel >= 0 ? a.lib[(size_t)a.libSel].name.c_str() : "none");
    ImGui::TextColored(C_DIM, "The selected entry (green) is shown in the views and saved.  Scale = a: depth in m x a = mm.");
    ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, ImVec4(0.10f, 0.11f, 0.14f, 1));
    if (ImGui::BeginTable("lib", 6, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, std::max(120.f, ImGui::GetContentRegionAvail().y - 40)))) {
        ImGui::TableSetupColumn("#", ImGuiTableColumnFlags_WidthFixed, 28); ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("E (mm)", ImGuiTableColumnFlags_WidthFixed, 80); ImGui::TableSetupColumn("Scale", ImGuiTableColumnFlags_WidthFixed, 80);
        ImGui::TableSetupColumn("Time", ImGuiTableColumnFlags_WidthFixed, 74); ImGui::TableSetupColumn("", ImGuiTableColumnFlags_WidthFixed, 64);
        ImGui::TableHeadersRow();
        for (size_t i = 0; i < a.lib.size(); ++i) {
            const Entry& e = a.lib[i]; const bool cur = (int)i == a.libSel; const bool man = e.kind == "manual";
            ImGui::TableNextRow(); ImGui::TableNextColumn();
            ImGui::PushStyleColor(ImGuiCol_Text, cur ? ImVec4(0.3f, 1.0f, 0.3f, 1) : man ? ImVec4(0.80f, 0.62f, 1.f, 1) : C_TEXT);
            ImGui::Text("%zu", i + 1); ImGui::TableNextColumn(); ImGui::TextUnformatted(e.name.c_str());
            if (!e.note.empty() && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", e.note.c_str());
            ImGui::TableNextColumn(); if (std::isnan(e.E)) ImGui::TextUnformatted("-"); else ImGui::Text("%.4f", e.E);
            ImGui::TableNextColumn(); ImGui::Text("%.4f", e.scale); ImGui::TableNextColumn(); ImGui::TextUnformatted(e.time.c_str());
            ImGui::PopStyleColor();
            ImGui::TableNextColumn(); ImGui::PushID((int)i); if (colorBtn(a, "Apply##lib" + std::to_string(i + 1), C_GREEN, cur, false, 56, 0)) a.libSel = (int)i; ImGui::PopID();
        }
        ImGui::EndTable();
    }
    ImGui::PopStyleColor();
    if (colorBtn(a, "Save library", C_GREY, false, false, 140, 30)) saveLibrary(a);
    ImGui::SameLine(0, 12); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "-> %s/pose_library_<patient>_<frame>.json", a.session.c_str());
    ImGui::End();
}

// ------------------------------------------------------------------------------------------------ views
static void requestView(App& a, zlgl::Fbo& fb, const zlgl::View& v, bool model, const Pose& pose, bool cloud, bool zones, bool lines2d, bool mlines) {
    a.pending.push_back({&fb, v, model, pose, cloud, zones, lines2d, mlines});
}
static void renderPending(App& a) {
    for (const auto& p : a.pending) {
        const zlgl::View& v = p.v; zlgl::Fbo& fb = *p.fb;
        glBindFramebuffer(GL_FRAMEBUFFER, fb.fbo); glViewport(0, 0, fb.w, fb.h);
        glClearColor(0.f, 0.f, 0.f, 1); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        glEnable(GL_BLEND); glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);   // the view stays opaque
        glDisable(GL_DEPTH_TEST); glDisable(GL_CULL_FACE);
        if (v.ar) {
            a.R.image(a.depthMap && a.fd.texDepth.id ? a.fd.texDepth : a.fd.texRgb, 1.f);
            if (p.zones) a.R.image(a.fd.texZones, 0.42f);
        }
        glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LEQUAL);
        if (!v.ar && a.showCamera) {   // the camera: frustum to the frame, placed behind the depth cloud (a backdrop), drawn first
            const double Zb = std::max(20.0, a.fd.dmax * 1000.0 * p.cloudScale * 1.25);
            auto cp = [&](double u, double vv, double* o) { o[0] = (u - a.fd.cx) / a.fd.fx * Zb; o[1] = (vv - a.fd.cy) / a.fd.fy * Zb; o[2] = Zb; };
            double c[4][3]; cp(0, 0, c[0]); cp(a.fd.W, 0, c[1]); cp(a.fd.W, a.fd.H, c[2]); cp(0, a.fd.H, c[3]);
            a.R.imageQuad(v, a.fd.texRgb, c, 0.9f);
            std::vector<float> L; const float col[4] = {0.75f, 0.75f, 0.8f, 0.55f}; const double o[3] = {0, 0, 0};
            for (int k = 0; k < 4; ++k) { zlgl::addThickLine(L, v, {v.toViewer(o), v.toViewer(c[k])}, 1.0f * (float)v.W / std::max(1, fb.w), col);
                zlgl::addThickLine(L, v, {v.toViewer(c[k]), v.toViewer(c[(k + 1) % 4])}, 1.5f * (float)v.W / std::max(1, fb.w), col); }
            a.R.flat(L);
        }
        if (p.cloud && a.fd.nCloud) { Pose cs; cs.s = p.cloudScale; a.R.mesh(v, cs, a.fd.cloud, v.ar ? 0.45f : 1.f, GL_POINTS, a.pointSize); }   // depth x a
        if (p.model && a.md.ok) {
            glDepthMask(GL_TRUE);
            a.R.mesh(v, p.pose, a.md.tri, (v.ar || p.cloud) ? a.modelAlpha : 1.f);   // see-through when the cloud is shown
            if (p.mlines) {
                std::vector<float> L;
                for (int k = 0; k < 3; ++k) for (const auto& path : a.md.paths[k]) {
                    std::vector<std::array<double, 3>> q;
                    for (int vi : path) { if (vi < 0 || 3 * (size_t)vi + 2 >= a.md.V.size()) continue; auto rp = zlgl::mulv(p.pose.R, &a.md.V[3 * (size_t)vi]);
                        double c[3]; for (int j = 0; j < 3; ++j) c[j] = p.pose.s * rp[j] + p.pose.t[j]; q.push_back(v.toViewer(c)); }
                    const float col[4] = {PCOL[k].r, PCOL[k].g, PCOL[k].b, 1.f}; zlgl::addThickLine(L, v, q, 3.0f * (float)v.W / std::max(1, fb.w), col);
                }
                glDepthFunc(GL_LEQUAL); glEnable(GL_POLYGON_OFFSET_FILL); glPolygonOffset(-2, -2); a.R.flat(L); glDisable(GL_POLYGON_OFFSET_FILL);
            }
        }
        if (!v.ar) {
            const double cs = p.cloudScale;
            auto camPt = [&](double u, double vv, double z, double* o) { o[0] = (u - a.fd.cx) / a.fd.fx * z; o[1] = (vv - a.fd.cy) / a.fd.fy * z; o[2] = z; };
            // the lines of the input lifted to 3D with the depth at the scale shown; correspondences: every 4th point to the nearest point of the
            // model curve of the same layer (right ridge - rim R, left ridge - rim L, falciform ligament - falciform), for the layers of arm V
            if (p.lines2d && !a.fd.depth.empty()) {
                std::vector<float> L, C; const int layerPath[5] = {-1, -1, 2, 0, 1};
                std::vector<std::array<double, 3>> curve[3];
                if (p.model && a.md.ok) for (int k = 0; k < 3; ++k) for (const auto& path : a.md.paths[k]) for (int vi : path) {
                    if (vi < 0 || 3 * (size_t)vi + 2 >= a.md.V.size()) continue; auto rp = zlgl::mulv(p.pose.R, &a.md.V[3 * (size_t)vi]);
                    curve[k].push_back({p.pose.s * rp[0] + p.pose.t[0], p.pose.s * rp[1] + p.pose.t[1], p.pose.s * rp[2] + p.pose.t[2]}); }
                for (int k = 0; k < 5; ++k) for (const auto& l : a.fd.lines[k]) {
                    std::vector<std::array<double, 3>> q, cam;
                    for (const auto& pt : l) {
                        const int x = (int)std::lround(pt[0]), y = (int)std::lround(pt[1]); if (x < 0 || y < 0 || x >= a.fd.dW || y >= a.fd.dH) { if (q.size() > 1) { const float col[4] = {LCOL[k].r, LCOL[k].g, LCOL[k].b, 1.f}; zlgl::addThickLine(L, v, q, 2.5f * (float)v.W / std::max(1, fb.w), col); } q.clear(); continue; }
                        const float d = a.fd.depth[(size_t)y * a.fd.dW + x]; if (!(std::isfinite(d) && d > 0)) continue;
                        double P3[3]; camPt(pt[0], pt[1], d * 1000.0 * cs, P3); q.push_back(v.toViewer(P3)); cam.push_back({P3[0], P3[1], P3[2]});
                    }
                    if (q.size() > 1) { const float col[4] = {LCOL[k].r, LCOL[k].g, LCOL[k].b, 1.f}; zlgl::addThickLine(L, v, q, 2.5f * (float)v.W / std::max(1, fb.w), col); }
                    const int pk = layerPath[k];
                    const bool used = pk >= 0 && (pk == 2 ? a.domLayers.find('F') != std::string::npos : pk == 0 ? a.domLayers.find('R') != std::string::npos : a.domLayers.find('L') != std::string::npos);
                    if (a.showCorr && used && !curve[pk].empty()) for (size_t i = 0; i < cam.size(); i += 4) {
                        double best = 1e300; std::array<double, 3> nb{};
                        for (const auto& c3 : curve[pk]) { const double dx = c3[0] - cam[i][0], dy = c3[1] - cam[i][1], dz = c3[2] - cam[i][2], dd = dx * dx + dy * dy + dz * dz; if (dd < best) { best = dd; nb = c3; } }
                        const float col[4] = {0.3f, 1.f, 0.95f, 0.95f}; zlgl::addThickLine(C, v, {v.toViewer(cam[i].data()), v.toViewer(nb.data())}, 1.5f * (float)v.W / std::max(1, fb.w), col);
                    }
                }
                glDisable(GL_DEPTH_TEST); a.R.flat(C); glEnable(GL_DEPTH_TEST); a.R.flat(L);   // the pairs in front, so the short ones stay visible
            }
        }
        if (v.ar && p.lines2d) {   // the 2D lines of the input on the image (always in front)
            std::vector<float> L; glDisable(GL_DEPTH_TEST);
            for (int k = 0; k < 5; ++k) for (const auto& l : a.fd.lines[k]) {
                std::vector<std::array<double, 3>> q; for (const auto& pt : l) q.push_back({(pt[0] - v.cx) / v.fx * 1000.0, (pt[1] - v.cy) / v.fy * 1000.0, 1000.0});
                const float col[4] = {LCOL[k].r, LCOL[k].g, LCOL[k].b, 1.f}; zlgl::addThickLine(L, v, q, 3.0f * (float)v.W / std::max(1, fb.w), col);
            }
            a.R.flat(L);
        }
        glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND);
    }
    a.pending.clear();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}
// a 3D view item of a given width (16:9 of the image); returns the screen rect. Mouse: left drag orbit, right drag pan, wheel dolly (A off).
static ImRect viewItem(App& a, const std::string& name, zlgl::Fbo& fb, float w, float h) {
    const float ar = a.fd.W > 0 ? (float)a.fd.W / a.fd.H : 16.f / 9.f;
    float vw = w, vh = w / ar; if (vh > h) { vh = h; vw = h * ar; }
    fb.ensure(std::max(16, (int)vw), std::max(16, (int)vh));
    const ImVec2 p0 = ImGui::GetCursorScreenPos();
    ImGui::Image((ImTextureID)(intptr_t)fb.col, ImVec2(vw, vh));
    ImGui::SetCursorScreenPos(p0); ImGui::InvisibleButton(name.c_str(), ImVec2(vw, vh), ImGuiButtonFlags_MouseButtonLeft | ImGuiButtonFlags_MouseButtonRight);
    track(a, name);
    return ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
}
static void orbitInput(App& a, zlgl::View& v) {
    if (v.ar) return;
    ImGuiIO& io = ImGui::GetIO(); const double dist = std::sqrt(v.target[0] * v.target[0] + v.target[1] * v.target[1] + v.target[2] * v.target[2]) + 1.0;
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) { v.yaw -= io.MouseDelta.x * 0.006; v.pitch = std::max(-1.5, std::min(1.5, v.pitch + io.MouseDelta.y * 0.006)); }
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Right)) { v.shift[0] += io.MouseDelta.x * dist / v.fx * 1.5; v.shift[1] += io.MouseDelta.y * dist / v.fy * 1.5; }
    if (ImGui::IsItemHovered() && io.MouseWheel != 0) v.shift[2] -= io.MouseWheel * 0.08 * dist;
}
static void defaultOrbit(App& a) { a.view.yaw = 0.55; a.view.pitch = -0.30; a.view.shift[0] = a.view.shift[1] = 0; a.view.shift[2] = 0.35 * a.view.target[2]; }

// ------------------------------------------------------------------------------------------------ jobs (the same commands as the CLI)
static void startJob(App& a, int what) {
    if (a.running.load()) return;
    a.jobT0 = ImGui::GetTime();
    a.running = what; if (a.worker.joinable()) a.worker.join();
    const std::string in = a.input, dep = a.depth, arm = a.arm, fr = a.frame, grp = groupOf(a, a.frame), dir = rowDir(a), pt = ptOf(a.frame), f6 = f6Of(a.frame);
    const int seed = a.seed;
    struct J { std::string selectFile, posesFile, modelFile, tplFile; std::vector<std::string> groupFrames; } I{a.in.selectFile, a.in.posesFile, a.in.modelFile, a.in.tplFile, a.in.groupFrames};
    const std::string ds = dsOf(a), lines = linesOf(a), sinit = sesInit(a), wroot = workInitRoot(a), ppaper = paperPoses(a), tplRef = (a.tplDir.empty() ? wroot + "/tpl" : a.tplDir) + "/tpl_" + pt + ".bin";
    const bool own = a.ownInit; const int tplMode = a.tplMode; const std::string tplHere = tplOwn(a);
    std::vector<std::string> srcCmd;   // job 9: an input set from your own files
    if (what == 9) { srcCmd = {a.exe, "source", "--root", a.session + "/source", "--set", "own", "--pt", a.srcPt, "--camera", a.srcCamera, "--model", a.srcModel, "--labels", a.srcLabels};
        for (size_t i = 0; i < a.srcImages.size(); ++i) { srcCmd.push_back("--image"); srcCmd.push_back(a.srcImages[i]);
            if (i < a.srcAnns.size()) { srcCmd.push_back("--annotation"); srcCmd.push_back(a.srcAnns[i]); } if (i < a.srcDepths.size()) { srcCmd.push_back("--depth"); srcCmd.push_back(a.srcDepths[i]); } } }
    a.worker = std::thread([&a, what, in, dep, arm, fr, grp, dir, pt, f6, seed, I, ds, lines, sinit, wroot, ppaper, tplRef, own, tplMode, tplHere, srcCmd]() {
        const std::string R = p2WorkRoot(), exe = a.exe;
        if (what == 9) {   // zlreg source: the input set "own" in <session>/source
            std::string c; for (size_t i = 2; i + 1 < srcCmd.size(); i += 2) c += " " + srcCmd[i] + " " + fs::path(srcCmd[i + 1]).filename().string();
            logMsg(a, "start: zlreg source" + c);
            const int rc = runCli(srcCmd, R + "/" + a.session + "/source/console_source.txt");
            { std::lock_guard<std::mutex> g(a.lk); a.srcMsg = rc == 0 ? "the input set is built" : "zlreg source failed (rc " + std::to_string(rc) + "), see " + a.session + "/source/console_source.txt"; }
            logMsg(a, rc == 0 ? std::string("zlreg source done: ") + std::to_string(std::count(srcCmd.begin(), srcCmd.end(), std::string("--image"))) + " frames" : a.srcMsg);
            if (rc != 0) { a.running = -99; return; }
        } else if (what == 8) {   // the templates of the patient: zlreg init model (always, into <session>/init), then zlreg init render (OpenGL 4.5) or the templates already made
            const std::string model = sinit + "/model/model_" + pt + ".bin";
            fs::create_directories(R + "/" + sinit + "/model");
            int rc = 0; std::string res, made;
            if (!exists(R + "/" + model)) { logMsg(a, "start: zlreg init model --ds " + ds + " --pt " + pt + " --out " + model);
                rc = runCli({exe, "init", "model", "--ds", ds, "--pt", pt, "--out", model}, R + "/" + sinit + "/console_model_" + pt + ".txt"); }
            auto A = [&](const std::string& q) { return fs::path(q).is_absolute() ? q : R + "/" + q; };
            if (rc == 0 && tplMode == 0) {   // make them: into the folder, or next to the templates that are there already (they are not touched)
                made = exists(A(tplHere)) ? sinit + "/tpl_made_" + stamp("%H%M%S") + "/tpl_" + pt + ".bin" : tplHere;
                fs::create_directories(fs::path(A(made)).parent_path());
                logMsg(a, "start: zlreg init render --model " + model + " --out " + made);
                { std::lock_guard<std::mutex> g(a.lk); a.tplMsg = "rendering the 14,742 templates ..."; }
                rc = runCli({exe, "init", "render", "--model", model, "--out", A(made)}, R + "/" + sinit + "/console_render_" + pt + ".txt");
            }
            if (rc != 0) res = "template generation failed (rc " + std::to_string(rc) + "), see " + sinit + "/console_*.txt";
            else {
                { std::lock_guard<std::mutex> g(a.lk); a.tplMsg = "comparing with the paper's files ..."; }
                auto say = [](int x) { return x == 1 ? std::string("same bytes as the paper's") : x == 0 ? std::string("DIFFERENT from the paper's") : std::string("no paper file to compare"); };
                const int m = sameBytes(R + "/" + model, R + "/" + wroot + "/model/model_" + pt + ".bin");
                if (tplMode == 1) res = "templates of " + pt + ": the ones in " + fs::path(tplHere).parent_path().generic_string() + " (not made again). model: " + say(m);
                else {
                    const bool beside = made != tplHere;   // made next to existing templates: compare with them, keep one
                    const int tq = sameBytes(A(made), beside ? A(tplHere) : A(tplRef));
                    if (beside && tq == 1) { std::error_code ec; fs::remove(A(made), ec); fs::remove(fs::path(A(made)).parent_path(), ec);
                        res = "templates of " + pt + " made again: the same bytes as the ones in the folder (the new copy was removed). model: " + say(m); }
                    else if (beside) { std::lock_guard<std::mutex> g(a.lk); a.tplFolder = fs::path(made).parent_path().generic_string();
                        res = "templates of " + pt + " made again: DIFFERENT from the ones in the folder; the new ones are used (" + made + "). model: " + say(m); }
                    else res = "templates of " + pt + " made. model: " + say(m) + "; templates: " + say(tq);
                }
            }
            { std::lock_guard<std::mutex> g(a.lk); a.tplMsg = res; }
            logMsg(a, res);
        } else if (what == 1) {   // template matching of the group (init score + init select), the poses file, then the comparison with the paper's initial poses
            std::string frames; for (auto& f : I.groupFrames) frames += (frames.empty() ? "" : ",") + f;
            const std::string od = own ? sinit : a.session + "/init_" + grp, sd = own ? od + "/score/" + in : od + "/score", pd = own ? od + "/place/" + in : od + "/place";
            logMsg(a, "start: zlreg init score / select for group " + grp + " (" + std::to_string(I.groupFrames.size()) + " frames)");
            { std::lock_guard<std::mutex> g(a.lk); a.initCheck = "template matching: scoring the 14,742 templates on " + std::to_string(I.groupFrames.size()) + " frames ..."; }
            int rc = runCli({exe, "init", "score", "--model", I.modelFile, "--tpl", I.tplFile, "--ds", ds, "--lines", lines, "--set", in, "--pt", pt,
                             "--frames", frames, "--out", sd, "--threads", std::to_string(std::max(1u, std::thread::hardware_concurrency()))}, R + "/" + od + "/console_score_" + grp + ".txt");
            if (rc == 0) rc = runCli({exe, "init", "select", "--model", I.modelFile, "--tpl", I.tplFile, "--scores", sd, "--set", in, "--group", grp,
                                      "--frames", frames, "--ds", ds, "--out", pd}, R + "/" + od + "/console_select_" + grp + ".txt");
            std::string res;
            if (rc != 0) res = "template matching failed (rc " + std::to_string(rc) + "), see " + od + "/console_*.txt";
            else try {
                const V mine = pj::parse(readFile(R + "/" + pd + "/init_" + in + "_" + grp + ".json"));
                if (own) {   // the poses file of the patient (as python/init_poses.py writes it): the frames of this group added
                    const std::string pf = R + "/" + od + "/poses/" + in + "/refinecand_" + pt + "_outline_poses.json";
                    V doc; try { doc = pj::parse(readFile(pf)); } catch (...) { doc = V::obj(); doc.set("format", V::str("classmatch-candidates")); doc.set("version", V::integer(1));
                        doc.set("patient", V::str(pt)); doc.set("set", V::str(in));
                        doc.set("note", V::str("initial poses: one template per frame group, square size and centre per frame; p_cam = R p_model + t (mm)")); doc.set("frames", V::obj()); }
                    V fr = *doc.get("frames"); for (auto& f : I.groupFrames) fr.set(f, *mine.get("frames")->get(f));
                    std::sort(fr.o.begin(), fr.o.end(), [](const std::pair<std::string, V>& x, const std::pair<std::string, V>& y) { return x.first < y.first; });
                    doc.set("frames", fr); fs::create_directories(fs::path(pf).parent_path()); std::ofstream o(pf, std::ios::binary); o << pj::dump(doc, 1, false) << "\n";
                }
                if (!exists(R + "/" + ppaper)) throw std::runtime_error("no paper poses for this input set (" + ppaper + ")");
                const V paper = pj::parse(readFile(R + "/" + ppaper));
                const V ms = pj::parse(readFile(R + "/" + pd + "/select_" + in + "_" + grp + ".json"));
                int same = 0, n = 0;
                for (auto& f : I.groupFrames) { ++n; const V& x = mine.get("frames")->get(f)->a[0]; const V& y = paper.get("frames")->get(f)->a[0];
                    bool eq = true; for (int i = 0; i < 3; ++i) { eq &= x.get("t")->a[(size_t)i].num() == y.get("t")->a[(size_t)i].num(); for (int j = 0; j < 3; ++j) eq &= x.get("R")->a[(size_t)i].a[(size_t)j].num() == y.get("R")->a[(size_t)i].a[(size_t)j].num(); }
                    same += eq; }
                std::string pt0 = "?"; try { const std::string ws = exists(R + "/" + wroot + "/place/" + in) ? in : std::string("hand");
                    const V ps = pj::parse(readFile(R + "/" + wroot + "/place/" + ws + "/select_" + ws + "_" + grp + ".json")); pt0 = std::to_string(ps.get("chosen")->get("template")->i); } catch (...) {}
                res = fmt("template matching done: chosen template %lld (paper %s); initial poses equal to the paper's: %d / %d frames",
                          ms.get("chosen")->get("template")->i, pt0.c_str(), same, n);
            } catch (const std::exception& e) { res = std::string("template matching done; comparison with the paper failed: ") + e.what(); }
            { std::lock_guard<std::mutex> g(a.lk); a.initCheck = res; }
            logMsg(a, res);
        } else if (what == 2) {
            std::vector<std::string> c = {exe, "row", "ag", "--paths", a.pathsFile, "--input", in, "--depth", dep, "--group", grp, "--out", dir, "--jobs", "4", "--reuse"};
            logMsg(a, "start: zlreg row ag --input " + in + " --depth " + dep + " --group " + grp + " --out " + dir);
            const int rc = runCli(c, R + "/" + dir + "/gui_console_ag_" + grp + "_" + stamp("%H%M%S") + ".txt");
            logMsg(a, "a_g of group " + grp + ": rc " + std::to_string(rc));
        } else if (what == 3 || what == 5 || what == 7) {
            const std::string out = a.runDir, slog = a.searchDir, gate = a.gateDir;
            std::vector<std::string> c = {exe, "row", "reg", "--paths", a.pathsFile, "--input", in, "--depth", dep, "--arm", arm, "--frame", fr, "--out", out, "--seed", std::to_string(seed),
                                          "--search-log", slog};
            if (what == 5) { c.push_back("--search-gate"); c.push_back(gate); }
            if (what == 7) { c.push_back("--init-file"); c.push_back(a.manInitFile); c.push_back("--a-group-value"); c.push_back(a.manScaleArg); }   // manual
            logMsg(a, std::string(what == 5 ? "start (one search per Ctrl+G): " : "start: ") + "zlreg row reg --input " + in + " --depth " + dep + " --arm " + arm + " --frame " + fr +
                      " --seed " + std::to_string(seed) + " --out " + out);
            const int rc = runCli(c, R + "/" + out + "/gui_console_reg_" + pt + "_" + f6 + "_" + stamp("%H%M%S") + ".txt");
            logMsg(a, "registration rc " + std::to_string(rc));
        }
        a.running = -what;
    });
}
static void readAg(App& a);
// the results of the session in one file: <session>/results.csv, one line per record (frame_<patient>_<frame>.json) of the session's folders;
// with a reference folder (--ref, or typed in the window): the record of the same frame there, and the largest differences of R and t
static void saveResults(App& a, bool popup = false) {
    const std::string R = p2WorkRoot(), S = R + "/" + a.session;
    std::vector<std::string> rows; rows.push_back("record,frame,input,arm,depth,seed,init,a_g,sigma_total,a,E_cloud_first_mm,E_cloud_last_mm,t_x,t_y,t_z,"
        "R00,R01,R02,R10,R11,R12,R20,R21,R22,rc,seconds,reference,max_abs_dR,max_abs_dt_mm,same_pose");
    std::vector<fs::path> recs; std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(S, ec); it != fs::recursive_directory_iterator(); it.increment(ec)) {
        const std::string n = it->path().filename().string(); if (it->is_regular_file() && n.rfind("frame_", 0) == 0 && n.size() > 5 && n.substr(n.size() - 5) == ".json") recs.push_back(it->path()); }
    std::sort(recs.begin(), recs.end());
    a.results.clear(); int same = 0, cmp = 0;
    for (const fs::path& f : recs) try {
        const V j = pj::parse(readFile(f.string())); if (!j.get("final_pose")) continue;
        auto num = [](const V* v) { return v && v->isNum() ? fmt("%.10g", v->num()) : std::string(""); };
        const V* st = j.get("settings"); const V* rs = j.get("result"); const V* fp = j.get("final_pose"); const V* ag = j.get("a_g");
        const double agv = ag && ag->get("a_g") ? ag->get("a_g")->num() : kNaN, sg = rs && rs->get("sigma_total") ? rs->get("sigma_total")->num() : kNaN;
        const V* ea = rs ? rs->get("e_acc_mm") : nullptr;
        std::string l = fs::relative(f, R, ec).generic_string() + "," + str(j.get("frame")) + "," + (st ? str(st->get("input")) + "," + str(st->get("arm")) + "," + str(st->get("depth")) + "," + num(st->get("seed")) + "," + str(st->get("init")) : ",,,,") +
            "," + num(ag ? ag->get("a_g") : nullptr) + "," + num(rs ? rs->get("sigma_total") : nullptr) + "," + (sg > 0 ? fmt("%.10g", agv / sg) : std::string("")) +
            "," + num(ea ? ea->get("first_before") : nullptr) + "," + num(ea ? ea->get("last_kept") : nullptr);
        for (int k = 0; k < 3; ++k) l += "," + num(&fp->get("t")->a[(size_t)k]);
        for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) l += "," + num(&fp->get("R")->a[(size_t)r].a[(size_t)c]);
        l += "," + num(j.get("rc")) + "," + num(j.get("seconds"));
        std::string ref, dR, dt, eq;
        if (!a.refDir.empty()) {   // the record of the same frame with the same settings, in the reference folder or one folder below it
            std::string key = f.filename().string(); key = key.substr(6, key.size() - 11);   // frame_<patient>_<frame>.json -> <patient>_<frame>
            const fs::path base = fs::path(a.refDir).is_absolute() ? fs::path(a.refDir) : fs::path(R) / a.refDir;
            std::vector<fs::path> dirs{base}; for (auto it = fs::directory_iterator(base, ec); it != fs::directory_iterator(); it.increment(ec)) if (it->is_directory(ec)) dirs.push_back(it->path());
            // your own input (zlreg source): the names of the input set and of the depth are its own, so they are not compared; of the records
            // with the other settings equal, the one with the closest pose is the reference (it tells which run of the folder it equals)
            const bool ownIn = st && str(st->get("input")) == "own";
            fs::path hit; int seen = 0; double best = 1e300;
            for (const fs::path& d : dirs) for (const char* pre : {"frame_", "r6_"}) {
                const fs::path c = d / (std::string(pre) + key + ".json"); if ((!ownIn && !hit.empty()) || !fs::is_regular_file(c, ec)) continue;
                try { const V q = pj::parse(readFile(c.string())); const V* qs = q.get("settings"); ++seen; bool same = st && qs && q.get("final_pose");
                    if (same) for (const auto& kv : st->o) {
                        if (ownIn && (kv.first == "input" || kv.first == "input_name" || kv.first == "init" || kv.first == "depth")) continue;
                        const V* x = qs->get(kv.first); if (!x || pj::dump(*x, 0, false) != pj::dump(kv.second, 0, false)) { same = false; break; } }
                    if (!same) continue;
                    if (!ownIn) { hit = c; continue; }
                    const V* qp = q.get("final_pose"); double m = 0;
                    for (int r = 0; r < 3; ++r) { m = std::max(m, std::fabs(fp->get("t")->a[(size_t)r].num() - qp->get("t")->a[(size_t)r].num()));
                        for (int k2 = 0; k2 < 3; ++k2) m = std::max(m, std::fabs(fp->get("R")->a[(size_t)r].a[(size_t)k2].num() - qp->get("R")->a[(size_t)r].a[(size_t)k2].num())); }
                    if (m < best) { best = m; hit = c; } } catch (...) {}
            }
            if (!hit.empty()) {
                const V q = pj::parse(readFile(hit.string())); const V* qp = q.get("final_pose"); double mr = 0, mt = 0;
                for (int r = 0; r < 3; ++r) { mt = std::max(mt, std::fabs(fp->get("t")->a[(size_t)r].num() - qp->get("t")->a[(size_t)r].num()));
                    for (int c = 0; c < 3; ++c) mr = std::max(mr, std::fabs(fp->get("R")->a[(size_t)r].a[(size_t)c].num() - qp->get("R")->a[(size_t)r].a[(size_t)c].num())); }
                ref = hit.generic_string(); dR = fmt("%.3g", mr); dt = fmt("%.3g", mt); eq = (mr == 0 && mt == 0) ? "yes" : "no"; ++cmp; same += mr == 0 && mt == 0;
            } else ref = seen ? "(no record with the same settings)" : "(none)";
        }
        l += "," + ref + "," + dR + "," + dt + "," + eq; rows.push_back(l);
        a.results.push_back(str(j.get("frame")) + "  " + fs::path(f).parent_path().filename().string() + (eq.empty() ? (a.refDir.empty() ? "" : "  " + ref) :
            (eq == "yes" ? "  = reference" : "  differs from the reference") + std::string("  (") + fs::path(ref).parent_path().filename().string() + ")"));
    } catch (...) {}
    std::ofstream o(S + "/results.csv", std::ios::binary); for (auto& r : rows) o << r << "\n";
    logMsg(a, fmt("results: %zu records -> %s/results.csv", rows.size() - 1, a.session.c_str()) + (a.refDir.empty() ? "" : fmt("; the same pose as the reference: %d / %d", same, cmp)));
    a.savedFile = S + "/results.csv"; std::replace(a.savedFile.begin(), a.savedFile.end(), char(92), char(47));
    a.savedSummary = fmt("%zu record(s)", rows.size() - 1) + (a.refDir.empty() ? std::string("; no reference folder given") : fmt("; the same pose as the reference: %d / %d", same, cmp));
    if (popup) a.askSaved = true;
}
static void jobDone(App& a, int what) {
    if (what == 2) readAg(a);
    if (what == 1 && a.ownInit) { loadInit(a); if (a.in.ok) { a.initStage = 0; a.stepSeen = 0; doTemplate(a); } }
    if (what == 8) { loadInit(a); a.initStage = 0; a.stepSeen = 0; }   // the initial pose now comes from the session's own files
    if (what == 9) addOwnInput(a, a.srcPt, (int)a.srcImages.size());
    if (what == 3 || what == 5 || what == 7) {
        if (a.runDir.empty()) a.runDir = rowDir(a);
        const std::string p = p2WorkRoot() + "/" + a.runDir + "/frame_" + ptOf(a.frame) + "_" + f6Of(a.frame) + ".json";
        try {
            a.regSum = pj::parse(readFile(p)); a.haveReg = true;
            if (const V* fp = a.regSum.get("final_pose")) {
                Entry e; e.kind = what == 7 ? "manual" : "registration";
                e.name = what == 7 ? "MANUAL: registration from the manual pose" : what == 5 ? "Registration record (Ctrl+G run, = press 20)" : "Registration (paper, 20 searches)"; e.time = stamp("%H:%M:%S"); readPose(*fp, e.pose);
                if (const V* r = a.regSum.get("result")) if (const V* ea = r->get("e_acc_mm")) if (const V* lk = ea->get("last_kept")) e.E = lk->num();
                if (!a.searches.empty() && std::isfinite(a.searches.back().eKept)) e.E = a.searches.back().eKept;   // E of the keep decision (cloud + lines)
                // the scale a of the depth cloud: a_g / sigma_total of the run (the registered pose belongs to the cloud scaled by a)
                if (const V* r = a.regSum.get("result")) if (const V* sg = r->get("sigma_total")) if (const V* ag = a.regSum.get("a_g")) if (const V* agv = ag->get("a_g"))
                    if (sg->isNum() && sg->num() > 0) e.scale = agv->num() / sg->num();
                e.note = "zlreg row reg with the paper's settings (" + rowName(a) + "); record " + a.runDir + "/frame_" + ptOf(a.frame) + "_" + f6Of(a.frame) + ".json";
                addEntry(a, e);
            }
        } catch (...) { a.regMsg = "no record " + p; }
        refreshThumbs(a); saveResults(a);
    }
}

// ------------------------------------------------------------------------------------------------ the registration, search by search
static void readAg(App& a) {
    a.agGroup = a.a0Frame = kNaN; a.agFile = rowDir(a) + "/ag/ag_" + groupOf(a, a.frame) + ".json";
    try {
        const V j = pj::parse(readFile(p2WorkRoot() + "/" + a.agFile)); a.agGroup = j.get("a_g")->num();
        for (const V& f : j.get("frames")->a) if (f.get("frame")->s == f6Of(a.frame) && f.get("a0")->isNum()) a.a0Frame = f.get("a0")->num();
    } catch (...) {}
    for (Entry& e : a.lib) if (e.kind == "initial") { e.scale = std::isnan(a.agGroup) ? 1.0 : a.agGroup;   // the registration starts from the initial pose with the depth at a_g
        if (!std::isnan(a.agGroup)) e.note = "the paper's initial pose; the depth at a_g of the group (the start of the registration)"; }
}
static void startRun(App& a, int mode) {   // 3 = all 20 searches (the paper's run), 5 = one search per Ctrl+G
    if (a.running.load()) return;
    readAg(a);
    if (std::isnan(a.agGroup)) { logMsg(a, "compute a_g of the group first (sidebar: Compute a_g of the group)"); return; }
    const std::string key = ptOf(a.frame) + "_" + f6Of(a.frame);
    if (mode == 3) a.runDir = rowDir(a);
    else {   // a folder of its own, with a copy of the group's a_g file (zlreg row reg reads it from <out>/ag)
        a.runDir = rowDir(a) + "_ctrlG_" + stamp("%H%M%S");
        const std::string ag = p2WorkRoot() + "/" + a.runDir + "/ag/" + fs::path(a.agFile).filename().string();
        fs::create_directories(fs::path(ag).parent_path()); std::error_code ec; fs::copy_file(p2WorkRoot() + "/" + a.agFile, ag, ec);
    }
    if (exists(p2WorkRoot() + "/" + a.runDir + "/frame_" + key + ".json")) { logMsg(a, "this frame is already registered in " + a.runDir); return; }
    a.searchDir = a.runDir + "/searches/" + key; a.gateDir = a.runDir + "/gate/" + key;
    a.searches.clear(); a.shown = -1; a.follow = true; a.playing = false; a.pressed = 0; a.runMode = mode; a.queuedPress = false; a.runManual = false;
    a.sessionsN = (int)a.paths.get("sessions")->i;
    startJob(a, mode); a.step = 5;
}
static void pressCtrlG(App& a) {
    if (a.runMode != 5 || a.running.load() != 5) { startRun(a, 5); if (a.runMode != 5 || a.running.load() != 5) return; }
    if (a.pressed >= a.sessionsN) { logMsg(a, "all searches are done"); return; }
    if ((int)a.searches.size() < a.pressed + 1) { a.queuedPress = true; return; }   // the run is not ready yet: the press waits (see pollSearches)
    const std::string go = p2WorkRoot() + "/" + a.gateDir + "/go_" + std::to_string(a.pressed + 1);
    fs::create_directories(fs::path(go).parent_path()); std::ofstream(go) << "go\n";
    ++a.pressed; a.follow = true; logMsg(a, fmt("Ctrl+G: search %d / %d", a.pressed, a.sessionsN));
}
static void stopRun(App& a) {
    if (a.gateDir.empty() || a.running.load() != 5) return;
    const std::string st = p2WorkRoot() + "/" + a.gateDir + "/stop"; fs::create_directories(fs::path(st).parent_path()); std::ofstream(st) << "stop\n";
}
static void pollSearches(App& a) {
    if (a.searchDir.empty()) return;
    for (;;) {
        const std::string p = p2WorkRoot() + "/" + a.searchDir + "/search_" + std::to_string(a.searches.size()) + ".json";
        if (!exists(p)) return;
        Search s; try {
            const V j = pj::parse(readFile(p)); s.k = (int)j.get("search")->i;
            auto num = [&](const char* k) { const V* v = j.get(k); return v && v->isNum() ? v->num() : kNaN; };
            s.accBefore = num("e_acc_before_mm"); s.accAfter = num("e_acc_after_mm"); s.accKept = num("e_acc_kept_mm"); s.lineBefore = num("line_before_mm"); s.lineKept = num("line_kept_mm");
            const bool tot = j.get("e_before_mm") != nullptr;   // arm V: E = cloud + lines; arm S1: E = the cloud term
            s.eBefore = tot ? num("e_before_mm") : s.accBefore; s.eAfter = tot ? num("e_after_mm") : s.accAfter; s.eKept = tot ? num("e_kept_mm") : s.accKept;
            s.a = num("a"); s.sigma = num("sigma_total"); s.seconds = num("seconds");
            if (const V* v = j.get("accepted")) s.accepted = v->b; if (const V* v = j.get("improved")) s.improved = v->b;
            if (j.get("R") && j.get("t")) { readPose(j, s.pose); s.hasPose = true; }
        } catch (...) { return; }
        a.searches.push_back(s);
        if (a.follow) a.shown = (int)a.searches.size() - 1;
        if (a.queuedPress && (int)a.searches.size() >= a.pressed + 1) { a.queuedPress = false; pressCtrlG(a); }
        if (a.runMode == 5 && s.k >= 1) {   // every Ctrl+G press goes to the Pose Library
            Entry e; e.kind = "ctrlG"; e.name = fmt("Ctrl+G %d / %d  (%s)", s.k, a.sessionsN, s.accepted ? "kept" : "not kept"); e.time = stamp("%H:%M:%S");
            e.E = s.eKept; e.scale = s.a; e.pose = s.pose;
            e.note = fmt("search %d: E %.4f -> %.4f mm, %s", s.k, s.eBefore, s.eAfter, s.accepted ? "kept (E decreased)" : "not kept (E did not decrease; the pose stays)"); addEntry(a, e);
        }
    }
}
// the 3D view of a pose with the depth cloud at the scale a of that pose (mm = depth in m x a); a = 1 draws the depth as predicted
static ImRect sceneView(App& a, const std::string& name, zlgl::Fbo& fb, float W, float H, bool model, const Pose& pose, double a_mmPerM, bool orbit = true) {
    const ImRect r = viewItem(a, name, fb, W, H); if (orbit) orbitInput(a, a.view);
    requestView(a, fb, a.view, model && a.showModel, pose, a.showCloud, a.showZones && a.view.ar, a.showLines, a.showModelLines);
    const double cs = a_mmPerM == 1.0 || std::isnan(a_mmPerM) ? 1.0 : a_mmPerM / 1000.0; a.pending.back().cloudScale = cs;   // the cloud is in mm = depth m x 1000
    if (cs != a.viewScale) { a.viewScale = cs; for (int k = 0; k < 3; ++k) a.view.target[k] = a.fd.cen[k] * cs; a.view.shift[0] = a.view.shift[1] = 0; a.view.shift[2] = 0.35 * a.view.target[2]; }
    return r;
}
static void ePlot(App& a, float w, float h) {
    ImDrawList* dl = ImGui::GetWindowDrawList(); const ImVec2 o = ImGui::GetCursorScreenPos();
    ImGui::InvisibleButton("eplot", ImVec2(w, h)); track(a, "eplot");
    dl->AddRectFilled(o, ImVec2(o.x + w, o.y + h), IM_COL32(12, 14, 20, 255), 6.f); dl->AddRect(o, ImVec2(o.x + w, o.y + h), u32(C_MUTED), 6.f);
    double lo = 1e9, hi = -1e9;
    for (const Search& s : a.searches) for (double v : {s.eBefore, s.eAfter, s.eKept}) if (std::isfinite(v)) { lo = std::min(lo, v); hi = std::max(hi, v); }
    const float L = 46, Rm = 10, T = 10, B = 26; const int N = a.sessionsN;
    dl->AddText(ImVec2(o.x + 4, o.y + h - 20), IM_COL32(170, 170, 180, 255), "search ->");
    if (!(hi > lo)) { dl->AddText(ImVec2(o.x + L, o.y + h / 2 - 8), IM_COL32(170, 170, 180, 255), "E (mm) of every search appears here"); return; }
    const double pad = 0.08 * (hi - lo); lo -= pad; hi += pad;
    auto X = [&](double k) { return o.x + L + (float)(k / N) * (w - L - Rm); };
    auto Y = [&](double e) { return o.y + T + (float)((hi - e) / (hi - lo)) * (h - T - B); };
    for (int g = 0; g <= 4; ++g) { const double e = lo + (hi - lo) * g / 4; dl->AddLine(ImVec2(o.x + L, Y(e)), ImVec2(o.x + w - Rm, Y(e)), IM_COL32(50, 52, 60, 255));
        dl->AddText(ImVec2(o.x + 4, Y(e) - 8), IM_COL32(170, 170, 180, 255), fmt("%.2f", e).c_str()); }
    for (int k = 0; k <= N; k += 5) dl->AddText(ImVec2(X(k) - 6, o.y + h - 20), IM_COL32(170, 170, 180, 255), std::to_string(k).c_str());
    // the kept E as a step line (from E before search 1), the E of every search as a dot: green = kept, red = not kept
    double prev = kNaN;
    for (const Search& s : a.searches) {
        if (s.k == 0) continue;
        if (std::isnan(prev)) prev = s.eBefore;
        dl->AddLine(ImVec2(X(s.k - 1), Y(prev)), ImVec2(X(s.k), Y(prev)), IM_COL32(230, 230, 230, 255), 2); dl->AddLine(ImVec2(X(s.k), Y(prev)), ImVec2(X(s.k), Y(s.eKept)), IM_COL32(230, 230, 230, 255), 2);
        prev = s.eKept;
        if (s.accepted) dl->AddCircleFilled(ImVec2(X(s.k), Y(s.eAfter)), 5, u32(C_GREEN));
        else dl->AddCircle(ImVec2(X(s.k), Y(s.eAfter)), 5, u32(C_RED), 0, 2);
    }
    if (a.shown >= 0 && a.shown < (int)a.searches.size()) dl->AddLine(ImVec2(X(a.searches[(size_t)a.shown].k), o.y + T), ImVec2(X(a.searches[(size_t)a.shown].k), o.y + h - B), u32(C_REG, 0.8f), 1);
    dl->AddText(ImVec2(o.x + L + 6, o.y + T), IM_COL32(200, 200, 210, 255), "E (mm)   white: kept E   green: kept   red: not kept");
}
static void stepRegistration(App& a, float W, float H) {
    if (a.runManual) { banner("##manrun", C_MAN, "MANUAL run - started from a manual pose and scale, not the paper's settings (" + a.runDir + ")"); H -= ImGui::GetItemRectSize().y + 6; }
    const float RW = 440, PW = RW + 28, VW = W - PW - 14;
    const Search* s = (a.shown >= 0 && a.shown < (int)a.searches.size()) ? &a.searches[(size_t)a.shown] : nullptr;
    ImGui::BeginGroup();
    Pose pose; bool model = false; double sc = 1.0; std::string what;
    if (s && s->hasPose) { pose = s->pose; model = true; sc = s->a; what = s->k == 0 ? "initial pose, depth at a_g" : fmt("after search %d", s->k); }
    else if (a.in.havePose) { pose = a.in.after; model = true; sc = std::isnan(a.agGroup) ? 1.0 : a.agGroup; what = std::isnan(a.agGroup) ? "initial pose (depth as predicted: compute a_g first)" : "initial pose, depth at a_g"; }
    const ImRect r = sceneView(a, "view:reg", a.fbMain, VW, H - 4, model, pose, sc);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    tag(dl, ImVec2(r.Min.x + 18, r.Min.y + 16), u32(C_GREEN), what);
    if (!std::isnan(sc) && sc != 1.0) tag(dl, ImVec2(r.Min.x + 18, r.Min.y + 48), IM_COL32(255, 210, 120, 255), fmt("depth: mm = m x a, a = %.4f", sc));
    tag(dl, ImVec2(r.Min.x + 18, r.Max.y - 34), IM_COL32(255, 255, 255, 220), a.view.ar ? "camera view (A)" : "3D view: drag to orbit (A: camera view)");
    ImGui::EndGroup(); ImGui::SameLine(0, 14);
    beginPanel("##regpanel", ImVec2(PW, H - 4));
    ImGui::TextColored(C_REG, "REGISTRATION"); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  the paper's settings");
    ImGui::Spacing();
    infoRow("a0 of this frame", std::isnan(a.a0Frame) ? "-" : fmt("%.4f", a.a0Frame));
    infoRow("a_g of the group", std::isnan(a.agGroup) ? "-  (sidebar: Compute a_g)" : fmt("%.4f", a.agGroup), std::isnan(a.agGroup) ? C_DIM : C_REG);
    ImGui::Spacing();
    const bool busy = a.running.load() > 0, ctrlRun = a.runMode == 5 && a.running.load() == 5;
    if (glowBtn(a, "Run all 20 searches (paper)", C_REG, busy, RW, 48, IC_AXES)) startRun(a, 3);
    if (glowBtn(a, ctrlRun ? "Next search  [Ctrl+G]" : "Search by search  [Ctrl+G]", C_REG, busy && !ctrlRun, RW, 48, IC_STEP)) pressCtrlG(a);
    if (ctrlRun) { if (colorBtn(a, "Stop the Ctrl+G run", C_RED, false, false, RW, 32)) stopRun(a); }
    ImGui::Spacing();
    const int done = std::max(0, (int)a.searches.size() - 1);
    if (a.runMode == 5) infoRow("Ctrl+G presses", fmt("%d / %d", a.pressed, a.sessionsN), C_REG);
    if (a.runMode == 3 || a.runMode == 5 || a.runMode == 7) progressRow(a.running.load() ? "searches done (running)" : "searches done", done, a.sessionsN, a.runMode == 7 ? C_MAN : C_REG);
    if (!a.searches.empty() && a.searches.back().k >= 1) { const Search& l = a.searches.back();
        ImGui::TextColored(l.accepted ? C_GREEN : C_RED, "search %d: E %.4f -> %.4f mm, %s", l.k, l.eBefore, l.eAfter, l.accepted ? "kept" : "not kept"); }
    ImGui::Spacing();
    ePlot(a, RW, 200);
    // replay
    const int n = (int)a.searches.size(); const float b5 = (RW - 4 * 6) / 5;
    if (colorBtn(a, "|<", C_GREY, false, false, b5, 32)) { a.shown = 0; a.follow = false; a.playing = false; } ImGui::SameLine(0, 6);
    if (colorBtn(a, "<", C_GREY, false, false, b5, 32)) { a.shown = std::max(0, a.shown - 1); a.follow = false; a.playing = false; } ImGui::SameLine(0, 6);
    if (colorBtn(a, a.playing ? "Pause" : "Play", C_REG, a.playing, false, b5, 32)) { a.playing = !a.playing; a.follow = false; if (a.playing && a.shown >= n - 1) a.shown = 0; a.playT = ImGui::GetTime(); } ImGui::SameLine(0, 6);
    if (colorBtn(a, ">", C_GREY, false, false, b5, 32)) { a.shown = std::min(n - 1, a.shown + 1); a.follow = false; a.playing = false; } ImGui::SameLine(0, 6);
    if (colorBtn(a, ">|", C_GREY, false, false, b5, 32)) { a.shown = n - 1; a.follow = true; a.playing = false; }
    if (n > 0) { int v = std::max(0, a.shown); ImGui::SetNextItemWidth(RW);
        ImGui::PushStyleColor(ImGuiCol_FrameBg, mulc(C_REG, 0.10f)); ImGui::PushStyleColor(ImGuiCol_FrameBgHovered, mulc(C_REG, 0.18f)); ImGui::PushStyleColor(ImGuiCol_FrameBgActive, mulc(C_REG, 0.25f));
        ImGui::PushStyleColor(ImGuiCol_SliderGrab, C_REG); ImGui::PushStyleColor(ImGuiCol_SliderGrabActive, ImVec4(1.f, 0.7f, 0.35f, 1));
        if (ImGui::SliderInt("##shown search", &v, 0, n - 1, v == 0 ? "shown: start" : "shown: search %d")) { a.shown = v; a.follow = false; a.playing = false; } track(a, "shown search");
        ImGui::PopStyleColor(5); }
    if (a.playing && ImGui::GetTime() - a.playT > 0.6) { a.playT = ImGui::GetTime(); if (a.shown < n - 1) ++a.shown; else a.playing = false; }
    ImGui::PushStyleColor(ImGuiCol_TableHeaderBg, ImVec4(0.10f, 0.11f, 0.14f, 1)); ImGui::PushStyleColor(ImGuiCol_TableRowBg, ImVec4(0, 0, 0, 0)); ImGui::PushStyleColor(ImGuiCol_TableRowBgAlt, ImVec4(1, 1, 1, 0.03f));
    if (ImGui::BeginTable("searches", 5, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(RW, std::max(120.f, ImGui::GetContentRegionAvail().y - 4)))) {
        ImGui::TableSetupScrollFreeze(0, 1);
        for (const char* h : {"search", "E before", "E after", "kept E", "kept"}) ImGui::TableSetupColumn(h);
        ImGui::TableHeadersRow();
        for (int i = 0; i < n; ++i) {
            const Search& q = a.searches[(size_t)i]; ImGui::TableNextRow();
            if (i == a.shown) ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg0, u32(C_REG, 0.28f));
            ImGui::TableNextColumn(); ImGui::Text("%s", q.k == 0 ? "start" : std::to_string(q.k).c_str());
            if (q.k && ImGui::IsItemHovered()) ImGui::SetTooltip("E = cloud + lines\nbefore: %.4f + %.4f\nkept:   %.4f + %.4f", q.accBefore, q.lineBefore, q.accKept, q.lineKept);
            ImGui::TableNextColumn(); if (q.k) ImGui::Text("%.4f", q.eBefore); ImGui::TableNextColumn(); if (q.k) ImGui::Text("%.4f", q.eAfter);
            ImGui::TableNextColumn(); if (q.k) ImGui::Text("%.4f", q.eKept);
            ImGui::TableNextColumn(); if (q.k) ImGui::TextColored(q.accepted ? C_GREEN : C_RED, "%s", q.accepted ? "yes" : "no");
        }
        ImGui::EndTable();
    }
    ImGui::PopStyleColor(3);
    endPanel();
}

// ------------------------------------------------------------------------------------------------ step 6: manual operation (not the paper's settings)
static void manualFromSelected(App& a) {
    if (a.libSel >= 0) { a.manPose = a.lib[(size_t)a.libSel].pose; a.manScale = a.lib[(size_t)a.libSel].scale; }
    else if (a.in.havePose) { a.manPose = a.in.after; a.manScale = std::isnan(a.agGroup) ? 1.0 : a.agGroup; }
    if (std::isnan(a.manScale) || a.manScale == 1.0) a.manScale = std::isnan(a.agGroup) ? 1.0 : a.agGroup;
    a.manValid = a.libSel >= 0 || a.in.havePose;
}
// the model centre in the camera, and a change of the pose about it: R' = D R, t' = c - R' c0 (D in camera axes)
static void manRotate(App& a, const zlgl::Mat3& Dcam) {
    auto rc = zlgl::mulv(a.manPose.R, a.md.c0); double c[3]; for (int k = 0; k < 3; ++k) c[k] = rc[k] + a.manPose.t[k];
    a.manPose.R = zlgl::mul(Dcam, a.manPose.R); auto rc2 = zlgl::mulv(a.manPose.R, a.md.c0); for (int k = 0; k < 3; ++k) a.manPose.t[k] = c[k] - rc2[k];
}
static zlgl::Mat3 transpose(const zlgl::Mat3& M) { zlgl::Mat3 T; for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) T.m[3 * i + j] = M.m[3 * j + i]; return T; }
static void manualMouse(App& a) {   // left drag: rotate about the model centre; right drag: move in the view plane; wheel: move along the view
    ImGuiIO& io = ImGui::GetIO(); const zlgl::Mat3 Rv = a.view.Rv(), RvT = transpose(Rv);
    auto rc = zlgl::mulv(a.manPose.R, a.md.c0); double c[3]; for (int k = 0; k < 3; ++k) c[k] = rc[k] + a.manPose.t[k];
    const double z = std::max(10.0, a.view.toViewer(c)[2]);
    bool moved = false;
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        const zlgl::Mat3 D = zlgl::mul(zlgl::rotY(-io.MouseDelta.x * 0.006), zlgl::rotX(io.MouseDelta.y * 0.006));   // the model follows the mouse
        manRotate(a, zlgl::mul(RvT, zlgl::mul(D, Rv))); moved = true;
    }
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Right) && (io.MouseDelta.x != 0 || io.MouseDelta.y != 0)) {
        const double dv[3] = {io.MouseDelta.x * z / a.view.fx * (double)a.fd.W / std::max(1.f, ImGui::GetItemRectSize().x), io.MouseDelta.y * z / a.view.fy * (double)a.fd.W / std::max(1.f, ImGui::GetItemRectSize().x), 0};
        auto d = zlgl::mulv(RvT, dv); for (int k = 0; k < 3; ++k) a.manPose.t[k] += d[k]; moved = true;
    }
    if (ImGui::IsItemHovered() && io.MouseWheel != 0) {
        if (io.KeyShift) a.manScale *= std::pow(1.02, io.MouseWheel);
        else { const double dv[3] = {0, 0, -io.MouseWheel * 0.04 * z}; auto d = zlgl::mulv(RvT, dv); for (int k = 0; k < 3; ++k) a.manPose.t[k] += d[k]; }
        moved = true;
    }
    if (moved) a.manMsg = "the pose was moved by hand (not in the Pose Library yet)";
}
static bool rayHitModel(const Model& m, const double* o, const double* d, const Pose& P, double* hitModel) {   // Moller-Trumbore on the posed mesh
    double best = 1e300; bool hit = false; const size_t nV = m.V.size() / 3; std::vector<std::array<double, 3>> W(nV);
    for (size_t i = 0; i < nV; ++i) { auto r = zlgl::mulv(P.R, &m.V[3 * i]); for (int k = 0; k < 3; ++k) W[i][k] = P.s * r[k] + P.t[k]; }
    for (size_t f = 0; f + 2 < m.F.size(); f += 3) {
        const auto& A = W[(size_t)m.F[f]]; const auto& B = W[(size_t)m.F[f + 1]]; const auto& C = W[(size_t)m.F[f + 2]];
        const double e1[3] = {B[0] - A[0], B[1] - A[1], B[2] - A[2]}, e2[3] = {C[0] - A[0], C[1] - A[1], C[2] - A[2]};
        const double p[3] = {d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]};
        const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2]; if (std::fabs(det) < 1e-12) continue;
        const double inv = 1.0 / det, s[3] = {o[0] - A[0], o[1] - A[1], o[2] - A[2]};
        const double u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) * inv; if (u < 0 || u > 1) continue;
        const double q[3] = {s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]};
        const double v = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) * inv; if (v < 0 || u + v > 1) continue;
        const double tt = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) * inv; if (tt <= 0 || tt >= best) continue;
        best = tt; hit = true;
        const double h[3] = {o[0] + tt * d[0], o[1] + tt * d[1], o[2] + tt * d[2]}, ht[3] = {(h[0] - P.t[0]) / P.s, (h[1] - P.t[1]) / P.s, (h[2] - P.t[2]) / P.s};
        auto mp = zlgl::mulv(transpose(P.R), ht); for (int k = 0; k < 3; ++k) hitModel[k] = mp[k];
    }
    return hit;
}
static void manualUmeyama(App& a) {
    const size_t n = std::min(a.pickImg.size(), a.pickModel.size());
    if (n < 3) { a.manMsg = "pick at least 3 pairs (image point, then the same point on the model)"; return; }
    Eigen::Matrix3Xd src(3, n), dst(3, n);
    for (size_t i = 0; i < n; ++i) for (int k = 0; k < 3; ++k) { src(k, (Eigen::Index)i) = a.pickModel[i][k]; dst(k, (Eigen::Index)i) = a.pickImg[i][k]; }
    const Eigen::Matrix4d T = Eigen::umeyama(src, dst, true);   // camera point = s R model point + t
    const Eigen::Matrix3d sR = T.block<3, 3>(0, 0); const double s = std::cbrt(sR.determinant()); const Eigen::Matrix3d Rm = sR / s;
    double rms = 0; for (size_t i = 0; i < n; ++i) rms += ((T.block<3, 3>(0, 0) * src.col((Eigen::Index)i) + T.block<3, 1>(0, 3)) - dst.col((Eigen::Index)i)).squaredNorm();
    a.pickRms = std::sqrt(rms / (double)n);
    // the same pose with the model at scale 1: the depth scale becomes a / s and t / s
    Pose P; for (int i = 0; i < 3; ++i) { for (int j = 0; j < 3; ++j) P.R.m[3 * i + j] = Rm(i, j); P.t[i] = T(i, 3) / s; }
    a.manPose = P; a.manScale = a.manScale / s; a.manValid = true;
    Entry e; e.kind = "manual"; e.name = fmt("MANUAL: point pairs (Umeyama, %zu pairs)", n); e.time = stamp("%H:%M:%S"); e.pose = P; e.scale = a.manScale;
    e.note = fmt("Umeyama similarity from %zu picked pairs, rms %.2f mm (at the picking scale); not the paper's settings", n, a.pickRms); addEntry(a, e);
    a.manMsg = fmt("pose from %zu pairs: rms of the pairs %.2f mm, depth scale a = %.4f", n, a.pickRms, a.manScale);
}
static void startManualRun(App& a) {
    if (a.running.load() || !a.manValid) return;
    const std::string key = ptOf(a.frame) + "_" + f6Of(a.frame);
    a.runDir = a.session + "/manual/" + rowName(a) + "_" + stamp("%H%M%S");
    a.manInitFile = a.runDir + "/init_" + key + ".json";
    V Rj = V::arr(); for (int r = 0; r < 3; ++r) { V row = V::arr(); for (int c = 0; c < 3; ++c) row.a.push_back(V::number(a.manPose.R.m[3 * r + c])); Rj.a.push_back(row); }
    V tj = V::arr(); for (int k = 0; k < 3; ++k) tj.a.push_back(V::number(a.manPose.t[k]));
    V e = V::obj(); e.set("R", Rj); e.set("t", tj); e.set("source", V::str("manual pose of zlreg gui (not the paper's settings)"));
    V fr = V::obj(); V ar = V::arr(); ar.a.push_back(e); fr.set(f6Of(a.frame), ar);
    V doc = V::obj(); doc.set("format", V::str("classmatch-candidates")); doc.set("version", V::integer(1)); doc.set("patient", V::str(ptOf(a.frame)));
    doc.set("note", V::str("manual start pose of zlreg gui: p_cam = R p_model + t (OpenCV camera mm); not the paper's settings")); doc.set("frames", fr);
    fs::create_directories(p2WorkRoot() + "/" + a.runDir); { std::ofstream f(p2WorkRoot() + "/" + a.manInitFile, std::ios::binary); f << pj::dump(doc, 1, false) << "\n"; }
    a.manScaleArg = fmt("%.9g", a.manScale);
    a.searchDir = a.runDir + "/searches/" + key; a.gateDir.clear();
    a.searches.clear(); a.shown = -1; a.follow = true; a.playing = false; a.pressed = 0; a.runMode = 7; a.runManual = true; a.sessionsN = (int)a.paths.get("sessions")->i;
    startJob(a, 7); a.step = 5;
}
static void stepManual(App& a, float W, float H) {
    banner("##manualbanner", C_MAN, "MANUAL - not the paper's settings. Poses and runs from here are marked MANUAL and go to " + a.session + "/manual/.");
    ImGui::Dummy(ImVec2(1, 2));
    if (!a.manValid) manualFromSelected(a);
    const bool busy = a.running.load() > 0;
    (void)busy;   // the actions (mouse or point pairs, compute, register) are in the sidebar, section MANUAL
    if (colorBtn(a, "Start from the selected Pose Library entry", C_GREY, false, false, 0, 32)) { manualFromSelected(a); a.manMsg = "the pose of the selected entry"; } ImGui::SameLine(0, 6);
    if (colorBtn(a, "Add this pose to the Pose Library", C_GREY, false, false, 0, 32)) { Entry e; e.kind = "manual"; e.name = "MANUAL: pose moved by hand"; e.time = stamp("%H:%M:%S"); e.pose = a.manPose; e.scale = a.manScale;
        e.note = "moved with the mouse in zlreg gui; not the paper's settings"; addEntry(a, e); a.manMsg = "added to the Pose Library"; }
    ImGui::SameLine(0, 24); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "depth scale a"); ImGui::SameLine();
    ImGui::SetNextItemWidth(130); double sc = a.manScale; if (ImGui::InputDouble("##depth scale a", &sc, 0, 0, "%.4f") && sc > 0) a.manScale = sc; track(a, "depth scale a");
    ImGui::SameLine(0, 6); if (colorBtn(a, "a -2%", C_MAN, false, false, 70, 32)) a.manScale *= 0.98; ImGui::SameLine(0, 6); if (colorBtn(a, "a +2%", C_MAN, false, false, 70, 32)) a.manScale *= 1.02;
    if (!a.manMsg.empty()) { ImGui::SameLine(0, 18); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "%s", a.manMsg.c_str()); }
    const ImVec2 av = ImGui::GetContentRegionAvail();
    if (a.manMode == 0) {
        toggleBtn(a, "the mouse moves the model", C_MAN, a.mouseMovesModel, 300, 30); ImGui::SameLine(0, 12); ImGui::AlignTextToFramePadding();
        ImGui::TextColored(C_DIM, "OFF: the mouse turns the 3D view instead");
        const ImRect r = sceneView(a, "view:manual", a.fbMain, av.x, ImGui::GetContentRegionAvail().y - 4, true, a.manPose, a.manScale, !a.mouseMovesModel);
        if (a.mouseMovesModel) manualMouse(a);
        tag(ImGui::GetWindowDrawList(), ImVec2(r.Min.x + 18, r.Min.y + 16), u32(ImVec4(0.80f, 0.62f, 1.f, 1)), fmt("MANUAL pose   depth scale a = %.4f", a.manScale));
        return;
    }
    // point pairs: the frame (camera view) on the left, the model alone on the right; a click picks a point, a drag turns the model view
    if (colorBtn(a, "Undo the last point", C_GREY, false, false, 0, 32)) { if (a.pickModel.size() >= a.pickImg.size() && !a.pickModel.empty()) a.pickModel.pop_back(); else if (!a.pickImg.empty()) a.pickImg.pop_back(); } ImGui::SameLine(0, 6);
    if (colorBtn(a, "Clear the points", C_RED, false, false, 0, 32)) { a.pickImg.clear(); a.pickModel.clear(); a.pickRms = kNaN; }
    ImGui::SameLine(0, 18); ImGui::AlignTextToFramePadding();
    ImGui::TextColored(C_TEXT, "pairs: %zu%s", std::min(a.pickImg.size(), a.pickModel.size()), std::isnan(a.pickRms) ? "" : fmt("   rms %.2f mm", a.pickRms).c_str());
    const ImVec2 av2 = ImGui::GetContentRegionAvail();
    const float hw = (av2.x - 16) / 2, hh = av2.y - 30;
    ImGui::BeginGroup();
    zlgl::View cv = a.view; cv.ar = true;
    ImGui::TextColored(C_MAN, "Frame"); ImGui::SameLine(); ImGui::TextColored(C_DIM, " click a point (it gets its depth)");
    const ImRect r1 = viewItem(a, "view:pickframe", a.fbPick, hw, hh);
    requestView(a, a.fbPick, cv, false, Pose(), false, a.showZones, a.showLines, false);
    if (ImGui::IsItemClicked(ImGuiMouseButton_Left) && a.pickImg.size() <= a.pickModel.size()) {
        const ImVec2 m = ImGui::GetIO().MousePos; const double u = (m.x - r1.Min.x) / r1.GetWidth() * a.fd.W, v = (m.y - r1.Min.y) / r1.GetHeight() * a.fd.H;
        const int x = (int)std::lround(u), y = (int)std::lround(v);
        if (x >= 0 && y >= 0 && x < a.fd.dW && y < a.fd.dH && a.fd.depth[(size_t)y * a.fd.dW + x] > 0) {
            const double z = a.fd.depth[(size_t)y * a.fd.dW + x] * a.manScale;   // mm = depth in m x a
            a.pickImg.push_back({(u - a.fd.cx) / a.fd.fx * z, (v - a.fd.cy) / a.fd.fy * z, z}); a.manMsg = fmt("frame point %zu at (%.0f, %.0f) px, depth %.1f mm", a.pickImg.size(), u, v, z);
        } else a.manMsg = "no depth at that pixel";
    }
    ImDrawList* dl = ImGui::GetWindowDrawList();
    for (size_t i = 0; i < a.pickImg.size(); ++i) { const auto& p = a.pickImg[i];
        const ImVec2 q(r1.Min.x + (float)((a.fd.fx * p[0] / p[2] + a.fd.cx) / a.fd.W) * r1.GetWidth(), r1.Min.y + (float)((a.fd.fy * p[1] / p[2] + a.fd.cy) / a.fd.H) * r1.GetHeight());
        pointDot(dl, q, i, 10); }
    ImGui::EndGroup(); ImGui::SameLine(0, 16);
    ImGui::BeginGroup();
    // the model view: the model alone at the current manual pose, seen from the camera (the same pixel = the same place as on the frame
    // when the pose is close); a drag turns this view about the model centre
    const Pose Pd = a.manPose;
    if (a.mview.W != a.fd.W) { a.mview = a.view; a.mview.ar = false; a.mview.yaw = a.mview.pitch = 0; for (double& s : a.mview.shift) s = 0; }
    { auto rc = zlgl::mulv(Pd.R, a.md.c0); for (int k = 0; k < 3; ++k) a.mview.target[k] = rc[k] + Pd.t[k]; }
    ImGui::TextColored(C_MAN, "Model at the manual pose"); ImGui::SameLine(); ImGui::TextColored(C_DIM, " click the same point; drag to turn");
    const ImRect r2 = viewItem(a, "view:pickmodel", a.fbModel, hw, hh);
    const float dragMax = ImGui::GetIO().MouseDragMaxDistanceSqr[0];
    if (ImGui::IsItemActive() && ImGui::IsMouseDown(ImGuiMouseButton_Left)) { a.mview.yaw -= ImGui::GetIO().MouseDelta.x * 0.006; a.mview.pitch += ImGui::GetIO().MouseDelta.y * 0.006; }
    if (ImGui::IsItemDeactivated() && dragMax < 9.0f && a.pickModel.size() < a.pickImg.size()) {   // a click (moved less than 3 px), not a drag
        const ImVec2 m = ImGui::GetIO().MousePos; const double u = (m.x - r2.Min.x) / r2.GetWidth() * a.fd.W, v = (m.y - r2.Min.y) / r2.GetHeight() * a.fd.H;
        const zlgl::Mat3 RvT = transpose(a.mview.Rv()); const double dvv[3] = {(u - a.fd.cx) / a.fd.fx, (v - a.fd.cy) / a.fd.fy, 1.0};
        const double oq[3] = {-a.mview.target[0] - a.mview.shift[0], -a.mview.target[1] - a.mview.shift[1], -a.mview.target[2] - a.mview.shift[2]};
        auto o = zlgl::mulv(RvT, oq); for (int k = 0; k < 3; ++k) o[k] += a.mview.target[k]; auto d = zlgl::mulv(RvT, dvv);
        double hm[3]; if (rayHitModel(a.md, o.data(), d.data(), Pd, hm)) { a.pickModel.push_back({hm[0], hm[1], hm[2]}); a.manMsg = fmt("model point %zu", a.pickModel.size()); }
        else a.manMsg = "the click missed the model";
    }
    requestView(a, a.fbModel, a.mview, true, Pd, false, false, false, a.showModelLines);
    for (size_t i = 0; i < a.pickModel.size(); ++i) {
        double p[3]; auto rp = zlgl::mulv(Pd.R, a.pickModel[i].data()); for (int k = 0; k < 3; ++k) p[k] = rp[k] + Pd.t[k];
        const auto q3 = a.mview.toViewer(p); if (q3[2] <= 1) continue;
        const ImVec2 q(r2.Min.x + (float)((a.fd.fx * q3[0] / q3[2] + a.fd.cx) / a.fd.W) * r2.GetWidth(), r2.Min.y + (float)((a.fd.fy * q3[1] / q3[2] + a.fd.cy) / a.fd.H) * r2.GetHeight());
        pointDot(dl, q, i, 10); }
    ImGui::EndGroup();
}

// ------------------------------------------------------------------------------------------------ the sidebar
static void wrapped(const ImVec4& c, const std::string& s) {
    ImGui::PushTextWrapPos(ImGui::GetCursorPosX() + ImGui::GetContentRegionAvail().x - 16); ImGui::PushStyleColor(ImGuiCol_Text, c); ImGui::TextUnformatted(s.c_str());
    ImGui::PopStyleColor(); ImGui::PopTextWrapPos();
}
// a choice with its name on the left (dim) and the box on the right
static void combo(App& a, const char* label, std::string& val, const std::vector<std::string>& items, const char* tip = nullptr,
                  const std::function<bool(const std::string&)>& avail = nullptr) {
    const float x0 = ImGui::GetCursorPosX();
    ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "%s", label); ImGui::SameLine(x0 + 64); ImGui::SetNextItemWidth(-16);
    if (ImGui::BeginCombo((std::string("##") + label).c_str(), val.c_str())) {   // the list: opaque, tall rows; a choice that is not in the work root is grey
        ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(8, 12));
        for (auto& it : items) {
            const bool ok = !avail || avail(it);
            if (ImGui::Selectable(ok ? it.c_str() : (it + "   (not in this work root)").c_str(), it == val, ok ? 0 : ImGuiSelectableFlags_Disabled)) { if (val != it) { val = it; a.wantLoad = true; } }
            track(a, std::string(label) + "/" + it);
        }
        ImGui::PopStyleVar(); ImGui::EndCombo();
    }
    track(a, label);
    if (tip && ImGui::IsItemHovered()) ImGui::SetTooltip("%s", tip);
}
// the steps of the work at the top: input, initial pose, registration (a click goes to the first step of each)
static void stepper(App& a) {
    ImGui::PushStyleColor(ImGuiCol_ChildBg, BG_DARK); ImGui::BeginChild("##stepper", ImVec2(0, 78));
    const float w = ImGui::GetContentRegionAvail().x, cy = 24; const float cx[3] = {w * 0.20f, w * 0.50f, w * 0.80f};
    ImDrawList* dl = ImGui::GetWindowDrawList(); const ImVec2 wp = ImGui::GetWindowPos();
    const ImVec4 col[3] = {C_INPUT, C_INIT, C_REG}; const char* name[3] = {"Input", "Initial pose", "Registration"};
    const int phase = std::min(a.phase, 2);
    const bool done[3] = {a.fd.ok, a.initStage >= 3, a.haveReg};
    bool lit[3]; for (int i = 0; i < 3; ++i) lit[i] = i <= phase || done[i];
    for (int i = 0; i < 2; ++i) dl->AddLine(ImVec2(wp.x + cx[i] + 14, wp.y + cy), ImVec2(wp.x + cx[i + 1] - 14, wp.y + cy), lit[i + 1] ? u32(col[i], 0.5f) : u32(C_MUTED, 0.2f), 2);
    for (int i = 0; i < 3; ++i) {
        const ImVec2 c(wp.x + cx[i], wp.y + cy);
        dl->AddCircleFilled(c, 14, lit[i] ? u32(col[i]) : u32(C_MUTED, 0.3f));
        const char* t = done[i] ? "ok" : i == 0 ? "1" : i == 1 ? "2" : "3"; const ImVec2 ts = ImGui::CalcTextSize(t);
        dl->AddText(ImVec2(c.x - ts.x * 0.5f, c.y - ts.y * 0.5f), IM_COL32(255, 255, 255, 220), t);
        const ImVec2 ls = ImGui::CalcTextSize(name[i]); dl->AddText(ImVec2(c.x - ls.x * 0.5f, c.y + 18), i == phase ? u32(col[i]) : lit[i] ? u32(col[i], 0.6f) : u32(C_MUTED, 0.45f), name[i]);
        ImGui::SetCursorScreenPos(ImVec2(c.x - 55, c.y - 16)); if (ImGui::InvisibleButton(fmt("##phase%d", i).c_str(), ImVec2(110, 56))) { a.phase = i; a.step = i == 2 ? 5 : 1; }
        track(a, fmt("stepper:%d", i + 1));
    }
    ImGui::EndChild(); ImGui::PopStyleColor(); ImGui::Separator();
}
static void sidebar(App& a) {
    const ImGuiViewport* vp = ImGui::GetMainViewport(); const float SW = 400;
    ImGui::SetNextWindowPos(ImVec2(vp->WorkPos.x + vp->WorkSize.x - SW, vp->WorkPos.y)); ImGui::SetNextWindowSize(ImVec2(SW, vp->WorkSize.y));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0)); ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.f); ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.f);
    ImGui::PushStyleColor(ImGuiCol_WindowBg, BG_SIDE);
    ImGui::Begin("##sidebar", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus);
    const int run = a.running.load(); const bool busy = run > 0;
    const bool o1 = a.phase == 0, o2 = a.phase == 1, o5 = a.phase == 2, o6 = a.phase == 3;   // the open section: the phase of the work
    stepper(a);

    // input: the group of frames (all loaded at once), the frame, then the labels and the depth
    if (section(a, "INPUT", C_INPUT, a.fd.ok, o1, false, nullptr, "1  Input: frame, zones, lines, depth")) { a.phase = 0; a.step = 1; }
    ImGui::Indent(16);
    if (o1) {   // the prepared work folder, or your own files (built into the session by zlreg source)
        const float w2 = (ImGui::GetContentRegionAvail().x - 16 - 6) / 2;
        if (stepBtn(a, "Prepared work folder", C_INPUT, a.srcMode == 0, false, w2)) a.srcMode = 0;
        tip("the input sets of the work folder, made beforehand by the scripts of docs/REPRODUCE.md (steps 1-3)"); ImGui::SameLine(0, 6);
        if (stepBtn(a, "Your own files", C_INPUT, a.srcMode == 1, false, w2)) a.srcMode = 1;
        tip("build an input from single files: the frame images, the camera, the liver model with its 3D annotation, the 2D annotation and the depth of every frame (zlreg source)");
    }
    if (o1 && a.srcMode == 1) {
        auto shortName = [](const std::string& s) { return s.empty() ? std::string() : fs::path(s).filename().string(); };
        auto slot = [&](const char* label, std::string& val, const char* hint, const wchar_t* fn, const wchar_t* fsp) {
            const float x0 = ImGui::GetCursorPosX(), bw = 40; ImGui::AlignTextToFramePadding();
            ImGui::TextColored(val.empty() ? C_DIM : C_INPUT, "%s", label); ImGui::SameLine(x0 + 100);
            const float w = ImGui::GetContentRegionAvail().x - 16 - bw - 6; const std::string shown = val.empty() ? hint : shortName(val);
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.10f, 0.11f, 0.14f, 1)); ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.12f, 0.13f, 0.17f, 1)); ImGui::PushStyleColor(ImGuiCol_ButtonActive, ImVec4(0.12f, 0.13f, 0.17f, 1));
            ImGui::PushStyleColor(ImGuiCol_Text, val.empty() ? C_DIM : C_TEXT); ImGui::PushStyleVar(ImGuiStyleVar_ButtonTextAlign, ImVec2(0.f, 0.5f));
            ImGui::Button((shown + "##slot_" + label).c_str(), ImVec2(w, 0)); ImGui::PopStyleVar(); ImGui::PopStyleColor(4); track(a, std::string("slot:") + label);
            if (!val.empty()) tip(val);
            ImGui::SameLine(0, 6); if (colorBtn(a, std::string("...##choose_") + label, C_INPUT, false, busy, bw, 0)) { auto f = pickFiles(false, fn, fsp); if (!f.empty()) val = f[0]; }
            tip("choose the file (or drop it onto the window)");
        };
        ImGui::TextColored(C_INPUT, "YOUR OWN FILES"); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  drop files or a folder here");
        slot("camera", a.srcCamera, "K.txt or the camera file", L"camera (K.txt, CameraParameters, .xml)", L"K.txt;CameraParameters;*.xml;*.txt");
        slot("liver model", a.srcModel, "liver.obj", L"liver model (*.obj)", L"*.obj");
        slot("3D labels", a.srcLabels, "labels.json (3D annotation)", L"3D annotation (labels.json)", L"*.json");
        { const float x0 = ImGui::GetCursorPosX(); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "patient"); ImGui::SameLine(x0 + 100); ImGui::SetNextItemWidth(-16);
          char b[64]; std::snprintf(b, sizeof b, "%s", a.srcPt.c_str()); if (ImGui::InputText("##srcpt", b, sizeof b)) a.srcPt = b; track(a, "patient name");
          tip("the name of the patient and of its frame group (the templates are tpl_<patient>.bin)"); }
        ImGui::TextColored(a.srcImages.empty() ? C_DIM : C_INPUT, "FRAMES  %zu", a.srcImages.size()); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  image, 2D annotation, depth (in name order)");
        if (ImGui::BeginTable("##srcframes", 4, ImGuiTableFlags_SizingFixedFit | ImGuiTableFlags_RowBg, ImVec2(ImGui::GetContentRegionAvail().x - 16, 0))) {
            ImGui::TableSetupColumn("#", 0, 22); ImGui::TableSetupColumn("image", ImGuiTableColumnFlags_WidthStretch); ImGui::TableSetupColumn("2D", 0, 34); ImGui::TableSetupColumn("depth", 0, 44);
            ImGui::TableHeadersRow();
            const size_t nr = std::max({a.srcImages.size(), a.srcAnns.size(), a.srcDepths.size()});
            for (size_t i = 0; i < nr; ++i) {
                ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextColored(C_DIM, "%zu", i);
                ImGui::TableNextColumn(); ImGui::TextColored(i < a.srcImages.size() ? C_TEXT : C_RED, "%s", i < a.srcImages.size() ? shortName(a.srcImages[i]).c_str() : "(no image)");
                if (ImGui::IsItemHovered()) ImGui::SetTooltip("%s\n%s\n%s", i < a.srcImages.size() ? a.srcImages[i].c_str() : "-", i < a.srcAnns.size() ? a.srcAnns[i].c_str() : "-", i < a.srcDepths.size() ? a.srcDepths[i].c_str() : "-");
                ImGui::TableNextColumn(); ImGui::TextColored(i < a.srcAnns.size() ? C_GREEN : C_DIM, "%s", i < a.srcAnns.size() ? "ok" : "-");
                ImGui::TableNextColumn(); ImGui::TextColored(i < a.srcDepths.size() ? C_GREEN : C_DIM, "%s", i < a.srcDepths.size() ? "ok" : "-");
            }
            ImGui::EndTable();
        }
        { const float w3 = (ImGui::GetContentRegionAvail().x - 16 - 12) / 3;
          if (colorBtn(a, "+ images", C_INPUT, false, busy, w3, 30)) for (auto& f : pickFiles(true, L"frame images", L"*.png;*.jpg;*.jpeg;*.bmp;*.tif")) dropToSource(a, f);
          ImGui::SameLine(0, 6); if (colorBtn(a, "+ 2D labels", C_INPUT, false, busy, w3, 30)) for (auto& f : pickFiles(true, L"2D annotation (the tool's json)", L"*.json")) dropToSource(a, f);
          ImGui::SameLine(0, 6); if (colorBtn(a, "+ depth", C_INPUT, false, busy, w3, 30)) for (auto& f : pickFiles(true, L"depth (depth_metric.bin)", L"*.bin")) dropToSource(a, f); }
        if (colorBtn(a, "Clear the files", C_GREY, false, busy, -16, 28)) { a.srcCamera.clear(); a.srcModel.clear(); a.srcLabels.clear(); a.srcImages.clear(); a.srcAnns.clear(); a.srcDepths.clear(); a.srcMsg.clear(); }
        const bool ready = !a.srcCamera.empty() && !a.srcModel.empty() && !a.srcLabels.empty() && !a.srcImages.empty() && !a.srcPt.empty();
        if (glowBtn(a, "Build the input", C_INPUT, busy || !ready, -16, 48, IC_IMAGES)) { a.srcMsg.clear(); startJob(a, 9); }
        tip("zlreg source: the frames (undistorted with the camera file; a 3840 x 2160 image is halved first), the zones and lines of the 2D annotation (undistorted the same way),"
            " the model with its 3D annotation, the depth and the dominant-zone rule, into " + a.session + "/source; then the input set \"own\" and the group of the patient are loaded");
        { std::lock_guard<std::mutex> g(a.lk); if (!a.srcMsg.empty()) wrapped(a.srcMsg.find("failed") != std::string::npos ? C_RED : C_GREEN, a.srcMsg); }
    } else if (o1) {
        ImGui::TextColored(C_INPUT, "GROUP"); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  one template and one a_g per group");
        auto glabel = [&](const std::string& g) { const V* gv = a.paths.get("groups")->get(g); if (!gv) return g;
            return fmt("%s     %s  %06lld - %06lld   (%lld frames)", g.c_str(), gv->a[0].s.c_str(), gv->a[1].i, gv->a[2].i - 1, gv->a[2].i - gv->a[1].i); };
        if (busy) ImGui::BeginDisabled();
        ImGui::SetNextItemWidth(-16);
        if (ImGui::BeginCombo("##group", glabel(a.groupSel).c_str())) {
            for (const auto& g : a.groups) { if (ImGui::Selectable(glabel(g).c_str(), g == a.groupSel)) a.groupSel = g; track(a, "group/" + g); }
            ImGui::EndCombo();
        }
        track(a, "group");
        if (busy) ImGui::EndDisabled();
        if (colorBtn(a, "Load the frames of the group", C_INPUT, a.groupSel != a.group, busy, -16, 40, IC_IMAGES)) {
            const V* gv = a.paths.get("groups")->get(a.groupSel);
            if (gv) { a.group.clear(); if (groupOf(a, a.frame) != a.groupSel) a.frame = fmt("%s/%06lld", gv->a[0].s.c_str(), gv->a[1].i); a.wantLoad = true; }
        }
    }
    if (!a.thumbs.empty()) {   // the frames of the group: a click chooses the frame (orange tick: registered in this session)
        const float gap = 6, tw = (ImGui::GetContentRegionAvail().x - 16 - 3 * gap) / 4, th = tw * 9.f / 16.f; ImDrawList* dl = ImGui::GetWindowDrawList();
        for (size_t i = 0; i < a.thumbs.size(); ++i) {
            const Thumb& t = a.thumbs[i]; if (i % 4) ImGui::SameLine(0, gap);
            const ImVec2 p = ImGui::GetCursorScreenPos(); const bool cur = t.frame == a.frame;
            if (ImGui::InvisibleButton(("##thumb" + t.frame).c_str(), ImVec2(tw, th)) && !busy && !cur) { a.frame = t.frame; a.wantLoad = true; }
            track(a, "thumb:" + f6Of(t.frame));
            const bool hov = ImGui::IsItemHovered(); if (hov) ImGui::SetTooltip("%s%s", t.frame.c_str(), t.reg ? "  (registered)" : "");
            if (t.tex.id) dl->AddImageRounded((ImTextureID)(intptr_t)t.tex.id, p, ImVec2(p.x + tw, p.y + th), ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, cur ? 255 : hov ? 225 : 140), 4.f);
            dl->AddRect(p, ImVec2(p.x + tw, p.y + th), cur ? u32(C_INPUT) : hov ? u32(C_INPUT, 0.6f) : u32(C_MUTED), 4.f, 0, cur ? 2.5f : 1.f);
            const std::string n = std::to_string(std::atoi(f6Of(t.frame).c_str())); const ImVec2 ns = ImGui::CalcTextSize(n.c_str());
            dl->AddRectFilled(ImVec2(p.x + 3, p.y + th - ns.y - 4), ImVec2(p.x + ns.x + 11, p.y + th - 3), IM_COL32(0, 0, 0, 180), 3.f);
            dl->AddText(ImVec2(p.x + 7, p.y + th - ns.y - 4), cur ? u32(C_INPUT) : IM_COL32(230, 230, 235, 255), n.c_str());
            if (t.reg) { const ImVec2 q(p.x + tw - 11, p.y + 11); dl->AddCircleFilled(q, 8, u32(C_REG));
                dl->AddLine(ImVec2(q.x - 4, q.y), ImVec2(q.x - 1, q.y + 3), IM_COL32_WHITE, 2); dl->AddLine(ImVec2(q.x - 1, q.y + 3), ImVec2(q.x + 4, q.y - 3), IM_COL32_WHITE, 2); }
        }
        ImGui::TextColored(C_INPUT, "frame %s", a.frame.c_str()); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  group %s, %zu frames", a.group.c_str(), a.thumbs.size());
    }
    if (o1) {
        ImGui::Spacing();
        ImGui::TextColored(C_INPUT, "LABELS AND DEPTH");
        if (busy) ImGui::BeginDisabled();
        combo(a, "input", a.input, a.inputs, "the zone and line labels: hand = drawn by hand; raw, auto = the outputs of the models (on request)",
              [&](const std::string& s) { return exists(p2WorkRoot() + "/" + str(a.paths.get("inputs")->get(s))); });
        combo(a, "depth", a.depth, a.depths, "the predicted depth", [&](const std::string& d) {
            std::string p; if (const V* x = a.paths.get("depth_by_input")) if (const V* xi = x->get(a.input)) if (const V* xd = xi->get(d)) p = xd->s;
            if (p.empty()) p = str(a.paths.get("depth")->get(d)); return !p.empty() && exists(p2WorkRoot() + "/" + p); });
        combo(a, "arm", a.arm, {"S1", "V"}, "arm V = zones, depth and 3D lines (the paper's method)\narm S1 = zones and depth only");
        { const float x0 = ImGui::GetCursorPosX(); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "seed"); ImGui::SameLine(x0 + 64); ImGui::SetNextItemWidth(-16); ImGui::InputInt("##seed", &a.seed); track(a, "seed"); }
        if (busy) ImGui::EndDisabled();
        ImGui::TextColored(C_DIM, "paper: arm V, seed 20260420, 20 searches");
        ImGui::Spacing();
        if (glowBtn(a, "Proceed to the initial pose >>", C_INIT, !a.fd.ok, -16, 44)) { a.phase = 1; a.step = 1; }
    } else ImGui::TextColored(C_DIM, "%s / %s / arm %s     seed %d", a.input.c_str(), a.depth.c_str(), a.arm.c_str(), a.seed);
    ImGui::Unindent(16); sectionEnd();

    // initial pose: three buttons, each moves the model in the view (the paper's results of the group)
    if (section(a, "INITIAL POSE", C_INIT, a.initStage >= 3, o2, run == 1, nullptr, "section:initial")) { a.phase = 1; a.step = 1; }
    ImGui::Indent(16);
    if (o2) {
        const Init& I = a.in;
        const bool tr = tplReady(a);
        ImGui::TextColored(C_INIT, "TEMPLATES"); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  folder (drop a folder or a tpl_*.bin here)");
        { const float bw = 92; ImGui::SetNextItemWidth(ImGui::GetContentRegionAvail().x - 16 - bw - 6);
          char buf[1024]; std::snprintf(buf, sizeof buf, "%s", a.tplFolder.c_str());
          if (ImGui::InputTextWithHint("##tplfolder", (sesInit(a) + "/tpl").c_str(), buf, sizeof buf)) a.tplFolder = buf; track(a, "template folder");
          tip("where the templates are kept: tpl_<patient>.bin (about 1.9 GB each). Empty: in the session (" + sesInit(a) + "/tpl)");
          ImGui::SameLine(0, 6); if (colorBtn(a, "Choose...", C_INIT, false, busy, bw, 0)) { const std::string f = pickFolder(); if (!f.empty()) a.tplFolder = f; } }
        if (glowBtn(a, "Generate templates", C_INIT, busy, -16, 48, IC_CUBE)) {
            if (exists(absPath(tplOwn(a)))) a.askTpl = true;   // already made: ask (use them, or make them again)
            else { useOwnInit(a); a.tplMode = 0; startJob(a, 8); } }
        tip("zlreg init model and zlreg init render: the liver model of the patient (zones, ridges, falciform ligament) rendered as 14,742 templates"
            " (42 viewing directions x 13 rolls x 3 sizes x 9 positions; OpenGL 4.5, a few seconds; the file is about 1.9 GB). Then compared byte by byte with the paper's files.");
        { std::lock_guard<std::mutex> g(a.lk); if (!a.tplMsg.empty() && (tr || run == 8)) wrapped(a.tplMsg.find("DIFFERENT") != std::string::npos || a.tplMsg.find("failed") != std::string::npos ? C_RED : C_INIT, "  " + a.tplMsg);
            else if (tr) ImGui::TextColored(C_INIT, "  templates of %s: ready", ptOf(a.frame).c_str()); }
        if (glowBtn(a, "Template matching", C_INIT, busy || !tr, -16, 48, IC_GRID)) { if (tmReady(a) && I.ok) doTemplate(a); else startJob(a, 1); a.step = 1; }
        tip(stepText(a, 2) + "\n\nzlreg init score (on all CPU threads; the same result as on 8) and init select for the frames of the group (about 25 s), then the model is shown where the chosen template had it.");
        if (a.initStage >= 1 && !I.top.empty()) ImGui::TextColored(C_INIT, "  template %d, group mean %.4f", I.top[0].id, I.top[0].mean);
        if (glowBtn(a, "Place: distance and centre", C_INIT, a.initStage < 1, -16, 48, IC_PLACE)) { doPlace(a); a.step = 1; }
        tip(stepText(a, 3));
        if (a.initStage >= 2) ImGui::TextColored(C_INIT, "  distance %.1f mm, centre (%.0f, %.0f) px", I.Zf, I.up, I.vp);
        if (glowBtn(a, "Rotate with the view ray", C_INIT, a.initStage < 2, -16, 48, IC_ROTATE)) { doRotate(a); a.step = 1; }
        tip(stepText(a, 4));
        if (a.initStage >= 3) ImGui::TextColored(C_GREEN, "  %.2f deg: the initial pose", I.angle);
        ImGui::Spacing(); ImGui::TextColored(C_INIT, "DETAILS");
        const float w3 = (ImGui::GetContentRegionAvail().x - 16 - 12) / 3;
        if (colorBtn(a, "Top 20###2  Template matching", C_INIT, a.step == 2, false, w3, 30)) a.step = a.step == 2 ? 1 : 2;
        tip("the frame as scored and the 20 best templates of the group"); ImGui::SameLine(0, 6);
        if (colorBtn(a, "Squares###3  Placement: distance and position", C_INIT, a.step == 3, false, w3, 30)) a.step = a.step == 3 ? 1 : 3;
        tip("the two squares of the placement and its numbers"); ImGui::SameLine(0, 6);
        if (colorBtn(a, "Rotation###4  Rotation with the view ray", C_INIT, a.step == 4, false, w3, 30)) a.step = a.step == 4 ? 1 : 4;
        tip("before and after the rotation with the view ray, side by side");
        { std::lock_guard<std::mutex> g(a.lk); if (!a.initCheck.empty()) wrapped(a.initCheck.find("failed") != std::string::npos ? C_RED : C_GREEN, a.initCheck); }
        ImGui::Spacing();
        if (glowBtn(a, "Proceed to Registration >>", C_REG, a.initStage < 3, -16, 44)) { a.phase = 2; a.step = 5; }
    } else {
        if (a.initStage >= 3) ImGui::TextColored(C_DIM, "initial pose done (template %d)", a.in.top.empty() ? -1 : a.in.top[0].id);
        else if (a.initStage > 0) ImGui::TextColored(C_DIM, "%d of 3 done", a.initStage);
        else ImGui::TextColored(C_DIM, "template matching, placement, rotation");
        std::lock_guard<std::mutex> g(a.lk); if (!a.initCheck.empty()) wrapped(a.initCheck.find("failed") != std::string::npos ? C_RED : C_GREEN, a.initCheck);
    }
    ImGui::Unindent(16); sectionEnd();

    // registration with the paper's settings
    if (section(a, "REGISTRATION", C_REG, a.haveReg, o5, run == 2 || run == 3 || run == 5, "paper settings", "5  Registration: the 20 searches")) { a.phase = 2; a.step = 5; }
    ImGui::Indent(16);
    if (o5) infoRow("a0 of this frame", std::isnan(a.a0Frame) ? "-" : fmt("%.4f", a.a0Frame));
    infoRow("a_g of the group", std::isnan(a.agGroup) ? "-  (compute it first)" : fmt("%.4f", a.agGroup), std::isnan(a.agGroup) ? C_DIM : C_REG);
    if (o5) {
        ImGui::Spacing();
        if (glowBtn(a, "Compute a_g of the group", C_REG, busy, -16, 44, IC_SCALE)) { startJob(a, 2); a.step = 5; }
        tip("the a0 pre-pass on the frames of the group: a0 = the scale that puts the depth on the model at the initial pose; a_g = the median of a0 over the group");
        if (glowBtn(a, "Register (20 searches)", C_REG, busy, -16, 52, IC_AXES)) { startRun(a, 3); a.step = 5; }
        tip(stepText(a, 5));
        if (glowBtn(a, "Search by search (Ctrl+G)", C_REG, busy && !(a.runMode == 5 && run == 5), -16, 52, IC_STEP)) { pressCtrlG(a); a.step = 5; }
        tip("the same run as the paper, held before every search: every press runs the next search; 20 presses give the same pose as the run above");
        if (a.runMode == 3 || a.runMode == 5 || a.runMode == 7) progressRow(run ? "searches (running)" : "searches", std::max(0, (int)a.searches.size() - 1), a.sessionsN, a.runMode == 7 ? C_MAN : C_REG);
    }
    if (a.haveReg && a.searches.size() > 1) infoRow("E (cloud + lines)", fmt("%.4f -> %.4f mm", a.searches[1].eBefore, a.searches.back().eKept), C_GREEN);
    else if (a.haveReg) if (const V* r = a.regSum.get("result")) if (const V* ea = r->get("e_acc_mm")) infoRow("E (cloud term)", fmt("%.4f -> %.4f mm", ea->get("first_before")->num(), ea->get("last_kept")->num()), C_GREEN);
    if (o5) {
        ImGui::Spacing(); ImGui::TextColored(C_REG, "RESULTS");
        { const float x0 = ImGui::GetCursorPosX(); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "compare with"); ImGui::SameLine(x0 + 110); ImGui::SetNextItemWidth(-16);
          char buf[512]; std::snprintf(buf, sizeof buf, "%s", a.refDir.c_str()); if (ImGui::InputTextWithHint("##ref", "a folder with records (optional)", buf, sizeof buf)) a.refDir = buf; track(a, "reference folder"); }
        tip("a folder with the records frame_<patient>_<frame>.json of another run (for example the paper's); the results then show whether every pose is the same");
        if (colorBtn(a, "Save the results (results.csv)", C_REG, false, busy, -16, 36, IC_LOG)) saveResults(a, true);
        tip("every record of this session in <session>/results.csv: frame, settings, a_g, a, E, the final pose, and the comparison with the folder above; also saved after every registration");
        for (const auto& r : a.results) ImGui::TextColored(r.find("differs") != std::string::npos ? C_RED : r.find("= reference") != std::string::npos ? C_GREEN : C_DIM, "  %s", r.c_str());
        const float w2 = (ImGui::GetContentRegionAvail().x - 16 - 6) / 2;
        if (colorBtn(a, "<< Initial pose", C_INIT, false, false, w2, 32)) { a.phase = 1; a.step = 1; } ImGui::SameLine(0, 6);
        if (colorBtn(a, "Manual >>", C_MAN, false, false, w2, 32)) { a.phase = 3; a.manValid = false; a.view.ar = true; a.step = 6; }
    }
    ImGui::Unindent(16); sectionEnd();

    // manual operation
    if (section(a, "MANUAL", C_MAN, false, o6, run == 7, "not the paper's settings", "6  Manual: move the pose, point pairs")) { if (!o6) { a.manValid = false; a.view.ar = true; } a.phase = 3; a.step = 6; }
    ImGui::Indent(16);
    if (o6) {
        if (stepBtn(a, "Move the pose with the mouse", C_MAN, a.manMode == 0, false, -16, IC_MOVE)) { a.manMode = 0; a.step = 6; }
        tip("left drag: rotate the model about its centre; right drag: move it; wheel: along the view; shift + wheel: the scale of the depth");
        if (stepBtn(a, "Pick point pairs (Umeyama)", C_MAN, a.manMode == 1, false, -16, IC_PAIRS)) { a.manMode = 1; a.mview.yaw = a.mview.pitch = 0; for (double& s : a.mview.shift) s = 0; a.step = 6; }
        tip("click a point on the frame (it gets its depth), then the same point on the model; 3 or more pairs give a pose by the Umeyama method");
        if (a.manMode == 1) {
            const size_t np = std::min(a.pickImg.size(), a.pickModel.size());
            progressRow("Umeyama pairs (3 or more)", (int)std::min<size_t>(np, 3), 3, C_MAN);
            pointProgress("frame", a.pickImg.size(), a.pickImg.size() <= a.pickModel.size(), C_MAN); pointProgress("model", a.pickModel.size(), a.pickModel.size() < a.pickImg.size(), C_MAN);
            if (glowBtn(a, "Compute the pose from the pairs", C_MAN, np < 3, -16, 44, IC_PAIRS)) manualUmeyama(a);
        }
        if (glowBtn(a, "Register from this pose (manual)", C_MAN, busy || !a.manValid, -16, 48, IC_AXES)) startManualRun(a);
        tip("the 20 searches from the manual pose and depth scale; marked MANUAL, into <session>/manual/");
        if (colorBtn(a, "<< Registration", C_REG, false, false, -16, 32)) { a.phase = 2; a.step = 5; }
    } else ImGui::TextColored(C_DIM, "move the pose, or point pairs (Umeyama)");
    ImGui::Unindent(16); sectionEnd();

    // what is shown
    { ImGui::Spacing(); const ImVec2 p = ImGui::GetCursorScreenPos();
      ImGui::GetWindowDrawList()->AddRectFilled(p, ImVec2(p.x + 4, p.y + ImGui::GetFontSize() + 12), u32(C_VIS, 0.7f), 2.f);
      ImGui::SetCursorScreenPos(ImVec2(p.x, p.y + 6)); ImGui::Indent(16); ImGui::TextColored(C_VIS, "  VISIBILITY"); ImGui::Spacing(); }
    const float bw = (ImGui::GetContentRegionAvail().x - 16 - 6) / 2;
    toggleBtn(a, "Camera view over the frame  [A]", C_GREY, a.view.ar, 2 * bw + 6);
    toggleBtn(a, "Zones", ImVec4(0.30f, 0.80f, 0.62f, 1), a.showZones, bw); ImGui::SameLine(0, 6); toggleBtn(a, "Lines", ImVec4(1.0f, 0.42f, 0.36f, 1), a.showLines, bw);
    toggleBtn(a, "Point cloud", ImVec4(0.55f, 0.75f, 1.0f, 1), a.showCloud, bw); ImGui::SameLine(0, 6); toggleBtn(a, "Depth map", ImVec4(0.40f, 0.60f, 1.0f, 1), a.depthMap, bw);
    toggleBtn(a, "Model", ImVec4(0.95f, 0.45f, 0.40f, 1), a.showModel, bw); ImGui::SameLine(0, 6); toggleBtn(a, "Model lines", ImVec4(1.0f, 0.86f, 0.24f, 1), a.showModelLines, bw);
    toggleBtn(a, "Camera and frame (3D)", C_GREY, a.showCamera, bw); ImGui::SameLine(0, 6); toggleBtn(a, "Line pairs (3D)", ImVec4(0.30f, 0.60f, 0.90f, 1), a.showCorr, bw);
    auto slider = [&](const char* k, float* v, float lo, float hi, const char* f) {
        const float x0 = ImGui::GetCursorPosX(); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "%s", k); ImGui::SameLine(x0 + 120); ImGui::SetNextItemWidth(-16);
        ImGui::SliderFloat((std::string("##") + k).c_str(), v, lo, hi, f); track(a, k); };
    slider("point size", &a.pointSize, 1.f, 6.f, "%.0f"); slider("model opacity", &a.modelAlpha, 0.1f, 1.f, "%.2f");
    if (colorBtn(a, "Reset the 3D view", C_GREY, false, false, bw, 32)) defaultOrbit(a);
    ImGui::SameLine(0, 6); if (colorBtn(a, "Pose Library  [Q]", ImVec4(0.62f, 0.55f, 0.95f, 1), a.showLib, false, bw, 32)) a.showLib = !a.showLib;
    ImGui::Unindent(16); sectionEnd();

    // info
    ImGui::Indent(16); ImGui::Spacing();
    if (ImGui::TreeNodeEx("Info", ImGuiTreeNodeFlags_NoTreePushOnOpen)) {
        if (a.fd.ok) {
            infoRow("image", fmt("%d x %d px", a.fd.W, a.fd.H)); infoRow("fx, fy", fmt("%.1f, %.1f", a.fd.fx, a.fd.fy)); infoRow("cx, cy", fmt("%.1f, %.1f", a.fd.cx, a.fd.cy));
            infoRow("point cloud", fmt("%ld points", a.fd.nCloud)); infoRow("depth as predicted", fmt("%.3f - %.3f m", a.fd.dmin, a.fd.dmax));
        }
        if (a.md.ok) infoRow("model", fmt("%zu vertices, %zu triangles", a.md.V.size() / 3, a.md.F.size() / 3));
        wrapped(C_DIM, "point cloud: every 2nd pixel in the liver mask");
        wrapped(C_DIM, "row folder: " + rowDir(a));
        wrapped(C_DIM, "session folder: " + a.session);
    }
    ImGui::Spacing();
    { std::lock_guard<std::mutex> g(a.lk); if (busy) ImGui::TextColored(C_YELLOW, "working ..."); if (!a.msg.empty()) wrapped(C_DIM, a.msg); }
    ImGui::Unindent(16); ImGui::Dummy(ImVec2(1, 10));
    ImGui::End(); ImGui::PopStyleColor(); ImGui::PopStyleVar(3);
}

// ------------------------------------------------------------------------------------------------ the main view, per step
static void stepInput(App& a, float W, float H) {
    const bool model = a.libSel >= 0;
    const double cscale = model ? a.lib[(size_t)a.libSel].scale : 1.0;
    const ImRect r = sceneView(a, "view:main", a.fbMain, W, H - 4, model, model ? a.lib[(size_t)a.libSel].pose : Pose(), cscale);
    ImDrawList* dl = ImGui::GetWindowDrawList(); float x = r.Min.x + 18, y = r.Min.y + 16;
    const int nz = a.fd.zonePx[5] > 0 ? 6 : 5;
    dl->AddRectFilled(ImVec2(x - 10, y - 8), ImVec2(x + 236, y + 22 * nz + 4), IM_COL32(0, 0, 0, 140), 8.f);
    for (int k = 0; k < nz; ++k) { const Col c = k < (int)a.md.col.size() ? a.md.col[k] : Col{0.5f, 0.5f, 0.5f};
        dl->AddRectFilled(ImVec2(x, y + 22 * k + 3), ImVec2(x + 14, y + 22 * k + 17), imcol(c)); dl->AddText(ImVec2(x + 20, y + 22 * k), IM_COL32_WHITE, fmt("%s  %ld px", ZNAMES[k], a.fd.zonePx[k]).c_str()); }
    x = r.Max.x - 262; y = r.Min.y + 16;
    dl->AddRectFilled(ImVec2(x - 10, y - 8), ImVec2(r.Max.x - 8, y + 22 * 5 + 4), IM_COL32(0, 0, 0, 140), 8.f);
    for (int k = 0; k < 5; ++k) { dl->AddLine(ImVec2(x, y + 22 * k + 10), ImVec2(x + 22, y + 22 * k + 10), imcol(LCOL[k]), 3);
        dl->AddText(ImVec2(x + 28, y + 22 * k), IM_COL32_WHITE, fmt("%s  %s", LNAMES[k], a.fd.absent[k] ? "(none)" : std::to_string(a.fd.lines[k].size()).c_str()).c_str()); }
    if (model && (a.lib[(size_t)a.libSel].kind == "template" || a.lib[(size_t)a.libSel].kind == "placed") && !a.in.top.empty() && a.in.top[0].tex.id) {
        const float S = 170; const ImVec2 q(r.Max.x - S - 16, r.Max.y - S - 44);
        dl->AddRectFilled(ImVec2(q.x - 8, q.y - 8), ImVec2(q.x + S + 8, q.y + S + 36), IM_COL32(0, 0, 0, 170), 8.f);
        dl->AddImage((ImTextureID)(intptr_t)a.in.top[0].tex.id, q, ImVec2(q.x + S, q.y + S)); dl->AddRect(q, ImVec2(q.x + S, q.y + S), u32(C_YELLOW), 0, 0, 2);
        dl->AddText(ImVec2(q.x, q.y + S + 8), u32(C_INIT), fmt("template %d, as scored", a.in.top[0].id).c_str());
    }
    float by = r.Max.y - 34; auto btag = [&](ImU32 c, const std::string& s) { tag(dl, ImVec2(r.Min.x + 18, by), c, s); by -= 32; };
    if (a.depthMap && a.view.ar) btag(IM_COL32_WHITE, fmt("depth map: %.3f m (blue) - %.3f m (red)", a.fd.dmin, a.fd.dmax));
    btag(IM_COL32(255, 255, 255, 220), a.view.ar ? "camera view (A)" : "3D view: drag to orbit (A: camera view)");
    if (model) btag(u32(C_GREEN), "model: " + a.lib[(size_t)a.libSel].name);
    if (model && a.showCloud) btag(IM_COL32(255, 210, 120, 255), cscale == 1.0 ?
        "the depth is drawn as predicted (metres); the registration scales it to the model (a0, a_g) before it moves the model" :
        fmt("the depth is drawn at the scale of the selected result: mm = depth in m x a, a = %.4f", cscale));
}
static void cropImage(App& a, const zlgl::Tex& t, float s, const std::string& name) { ImGui::Image((ImTextureID)(intptr_t)t.id, ImVec2(s, s)); track(a, name); }
static void stepTemplates(App& a, float W, float H) {
    const Init& I = a.in;
    if (!I.ok) { ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", I.err.c_str()); return; }
    if (!I.err.empty()) ImGui::TextColored(ImVec4(1, 0.7f, 0.3f, 1), "%s", I.err.c_str());
    ImGui::BeginGroup();
    ImGui::Text("This frame (%s), as scored", a.frame.c_str()); cropImage(a, I.texQuery, 256, "img:query");
    const Cand* c = I.top.empty() ? nullptr : &I.top[(size_t)std::min(a.in.sel, (int)I.top.size() - 1)];
    if (c) { ImGui::Text("Selected: rank %d, template %d", c->rank, c->id); cropImage(a, c->tex, 256, "img:selected");
        ImGui::Text("direction (%d, %d), roll %d deg, size %.2f, position %d", c->dx, c->dy, c->inp, c->fill, c->pi);
        ImGui::Text("this frame: total %.4f  (zones %.4f, lines %.4f)", c->total, c->regU, c->bandF); ImGui::Text("group mean: %.4f", c->mean); }
    ImGui::EndGroup(); ImGui::SameLine(0, 24);
    ImGui::BeginGroup();
    ImGui::TextColored(C_INIT, "Top 20 of group %s (by the group mean)", I.group.c_str()); ImGui::SameLine(); ImGui::TextColored(C_DIM, "  yellow frame: the chosen template");
    const float th = std::max(60.f, std::min({150.f, (W - 330) / 5 - 14, (H - 40) / 4 - 48}));
    for (size_t i = 0; i < I.top.size(); ++i) {
        const Cand& t = I.top[i]; if (i % 5) ImGui::SameLine();
        ImGui::BeginGroup(); ImGui::PushID((int)i);
        const bool chosen = t.rank == 1, sel = (int)i == a.in.sel;
        ImGui::PushStyleColor(ImGuiCol_Button, chosen ? C_YELLOW : sel ? C_INIT : ImVec4(0.12f, 0.13f, 0.16f, 1));
        if (ImGui::ImageButton("t", (ImTextureID)(intptr_t)t.tex.id, ImVec2(th, th))) a.in.sel = (int)i;
        track(a, "tpl:" + std::to_string(t.rank)); ImGui::PopStyleColor();
        if (chosen) ImGui::TextColored(C_YELLOW, "#%d CHOSEN  %.4f", t.rank, t.mean); else ImGui::Text("#%d  mean %.4f", t.rank, t.mean);
        ImGui::TextDisabled("this frame %.4f", t.total);
        ImGui::PopID(); ImGui::EndGroup();
    }
    ImGui::EndGroup();
}
static void stepPlacement(App& a, float W, float H) {
    const Init& I = a.in;
    if (!I.ok) { ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", I.err.c_str()); return; }
    const float iw = (W - 24) / 2, ih = std::max(200.f, H - 240);
    ImDrawList* dl = ImGui::GetWindowDrawList();
    // an image (W x H px) on a canvas that also holds its square (half side h around cx, cy); returns pixel -> screen
    auto canvas = [&](const char* id, const zlgl::Tex& t, const zlgl::Tex* over, double cx, double cy, double h, ImU32 c, const char* label, bool ray) {
        const double x0 = std::min(0.0, cx - h) - 20, y0 = std::min(0.0, cy - h) - 20, x1 = std::max((double)a.fd.W, cx + h) + 20, y1 = std::max((double)a.fd.H, cy + h) + 20;
        const float s = (float)std::min(iw / (x1 - x0), ih / (y1 - y0));
        const ImVec2 o = ImGui::GetCursorScreenPos(); ImGui::InvisibleButton(id, ImVec2((float)(x1 - x0) * s, (float)(y1 - y0) * s)); track(a, id);
        auto P = [&](double x, double y) { return ImVec2(o.x + (float)(x - x0) * s, o.y + (float)(y - y0) * s); };
        dl->AddRectFilled(P(x0, y0), P(x1, y1), IM_COL32(0, 0, 0, 255), 8.f);
        dl->AddImage((ImTextureID)(intptr_t)t.id, P(0, 0), P(a.fd.W, a.fd.H));
        if (over) dl->AddImage((ImTextureID)(intptr_t)over->id, P(0, 0), P(a.fd.W, a.fd.H), ImVec2(0, 0), ImVec2(1, 1), IM_COL32(255, 255, 255, 110));
        dl->AddRect(P(0, 0), P(a.fd.W, a.fd.H), IM_COL32(120, 120, 130, 255));
        dl->AddRect(P(cx - h, cy - h), P(cx + h, cy + h), c, 0, 0, 3); dl->AddCircleFilled(P(cx, cy), 6, c);
        dl->AddText(ImVec2(P(cx - h, cy - h).x + 6, P(cx - h, cy - h).y + 4), c, label);
        if (ray) dl->AddCircle(P(I.up, I.vp), 10, IM_COL32(255, 80, 200, 255), 0, 3);
    };
    ImGui::BeginGroup(); ImGui::Text("Template %d as rendered (Z = %.1f mm): its square", I.top.empty() ? -1 : I.top[0].id, I.Z);
    canvas("img:template", I.texMap, nullptr, I.tplBox[0], I.tplBox[1], I.tplBox[2], IM_COL32(255, 210, 40, 255), "template square", false); ImGui::EndGroup();
    ImGui::SameLine(0, 24);
    ImGui::BeginGroup(); ImGui::Text("Frame %s: the square of the labelled liver", a.frame.c_str());
    canvas("img:frame", a.fd.texRgb, &a.fd.texZones, I.qBox[0], I.qBox[1], I.qBox[2], IM_COL32(80, 230, 255, 255), "frame square", true); ImGui::EndGroup();
    ImGui::Spacing();
    if (ImGui::BeginTable("pl", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_SizingFixedFit)) {
        auto row = [](const char* k, const std::string& v) { ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextUnformatted(k); ImGui::TableNextColumn(); ImGui::TextUnformatted(v.c_str()); };
        row("template distance Z", fmt("%.2f mm", I.Z));
        row("half sides (template / frame)", fmt("%.1f / %.1f px", I.tplBox[2], I.qBox[2]));
        row("placed distance Z' = Z x ratio", fmt("%.2f mm", I.Zp));
        row("placed centre on the image (u', v')", fmt("(%.1f, %.1f) px  (pink circle)", I.up, I.vp));
        row("pushed away from the camera", fmt("%.2f mm (nearest vertex at least 5 mm in front)", I.push));
        row("final distance", fmt("%.2f mm", I.Zf));
        row("model centre in the camera t'", fmt("(%.1f, %.1f, %.1f) mm", I.tPrime[0], I.tPrime[1], I.tPrime[2]));
        ImGui::EndTable();
    }
}
static void stepRay(App& a, float W, float H) {
    const Init& I = a.in;
    if (!I.ok || !I.havePose) { ImGui::TextColored(ImVec4(1, 0.5f, 0.4f, 1), "%s", I.err.c_str()); return; }
    const float iw = (W - 24) / 2;
    zlgl::View v = a.view; v.ar = true;
    ImGui::BeginGroup(); ImGui::Text("Before: the template's rotation at the placed centre"); viewItem(a, "view:before", a.fbBefore, iw, H - 70); ImGui::EndGroup();
    requestView(a, a.fbBefore, v, true, I.before, false, false, false, a.showModelLines);
    ImGui::SameLine(0, 24);
    ImGui::BeginGroup(); ImGui::Text("After: rotated with the view ray (%.2f deg) = the initial pose", I.angle); viewItem(a, "view:after", a.fbAfter, iw, H - 70); ImGui::EndGroup();
    requestView(a, a.fbAfter, v, true, I.after, false, false, false, a.showModelLines);
    ImGui::TextColored(C_DIM, "The button \"Rotate with the view ray\" (sidebar, INITIAL POSE) puts the model at this pose: the initial pose.");
}
static void addInitialEntry(App& a) {
    const Init& I = a.in; if (!I.havePose || a.stepSeen >= 4) return;
    Entry e; e.kind = "initial"; e.name = fmt("Initial pose (template %d)", I.top.empty() ? -1 : I.top[0].id); e.time = stamp("%H:%M:%S"); e.pose = I.after; e.scale = 1.0;
    e.note = "the paper's initial pose of frame " + a.frame + " (rigid; the depth as predicted)"; addEntry(a, e); a.stepSeen = 4; a.initStage = 3;
}
// the initial pose by the buttons: the paper's template-matching result of the group, then the placement, then the rotation with the view ray
static void selectKind(App& a, const std::string& kind) { for (size_t i = 0; i < a.lib.size(); ++i) if (a.lib[i].kind == kind) a.libSel = (int)i; }
static void doTemplate(App& a) {
    const Init& I = a.in; if (!I.ok || I.top.empty() || !I.havePose) { logMsg(a, "no template-matching result for this frame: " + I.err); return; }
    if (a.initStage >= 1) { selectKind(a, "template"); return; }
    Entry e; e.kind = "template"; e.name = fmt("Template %d as rendered", I.top[0].id); e.time = stamp("%H:%M:%S"); e.scale = 1.0; e.pose.R = I.before.R;
    { auto rc = zlgl::mulv(I.before.R, a.md.c0); for (int k = 0; k < 3; ++k) e.pose.t[k] = I.tTpl[k] - rc[k]; }   // the model centre where the template had it (distance Z)
    e.note = fmt("the chosen template of group %s (group mean %.4f): its rotation, at its own centre and distance Z = %.1f mm", I.group.c_str(), I.top[0].mean, I.Z);
    addEntry(a, e); a.initStage = 1; a.view.ar = true;
}
static void doPlace(App& a) {
    const Init& I = a.in; if (a.initStage < 1) return;
    if (a.initStage >= 2) { selectKind(a, "placed"); return; }
    Entry e; e.kind = "placed"; e.name = fmt("Placed: distance %.1f mm, centre (%.0f, %.0f) px", I.Zf, I.up, I.vp); e.time = stamp("%H:%M:%S"); e.scale = 1.0; e.pose = I.before;
    e.note = fmt("the template moved onto the frame's liver: Z' = Z x (template half side / frame half side) = %.2f mm, centre (%.1f, %.1f) px", I.Zp, I.up, I.vp);
    addEntry(a, e); a.initStage = 2;
}
static void doRotate(App& a) {
    if (a.initStage < 2) return;
    if (a.stepSeen >= 4) { selectKind(a, "initial"); a.initStage = 3; return; }
    addInitialEntry(a);
}
// the log at the bottom of the view: what runs now (the command, the time, the last lines of its output) and the window's log
static void readConsoleTail(App& a) {
    std::string con, cmd; double el = 0;
    { std::lock_guard<std::mutex> g(g_runLk); con = g_runConsole; cmd = g_runCmd; el = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_runT0).count(); }
    (void)el;
    if (con.empty() || ImGui::GetTime() - a.conT < 0.5) return;
    a.conT = ImGui::GetTime(); a.conFile = con;
    std::ifstream f(con, std::ios::binary); if (!f) return;
    f.seekg(0, std::ios::end); const std::streamoff n = f.tellg(); const std::streamoff k = std::min<std::streamoff>(n, 6000); f.seekg(n - k);
    std::string s((size_t)k, '\0'); f.read(&s[0], k);
    std::vector<std::string> L; std::string cur; for (char ch : s) { if (ch == '\n' || ch == '\r') { if (!cur.empty()) L.push_back(cur); cur.clear(); } else cur += ch; } if (!cur.empty()) L.push_back(cur);
    if (k < n && !L.empty()) L.erase(L.begin());   // the first line may be cut
    if (L.size() > 12) L.erase(L.begin(), L.end() - 12);
    a.conTail = L;
}
static void logPanel(App& a, float h) {
    readConsoleTail(a);
    std::string cmd; double el = 0; { std::lock_guard<std::mutex> g(g_runLk); cmd = g_runCmd; el = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_runT0).count(); }
    const int run = a.running.load();
    beginPanel("##logpanel", ImVec2(-1, h));
    ImGui::TextColored(C_DIM, "LOG"); ImGui::SameLine(0, 14);
    if (run > 0) {
        const char* sp = "|/-\\"; ImGui::TextColored(C_YELLOW, "%c  running", sp[(int)(ImGui::GetTime() * 8) % 4]); ImGui::SameLine(0, 10);
        if (!cmd.empty()) { std::string c = cmd; const size_t e = c.find(".exe"); if (e != std::string::npos) { const size_t b = c.find_last_of("\\/", e); c = "zlreg" + c.substr(e + 4); (void)b; }
            ImGui::TextColored(C_TEXT, "%s", c.c_str()); ImGui::SameLine(0, 10); ImGui::TextColored(C_YELLOW, "%.0f s", el); }
        else ImGui::TextColored(C_TEXT, "%.0f s", ImGui::GetTime() - a.jobT0);
    } else ImGui::TextColored(C_GREEN, "ready");
    ImGui::SameLine(); ImGui::SetCursorPosX(ImGui::GetWindowWidth() - 150); ImGui::TextColored(C_DIM, "L: hide the log");
    const float cw = ImGui::GetContentRegionAvail().x, ch = ImGui::GetContentRegionAvail().y;
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.02f, 0.025f, 0.04f, 1)); ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 6.f);
    ImGui::BeginChild("##logwin", ImVec2(cw * 0.52f, ch), ImGuiChildFlags_AlwaysUseWindowPadding);
    { std::lock_guard<std::mutex> g(a.lk);
      for (const auto& l : a.logLines) { const ImVec4 c = l.find("failed") != std::string::npos || l.find("DIFFERENT") != std::string::npos || l.find("differs") != std::string::npos ? C_RED :
              l.find("start") != std::string::npos ? C_YELLOW : l.find("equal") != std::string::npos || l.find("same bytes") != std::string::npos || l.find("done") != std::string::npos ? C_GREEN : C_TEXT;
          ImGui::PushStyleColor(ImGuiCol_Text, c); ImGui::TextUnformatted(l.c_str()); ImGui::PopStyleColor(); } }
    if (ImGui::GetScrollY() >= ImGui::GetScrollMaxY() - 30) ImGui::SetScrollHereY(1.f);
    ImGui::EndChild(); ImGui::SameLine(0, 8);
    ImGui::BeginChild("##conwin", ImVec2(0, ch), ImGuiChildFlags_AlwaysUseWindowPadding);
    ImGui::TextColored(C_DIM, "output of the command%s", a.conFile.empty() ? "" : ("  (" + fs::path(a.conFile).filename().string() + ")").c_str());
    for (const auto& l : a.conTail) ImGui::TextColored(run > 0 ? C_TEXT : C_DIM, "%s", l.c_str());
    ImGui::EndChild();
    ImGui::PopStyleVar(); ImGui::PopStyleColor();
    endPanel();
}
static void hintPill(App& a) {
    std::string s; ImVec4 c = C_INPUT; const int run = a.running.load(); const Init& I = a.in; const int sec = (int)(ImGui::GetTime() - a.jobT0);
    if (run == 8) { s = fmt("Generating the templates ...  %d s", sec); c = C_YELLOW; }
    else if (run == 1) { s = fmt("Template matching: scoring the 14,742 templates on the frames of the group ...  %d s  (about 25 s)", sec); c = C_YELLOW; }
    else if (run == 9) { s = fmt("Building the input from your files ...  %d s", sec); c = C_YELLOW; }
    else if (a.phase == 0 && a.srcMode == 1 && a.input == "own") { s = "The input is built (input set own).  Proceed to the initial pose >>"; c = C_INPUT; }
    else if (a.phase == 0 && a.srcMode == 1) { s = "Drop your files (or choose them), then  Build the input"; c = C_INPUT; }
    else if (a.phase == 0) { s = "Choose a group and a frame of it, then  Proceed to the initial pose >>"; c = C_INPUT; }
    else if (a.phase == 1) { c = C_INIT;
        s = a.initStage == 0 ? (tplReady(a) ? "Press  Template matching : the template that fits the group best (about 25 s)" : "Press  Generate templates : the templates of the patient's liver model") :
            a.initStage == 1 ? fmt("Template %d as rendered.  Press  Place : moved onto the frame's liver", I.top.empty() ? -1 : I.top[0].id) :
            a.initStage == 2 ? "Placed.  Press  Rotate with the view ray" : "The initial pose.  Proceed to Registration >>"; }
    else if (a.phase == 2) { c = C_REG; const int done = std::max(0, (int)a.searches.size() - 1);
        if (run == 2) s = fmt("Computing a_g of the group ...  %d s", sec);
        else if (run == 3 || run == 7) s = fmt("Registration running: search %d / %d  (%d s)", done, a.sessionsN, sec);
        else if (run == 5) s = fmt("Ctrl+G: search %d / %d done.  Press Ctrl+G for the next search", done, a.sessionsN);
        else if (std::isnan(a.agGroup)) s = "Press  Compute a_g of the group : the depth is scaled to the model";
        else if (!a.haveReg) s = fmt("a_g = %.4f.  Press  Register (20 searches) , or Ctrl+G for one search at a time", a.agGroup);
        else if (a.searches.size() > 1) s = fmt("Registered: E %.4f -> %.4f mm.  Replay the searches, or choose another frame", a.searches[1].eBefore, a.searches.back().eKept);
        else s = "Registered."; }
    else { c = ImVec4(0.80f, 0.62f, 1.f, 1); s = a.manMode == 0 ? "MANUAL: move the model with the mouse, then  Register from this pose" : "MANUAL: click a point on the frame, then the same point on the model (3 or more pairs)"; }
    ImDrawList* dl = ImGui::GetWindowDrawList(); ImFont* f = ImGui::GetFont(); const float fs = ImGui::GetFontSize() * 1.2f;
    const ImVec2 ts = f->CalcTextSizeA(fs, FLT_MAX, 0.f, s.c_str()); const float W = ImGui::GetContentRegionAvail().x; const ImVec2 o = ImGui::GetCursorScreenPos();
    const float pw = ts.x + 48, ph = ts.y + 18, x0 = o.x + std::max(0.f, (W - pw) * 0.5f);
    dl->AddRectFilled(ImVec2(x0, o.y), ImVec2(x0 + pw, o.y + ph), u32(BG_PILL), 12.f); dl->AddText(f, fs, ImVec2(x0 + 24, o.y + 9), u32(c), s.c_str());
    ImGui::Dummy(ImVec2(W, ph + 6));
}
static std::string stepText(App& a, int page) {
    const Init& I = a.in;
    switch (page) {
    case 1: return "The frame with the zone labels and the lines of the input (A: camera view), and the depth as a point cloud in camera mm, coloured by zone."
                   " A off: left drag orbits, right drag pans, the wheel zooms.";
    case 2: return "Every template (a rendered view of the liver model: 42 viewing directions x 13 rolls x 3 sizes x 9 positions = 14,742) is cut to its square and"
                   " compared with the frame's zones and lines, cut the same way (128 x 128). Score = (zone overlap + line agreement) / 2. One template is chosen for"
                   " the whole group: the highest mean score over the group's frames.";
    case 3: return "The chosen template is placed per frame from two squares: the square around the template's zones and the square around the frame's labelled liver."
                   " Distance Z' = Z x (template half side / frame half side); position: the template's square centre is moved onto the frame's.";
    case 4: return fmt("The template was rendered with its centre at (u, v) of the template grid; at the placed centre the same rotation would show the model from another"
                       " angle. The model is rotated with the view ray (the smallest rotation from the template's centre ray to the placed centre ray): %.2f degrees.", I.angle);
    case 5: return fmt("The depth is first scaled to the model: a0 of this frame (the scale that puts the depth on the model at the initial pose), then a_g = the median of a0"
                       " over the group's frames. The registration then runs %d searches; each search runs 10 CMA-ES runs from the current best pose and is kept only if E"
                       " decreases (E = the distance of the depth points to the model + the distance of the 3D lines, mm). Ctrl+G runs the next search (the same run as the"
                       " paper, held between searches).", a.sessionsN);
    default: return a.manMode == 0 ? "Left drag: rotate the model about its centre;  right drag: move it in the view plane;  wheel: move it along the view;  shift + wheel: scale the depth."
                                   : "Click a point on the frame (it gets its depth), then the same anatomical point on the model; 3 or more pairs -> Compute. Drag on the model view to turn it.";
    }
}
static void mainView(App& a) {
    const ImGuiViewport* vp = ImGui::GetMainViewport(); const float SW = 400;
    ImGui::SetNextWindowPos(vp->WorkPos); ImGui::SetNextWindowSize(ImVec2(vp->WorkSize.x - SW, vp->WorkSize.y));
    ImGui::PushStyleColor(ImGuiCol_WindowBg, ImVec4(0, 0, 0, 1)); ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.f); ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14, 12));
    ImGui::Begin("##main", nullptr, ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_NoBringToFrontOnFocus);
    static const char* titles[7] = {"", "Input", "Template matching", "Placement", "Rotation with the view ray", "Registration: the 20 searches", "MANUAL  (not the paper's settings)"};
    const ImVec4 sc = a.step == 1 ? C_INPUT : a.step <= 4 ? C_INIT : a.step == 5 ? C_REG : C_MAN;
    if (a.step >= 2 && a.step <= 4) {   // a detail page of the initial pose
        if (colorBtn(a, "<  Back to the view", C_INIT, false, false, 0, 32)) a.step = 1;
        ImGui::SameLine(0, 12); ImGui::AlignTextToFramePadding(); ImGui::TextColored(C_DIM, "details of the initial pose");
        stepHeader("DETAILS", sc, titles[a.step], a.frame + "     " + a.input + " / " + a.depth + " / arm " + a.arm, stepText(a, a.step));
    } else hintPill(a);
    const float LH = a.showLog ? 210.f : 0.f;   // the log panel at the bottom
    const ImVec2 av0 = ImGui::GetContentRegionAvail(), av(av0.x, av0.y - LH - (LH > 0 ? 8 : 0)); const ImVec2 top = ImGui::GetCursorScreenPos();
    ImGui::BeginChild("##stepview", av, ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar | ImGuiWindowFlags_NoScrollWithMouse);
    if (!a.fd.ok) ImGui::TextColored(C_RED, "cannot load the frame: %s", a.fd.err.c_str());
    else if (a.step == 1) stepInput(a, av.x, av.y);
    else if (a.step == 2) stepTemplates(a, av.x, av.y);
    else if (a.step == 3) stepPlacement(a, av.x, av.y);
    else if (a.step == 4) stepRay(a, av.x, av.y);
    else if (a.step == 5) stepRegistration(a, av.x, av.y);
    else stepManual(a, av.x, av.y);
    ImGui::EndChild();
    if (LH > 0) { ImGui::SetCursorScreenPos(ImVec2(top.x, top.y + av.y + 8)); logPanel(a, LH); }
    ImGui::End(); ImGui::PopStyleVar(2); ImGui::PopStyleColor();
}

// ------------------------------------------------------------------------------------------------ keys and the script
static void onKey(App& a, int key, int mods) {
    if (ImGui::GetIO().WantTextInput) return;
    if (key == GLFW_KEY_A && !mods) a.view.ar = !a.view.ar;
    else if (key == GLFW_KEY_Q && !mods) a.showLib = !a.showLib;
    else if (key == GLFW_KEY_L && !mods) a.showLog = !a.showLog;
    else if (key >= GLFW_KEY_1 && key <= GLFW_KEY_5 && !mods) { a.step = key - GLFW_KEY_0; if (a.step == 5) a.phase = 2; else if (a.step >= 2) a.phase = 1; }
    else if (key == GLFW_KEY_G && (mods & GLFW_MOD_CONTROL)) pressCtrlG(a);
    else if (key == GLFW_KEY_F12) a.pendingShot = a.session + "/screenshots/" + stamp("%H%M%S") + ".png";
}
static void keyCb(GLFWwindow*, int key, int, int action, int mods) { if (g_app && action == GLFW_PRESS) onKey(*g_app, key, mods); }
static void dropCb(GLFWwindow*, int n, const char** paths) { if (!g_app) return; std::lock_guard<std::mutex> g(g_app->lk); for (int i = 0; i < n; ++i) g_app->drops.push_back(paths[i]); }
static int keyCode(const std::string& k) {
    if (k.size() == 1 && std::isalpha((unsigned char)k[0])) return GLFW_KEY_A + (std::toupper((unsigned char)k[0]) - 'A');
    if (k.size() == 1 && std::isdigit((unsigned char)k[0])) return GLFW_KEY_0 + (k[0] - '0');
    if (k == "F12") return GLFW_KEY_F12; if (k == "ESC") return GLFW_KEY_ESCAPE; return -1;
}
static void shot(GLFWwindow* win, const std::string& path) {
    int w = 0, h = 0; glfwGetFramebufferSize(win, &w, &h); if (w <= 0 || h <= 0) return;
    std::vector<unsigned char> px((size_t)w * h * 3), fl((size_t)w * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1); glReadBuffer(GL_BACK); glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    for (int y = 0; y < h; ++y) std::memcpy(&fl[(size_t)y * w * 3], &px[(size_t)(h - 1 - y) * w * 3], (size_t)w * 3);
    fs::create_directories(fs::path(path).parent_path()); stbi_write_png(path.c_str(), w, h, 3, fl.data(), w * 3);
}
// script: wait N | key A | key ctrl+G | click <label> | drag <label> x0 y0 x1 y1 [right] | wheel <label> n | waitidle | shot <name> | quit
static void scriptStep(App& a) {
    Script& s = a.sc; ImGuiIO& io = ImGui::GetIO();
    if (!s.queue.empty()) { auto f = s.queue.front(); s.queue.pop_front(); f(); return; }
    if (s.wait > 0) { --s.wait; return; }
    while (s.pc < s.lines.size()) {
        std::istringstream is(s.lines[s.pc++]); std::string cmd; is >> cmd; if (cmd.empty() || cmd[0] == '#') continue;
        std::string rest; std::getline(is, rest); while (!rest.empty() && rest[0] == ' ') rest.erase(0, 1);
        logMsg(a, "script: " + cmd + " " + rest);
        if (cmd == "wait") { s.wait = std::max(0, std::atoi(rest.c_str())); return; }
        if (cmd == "waitidle") { if (a.running.load() != 0 || a.wantLoad) { --s.pc; s.wait = 10; } else s.wait = 5; return; }
        if (cmd == "waitsearch") {   // until the search of the last Ctrl+G press (or search 0 of a new run) is in
            const bool in = (int)a.searches.size() >= a.pressed + 1 || a.running.load() == 0; if (!in) { --s.pc; s.wait = 5; } else s.wait = 3; return; }
        if (cmd == "key") {
            int mods = 0; std::string k = rest; size_t p;
            while ((p = k.find('+')) != std::string::npos) { const std::string m = k.substr(0, p); k = k.substr(p + 1); if (m == "ctrl") mods |= GLFW_MOD_CONTROL; else if (m == "shift") mods |= GLFW_MOD_SHIFT; else if (m == "alt") mods |= GLFW_MOD_ALT; }
            const int kc = keyCode(k); if (kc >= 0) onKey(a, kc, mods); s.wait = 3; return;
        }
        if (cmd == "click") {
            auto it = a.rects.find(rest); if (it == a.rects.end()) { logMsg(a, "script: no item '" + rest + "'"); continue; }
            const ImVec2 c = it->second.GetCenter();
            s.queue.push_back([c, &s]() { s.mouse = c; s.mouseSet = true; });
            s.queue.push_back([&io]() { io.AddMouseButtonEvent(0, true); });
            s.queue.push_back([&io]() { io.AddMouseButtonEvent(0, false); });
            s.wait = 3; return;
        }
        if (cmd == "clickat") {   // clickat <label> fx fy: a click at that fraction of the item
            std::istringstream ds(rest); std::string lab; float fx = 0.5f, fy = 0.5f; ds >> lab >> fx >> fy;
            auto it = a.rects.find(lab); if (it == a.rects.end()) { logMsg(a, "script: no item '" + lab + "'"); continue; }
            const ImVec2 c(it->second.Min.x + fx * it->second.GetWidth(), it->second.Min.y + fy * it->second.GetHeight());
            s.queue.push_back([c, &s]() { s.mouse = c; s.mouseSet = true; });
            s.queue.push_back([&io]() { io.AddMouseButtonEvent(0, true); });
            s.queue.push_back([&io]() { io.AddMouseButtonEvent(0, false); });
            s.wait = 3; return;
        }
        if (cmd == "drag") {
            std::istringstream ds(rest); std::string lab; float x0, y0, x1, y1; std::string btn; ds >> lab >> x0 >> y0 >> x1 >> y1 >> btn;
            auto it = a.rects.find(lab); if (it == a.rects.end()) { logMsg(a, "script: no item '" + lab + "'"); continue; }
            const ImRect r = it->second; const int b = btn == "right" ? 1 : 0; const int n = 20;
            auto at = [r](float fx, float fy) { return ImVec2(r.Min.x + fx * r.GetWidth(), r.Min.y + fy * r.GetHeight()); };
            const ImVec2 A0 = at(x0, y0), A1 = at(x1, y1);
            s.queue.push_back([A0, &s]() { s.mouse = A0; s.mouseSet = true; });
            s.queue.push_back([b, &io]() { io.AddMouseButtonEvent(b, true); });
            for (int i = 1; i <= n; ++i) s.queue.push_back([A0, A1, i, n, &s]() { s.mouse = ImVec2(A0.x + (A1.x - A0.x) * i / n, A0.y + (A1.y - A0.y) * i / n); });
            s.queue.push_back([b, &io]() { io.AddMouseButtonEvent(b, false); });
            s.wait = 3; return;
        }
        if (cmd == "wheel") {
            std::istringstream ds(rest); std::string lab; float n = 0; ds >> lab >> n; auto it = a.rects.find(lab); if (it == a.rects.end()) continue;
            const ImVec2 c = it->second.GetCenter();
            s.queue.push_back([c, &s]() { s.mouse = c; s.mouseSet = true; }); s.queue.push_back([n, &io]() { io.AddMouseWheelEvent(0, n); }); s.wait = 3; return;
        }
        if (cmd == "shot") { a.pendingShot = s.shotDir + "/" + rest + ".png"; s.wait = 1; return; }
        if (cmd == "drop") { { std::lock_guard<std::mutex> g(a.lk); a.drops.push_back(rest); } s.wait = 3; return; }
        if (cmd == "type") { std::istringstream ds(rest); std::string what, val; ds >> what; std::getline(ds, val); while (!val.empty() && val[0] == ' ') val.erase(0, 1);
            if (what == "patient") a.srcPt = val; else if (what == "ref") a.refDir = val; s.wait = 2; return; }
        if (cmd == "quit") { a.quit = true; return; }
        logMsg(a, "script: unknown command " + cmd);
    }
    s.active = false;
}

static int main_gui(int argc, char** argv) {
    App& a = *new App(); g_app = &a; a.exe = selfExe();
    fs::current_path(p2WorkRoot());
    a.pathsFile = "config/paths.json"; a.session = "gui/" + stamp("%Y%m%d_%H%M%S");
    std::string script;
    for (int i = 1; i + 1 < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--paths") a.pathsFile = argv[i + 1]; else if (k == "--out") a.session = argv[i + 1]; else if (k == "--tpl-dir") a.tplDir = argv[i + 1];
        else if (k == "--script") script = argv[i + 1]; else if (k == "--shots") a.sc.shotDir = argv[i + 1]; else if (k == "--frame") a.frame = argv[i + 1];
        else if (k == "--ref") a.refDir = argv[i + 1];
        else if (k == "--tpl-folder") a.tplFolder = argv[i + 1];
        else if (k == "--rects") a.rectsFile = argv[i + 1];
    }
    try { a.paths = pj::parse(readFile(a.pathsFile)); } catch (...) { std::fprintf(stderr, "cannot read %s\n", a.pathsFile.c_str()); return 1; }
    a.workPaths = a.paths;
    if (exists(sesPaths(a))) try { a.paths = pj::parse(readFile(sesPaths(a))); a.pathsFile = sesPaths(a); a.ownInit = true; } catch (...) {}   // a session with its own initial poses
    reloadLists(a);
    if (!script.empty()) { std::istringstream is(readFile(script)); std::string l; while (std::getline(is, l)) { if (!l.empty() && l.back() == '\r') l.pop_back(); a.sc.lines.push_back(l); } a.sc.active = true;
        if (a.sc.shotDir.empty()) a.sc.shotDir = a.session + "/screenshots"; }
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    a.win = glfwCreateWindow(1600, 1000, "zlreg - zone and line registration", nullptr, nullptr); if (!a.win) return 1;
    glfwMakeContextCurrent(a.win); glfwSwapInterval(1); glewExperimental = GL_TRUE; glewInit();
    glfwSetKeyCallback(a.win, keyCb);   // before ImGui, which chains it
    glfwSetDropCallback(a.win, dropCb);
    AppImGuiBoot::init(a.win);
    { ImGuiStyle& st = ImGui::GetStyle(); st.Colors[ImGuiCol_PopupBg] = ImVec4(0.08f, 0.09f, 0.11f, 1.f); st.PopupRounding = 4.f; st.PopupBorderSize = 1.f; }
    {   // the font of the sidebar: Yu Gothic Medium 18 px where it exists (Windows), else the font set by AppImGuiBoot
        const char* yu = "C:\\Windows\\Fonts\\YuGothM.ttc";
        if (exists(yu)) { ImGuiIO& io = ImGui::GetIO(); io.Fonts->Clear(); ImFontConfig c; c.OversampleH = 1; c.OversampleV = 1; c.PixelSnapH = true; io.Fonts->AddFontFromFileTTF(yu, 18.f, &c); }
    }
    a.R.init();
    while (!glfwWindowShouldClose(a.win) && !a.quit) {
        glfwPollEvents();
        pollSearches(a);
        const int r = a.running.load(); if (r < 0) { if (a.worker.joinable()) a.worker.join(); a.running = 0; pollSearches(a); if (r != -99) jobDone(a, -r); }
        if (a.wantLoad && a.running.load() == 0) { loadAll(a); a.wantLoad = false; }
        ImGui_ImplOpenGL3_NewFrame(); ImGui_ImplGlfw_NewFrame();
        // the script's pointer goes after the backend's (real cursor) position and before the script's button events of this frame
        if (a.sc.mouseSet) ImGui::GetIO().AddMousePosEvent(a.sc.mouse.x, a.sc.mouse.y);
        if (a.sc.active) scriptStep(a);
        if (a.sc.mouseSet) ImGui::GetIO().AddMousePosEvent(a.sc.mouse.x, a.sc.mouse.y);
        ImGui::NewFrame();
        { std::vector<std::string> dr; { std::lock_guard<std::mutex> g(a.lk); dr.swap(a.drops); }   // dropped: a folder of templates, or a template file
          for (const std::string& d : dr) { std::error_code ec; fs::path q(d); bool tpl = false;
              if (fs::is_regular_file(q, ec) && q.filename().string().rfind("tpl_", 0) == 0) { q = q.parent_path(); tpl = true; }
              else if (fs::is_directory(q, ec)) for (auto it = fs::directory_iterator(q, ec); it != fs::directory_iterator(); it.increment(ec)) if (it->path().filename().string().rfind("tpl_", 0) == 0) { tpl = true; break; }
              if (tpl) { a.tplFolder = q.generic_string(); logMsg(a, "template folder: " + a.tplFolder); }
              else { dropToSource(a, q); a.srcMode = 1; a.phase = 0;
                  logMsg(a, fmt("dropped %s: camera %s, model %s, 3D labels %s, %zu images, %zu 2D annotations, %zu depths", q.filename().string().c_str(), a.srcCamera.empty() ? "-" : "ok",
                                a.srcModel.empty() ? "-" : "ok", a.srcLabels.empty() ? "-" : "ok", a.srcImages.size(), a.srcAnns.size(), a.srcDepths.size())); } } }
        sidebar(a); mainView(a); libraryWindow(a); templatesPopup(a); savedPopup(a);
        if (!a.rectsFile.empty() && ++a.frameNo % 10 == 0) {   // label <tab> x0 y0 x1 y1 (client pixels), and the state
            const char T = 9, N = 10; std::ostringstream o;
            o << "#state" << T << a.running.load() << T << a.phase << T << a.srcMode << T << a.input << T << a.frame << T << a.initStage << T << (int)ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopupId) << T << !a.srcCamera.empty() << T << !a.srcModel.empty() << T << !a.srcLabels.empty() << T << a.srcImages.size() << T << a.srcAnns.size() << T << a.srcDepths.size() << N;
            for (const auto& kv : a.rects) o << kv.first << T << kv.second.Min.x << T << kv.second.Min.y << T << kv.second.Max.x << T << kv.second.Max.y << N;
            { std::ofstream f(a.rectsFile + ".tmp", std::ios::binary); f << o.str(); } std::error_code ec; fs::rename(a.rectsFile + ".tmp", a.rectsFile, ec); }
        renderPending(a);
        int w = 0, h = 0; glfwGetFramebufferSize(a.win, &w, &h); glViewport(0, 0, w, h); glClearColor(0.07f, 0.075f, 0.094f, 1); glClear(GL_COLOR_BUFFER_BIT);
        AppImGuiBoot::endFrame();
        if (!a.pendingShot.empty()) { shot(a.win, p2WorkRoot() + "/" + a.pendingShot); logMsg(a, "screenshot " + a.pendingShot); a.pendingShot.clear(); }
        glfwSwapBuffers(a.win);
    }
    stopRun(a);   // a Ctrl+G run that waits for the next press ends
    if (a.worker.joinable()) a.worker.join();
    AppImGuiBoot::shutdown(); glfwDestroyWindow(a.win); glfwTerminate();
    return 0;
}

}

int zl_gui_main(int argc, char** argv) { return zlgui::main_gui(argc, argv); }

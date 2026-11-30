#include <GL/glew.h>
#include <GLFW/glfw3.h>
#include <windows.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "AppImGuiBoot.h"
#include "stb_image.h"
#include "stb_image_write.h"
#include "pyjson.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "WorkRoot.h"

namespace fs = std::filesystem;

namespace p2gui {
using pj::V;

static std::string readFile(const std::string& p) { std::ifstream f(p, std::ios::binary); std::ostringstream ss; ss << f.rdbuf(); return ss.str(); }
static bool exists(const std::string& p) { std::error_code ec; return fs::exists(p, ec); }
static std::string selfExe() { char b[MAX_PATH * 4]; const DWORD n = GetModuleFileNameA(nullptr, b, (DWORD)sizeof b); return std::string(b, n); }
static std::string stamp(const char* f) { std::time_t t = std::time(nullptr); char b[64]; std::strftime(b, sizeof b, f, std::localtime(&t)); return b; }

struct Tex { GLuint id = 0; int w = 0, h = 0; };
static Tex loadTex(const std::string& path) {
    Tex t; int n = 0; unsigned char* d = stbi_load(path.c_str(), &t.w, &t.h, &n, 4); if (!d) return t;
    glGenTextures(1, &t.id); glBindTexture(GL_TEXTURE_2D, t.id);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR); glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1); glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, t.w, t.h, 0, GL_RGBA, GL_UNSIGNED_BYTE, d);
    stbi_image_free(d); return t;
}
static void freeTex(Tex& t) { if (t.id) glDeleteTextures(1, &t.id); t = Tex(); }

static int runCli(const std::vector<std::string>& args, const std::string& console) {
    std::string cl; for (auto& x : args) { if (!cl.empty()) cl += ' '; cl += (x.find(' ') != std::string::npos ? "\"" + x + "\"" : x); }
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
static std::string gpuBusy() {
    std::string out; FILE* p = _popen("nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader", "r"); if (!p) return "nvidia-smi failed";
    const unsigned long self = (unsigned long)GetCurrentProcessId();
    char b[512]; while (std::fgets(b, sizeof b, p)) { std::string l = b; std::string lo = l; for (auto& c : lo) c = (char)std::tolower((unsigned char)c);
        if (std::strtoul(l.c_str(), nullptr, 10) == self) continue;
        if (lo.find("p2reg") != std::string::npos || lo.find("python") != std::string::npos) out += l; }
    _pclose(p); return out;
}

struct App {
    std::string exe; V paths; std::string pathsFile;
    std::vector<std::string> frames, inputs, depths;
    char frame[64] = "echoPt1/000000", input[16] = "hand", depth[16] = "raw", arm[8] = "S1";
    int seed = 20260420; bool allowGpu = false; char out[512] = "";
    std::atomic<int> running{0}; std::thread worker; std::mutex lk; std::string msg;
    std::string agJson, sumJson; V ag, sum; bool haveAg = false, haveSum = false;
    Tex initTex, finalTex; bool wantReload = true;
};
static std::string ptOf(const App& a) { const std::string f = a.frame; return f.substr(0, f.find('/')); }
static std::string f6Of(const App& a) { const std::string f = a.frame; return f.substr(f.find('/') + 1); }
static std::string groupOf(const App& a) {
    const std::string pt = ptOf(a); const int i = std::stoi(f6Of(a));
    for (const auto& kv : a.paths.get("groups")->o) if (kv.second.a[0].s == pt && i >= kv.second.a[1].i && i < kv.second.a[2].i) return kv.first;
    return "?";
}
static std::string rowDir(const App& a) { return std::string(a.out) + "/" + a.input + "_" + (std::string(a.arm) == "S1" ? "S1" : "Vdom") + "_" + a.depth; }
static void logLine(App& a, const std::string& s) {
    { std::lock_guard<std::mutex> g(a.lk); a.msg = s; }
    fs::create_directories(p2WorkRoot() + "/" + a.out);
    std::ofstream f(p2WorkRoot() + "/" + a.out + "/gui_log.txt", std::ios::app); f << stamp("%Y-%m-%d %H:%M:%S") << "  " << s << "\n";
}
static void reload(App& a) {
    const std::string R = p2WorkRoot(), pt = ptOf(a), f6 = f6Of(a);
    freeTex(a.initTex); freeTex(a.finalTex); a.haveAg = a.haveSum = false;
    a.initTex = loadTex(R + "/" + rowDir(a) + "/init_" + pt + "_" + f6 + ".png");
    a.agJson = rowDir(a) + "/ag/ag_" + groupOf(a) + ".json";
    if (exists(R + "/" + a.agJson)) try { a.ag = pj::parse(readFile(R + "/" + a.agJson)); a.haveAg = true; } catch (...) {}
    a.sumJson = rowDir(a) + "/frame_" + pt + "_" + f6 + ".json";
    if (exists(R + "/" + a.sumJson)) try { a.sum = pj::parse(readFile(R + "/" + a.sumJson)); a.haveSum = true; } catch (...) {}
    a.finalTex = loadTex(R + "/" + rowDir(a) + "/final_" + pt + "_" + f6 + ".png");
}
static void start(App& a, int what) {
    if (a.running.load()) return;
    if (what == 3 && std::string(a.arm) == "V") {
        if (!a.allowGpu) { logLine(a, u8"check 'Use GPU' before running V"); return; }
        const std::string busy = gpuBusy(); if (!busy.empty()) { logLine(a, u8"the GPU is busy; V is not started (wait until the running V job ends): " + busy); return; }
    }
    a.running = what; if (a.worker.joinable()) a.worker.join();
    const std::string in = a.input, dep = a.depth, arm = a.arm, fr = a.frame, grp = groupOf(a), dir = rowDir(a), pt = ptOf(a), f6 = f6Of(a);
    const std::string row = dir.substr(dir.find_last_of('/') + 1);   // <input>_<S1|Vdom>_<depth>, the row of the paper
    const int seed = a.seed;
    a.worker = std::thread([&a, what, in, dep, arm, fr, grp, dir, row, pt, f6, seed]() {
        const std::string R = p2WorkRoot();
        if (what == 1) {
            const std::string ds = a.paths.get("inputs")->get(in)->s, ip = a.paths.get("init")->get(in)->s + "/refinecand_" + pt + "_outline_poses.json";
            fs::create_directories(R + "/" + dir);
            const int rc = runCli({a.exe, "view", "pose", "--ds", ds, "--pt", pt, "--frame", f6, "--poses", ip, "--out", dir + "/init_" + pt + "_" + f6 + ".png",
                                   "--title", row + " - " + fr + " - initial pose", "--source", "0"}, R + "/" + dir + "/gui_console_view_init_" + pt + "_" + f6 + ".txt");
            logLine(a, "initial pose picture rc " + std::to_string(rc));
        } else if (what == 2) {
            std::vector<std::string> c = {a.exe, "row", "ag", "--paths", a.pathsFile, "--input", in, "--depth", dep, "--group", grp, "--out", dir, "--jobs", "4", "--reuse"};
            logLine(a, "start: p2reg row ag --input " + in + " --depth " + dep + " --group " + grp + " --out " + dir);
            const int rc = runCli(c, R + "/" + dir + "/gui_console_ag_" + grp + "_" + stamp("%H%M%S") + ".txt");
            logLine(a, "a_g " + grp + " rc " + std::to_string(rc));
        } else {
            std::vector<std::string> c = {a.exe, "row", "reg", "--paths", a.pathsFile, "--input", in, "--depth", dep, "--arm", arm, "--frame", fr, "--out", dir, "--seed", std::to_string(seed)};
            logLine(a, "start: p2reg row reg --input " + in + " --depth " + dep + " --arm " + arm + " --frame " + fr + " --seed " + std::to_string(seed) + " --out " + dir);
            const int rc = runCli(c, R + "/" + dir + "/gui_console_reg_" + pt + "_" + f6 + "_" + stamp("%H%M%S") + ".txt");
            logLine(a, "registration rc " + std::to_string(rc));
            if (rc == 0) {
                try {
                    const V s = pj::parse(readFile(R + "/" + dir + "/frame_" + pt + "_" + f6 + ".json"));
                    const std::string ds = a.paths.get("inputs")->get(in)->s;
                    runCli({a.exe, "view", "pose", "--ds", ds, "--pt", pt, "--frame", f6, "--poses", s.get("pose_json")->s, "--out", dir + "/final_" + pt + "_" + f6 + ".png",
                            "--title", row + " - " + fr + " - registration", "--source", "0"}, R + "/" + dir + "/gui_console_view_" + pt + "_" + f6 + ".txt");
                } catch (...) { logLine(a, "final picture not made"); }
            }
        }
        a.running = -what;
    });
}

static void shot(GLFWwindow* win, const std::string& path) {
    int w = 0, h = 0; glfwGetFramebufferSize(win, &w, &h); if (w <= 0 || h <= 0) return;
    std::vector<unsigned char> px((size_t)w * h * 3), fl((size_t)w * h * 3);
    glPixelStorei(GL_PACK_ALIGNMENT, 1); glReadBuffer(GL_BACK); glReadPixels(0, 0, w, h, GL_RGB, GL_UNSIGNED_BYTE, px.data());
    for (int y = 0; y < h; ++y) std::memcpy(&fl[(size_t)y * w * 3], &px[(size_t)(h - 1 - y) * w * 3], (size_t)w * 3);
    fs::create_directories(fs::path(path).parent_path()); stbi_write_png(path.c_str(), w, h, 3, fl.data(), w * 3);
}

static void ui(App& a) {
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos); ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("p2reg gui", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize);
    ImGui::BeginChild("set", ImVec2(400, 0), ImGuiChildFlags_Borders);
    ImGui::TextUnformatted(u8"registration (the same commands as the CLI)");
    auto combo = [&](const char* label, char* buf, size_t n, const std::vector<std::string>& items) {
        if (ImGui::BeginCombo(label, buf)) { for (auto& it : items) if (ImGui::Selectable(it.c_str(), it == buf)) { std::snprintf(buf, n, "%s", it.c_str()); a.wantReload = true; } ImGui::EndCombo(); } };
    combo(u8"frame", a.frame, sizeof a.frame, a.frames);
    combo(u8"input", a.input, sizeof a.input, a.inputs);
    combo(u8"depth", a.depth, sizeof a.depth, a.depths);
    combo(u8"arm", a.arm, sizeof a.arm, {"S1", "V"});
    ImGui::InputInt(u8"random seed (paper: 20260420)", &a.seed);
    ImGui::InputText(u8"output folder", a.out, sizeof a.out);
    ImGui::Checkbox(u8"Use GPU (V)", &a.allowGpu);
    ImGui::TextWrapped(u8"settings file: %s", a.pathsFile.c_str());
    ImGui::Separator();
    ImGui::Text(u8"group %s / row folder:", groupOf(a).c_str()); ImGui::TextWrapped("%s", rowDir(a).c_str());
    const int run = a.running.load(); const bool busy = run > 0;
    if (busy) ImGui::BeginDisabled();
    if (ImGui::Button(u8"1 Show the initial pose", ImVec2(360, 0))) start(a, 1);
    if (ImGui::Button(u8"2 Compute a_g (median of the a0 of the group frames)", ImVec2(360, 0))) start(a, 2);
    if (ImGui::Button(u8"3 Register (with a_g)", ImVec2(360, 0))) start(a, 3);
    if (ImGui::Button(u8"Reload results", ImVec2(360, 0))) a.wantReload = true;
    if (busy) ImGui::EndDisabled();
    if (busy) ImGui::TextColored(ImVec4(1, 0.8f, 0.2f, 1), run == 1 ? u8"drawing the initial pose..." : run == 2 ? u8"computing a_g..." : u8"registering...");
    { std::lock_guard<std::mutex> g(a.lk); ImGui::TextWrapped("%s", a.msg.c_str()); }
    ImGui::Separator();
    if (a.haveAg) {
        ImGui::Text(u8"a_g = %s (median of %lld frames, excluded %zu)", a.ag.get("a_g_arg")->s.c_str(), a.ag.get("n_used")->i, a.ag.get("excluded")->a.size());
        if (ImGui::BeginTable("a0", 3, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
            ImGui::TableSetupColumn(u8"frame"); ImGui::TableSetupColumn("a0"); ImGui::TableSetupColumn(u8"used"); ImGui::TableHeadersRow();
            for (const V& e : a.ag.get("frames")->a) { ImGui::TableNextRow(); ImGui::TableNextColumn(); ImGui::TextUnformatted(e.get("frame")->s.c_str());
                ImGui::TableNextColumn(); ImGui::Text("%s", e.get("a0")->t == V::Null ? "-" : pj::repr(e.get("a0")->num()).c_str());
                ImGui::TableNextColumn(); ImGui::TextUnformatted(e.get("ok")->b ? u8"yes" : u8"no"); }
            ImGui::EndTable();
        }
    } else ImGui::TextWrapped(u8"no a_g yet (press 2): %s", a.agJson.c_str());
    ImGui::EndChild(); ImGui::SameLine();
    ImGui::BeginChild("res", ImVec2(0, 0), ImGuiChildFlags_Borders);
    const float w = std::min(ImGui::GetContentRegionAvail().x * 0.5f - 8, 640.0f);
    if (a.initTex.id) { ImGui::BeginGroup(); ImGui::TextUnformatted(u8"initial pose (group orientation, placed model)"); ImGui::Image((ImTextureID)(intptr_t)a.initTex.id, ImVec2(w, w * a.initTex.h / a.initTex.w)); ImGui::EndGroup(); ImGui::SameLine(); }
    if (a.finalTex.id) { ImGui::BeginGroup(); ImGui::TextUnformatted(u8"after registration"); ImGui::Image((ImTextureID)(intptr_t)a.finalTex.id, ImVec2(w, w * a.finalTex.h / a.finalTex.w)); ImGui::EndGroup(); }
    if (a.haveSum) {
        const V& s = a.sum;
        auto vstr = [](const V* v) { return v && v->t == V::Str ? v->s : std::string("n/a"); };
        auto vnum = [](const V* v, const char* f) { char b[64]; if (v && v->isNum()) std::snprintf(b, sizeof b, f, v->num()); else std::snprintf(b, sizeof b, "n/a"); return std::string(b); };
        auto vyes = [](const V* v) { return std::string(v && v->t == V::Bool ? (v->b ? u8"yes" : u8"no") : "n/a"); };
        auto vsub = [](const V* v, const char* k) { return v ? v->get(k) : nullptr; };
        ImGui::Text(u8"row %s (CLI results: reg/%s)  rc %s  %s s", vstr(s.get("row")).c_str(), vstr(s.get("row")).c_str(), vnum(s.get("rc"), "%.0f").c_str(), vnum(s.get("seconds"), "%.1f").c_str());
        ImGui::TextWrapped(u8"record: %s", a.sumJson.c_str());
        if (const V* f = s.get("result")) {
            const V* sg = f->get("sigma_total"); const V* ag = a.haveAg ? a.ag.get("a_g") : nullptr;
            V sc; if (sg && sg->isNum() && sg->num() > 0 && ag && ag->isNum()) sc = V::number(ag->num() / sg->num());
            ImGui::Text(u8"final: E_acc %s mm (CT mm %s), scale a %s (sigma %s), nearest vertex z %s mm, never accepted %s, failed (z<5mm) %s",
                vnum(vsub(f->get("e_acc_mm"), "last_kept"), "%.5f").c_str(), vnum(f->get("e_acc_ct_mm_last"), "%.5f").c_str(), vnum(&sc, "%.3f").c_str(), vnum(sg, "%.5f").c_str(),
                vnum(f->get("min_vertex_z_mm"), "%.1f").c_str(), vyes(f->get("never_accepted")).c_str(), vyes(f->get("fail_z_below_5mm")).c_str());
        } else ImGui::TextUnformatted(u8"final: n/a (no result block in the record)");
        if (const V* ss = s.get("sessions")) if (ImGui::BeginTable("ses", 7, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg | ImGuiTableFlags_ScrollY, ImVec2(0, 420))) {
            for (const char* h : {u8"run", u8"E_acc before", u8"E_acc after", u8"kept E_acc", u8"scale a", u8"improved", u8"accepted"}) ImGui::TableSetupColumn(h);
            ImGui::TableHeadersRow();
            for (const V& e : ss->a) {
                ImGui::TableNextRow();
                auto num = [&](const char* k, const char* f) { ImGui::TableNextColumn(); const V* v = e.get(k); if (v && v->isNum()) ImGui::Text(f, v->num()); else ImGui::TextUnformatted("-"); };
                auto yes = [&](const char* k) { ImGui::TableNextColumn(); const V* v = e.get(k); ImGui::TextUnformatted(v && v->t == V::Bool && v->b ? u8"yes" : ""); };
                num("session", "%.0f"); num("e_acc_before_mm", "%.5f"); num("e_acc_after_mm", "%.5f"); num("e_acc_kept_mm", "%.5f"); num("a_kept", "%.3f"); yes("improved"); yes("accepted");
            }
            ImGui::EndTable();
        }
    } else ImGui::TextWrapped(u8"no results yet: %s", a.sumJson.c_str());
    ImGui::EndChild();
    ImGui::End();
}

static int main_gui(int argc, char** argv) {
    App& a = *new App(); a.exe = selfExe();
    fs::current_path(p2WorkRoot());
    a.pathsFile = "config/paths.json";
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--paths") a.pathsFile = argv[i + 1];
    try { a.paths = pj::parse(readFile(a.pathsFile)); } catch (...) { std::fprintf(stderr, "cannot read %s\n", a.pathsFile.c_str()); return 1; }
    for (const auto& kv : a.paths.get("inputs")->o) a.inputs.push_back(kv.first);
    for (const auto& kv : a.paths.get("depth")->o) a.depths.push_back(kv.first);
    if (!a.inputs.empty()) std::snprintf(a.input, sizeof a.input, "%s", a.inputs[0].c_str());
    for (const auto& kv : a.paths.get("groups")->o) for (long long i = kv.second.a[1].i; i < kv.second.a[2].i; ++i) { char b[64]; std::snprintf(b, sizeof b, "%s/%06lld", kv.second.a[0].s.c_str(), i); a.frames.push_back(b); }
    std::snprintf(a.out, sizeof a.out, "gui/%s", stamp("%Y%m%d_%H%M").c_str());
    std::string shots; int autoPhase = -1, autoWait = 0;
    for (int i = 1; i + 1 < argc; ++i) if (std::string(argv[i]) == "--auto") {
        std::string s = argv[i + 1]; autoPhase = 0; size_t p = 0;
        while (p <= s.size()) { size_t q = s.find(';', p); if (q == std::string::npos) q = s.size(); const std::string kv = s.substr(p, q - p); p = q + 1;
            const size_t e = kv.find('='); if (e == std::string::npos) continue; const std::string k = kv.substr(0, e), v = kv.substr(e + 1);
            if (k == "frame") std::snprintf(a.frame, sizeof a.frame, "%s", v.c_str()); else if (k == "input") std::snprintf(a.input, sizeof a.input, "%s", v.c_str());
            else if (k == "depth") std::snprintf(a.depth, sizeof a.depth, "%s", v.c_str()); else if (k == "arm") std::snprintf(a.arm, sizeof a.arm, "%s", v.c_str());
            else if (k == "seed") a.seed = std::stoi(v); else if (k == "out") std::snprintf(a.out, sizeof a.out, "%s", v.c_str());
            else if (k == "gpu") a.allowGpu = v == "1"; else if (k == "shots") shots = v; }
    }
    if (!glfwInit()) return 1;
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3); glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE); glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GL_TRUE); glfwWindowHint(GLFW_MAXIMIZED, GLFW_TRUE);
    GLFWwindow* win = glfwCreateWindow(1600, 1000, "p2reg", nullptr, nullptr); if (!win) return 1;
    glfwMakeContextCurrent(win); glfwSwapInterval(1); glewExperimental = GL_TRUE; glewInit();
    AppImGuiBoot::init(win);
    while (!glfwWindowShouldClose(win)) {
        glfwPollEvents();
        const int r = a.running.load(); if (r < 0) { if (a.worker.joinable()) a.worker.join(); a.running = 0; a.wantReload = true; }
        if (a.wantReload && a.running.load() == 0) { reload(a); a.wantReload = false; }
        AppImGuiBoot::beginFrame(); ui(a); AppImGuiBoot::endFrame();
        if (autoPhase >= 0) {
            const bool idle = a.running.load() == 0 && !a.wantReload;
            if (idle && ++autoWait > 40) {
                autoWait = 0; const std::string R = p2WorkRoot();
                if (autoPhase == 0) { start(a, 1); autoPhase = 3; }
                else if (autoPhase == 3) { if (!shots.empty()) shot(win, R + "/" + shots + "/1_init.png"); start(a, 2); autoPhase = 1; }
                else if (autoPhase == 1) { if (!shots.empty()) shot(win, R + "/" + shots + "/2_ag.png"); start(a, 3); autoPhase = 2; }
                else { if (!shots.empty()) shot(win, R + "/" + shots + "/3_reg.png"); glfwSetWindowShouldClose(win, 1); autoPhase = -1; }
            }
        }
        glfwSwapBuffers(win);
    }
    if (a.worker.joinable()) a.worker.join();
    AppImGuiBoot::shutdown(); glfwDestroyWindow(win); glfwTerminate();
    return 0;
}

}

int p2_gui_main(int argc, char** argv) { return p2gui::main_gui(argc, argv); }

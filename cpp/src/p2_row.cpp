#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "pyjson.h"
#include "../app/Md5.h"

#include "WorkRoot.h"

namespace fs = std::filesystem;

namespace p2row {
using pj::V;

[[noreturn]] static void fail(const std::string& m) { throw std::runtime_error(m); }
static bool exists(const std::string& p) { std::error_code ec; return fs::exists(p, ec); }
static std::string readFile(const std::string& p) {
    std::ifstream f(p, std::ios::binary); if (!f) fail("cannot read " + p);
    std::ostringstream ss; ss << f.rdbuf(); return ss.str();
}
static void writeNew(const std::string& p, const std::string& text) {
    if (exists(p)) fail("exists (never overwritten): " + p);
    const fs::path par = fs::path(p).parent_path(); if (!par.empty()) fs::create_directories(par);
    std::ofstream f(p, std::ios::binary); f << text; f.close(); if (!f) fail("cannot write " + p);
}
static std::string md5f(const std::string& p) { return exists(p) ? cm::md5File(p) : std::string(); }
static std::string selfExe() { char b[MAX_PATH * 4]; const DWORD n = GetModuleFileNameA(nullptr, b, (DWORD)sizeof b); return std::string(b, n); }
static std::string nowText() { std::time_t t = std::time(nullptr); char b[64]; std::strftime(b, sizeof b, "%Y-%m-%d %H:%M:%S", std::localtime(&t)); return b; }
static std::string f6of(int i) { char b[16]; std::snprintf(b, sizeof b, "%06d", i); return b; }
static std::string g9(double x) { char b[64]; std::snprintf(b, sizeof b, "%.9g", x); return b; }
static const V& at(const V& j, const std::string& k) { const V* v = j.get(k); if (!v) fail("config has no key " + k); return *v; }
static std::string sat(const V& j, const std::string& k) { const V& v = at(j, k); if (v.t != V::Str) fail("config key " + k + " is not a string"); return v.s; }
static V strList(const std::vector<std::string>& v) { V a = V::arr(); for (auto& s : v) a.a.push_back(V::str(s)); return a; }

struct Args { std::map<std::string, std::string> kv; std::vector<std::string> env; std::map<std::string, bool> flags; };
static Args parseArgs(int argc, char** argv, int from) {
    Args a;
    for (int i = from; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--agn" || k == "--domcloud" || k == "--reuse" || k == "--sil") { a.flags[k] = true; continue; }
        if (i + 1 >= argc) fail("missing value for " + k);
        if (k == "--env") a.env.push_back(argv[++i]); else a.kv[k] = argv[++i];
    }
    return a;
}
static std::string need(const Args& a, const std::string& k) { auto it = a.kv.find(k); if (it == a.kv.end()) fail("missing " + k); return it->second; }
static std::string opt(const Args& a, const std::string& k, const std::string& d) { auto it = a.kv.find(k); return it == a.kv.end() ? d : it->second; }

static int runChild(const std::vector<std::string>& args, const std::string& console, const std::vector<std::string>& env) {
    for (const std::string& kv : env) { const size_t e = kv.find('='); if (e == std::string::npos) fail("--env needs K=V: " + kv); SetEnvironmentVariableA(kv.substr(0, e).c_str(), kv.substr(e + 1).c_str()); }
    std::string cl; for (auto& x : args) { if (!cl.empty()) cl += ' '; cl += (x.find(' ') != std::string::npos ? "\"" + x + "\"" : x); }
    if (exists(console)) fail("exists (never overwritten): " + console);
    fs::create_directories(fs::path(console).parent_path());
    SECURITY_ATTRIBUTES sa{sizeof sa, nullptr, TRUE};
    HANDLE h = CreateFileA(console.c_str(), GENERIC_WRITE, FILE_SHARE_READ, &sa, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) fail("cannot create " + console);
    STARTUPINFOA si{}; si.cb = sizeof si; si.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW; si.wShowWindow = SW_HIDE; si.hStdOutput = h; si.hStdError = h;
    PROCESS_INFORMATION pi{}; std::vector<char> b(cl.begin(), cl.end()); b.push_back(0); const std::string wr = p2WorkRoot();
    if (!CreateProcessA(nullptr, b.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW | BELOW_NORMAL_PRIORITY_CLASS, nullptr, wr.c_str(), &si, &pi)) { CloseHandle(h); return -1; }
    WaitForSingleObject(pi.hProcess, INFINITE); DWORD code = 1; GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(h);
    return (int)code;
}

struct Cfg {
    V j; std::string path;
    std::string ds, lines, initDir, initKey, depthDir, dom, inName;
};
static Cfg loadCfg(const Args& a, const std::string& in, const std::string& ini, const std::string& dep) {
    Cfg c; c.path = opt(a, "--paths", "config/paths.json"); c.j = pj::parse(readFile(c.path));
    c.ds = sat(at(c.j, "inputs"), in); c.lines = sat(at(c.j, "lines"), in); c.inName = sat(at(c.j, "input_names"), in);
    c.initKey = ini; c.initDir = sat(at(c.j, "init"), ini); c.depthDir = sat(at(c.j, "depth"), dep);
    if (const V* dbi = c.j.get("depth_by_input")) if (const V* di = dbi->get(in)) c.depthDir = sat(*di, dep);
    c.dom = sat(at(c.j, "dom"), in);
    return c;
}
static std::vector<std::string> cfgList(const V& j, const std::string& k) { std::vector<std::string> r; for (const V& x : at(j, k).a) r.push_back(x.s); return r; }
static std::vector<std::string> cfgEnv(const V& j, const std::string& k) { std::vector<std::string> r; for (const auto& kv : at(j, k).o) r.push_back(kv.first + "=" + kv.second.s); return r; }

static std::string groupOf(const V& j, const std::string& pt, int idx) {
    for (const auto& kv : at(j, "groups").o) if (kv.second.a[0].s == pt && idx >= kv.second.a[1].i && idx < kv.second.a[2].i) return kv.first;
    fail("no group for " + pt + "/" + f6of(idx));
}
static double medianOf(std::vector<double> v) {
    std::sort(v.begin(), v.end()); const size_t n = v.size(); if (n == 0) fail("median of nothing");
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static std::string rowId(const std::string& in, const std::string& ini, const std::string& dep, const std::string& arm, const std::string& layers, bool agn, bool domcloud, long long seed, bool sil = false) {
    std::string t = arm == "S1" ? (agn ? "S1agn" : "S1") : (agn ? "Vagn" : (layers == "dom" ? "Vdom" : "V" + layers));
    if (domcloud) t += "domcloud";
    if (sil) t += "SilDom";
    std::string id = (ini == in) ? in + "_" + t + "_" + dep : (ini.rfind("pert_", 0) == 0 ? ini + "_" + t + "_" + dep : in + "in_" + ini + "init_" + t + "_" + dep);
    if (seed != 20260420) id += "_s" + std::to_string(seed);
    return id;
}
static V binMd5() {
    V m = V::obj(); const fs::path dir = fs::path(selfExe()).parent_path();
    m.set("zlreg.exe", V::str(md5f(selfExe())));
    std::vector<std::string> names; for (auto& e : fs::directory_iterator(dir)) if (e.path().extension() == ".dll") names.push_back(e.path().filename().string());
    std::sort(names.begin(), names.end()); for (auto& n : names) m.set(n, V::str(md5f((dir / n).string())));
    return m;
}

static int cmdAg(const Args& a) {
    const std::string in = need(a, "--input"), ini = opt(a, "--init", in), dep = need(a, "--depth"), grp = need(a, "--group"), out = need(a, "--out");
    const Cfg c = loadCfg(a, in, ini, dep);
    const int jobs = std::max(1, std::stoi(opt(a, "--jobs", "4")));
    const V& g = at(at(c.j, "groups"), grp); const std::string pt = g.a[0].s; const int f0 = (int)g.a[1].i, f1 = (int)g.a[2].i;
    const std::string agp = out + "/ag/ag_" + grp + ".json";
    if (exists(agp)) {
        if (a.flags.count("--reuse")) { const V j = pj::parse(readFile(agp)); std::printf("row ag %s: exists, a_g %s (%s)\n", grp.c_str(), pj::repr(j.get("a_g")->num()).c_str(), agp.c_str()); return 0; }
        fail("exists (never overwritten): " + agp);
    }
    const std::string initJson = c.initDir + "/refinecand_" + pt + "_outline_poses.json";
    if (!exists(initJson)) fail("no init poses " + initJson);
    const std::string seed = std::to_string((long long)at(c.j, "seed").i), sessions = std::to_string((long long)at(c.j, "sessions").i);
    std::vector<std::string> env = cfgEnv(c.j, "env");
    const std::string exe = selfExe();
    std::vector<int> idx; for (int i = f0; i < f1; ++i) idx.push_back(i);
    std::vector<int> rc(idx.size(), -9); std::mutex lk; size_t next = 0;
    const auto t0 = std::chrono::steady_clock::now();
    auto work = [&]() {
        for (;;) {
            size_t k; { std::lock_guard<std::mutex> g2(lk); if (next >= idx.size()) return; k = next++; }
            const std::string f6 = f6of(idx[k]);
            const std::vector<std::string> cmd = {exe, "reg", "--pt", pt, "--frame", std::to_string(idx[k]), "--seed", seed, "--sessions", sessions,
                                                  "--dataset", c.ds, "--lines", c.lines, "--depth-dir", c.depthDir, "--init-poses", initJson,
                                                  "--out", out + "/ag/run_" + grp + "/" + f6, "--arm", "S1", "--threads", "8",
                                                  "--a0-only", out + "/ag/a0_" + pt + "_" + f6 + ".json"};
            try { rc[k] = runChild(cmd, out + "/ag/console_" + pt + "_" + f6 + ".txt", env); } catch (...) { rc[k] = -2; }
        }
    };
    { std::vector<std::thread> th; for (int t = 0; t < std::min<int>(jobs, (int)idx.size()); ++t) th.emplace_back(work); for (auto& t : th) t.join(); }
    V frames = V::arr(); V excluded = V::arr(); std::vector<double> ok;
    for (size_t k = 0; k < idx.size(); ++k) {
        const std::string f6 = f6of(idx[k]), p = out + "/ag/a0_" + pt + "_" + f6 + ".json";
        if (rc[k] != 0 || !exists(p)) fail("a0 pre-pass failed for " + pt + "/" + f6 + " (rc " + std::to_string(rc[k]) + ", see " + out + "/ag/console_" + pt + "_" + f6 + ".txt)");
        const V j = pj::parse(readFile(p)); const bool good = j.get("ok") && j.get("ok")->t == V::Bool && j.get("ok")->b;
        V e = V::obj(); e.set("frame", V::str(f6)); e.set("ok", V::boolean(good)); e.set("a0", good ? V::number(j.get("a0")->num()) : V::null());
        e.set("samples", V::integer(j.get("samples")->i)); e.set("file_md5", V::str(md5f(p))); frames.a.push_back(e);
        if (good) ok.push_back(j.get("a0")->num()); else excluded.a.push_back(V::str(f6));
    }
    if (ok.empty()) fail("no frame of group " + grp + " has an a0");
    const double ag = medianOf(ok);
    V r = V::obj();
    r.set("format", V::str("row-ag")); r.set("version", V::integer(1)); r.set("created", V::str(nowText()));
    r.set("input", V::str(in)); r.set("input_name", V::str(c.inName)); r.set("init", V::str(ini)); r.set("depth", V::str(dep)); r.set("group", V::str(grp)); r.set("patient", V::str(pt));
    V ip = V::obj(); ip.set("path", V::str(initJson)); ip.set("md5", V::str(md5f(initJson))); r.set("init_poses", ip);
    r.set("dataset", V::str(c.ds)); r.set("depth_dir", V::str(c.depthDir));
    r.set("frames", frames); r.set("excluded", excluded); r.set("n_used", V::integer((long long)ok.size()));
    r.set("a_g", V::number(ag)); r.set("a_g_arg", V::str(g9(ag)));
    r.set("rule", V::str("a_g = median of the computable a0 of the group's frames (even n: mean of the two middle values)"));
    r.set("binaries", binMd5()); r.set("paths_json", V::str(c.path)); r.set("paths_md5", V::str(md5f(c.path)));
    r.set("seconds", V::number(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()));
    writeNew(agp, pj::dump(r, 1, false) + "\n");
    std::printf("row ag %s %s %s %s: a_g %s from %zu frames (excluded %zu) -> %s\n", in.c_str(), ini.c_str(), dep.c_str(), grp.c_str(), g9(ag).c_str(), ok.size(), excluded.a.size(), agp.c_str());
    return 0;
}

static std::string findOne(const std::string& out, const std::string& seed, const std::string& pt, const std::string& tail) {
    std::vector<std::string> hits;
    if (exists(out)) for (auto& e : fs::directory_iterator(out)) if (e.is_directory()) { const std::string p = (e.path() / ("s" + seed) / pt / tail).string(); if (exists(p)) hits.push_back(p); }
    if (hits.size() != 1) fail("expected one " + tail + " under " + out + "/*/s" + seed + "/" + pt + " (found " + std::to_string(hits.size()) + ")");
    return hits[0];
}
static int cmdReg(const Args& a) {
    const std::string in = need(a, "--input"), ini = opt(a, "--init", in), dep = need(a, "--depth"), arm = need(a, "--arm"), out = need(a, "--out"), fr = need(a, "--frame");
    if (arm != "S1" && arm != "V") fail("--arm S1|V");
    const Cfg c = loadCfg(a, in, ini, dep);
    const std::string pt = fr.substr(0, fr.find('/')), f6 = fr.substr(fr.find('/') + 1); const int idx = std::stoi(f6);
    const std::string layers = opt(a, "--layers", arm == "V" ? "dom" : "");
    const bool agn = a.flags.count("--agn") > 0, domcloud = a.flags.count("--domcloud") > 0, sil = a.flags.count("--sil") > 0;
    if (sil && (arm != "V" || layers != "dom")) fail("--sil needs --arm V and --layers dom");
    const long long seed = std::stoll(opt(a, "--seed", std::to_string((long long)at(c.j, "seed").i)));
    const std::string sessions = opt(a, "--sessions", std::to_string((long long)at(c.j, "sessions").i));
    const long long cmaOff = std::stoll(opt(a, "--cma-seed-offset", "0"));
    const std::string grp = groupOf(c.j, pt, idx);
    // manual runs of zlreg gui only (not the paper's rows): --init-file <json> (frames[f6][0] = the start pose) and --a-group-value <a>
    // (the scale of the depth at the start) replace the initial-pose file and the a_g file of the row; the record says manual.
    const std::string initFile = opt(a, "--init-file", ""), agValue = opt(a, "--a-group-value", "");
    const bool manual = !initFile.empty() || !agValue.empty();
    std::string agp = out + "/ag/ag_" + grp + ".json"; V ag;
    if (!agValue.empty()) {
        ag = V::obj(); ag.set("input", V::str(in)); ag.set("init", V::str(ini)); ag.set("depth", V::str(dep)); ag.set("a_g", V::number(std::stod(agValue)));
        ag.set("a_g_arg", V::str(agValue)); ag.set("frames", V::arr()); ag.set("excluded", V::arr()); agp = "(manual a_g " + agValue + ")";
    } else {
        if (!exists(agp)) fail("no a_g file " + agp + " (run zlreg row ag first)");
        ag = pj::parse(readFile(agp));
        if (ag.get("input")->s != in || ag.get("init")->s != ini || ag.get("depth")->s != dep) fail("a_g file is for another input / init / depth: " + agp);
    }
    const double agv = ag.get("a_g")->num();
    const std::string initJson = initFile.empty() ? c.initDir + "/refinecand_" + pt + "_outline_poses.json" : initFile;
    std::string L;
    if (arm == "V") {
        if (layers == "dom") {
            if (c.dom.empty()) fail("no dom rule for input " + in);
            const V d = pj::parse(readFile(c.dom)); const V* e = d.get("frames") ? d.get("frames")->get(pt + "/" + f6) : nullptr;
            if (!e || !e->get("layers")) fail("dom rule has no layers for " + pt + "/" + f6);
            L = e->get("layers")->s;
        } else L = layers;
    }
    const std::string exe = selfExe();
    std::vector<std::string> cmd = {exe, "reg", "--pt", pt, "--frame", std::to_string(idx), "--seed", std::to_string(seed), "--sessions", sessions,
                                    "--dataset", c.ds, "--lines", c.lines, "--depth-dir", c.depthDir, "--init-poses", initJson, "--out", out};
    for (auto& x : cfgList(c.j, arm == "S1" ? "args_S1" : "args_V")) cmd.push_back(x);
    if (arm == "V") { cmd.push_back("--rim-layers"); cmd.push_back(L); }
    if (agn) { cmd.push_back("--cloud-agnostic"); cmd.push_back("1"); }
    if (domcloud) { cmd.push_back("--cloud-dominant"); cmd.push_back("1"); }
    cmd.push_back("--a-group"); cmd.push_back(ag.get("a_g_arg")->s);
    if (cmaOff != 0) { cmd.push_back("--cma-seed-offset"); cmd.push_back(std::to_string(cmaOff)); }
    // zlreg gui step mode only (not used by the paper's rows): per-search record files and the wait before each search
    const std::string slog = opt(a, "--search-log", ""), sgate = opt(a, "--search-gate", "");
    if (!slog.empty()) { cmd.push_back("--search-log"); cmd.push_back(slog); }
    if (!sgate.empty()) { cmd.push_back("--search-gate"); cmd.push_back(sgate); }
    for (auto& x : cmd) if (x == "--eval-dir" || x == "--no-tre") fail("--eval-dir / --no-tre in a command");
    std::vector<std::string> env = cfgEnv(c.j, "env"); if (arm == "V") for (auto& e : cfgEnv(c.j, "env_V")) env.push_back(e);
    for (auto& e : a.env) env.push_back(e);
    // silhouette rows (--sil): the outline term on the side of the dominant zone (RF -> R, LF -> L) with the silhouette line of that side
    // from the row's --lines file. A side without a line, or a line with no usable point (the engine stops with the message below), runs
    // without the silhouette term (the same command as the Vdom row) and is listed with its reason.
    std::string silSide, listed; bool silUsed = false;
    std::vector<std::string> cmdRun = cmd;
    if (sil) {
        if (L != "RF" && L != "LF") fail("--sil: the dominant layer is " + L + " (RF or LF expected) for " + fr);
        silSide = L == "RF" ? "R" : "L";
        const V lj = pj::parse(readFile(c.lines)); const V* fj = lj.get("frames") ? lj.get("frames")->get(fr) : nullptr;
        const V* sj = fj ? fj->get("sil_" + silSide) : nullptr; const V* ab = sj ? sj->get("absent") : nullptr; const V* ls = sj ? sj->get("lines") : nullptr;
        const bool have = sj && !(ab && ab->b) && ls && !ls->a.empty();
        if (have) { for (const char* x : {"--sil3d", "1", "--sil3d-input", "hand", "--sil3d-dist", "2d", "--sil3d-side"}) cmdRun.push_back(x); cmdRun.push_back(silSide); silUsed = true; }
        else listed = "side " + silSide + " has no silhouette line -> run without the silhouette term (Vdom settings)";
    }
    const std::string sumPath = out + "/frame_" + pt + "_" + f6 + ".json";
    if (exists(sumPath)) fail("exists (never overwritten): " + sumPath);
    const std::string started = nowText(); const auto t0 = std::chrono::steady_clock::now();
    const std::string console = out + "/console/" + pt + "_" + f6 + ".txt";
    int rc = runChild(cmdRun, console, env);
    if (silUsed && rc != 0 && readFile(console).find("[run3] FAIL: sil3d: no hand-drawn sil_R / sil_L points (no line, or no depth)") != std::string::npos) {
        listed = "side " + silSide + ": the silhouette line gives no usable point -> run without the silhouette term (Vdom settings)";
        silUsed = false; cmdRun = cmd;
        rc = runChild(cmdRun, out + "/console/" + pt + "_" + f6 + "_nosil.txt", env);
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    V r = V::obj();
    r.set("format", V::str("row-frame")); r.set("version", V::integer(1)); r.set("started", V::str(started)); r.set("finished", V::str(nowText()));
    r.set("row", V::str(rowId(in, ini, dep, arm, layers, agn, domcloud, seed, sil))); r.set("frame", V::str(pt + "/" + f6)); r.set("group", V::str(grp));
    V s = V::obj(); s.set("input", V::str(in)); s.set("input_name", V::str(c.inName)); s.set("init", V::str(ini)); s.set("depth", V::str(dep)); s.set("arm", V::str(arm));
    s.set("layers", V::str(L)); s.set("agn", V::boolean(agn)); s.set("domcloud", V::boolean(domcloud)); s.set("seed", V::integer(seed));
    s.set("sessions", V::str(sessions)); s.set("cma_seed_offset", V::integer(cmaOff));
    if (manual) { s.set("manual", V::boolean(true)); s.set("init_file", V::str(initJson)); s.set("a_g_value", V::str(ag.get("a_g_arg")->s)); }
    if (sil) { s.set("sil", V::str("dom")); s.set("sil_side", V::str(silSide)); s.set("sil_used", V::boolean(silUsed)); }
    r.set("settings", s); if (!listed.empty()) r.set("listed", V::str(listed));
    r.set("command", strList(cmdRun)); r.set("env", strList(env)); r.set("rc", V::integer(rc)); r.set("seconds", V::number(secs));
    V m = V::obj();
    m.set("binaries", binMd5()); m.set("paths_json", V::str(md5f(c.path))); m.set("lines", V::str(md5f(c.lines))); m.set("init_poses", V::str(md5f(initJson)));
    V dsm = V::obj(); const std::string fdir = c.ds + "/" + pt + "/" + f6;
    if (exists(fdir)) { std::vector<std::string> nm; for (auto& e : fs::directory_iterator(fdir)) if (e.is_regular_file()) nm.push_back(e.path().filename().string()); std::sort(nm.begin(), nm.end()); for (auto& n : nm) dsm.set(n, V::str(md5f(fdir + "/" + n))); }
    m.set("dataset_frame", dsm);
    m.set("depth_md5sums", V::str(md5f(fs::path(c.depthDir).parent_path().string() + "/MD5SUMS.txt")));
    m.set("ag_file", V::str(md5f(agp))); if (arm == "V" && layers == "dom") m.set("dom_rule", V::str(md5f(c.dom)));
    r.set("md5", m);
    V agc = V::obj(); agc.set("file", V::str(agp)); agc.set("a_g", V::number(agv)); agc.set("a_g_arg", V::str(ag.get("a_g_arg")->s));
    agc.set("frames", *ag.get("frames")); agc.set("excluded", *ag.get("excluded")); r.set("a_g", agc);
    if (rc == 0) {
        const std::string sd = std::to_string(seed);
        const std::string rj = findOne(out, sd, pt, f6 + ".json"), pjp = findOne(out, sd, pt, f6 + "_pose.json");
        const V run = pj::parse(readFile(rj));
        r.set("run_json", V::str(rj)); r.set("run_json_md5", V::str(md5f(rj))); r.set("pose_json", V::str(pjp)); r.set("pose_json_md5", V::str(md5f(pjp)));
        V tr = V::arr();
        if (const V* t = run.get("trajectory")) for (const V& x : t->a) {
            V e = V::obj();
            for (const char* k : {"session", "e_acc_before_mm", "e_acc_after_mm", "e_acc_kept_mm", "e_acc_n", "sigma_kept", "improved", "accepted", "rmse_before_mm", "rmse_after_mm", "seconds"})
                if (const V* v = x.get(k)) e.set(k, *v);
            if (const V* sg = x.get("sigma_kept")) if (sg->isNum() && sg->num() > 0) e.set("a_kept", V::number(agv / sg->num()));
            tr.a.push_back(e);
        }
        r.set("sessions", tr);
        if (const V* b = run.get("result")) r.set("result", *b);
        const V pj2 = pj::parse(readFile(pjp));
        if (const V* f = pj2.get("frames")) if (const V* e = f->get(f6)) if (!e->a.empty()) r.set("final_pose", e->a[0]);
    }
    writeNew(sumPath, pj::dump(r, 1, false) + "\n");
    std::printf("row reg %s %s: rc %d, %.1f s -> %s\n", r.get("row")->s.c_str(), (pt + "/" + f6).c_str(), rc, secs, sumPath.c_str());
    return rc;
}

static int main_row(int argc, char** argv) {
    try {
        fs::current_path(p2WorkRoot());
        if (argc < 2) fail("usage: zlreg row ag|reg ...");
        const std::string sub = argv[1]; const Args a = parseArgs(argc, argv, 2);
        if (sub == "ag") return cmdAg(a);
        if (sub == "reg") return cmdReg(a);
        fail("unknown row command " + sub);
    } catch (const std::exception& e) { std::fprintf(stderr, "row ERROR: %s\n", e.what()); return 1; }
}

}

int p2_row_main(int argc, char** argv) { return p2row::main_row(argc, argv); }

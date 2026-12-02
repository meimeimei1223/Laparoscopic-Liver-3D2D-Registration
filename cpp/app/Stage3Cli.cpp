#include "AppState.h"
#include "Stage3Cli.h"
#include "Stage3Logic.h"
#include "Stage3Mm.h"
#include "Stage2Logic.h"
#include "Stage3Rim.h"
#include "Stage3Line3d.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <cstring>
#include "MiniJson.h"
#include "Line3dGpu.h"
#include "GpuGen.h"
#include "Sil3dGpu.h"
#include "GpuOutline.h"
#include "Stage3Sil3d.h"
#include "Line3dVis.h"
#include "OrderAlign.h"
#include "Md5.h"
#include <algorithm>
#include <filesystem>
#include <thread>

namespace cm {
std::shared_ptr<cmdr::mm::GenGpu>& line3dGenGpu3();

namespace {

struct Run3Log {
    std::ofstream f;
    void add(const std::string& s) { std::printf("%s\n", s.c_str()); std::fflush(stdout); if (f) { f << s << "\n"; f.flush(); } }
};

std::string jsonEsc(const std::string& s) {
    std::string o; o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break; case '\\': o += "\\\\"; break; case '\n': o += "\\n"; break; case '\r': o += "\\r"; break; case '\t': o += "\\t"; break;
            default: if (c < 0x20) o += fmt("\\u%04x", c); else o += (char)c;
        }
    }
    return o;
}
std::string jnum(double v) { if (!std::isfinite(v)) return "null"; return fmt("%.10g", v); }
std::string jmat3(const double R[9]) {
    return fmt("[[%s, %s, %s], [%s, %s, %s], [%s, %s, %s]]", jnum(R[0]).c_str(), jnum(R[1]).c_str(), jnum(R[2]).c_str(), jnum(R[3]).c_str(), jnum(R[4]).c_str(), jnum(R[5]).c_str(), jnum(R[6]).c_str(), jnum(R[7]).c_str(), jnum(R[8]).c_str());
}
std::string jvec3(const double t[3]) { return fmt("[%s, %s, %s]", jnum(t[0]).c_str(), jnum(t[1]).c_str(), jnum(t[2]).c_str()); }
std::string jhist(const long* h) {
    std::string s = "{"; bool first = true;
    for (int c = 0; c < 256; ++c) if (h[c]) { s += fmt("%s\"%d\": %ld", first ? "" : ", ", c, h[c]); first = false; }
    return s + "}";
}
std::string histText(const long* h) {
    std::string s; for (int c = 0; c < 256; ++c) if (h[c]) s += fmt("%d:%ld ", c, h[c]);
    return s;
}
void hist256(const std::vector<uint8_t>& v, long* h) { for (int c = 0; c < 256; ++c) h[c] = 0; for (uint8_t x : v) h[x]++; }

Pose poseFromMmMat(const cmdr::mm::Mat4f& M) {
    Pose P; P.s = 1.0;
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) P.R[r * 3 + c] = M.at(r, c); P.t[r] = M.at(r, 3); }
    return P;
}
// zlreg gui step mode. --search-log <dir>: after every search, <dir>/search_<k>.json with the E values of the search, the kept flag
// and the kept pose (rigid R, t as in the final pose file, and the scale a of the depth cloud); search_0.json = the initial pose.
// --search-gate <dir>: before search k the run waits for <dir>/go_<k> (or ends on <dir>/stop). Neither changes a computed value;
// the paper's commands do not use them.
// With the line term (arm V), E of the keep decision = the cloud term (e_acc) + the line term: e_before_mm, e_after_mm (the best
// candidate of the search: its e_acc + its line term), e_kept_mm and the line terms line_before_mm / line_kept_mm.
static void writeSearchSnap(const std::string& dir, int k, const char* kind, const cmdr::mm::SessionLine* Ln, const Pose* P, double a, double sigma,
                            double lineRmse, double a0, const cmdr::mm::ExtraLine* X = nullptr) {
    std::error_code ec; std::filesystem::create_directories(dir, ec);
    auto g = [](double v) { return std::isfinite(v) ? fmt("%.17g", v) : std::string("null"); };
    std::string s = fmt("{\"search\": %d, \"kind\": \"%s\"", k, kind);
    if (Ln) s += fmt(", \"e_acc_before_mm\": %s, \"e_acc_after_mm\": %s, \"e_acc_kept_mm\": %s, \"accepted\": %s, \"improved\": %s, \"sigma_kept\": %s, \"rmse_cloud_after_mm\": %s, \"seconds\": %s",
                     jnum(Ln->eAccBefore).c_str(), jnum(Ln->eAccAfter).c_str(), jnum(Ln->eAccState).c_str(), Ln->accepted ? "true" : "false", Ln->improved ? "true" : "false",
                     jnum(Ln->sigmaKept).c_str(), jnum(Ln->rmseAfterMm).c_str(), jnum(Ln->seconds).c_str());   // the format of the run record
    if (Ln && X) s += fmt(", \"e_before_mm\": %s, \"e_after_mm\": %s, \"e_kept_mm\": %s, \"line_before_mm\": %s, \"line_kept_mm\": %s", jnum(X->eBefore).c_str(),
                          jnum(Ln->improved ? Ln->eAccAfter + X->bestRunD : X->eBefore).c_str(), jnum(X->eAfter).c_str(), jnum(X->d0).c_str(), jnum(X->dAfter).c_str());
    s += fmt(", \"line_rmse_mm\": %s, \"a\": %s, \"sigma_total\": %s, \"a0\": %s", g(lineRmse).c_str(), g(a).c_str(), g(sigma).c_str(), g(a0).c_str());
    if (P) s += fmt(", \"R\": [[%s, %s, %s], [%s, %s, %s], [%s, %s, %s]], \"t\": [%s, %s, %s]", g(P->R[0]).c_str(), g(P->R[1]).c_str(), g(P->R[2]).c_str(), g(P->R[3]).c_str(),
                    g(P->R[4]).c_str(), g(P->R[5]).c_str(), g(P->R[6]).c_str(), g(P->R[7]).c_str(), g(P->R[8]).c_str(), g(P->t[0]).c_str(), g(P->t[1]).c_str(), g(P->t[2]).c_str());
    s += "}\n";
    const std::string fn = dir + "/search_" + std::to_string(k) + ".json", tmp = fn + ".tmp";
    { std::ofstream f(tmp, std::ios::binary); f << s; }
    std::filesystem::rename(tmp, fn, ec);
}
static bool waitSearchGate(const std::string& dir, int k) {
    const std::string go = dir + "/go_" + std::to_string(k), stop = dir + "/stop";
    for (;;) { if (fileExists(go)) return true; if (fileExists(stop)) return false; std::this_thread::sleep_for(std::chrono::milliseconds(20)); }
}
Pose poseFromBridgeMat(const eb::Mat4f& M) {
    Pose P; P.s = 1.0;
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) P.R[r * 3 + c] = M.at(r, c); P.t[r] = M.at(r, 3); }
    return P;
}
double treAtPose(const LiverModel& model, const Pose& P, const std::vector<double>& gt) {
    if (gt.empty() || !model.hasTumor || model.tumor.nV() == 0) return -1;
    std::vector<double> tum(model.tumor.nV() * 3);
    for (size_t i = 0; i < model.tumor.nV(); ++i) transformPoint(P, &model.tumor.Vd[i * 3], &tum[i * 3]);
    return treFrame(gt, tum, 10, nullptr);
}

struct ReprojStats { bool centre = true; double maxDevPx = 0; long outOfImage = 0, badZ = 0; long nearHalf = 0, nearInt = 0; };
void reprojectLabels(const std::vector<float>& xyz, const Intrinsics& K, int W, int H, const std::vector<uint8_t>& img, std::vector<uint8_t>& lab, ReprojStats& st,
                     std::vector<int>* pixOut = nullptr) {
    const size_t n = xyz.size() / 3;
    std::vector<double> U(n), V(n);
    st = ReprojStats();
    for (size_t i = 0; i < n; ++i) {
        const double x = xyz[i * 3], y = xyz[i * 3 + 1], z = xyz[i * 3 + 2];
        if (!(z > 1e-9)) { ++st.badZ; U[i] = V[i] = -1e9; continue; }
        U[i] = K.fx * x / z + K.cx; V[i] = K.fy * y / z + K.cy;
        const double fu = U[i] - std::floor(U[i]);
        if (std::fabs(fu - 0.5) < 0.25) ++st.nearHalf; else ++st.nearInt;
    }
    st.centre = st.nearHalf >= st.nearInt;
    lab.assign(n, kUnlabeled);
    if (pixOut) pixOut->assign(n, -1);
    for (size_t i = 0; i < n; ++i) {
        if (U[i] < -1e8) continue;
        int px, py; double dev;
        if (st.centre) { px = (int)std::floor(U[i]); py = (int)std::floor(V[i]); dev = std::max(std::fabs(U[i] - px - 0.5), std::fabs(V[i] - py - 0.5)); }
        else { px = (int)std::lround(U[i]); py = (int)std::lround(V[i]); dev = std::max(std::fabs(U[i] - px), std::fabs(V[i] - py)); }
        st.maxDevPx = std::max(st.maxDevPx, dev);
        if (px < 0 || py < 0 || px >= W || py >= H) { ++st.outOfImage; continue; }
        lab[i] = img[(size_t)py * W + px];
        if (pixOut) (*pixOut)[i] = py * W + px;
    }
}

}

int run3(const Run3Args& A) {

    struct GenGpuReset { ~GenGpuReset() { line3dGenGpu3().reset(); } } genGpuReset;
    const auto t0 = std::chrono::steady_clock::now();
    auto secs = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    if (A.arm != "S1" && A.arm != "S0mm" && A.arm != "S2") { std::fprintf(stderr, "--arm must be S1|S0mm|S2 (got %s)\n", A.arm.c_str()); return 2; }
    if (A.lineMode != "2d" && A.lineMode != "3d") { std::fprintf(stderr, "--line-mode must be 2d|3d (got %s)\n", A.lineMode.c_str()); return 2; }
    const bool line3d = A.lineMode == "3d";
    if (line3d ? (A.combine != "a" && A.combine != "b" && A.combine != "sum3d" && A.combine != "line") : (A.combine != "a" && A.combine != "b")) {
        std::fprintf(stderr, "--combine must be %s (got %s)\n", line3d ? "sum3d|a|b|line (--line-mode 3d)" : "a|b (--line-mode 2d)", A.combine.c_str()); return 2; }
    if (A.source != "cache" && A.source != "auto") { std::fprintf(stderr, "--source must be cache|auto (got %s)\n", A.source.c_str()); return 2; }
    if (A.outDir.empty()) { std::fprintf(stderr, "--out <dir> is required\n"); return 2; }
    if (A.sessions <= 0 || A.frame < 0 || A.threads <= 0) { std::fprintf(stderr, "bad --sessions / --frame / --threads\n"); return 2; }
    const bool s2 = A.arm == "S2";
    const bool s1 = A.arm == "S1" || s2;
    std::string armDir = A.arm;
    if (s2 && line3d) { armDir = "S2_3d"; if (A.combine != "sum3d") armDir += "_" + A.combine; if (A.rimMerge) armDir += "_m"; if (A.rimLayers != "RLF") armDir += "_" + A.rimLayers;
                       if (A.line3dVisible) armDir += "_vis";
                       if (A.line3dVisible && !A.line3dVisSentinel) armDir += "_nosent";
                       if (A.line3dVisible && !A.line3dVisMinCount) armDir += "_nomin";
                       if (A.line3dOrder) { armDir += "_ord"; if (A.line3dOrderStepPx != 5.0 || A.line3dOrderTauPx != 100.0) armDir += fmt("_s%g_t%g", A.line3dOrderStepPx, A.line3dOrderTauPx); }
                       if (A.line3dCross) { armDir += fmt("_cross_d%g_w%g", A.line3dCrossDPx, A.line3dCrossWMm); if (!A.line3dCrossVis) armDir += "_v0"; if (!A.line3dOrder && A.line3dOrderStepPx != 5.0) armDir += fmt("_s%g", A.line3dOrderStepPx); } }
    else if (s2) { armDir = "S2" + A.combine; if (std::fabs(A.rimR - 5.0) > 1e-9) armDir += fmt("_r%g", A.rimR); if (A.rimMerge) armDir += "_m"; if (A.rimLayers != "RLF") armDir += "_" + A.rimLayers;
              if (rimKernelCli3().kernel == 1) armDir += fmt("_gm%g", rimKernelCli3().sFullPx); }
    if (A.line3dMute && !A.sil3d) { std::fprintf(stderr, "--line3d-mute 1 needs --combine line --sil3d 1\n"); return 2; }
    if (A.sil3d) {
        if (!(s2 && line3d && (A.combine == "sum3d" || A.combine == "line"))) { std::fprintf(stderr, "--sil3d 1 / --sil3d-eval need --arm S2 --line-mode 3d --combine sum3d\n"); return 2; }
        armDir += "_sil3d_" + A.sil3dDepth;
        if (A.line3dMute) { if (A.combine != "line" && A.combine != "sum3d") { std::fprintf(stderr, "--line3d-mute 1 needs --combine line|sum3d --sil3d 1\n"); return 2; } armDir += A.combine == "line" ? "_silonly" : "_cloudsil"; }
        if (A.sil3dModel == "outline") armDir += "_outline";
        else if (A.sil3dModel != "edges") { std::fprintf(stderr, "--sil3d-model must be edges|outline (got %s)\n", A.sil3dModel.c_str()); return 2; }
        if (!(A.sil3dRimR >= 0) || !(A.sil3dRimL >= 0)) { std::fprintf(stderr, "--sil3d-rim-excl-mm(-r/-l) must be >= 0\n"); return 2; }
        if (A.sil3dRimR != A.sil3dRimL) armDir += fmt("_rxR%g_L%g", A.sil3dRimR, A.sil3dRimL);
        else if (std::fabs(A.sil3dRimR - 5.0) > 1e-9) armDir += fmt("_rx%g", A.sil3dRimR);
        if (A.sil3dBack) armDir += "_back";
        if (A.sil3dHand) { if (A.sil3dModel != "outline") { std::fprintf(stderr, "--sil3d-input hand needs --sil3d-model outline\n"); return 2; } armDir += "_hand"; }
        if ((A.sil3dFov || A.sil3dDist2d) && A.sil3dModel != "outline") { std::fprintf(stderr, "--sil3d-fov / --sil3d-dist need --sil3d-model outline\n"); return 2; }
        if (A.sil3dFov) armDir += "_fov";
        if (A.sil3dDist2d) armDir += "_2d";
        if (A.sil3dOrder) { if (!(A.sil3dHand && A.sil3dDist2d)) { std::fprintf(stderr, "--sil3d-match order needs --sil3d-input hand --sil3d-dist 2d\n"); return 2; } armDir += "_sord"; }
    }
    if (A.line3dOrder && !(s2 && line3d && A.line3dVisible)) { std::fprintf(stderr, "--line3d-match order needs --arm S2 --line-mode 3d --line3d-visible 1\n"); return 2; }
    if (A.line3dCross && !(s2 && line3d && A.line3dVisible)) { std::fprintf(stderr, "--line3d-cross needs --arm S2 --line-mode 3d --line3d-visible 1\n"); return 2; }
    if (!A.line3dCrossVis && !A.line3dCross) { std::fprintf(stderr, "--line3d-cross-vis 0 needs --line3d-cross\n"); return 2; }
    if (A.rimLayers.find('G') != std::string::npos && !(s2 && line3d && A.line3dVisible)) { std::fprintf(stderr, "G (gallbladder) in --rim-layers needs --arm S2 --line-mode 3d --line3d-visible 1\n"); return 2; }
    if (!A.initPoses.empty()) armDir += "_initpose";

    const std::string root = projectRoot();
    const std::string pt = A.pt, frame6 = fmt("%06d", A.frame);
    const bool r4 = !A.r4Dataset.empty();
    if (r4 && (A.r4Lines.empty() || A.r4DepthDir.empty())) { std::fprintf(stderr, "--dataset needs --lines and --depth-dir\n"); return 2; }
    const bool r4NoEval = r4 && A.r4EvalDir.empty();
    if (r4 && A.sil3dEval == "init") { std::fprintf(stderr, "--sil3d-eval init reads the legacy GT profile folder: not allowed with --dataset\n"); return 2; }
    const std::string datasetRoot = absPath(A.r4Dataset);
    const std::string ptDir = joinPath(datasetRoot, pt), frameDir = joinPath(ptDir, frame6), modelDir = joinPath(ptDir, "model");
    const std::string outDir = absPath(A.outDir);
    const std::string runDir = joinPath(joinPath(joinPath(outDir, armDir), fmt("s%d", A.seed)), pt);
    if (!makeDirs(runDir)) { std::fprintf(stderr, "cannot create %s\n", runDir.c_str()); return 1; }
    const std::string jsonPath = joinPath(runDir, frame6 + ".json"), logPath = joinPath(runDir, frame6 + "_log.txt");
    const std::string stlPath = r4NoEval ? std::string() : joinPath(runDir, frame6 + "_tumor.stl"), csvPath = joinPath(runDir, frame6 + "_traj.csv");
    Run3Log L; L.f.open(logPath, std::ios::binary);
    auto fail = [&](const std::string& m) { L.add("[run3] FAIL: " + m); L.add(fmt("[run3] exit 1 (%.1f s)", secs())); return 1; };

    L.add(fmt("[run3] arm=%s pt=%s frame=%d (%s) seed=%d sessions=%d threads=%d source=%s scale=%s", A.arm.c_str(), pt.c_str(), A.frame, frame6.c_str(), A.seed, A.sessions, A.threads, A.source.c_str(), A.optimiseScale ? "7dof" : "6dof"));
    L.add("[run3] root=" + root + "  dataset=" + datasetRoot + "  out=" + runDir);
    if (r4) L.add("[run3] r4 inputs: dataset=" + datasetRoot + "  lines=" + absPath(A.r4Lines) + "  depth=" + absPath(A.r4DepthDir) + "  eval=" + (r4NoEval ? std::string("(none: no tumour, no STL, no GT profile, no TRE)") : absPath(A.r4EvalDir)) + (A.r4NoTre ? "  (--no-tre)" : "") + "  (no instrument; zones 0..5 only; 3D = labels_region / rim_paths / falc_paths)");
    if (s2 && line3d) L.add(fmt("[run3] S2: 3D line term (--line-mode 3d) combine=%s (%s) merge=%d layers=%s (R = RIM right, L = RIM left, F = falciform)", A.combine.c_str(),
                                line3dCombineName3(A.combine == "line" ? RIMC_LINE : (A.combine == "b") ? RIMC_ALT : (A.combine == "a" ? RIMC_SUM : RIMC_SUM3D)), A.rimMerge ? 1 : 0, A.rimLayers.c_str()));
    else if (s2) L.add(fmt("[run3] S2: line term combine=%s (%s) r=%.3g mm merge=%d layers=%s (R = RIM right, L = RIM left, F = falciform)", A.combine.c_str(), A.combine == "b" ? "alternating" : "normalized sum", A.rimR, A.rimMerge ? 1 : 0, A.rimLayers.c_str()));

    std::string e;
    const std::string stem = frame6;
    if (!dirExists(frameDir)) return fail("no frame folder: " + frameDir);

    FrameInputs fi; fi.dir = frameDir; fi.patient = pt; fi.frameId = frame6; fi.frameIdx = A.frame; fi.stem = stem;
    if (!loadRgbAndK(fi, &e)) return fail("rgb/K: " + e);
    if (!loadMask(fi, &e)) return fail("mask: " + e);
    L.add(fmt("[run3] 1 inputs: %dx%d K=(%.6f %.6f %.6f %.6f) fg=%ld stem=%s", fi.W, fi.H, fi.K.fx, fi.K.fy, fi.K.cx, fi.K.cy, fi.fgPixels, stem.c_str()));

    const auto tD = std::chrono::steady_clock::now();
    DepthMap dm;
    const std::string depthDir = joinPath(joinPath(absPath(A.r4DepthDir), pt), frame6);
    if (!loadDepthMetricBin(joinPath(depthDir, "depth_metric.bin"), dm, &e)) return fail("depth: " + e);
    dm.fromCache = true;
    const double depthSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tD).count();
    const std::string depthPath = joinPath(depthDir, "depth_metric.bin");
    L.add(fmt("[run3] 2 depth: %s (%s, %.6f .. %.6f m, %.1f s)", depthPath.c_str(), dm.fromCache ? "cache" : "sam2_da3_lite", dm.dmin, dm.dmax, depthSec));

    LiverModel model;
    const std::string tumorEval = (r4 && !r4NoEval) ? joinPath(joinPath(absPath(A.r4EvalDir), pt), "tumor.obj") : std::string();
    if (r4) {
        loadLiverModel(modelDir, model, &e, tumorEval, false, !r4NoEval);
        if (!model.hasLiver || (!r4NoEval && !model.hasTumor)) return fail("model (r4): " + e);
    } else if (!loadLiverModel(modelDir, model, &e)) { if (!model.hasLiver || !model.hasTumor) return fail("model: " + e); L.add("[run3] model (warning): " + e); }
    if (!s1 && !model.hasLabels) return fail("S0mm needs liver_labels.txt: " + modelDir);
    Labels3DResult l3;
    if (s1) {
        if (!loadLabels3D(joinPath(modelDir, "labels.json"), (int)model.liver.nV(), l3, &e, r4)) return fail("labels.json: " + e);
        if (l3.region.size() != model.liver.nV()) return fail(fmt("labels_region size %zu != liver.obj nV %zu", l3.region.size(), model.liver.nV()));
    }
    {
        std::string h; if (s1) for (int c = 0; c <= kNumClass3; ++c) h += fmt("%s:%ld ", c < kNumClass3 ? std::to_string(c).c_str() : "255", l3.regionHist[c]);
        else for (int c = 0; c < kNumClass; ++c) h += fmt("%d:%ld ", c, model.countPerClass[c]);
        L.add(fmt("[run3] 3 model: liver %zu v %zu f (aabb diag %.4f mm) tumor %zu v %zu f  3D labels %s: %s", model.liver.nV(), model.liver.nF(), model.aabbDiag, model.tumor.nV(), model.tumor.nF(),
                  s1 ? "labels.json labels_region" : "liver_labels.txt", h.c_str()));
    }

    std::vector<uint8_t> lab; std::string labelSrc, labelNote;
    long labRawHist[256] = {0}, labHist[256] = {0}; long coercedGe8 = 0, coercedMaskOut = 0, coercedRim = 0, inMaskUnlabeled = 0;
    if (s1) {
        labelSrc = joinPath(frameDir, "label_gt.png");
        LabelGtResult r1;
        if (!loadLabelGt3(labelSrc, "", joinPath(frameDir, "mask.png"), r1, &e, true)) return fail("current label_gt: " + e);
        if (r1.W != fi.W || r1.H != fi.H) return fail(fmt("current label_gt size %dx%d != rgb %dx%d", r1.W, r1.H, fi.W, fi.H));
        lab = r1.cur;
        if (r4) for (int c = 6; c < 255; ++c) if (r1.histCurRaw[c]) return fail(fmt("zone image %s has value %d (%ld px): only zones 0..5 and 255 are allowed (no RIM codes)", labelSrc.c_str(), c, r1.histCurRaw[c]));
        for (auto& v : lab) if (v == kRimRClass || v == kRimLClass) { v = kUnlabeled; ++coercedRim; }
        for (int c = 0; c < 256; ++c) labRawHist[c] = r1.histCurRaw[c];
        coercedGe8 = r1.coercedGe8; coercedMaskOut = r1.coercedMaskOut; inMaskUnlabeled = r1.inMaskUnlabeled;
        labelNote = r4 ? "r4 zones (label_gt.png of --dataset): values 0..5 kept, outside mask.png -> 255; any 6/7 or other value stops the run" : "current hand-drawn label_gt (10-05), ids 0..5 kept (5 kept), >=8 -> 255, outside mask.png -> 255";
    } else {
        if (!loadLabel8(fi, &e)) return fail("old label_gt: " + e);
        lab = fi.label8; labelSrc = joinPath(frameDir, "label_gt.png");
        {
            std::vector<uint8_t> raw; int w = 0, h = 0;
            if (loadGray(labelSrc, raw, w, h)) hist256(raw, labRawHist);
            for (int c = 8; c < 255; ++c) coercedGe8 += labRawHist[c];
        }
        labelNote = "old 8-class label_gt (work), ids 0..7, >=8 -> 255 (no mask coercion; the engine drops out-of-mask points itself)";
    }
    hist256(lab, labHist);
    L.add(fmt("[run3] 4 labels %s: %s", A.arm.c_str(), labelSrc.c_str()));
    L.add(fmt("[run3]   raw png hist: %s", histText(labRawHist).c_str()));
    L.add(fmt("[run3]   used hist:    %s (>=8->255 %ld, 6/7->255 %ld, mask-out->255 %ld, in-mask unlabeled %ld)", histText(labHist).c_str(), coercedGe8, coercedRim, coercedMaskOut, inMaskUnlabeled));

    const int preset = 12;   // rotation preset of the stage-2 session; the start pose itself comes from --init-poses
    const bool extInit = !A.initPoses.empty();
    if ((A.aGroup > 0 || !A.a0Only.empty()) && A.initPoses.empty()) return fail("--a-group / --a0-only need --init-poses");
    if (A.aGroup > 0 && A.a0Fixed > 0) return fail("--a-group and --a0 cannot be used together");
    if (A.a0Fixed > 0 && A.initPoses.empty()) return fail("--a0 needs --init-poses");
    Pose extPose; std::string extSrc;
    if (extInit) {
        std::string txt; if (!readTextFile(A.initPoses, txt)) return fail("--init-poses: cannot read: " + A.initPoses);
        JsonValue jv; try { jv = JsonParser::parse(txt); } catch (const std::exception& ex) { return fail(std::string("--init-poses: JSON: ") + ex.what()); }
        const JsonValue& fr = jv["frames"][frame6];
        if (fr.size() < 1) return fail("--init-poses: frames[\"" + frame6 + "\"] missing or empty: " + A.initPoses);
        const JsonValue& c0 = fr[(size_t)0]; const JsonValue& Rj = c0["R"]; const JsonValue& tj = c0["t"];
        if (Rj.size() != 3 || tj.size() != 3) return fail("--init-poses: cannot read R (3x3) / t (3)");
        extPose.s = 1.0;
        for (int r = 0; r < 3; ++r) { if (Rj[(size_t)r].size() != 3) return fail("--init-poses: R does not have 3 rows"); for (int c = 0; c < 3; ++c) extPose.R[r * 3 + c] = Rj[(size_t)r][(size_t)c].asNum(); extPose.t[r] = tj[(size_t)r].asNum(); }
        extSrc = c0["source"].isStr() ? c0["source"].asStr() : std::string("?");
        L.add(fmt("[run3] init: --init-poses %s frames[%s][0] (source: %s)  t = (%.3f, %.3f, %.3f) mm", A.initPoses.c_str(), frame6.c_str(), extSrc.c_str(), extPose.t[0], extPose.t[1], extPose.t[2]));
    }
    Stage2PathArgs pa;
    const std::string stage2WorkRoot = joinPath(outDir, "stage2work");
    pa.root = root; pa.datasetRoot = datasetRoot;
    pa.cacheRoot = absPath(A.r4DepthDir); pa.workRoot = stage2WorkRoot; pa.patient = pt; pa.frame = A.frame; pa.seed = A.seed; pa.stem = stem;
    pa.source = A.source == "auto" ? S2S_AUTO : S2S_CACHE; pa.mode = S2M_MM_FIXED; pa.ctrlG = A.sessions; pa.threads = A.threads;
    eb::Inputs in; std::string workDir, note;
    if (!resolveStage2Inputs(pa, in, workDir, &note, &e)) return fail("stage2 inputs: " + e);
    if (r4) {
        in.labelPng = joinPath(frameDir, "label_gt.png");
        in.liverLabelsOverride.assign(l3.region.begin(), l3.region.end());
        in.tumorObjOverride = tumorEval;
        in.noTumor = r4NoEval;
        in.refLog.clear(); in.refStl.clear();
    }
    in.presetOverride = preset;
    L.add("[run3] 5 stage2 inputs: " + note);
    L.add(fmt("[run3]   obj=%s depth=%s mask=%s label(session)=%s K=%s reflog=%s", in.archivedObj.empty() ? "(regenerate)" : in.archivedObj.c_str(), in.depthBin.c_str(), in.maskPng.c_str(), in.labelPng.c_str(),
              in.intrinsicsTxt.empty() ? in.datasetKTxt.c_str() : in.intrinsicsTxt.c_str(), in.refLog.empty() ? "(none)" : in.refLog.c_str()));
    const auto tInit = std::chrono::steady_clock::now();
    auto ses = std::make_unique<eb::Stage2Session>();
    eb::LoadResult lr = ses->loadInputs(in); if (!lr.ok) return fail("Stage2Session loadInputs: " + lr.err);
    L.add(fmt("[run3]   loadInputs: obj V %d F %d (%s)  mask fg %ld  session labels %s unlabeled %d coerced %d  liver V %d F %d tumor V %d F %d  origLiverDiag %.6f  preset %d  %.1f s",
              lr.objVerts, lr.objFaces, lr.usedArchivedObj ? "archived" : "regenerated", lr.maskForeground,
              [&]() { std::string s; for (int c = 0; c < eb::kClasses; ++c) s += fmt("%d:%d ", c, lr.labelPx[(size_t)c]); return s; }().c_str(), lr.labelUnlabeled, lr.labelCoerced,
              lr.liverVerts, lr.liverFaces, lr.tumorVerts, lr.tumorFaces, lr.originalLiverDiagMm, lr.initRotPreset, lr.seconds));
    eb::TargetResult tr = ses->buildTarget(); if (!tr.ok) return fail("Stage2Session buildTarget: " + tr.err);
    L.add(fmt("[run3]   buildTarget: cleanup V %d T %d  boundary px %d  kept %d z_filtered %d out_of_frame %d out_of_mask %d  cloud labels %s unlabeled %d  sceneDiag %.6f m  %.1f s",
              tr.cleanupVertsAfter, tr.cleanupTrisAfter, tr.boundaryPixels, tr.kept, tr.zFiltered, tr.outOfFrame, tr.outOfMask,
              [&]() { std::string s; for (int c = 0; c < eb::kClasses; ++c) s += fmt("%d:%d ", c, tr.cloudHist[(size_t)c]); return s; }().c_str(), tr.cloudUnlabeled, tr.sceneDiagM, tr.seconds));
    eb::InitPoseResult ir = ses->initPose(); if (!ir.ok) return fail("Stage2Session initPose: " + ir.err);
    const double initSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - tInit).count();
    if (lr.initRotPreset != preset) return fail(fmt("preset mismatch: session used %d, expected %d", lr.initRotPreset, preset));
    float a0 = ses->scaleA();
    L.add(fmt("[run3]   initPose: prealign s=%.8f srcDiag %.6f mm tgtDiag %.6f m  a0 = %.6f mm/m  preset %d  t_pos=(%.5f, %.5f, %.5f)  %.1f s", ir.prealignS, ir.srcDiagMm, ir.tgtDiagM, a0, lr.initRotPreset, ir.initTPosM[0], ir.initTPosM[1], ir.initTPosM[2], ir.seconds));

    cmdr::mm::Problem P; std::vector<uint32_t> tumorFaces;
    if (!eb::mmProblemFromStage2(*ses, P, &tumorFaces, tr.sceneDiagM, &e)) return fail("mmProblemFromStage2: " + e);
    const size_t nCloud = P.cloudXyz.size() / 3, nV = P.modelXyz.size() / 3;
    if (nV != model.liver.nV()) return fail(fmt("session liver nV %zu != liver.obj nV %zu", nV, model.liver.nV()));
    if (tumorFaces.size() != model.tumor.F.size()) return fail(fmt("session tumor faces %zu != tumor.obj %zu", tumorFaces.size() / 3, model.tumor.nF()));
    Pose poseInit = poseFromBridgeMat(ir.poseCv);
    {
        double md = 0; for (size_t i = 0; i < nV; ++i) { double q[3]; transformPoint(poseInit, &model.liver.Vd[i * 3], q); for (int j = 0; j < 3; ++j) md = std::max(md, std::fabs(q[j] - P.modelXyz[i * 3 + j])); }
        L.add(fmt("[run3] 6 problem: cloud %zu pts  model %zu v  a0 %.6f  sceneDiag_mm %.6f  |session liver - poseCv*liver.obj| max %.3e mm", nCloud, nV, P.cloudScale0, P.sceneDiagMm, md));
    }

    std::vector<uint8_t> relab; ReprojStats rs; std::vector<int> cloudPix;
    reprojectLabels(P.cloudXyz, fi.K, fi.W, fi.H, lab, relab, rs, &cloudPix);
    long reprojMismatch = 0;
    {
        std::vector<uint8_t> sessionLab8 = P.cloudLabel;
        long mismatchVsSession = 0; for (size_t i = 0; i < nCloud; ++i) if (!s1 && sessionLab8[i] != relab[i]) ++mismatchVsSession;
        L.add(fmt("[run3]   reprojection: convention=%s (near-half %ld / near-int %ld)  max dev %.2e px  out-of-image %ld  z<=0 %ld%s", rs.centre ? "pixel-centre (u = px + 0.5)" : "pixel-corner (u = px)", rs.nearHalf, rs.nearInt, rs.maxDevPx, rs.outOfImage, rs.badZ,
                  s1 ? "" : fmt("  mismatches vs session labels %ld / %zu", mismatchVsSession, nCloud).c_str()));
        if (rs.maxDevPx > 0.05) return fail(fmt("reprojection does not land on pixel centres (max dev %.3f px)", rs.maxDevPx));
        if (rs.outOfImage > 0 || rs.badZ > 0) return fail("reprojected points outside the image / behind the camera");
        reprojMismatch = mismatchVsSession;
        if (!s1 && mismatchVsSession > 0) return fail("S0mm: reprojected labels differ from the session's labels (same label_gt.png)");
    }
    long extA0Samples = 0; const float a0Session = a0;
    double r6A0Frame_ = -1, r6AGroup_ = -1, r6K_ = -1;
    if (extInit) {
        PointCloud pcS; pcS.xyz.resize(P.cloudXyz.size()); pcS.label = relab; pcS.pix.assign(cloudPix.begin(), cloudPix.end());
        const double inv = 1000.0 / (double)a0;
        for (size_t i = 0; i < P.cloudXyz.size(); ++i) pcS.xyz[i] = (float)(P.cloudXyz[i] * inv);
        float a0n = 0;
        const bool a0ok6 = estimateCloudScale3(model, extPose, fi.K, fi.W, fi.H, pcS, a0n, extA0Samples) && a0n > 0;
        r6A0Frame_ = a0ok6 ? (double)a0n : -1.0;
        if (!A.a0Only.empty()) {
            std::ofstream ao(A.a0Only, std::ios::binary);
            if (!ao) return fail("--a0-only: cannot write " + A.a0Only);
            ao << fmt("{\"format\": \"row-a0\", \"version\": 1, \"patient\": \"%s\", \"frame\": \"%s\", \"ok\": %s, \"a0\": %s, \"samples\": %ld, \"a0_session\": %.9g, \"init_poses\": \"%s\"}\n",
                      pt.c_str(), frame6.c_str(), a0ok6 ? "true" : "false", a0ok6 ? fmt("%.9g", (double)a0n).c_str() : "null", extA0Samples, (double)a0Session, jsonEsc(A.initPoses).c_str());
            ao.close();
            if (!ao) return fail("--a0-only: write failed " + A.a0Only);
            L.add(fmt("[run3] --a0-only: a0 %s (%ld samples) -> %s", a0ok6 ? fmt("%.9g", (double)a0n).c_str() : "not computable", extA0Samples, A.a0Only.c_str()));
            L.add(fmt("[run3] exit 0 (%.1f s)", secs()));
            return 0;
        }
        if (A.aGroup > 0) {
            r6AGroup_ = (double)A.aGroup;
            if (a0ok6) L.add(fmt("[run3]   init (--a-group): a_g %.9g mm/m, a0 of this frame %.9g (%ld samples); the model starts from the initial pose as it is (k = a_g / a0 = %.9g is not applied)", (double)A.aGroup, (double)a0n, extA0Samples, (double)A.aGroup / (double)a0n));
            else L.add(fmt("[run3]   init (--a-group): a_g %.9g mm/m; the a0 of this frame cannot be computed -> started from a_g, model not moved", (double)A.aGroup));
            a0n = A.aGroup;
        }
        if (!a0ok6 && !(A.aGroup > 0)) return fail("--init-poses: cannot estimate a0 (the liver at the initial pose does not project onto the cloud pixels)");
        if (A.a0Fixed > 0) {
            L.add(fmt("[run3]   init (--init-poses): a0 fixed by --a0 at %.6f mm/m (estimate %.6f mm/m, %ld points)", (double)A.a0Fixed, (double)a0n, extA0Samples));
            a0n = A.a0Fixed;
        }
        if (r4NoEval ? !P.extraXyz.empty() : (P.extraXyz.empty() || P.extraXyz[0].size() != model.tumor.nV() * 3)) return fail("--init-poses: unexpected shape of the tumour points (extraXyz[0])");
        const float f = a0n / a0;
        for (auto& v : P.cloudXyz) v *= f;
        P.cloudScale0 = a0n; P.sceneDiagMm *= f;
        for (size_t i = 0; i < nV; ++i) { double q[3]; transformPoint(extPose, &model.liver.Vd[i * 3], q); for (int j = 0; j < 3; ++j) P.modelXyz[i * 3 + j] = (float)q[j]; }
        for (size_t i = 0; i < model.tumor.nV(); ++i) { double q[3]; transformPoint(extPose, &model.tumor.Vd[i * 3], q); for (int j = 0; j < 3; ++j) P.extraXyz[0][i * 3 + j] = (float)q[j]; }
        for (int rr = 0; rr < 3; ++rr) { for (int cc = 0; cc < 3; ++cc) P.pose0.at(rr, cc) = (float)extPose.R[rr * 3 + cc]; P.pose0.at(rr, 3) = (float)extPose.t[rr]; }
        for (int cc = 0; cc < 3; ++cc) P.pose0.at(3, cc) = 0.0f; P.pose0.at(3, 3) = 1.0f;
        poseInit = extPose; a0 = a0n;
        L.add(fmt("[run3]   init (--init-poses): a0 = %.6f mm/m (median of z-buffer depth / cloud depth, %ld points; session a0 %.6f, ratio %.4f)  sceneDiag_mm %.6f",
                  a0n, extA0Samples, a0Session, f, P.sceneDiagMm));
    }
    std::string mlabNote;
    if (s1) { P.cloudLabel = relab; P.modelLabel = l3.region; mlabNote = "labels.json labels_region (0..5)"; }
    else {

        long d = 0; if (model.vlabel.size() == nV) for (size_t i = 0; i < nV; ++i) if (model.vlabel[i] != P.modelLabel[i]) ++d;
        mlabNote = fmt("liver_labels.txt (0..7) via Stage2Session (app copy differs on %ld vertices)", d);
        if (d) L.add(fmt("[run3]   WARNING: liver_labels.txt via session vs app differ on %ld / %zu vertices", d, nV));
    }
    if (!A.cloudClasses.empty()) {
        bool keep[256] = {false}; for (size_t a = 0; a < A.cloudClasses.size();) { size_t b = A.cloudClasses.find(',', a); if (b == std::string::npos) b = A.cloudClasses.size(); const int c = std::atoi(A.cloudClasses.substr(a, b - a).c_str()); if (c >= 0 && c < 255) keep[c] = true; a = b + 1; }
        long dropped = 0; for (auto& v : P.cloudLabel) if (v != kUnlabeled && !keep[v]) { v = kUnlabeled; ++dropped; }
        L.add(fmt("[run3]   --cloud-classes %s: %ld labelled pts of other classes -> unlabeled", A.cloudClasses.c_str(), dropped));
    }
    if (A.cloudAgnostic) {
        long nc = 0, nm = 0; for (auto& v : P.cloudLabel) if (v != kUnlabeled) { v = 0; ++nc; } for (auto& v : P.modelLabel) if (v != kUnlabeled) { v = 0; ++nm; }
        L.add(fmt("[run3]   --cloud-agnostic: %ld cloud pts and %ld model vertices -> class 0", nc, nm));
    }
    if (A.cloudDominant) {
        long h[5] = {0, 0, 0, 0, 0}; for (uint8_t v : P.cloudLabel) if (v < 5) ++h[v];
        int dom = 0; for (int c = 1; c < 5; ++c) if (h[c] > h[dom]) dom = c;
        long dropped = 0; for (auto& v : P.cloudLabel) if (v != kUnlabeled && v != (uint8_t)dom) { v = kUnlabeled; ++dropped; }
        L.add(fmt("[run3]   --cloud-dominant: region %d kept (%ld pts), %ld other labelled pts -> unlabeled (counts 0-4: %ld %ld %ld %ld %ld)", dom, h[dom], dropped, h[0], h[1], h[2], h[3], h[4]));
    }
    P.compat = cmdr::mm::CompatTable::identity(eb::kClasses);
    long cloudHist[256], modelHist[256]; hist256(P.cloudLabel, cloudHist); hist256(P.modelLabel, modelHist);
    long nCloudLabeled = 0; for (uint8_t v : P.cloudLabel) if (v != kUnlabeled) ++nCloudLabeled;
    const std::string compatDesc = P.compat.describe();
    L.add(fmt("[run3]   cloud labels (%zu pts, %ld labelled): %s", nCloud, nCloudLabeled, histText(cloudHist).c_str()));
    L.add(fmt("[run3]   model labels (%zu v, %s): %s", nV, mlabNote.c_str(), histText(modelHist).c_str()));
    L.add("[run3]   compat (identity): " + compatDesc);

    std::shared_ptr<cmdr::rim::RimTerm> rimTerm; RimOpts3 rimO; std::string rimNote;
    std::vector<RimTraj3> rimTraj; std::vector<std::string> rimPngs; double rimDInit = -1;

    std::shared_ptr<cmdr::line3d::Line3dGpu> l3dGpuLog;
    std::shared_ptr<cmdr::GpuGen> gpuGenLog;
    std::shared_ptr<cmdr::sil3d::Sil3dGpu> silGpuLog;
    std::shared_ptr<cmdr::gpuv3::Shared> gpuV3;
    std::shared_ptr<cmdr::line3d::Line3dTerm> l3dTerm; Line3dBuild3 l3dB; cmdr::line3d::Line3dDetail l3dInit; int l3dCombine = RIMC_SUM3D;

    std::shared_ptr<cmdr::line3d::Line3dVisTerm> l3dVis; cmdr::line3d::Line3dVisDetail l3dVisInit;
    double zRefOrder = 0;
    if (A.line3dOrder || A.sil3dOrder || A.line3dCross) {
        std::vector<double> zs; zs.reserve(P.cloudXyz.size() / 3);
        for (size_t q = 2; q < P.cloudXyz.size(); q += 3) zs.push_back(P.cloudXyz[q]);
        if (!zs.empty()) { std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end()); zRefOrder = zs[zs.size() / 2]; }
    }
    auto l3dEvalD = [&](const cmdr::mm::Mat4f& M, cmdr::line3d::Line3dDetail& d, cmdr::line3d::Line3dVisDetail* vd = nullptr) -> double {
        if (!l3dVis) return l3dTerm->evalDetail(M, d);
        cmdr::line3d::Line3dVisDetail v; l3dVis->evalDetail(M, v); d = v.d; if (vd) *vd = v; return v.d.rmse; };
    auto visText = [&](const cmdr::line3d::Line3dVisDetail& v) {
        const char* nm[3] = {"RIM right", "RIM left", "falciform"}; std::string t = "visible parts (CT mm):";
        for (int l = 0; l < 3; ++l) { if (!l3dTerm->layerPresent(l)) continue;
            t += fmt("  %s %.1f / %.1f mm (%.0f%%, samples %ld / %ld, outside the image %ld, occluded %ld [z-buffer only %ld / ray cast only %ld])%s", nm[l], v.visLenMm[(size_t)l], v.lenMm[(size_t)l], v.lenMm[(size_t)l] > 0 ? 100.0 * v.visLenMm[(size_t)l] / v.lenMm[(size_t)l] : 0.0,
                     v.visSamples[(size_t)l], v.samples[(size_t)l], v.outside[(size_t)l], v.occluded[(size_t)l], v.zbOnly[(size_t)l], v.rayOnly[(size_t)l], v.skipped[(size_t)l] ? (l3dVis->sentinelOn() ? fmt(" [no visible part -> sentinel %.1f mm]", l3dVis->sentinelMm()) : std::string(" [no visible part -> skipped (--line3d-vis-sentinel 0)]")).c_str() : ""); }
        if (l3dVis->viewMaskOn()) { t += "  [outside the view = not visible:"; for (int l = 0; l < 3; ++l) if (l3dTerm->layerPresent(l)) t += fmt(" %s %ld (visible under the previous rule %ld, by rays only %ld)", nm[l], v.outView[(size_t)l], v.outViewPrevVis[(size_t)l], v.outViewRayVis[(size_t)l]); t += "]"; }
        if (v.allSkipped) t += l3dVis->sentinelOn() ? "  [no visible part in any layer -> sentinel for all layers]" : "  [no visible part in any layer -> all layers skipped]";
        if (l3dVis->gbOn()) t += fmt("  gallbladder G: RMSE %.4f mm (n %ld, mean %.3f, max %.2f, segments in front of the camera %ld / %ld)%s", v.gbRmse, v.gbN, v.gbMean, v.gbMax, v.gbSegsUsed, l3dVis->gbSegCount(), v.gbNone ? " [no segment -> sentinel]" : "");
        if (l3dVis->crossOn()) {
            const char* nm2[3] = {"R", "L", "F"};
            t += fmt("  [cross d %g px%s] penalty %.4f mm (w %g x %ld / %ld):", l3dVis->crossDPx(), l3dVis->crossVisOnly() ? "" : " no visibility test", v.crossPenaltyMm, l3dVis->crossWMm(), v.crossKAll, v.crossNAll);
            for (int l = 0; l < 3; ++l) {
                if (!l3dVis->crossLayerActive(l)) continue;
                std::string to; for (int m = 0; m < 3; ++m) if (m != l && l3dVis->crossHandLayer(m)) to += fmt("%s->%s %ld", to.empty() ? "" : ", ", nm2[m], v.crossTo[(size_t)l][(size_t)m]);
                t += fmt("  %s%s %ld / %ld", nm[l], l3dVis->crossHandLayer(l) ? "" : "(no hand-drawn line)", v.crossK[(size_t)l], v.crossN[(size_t)l]) + (to.empty() ? std::string() : " (" + to + ")");
            }
        }
        return t; };
    std::shared_ptr<cmdr::sil3d::Sil3dTerm> silTerm; Sil3dBuild silB; cmdr::sil3d::Sil3dDetail silInit;
    cmdr::sil3d::OutlineExcl silEx; silEx.rMm = A.sil3dRimR; silEx.lMm = A.sil3dRimL; silEx.back = A.sil3dBack; silEx.hand = A.sil3dHand; silEx.fov = A.sil3dFov; silEx.d2 = A.sil3dDist2d; silEx.sideOnly = A.sil3dSide;
    silEx.ord = A.sil3dOrder; silEx.ordStepPx = A.line3dOrderStepPx; silEx.ordTauPx = A.line3dOrderTauPx; silEx.zRef = (A.line3dOrder || A.sil3dOrder) ? zRefOrder : 0.0;
    if (s2 && line3d) {
        rimO.enabled = true; rimO.lineMode = LINE_3D; rimO.merge = A.rimMerge;
        rimO.useR = A.rimLayers.find('R') != std::string::npos; rimO.useL = A.rimLayers.find('L') != std::string::npos; rimO.useF = A.rimLayers.find('F') != std::string::npos;
        rimO.useG = A.rimLayers.find('G') != std::string::npos;
        l3dCombine = A.combine == "line" ? RIMC_LINE : (A.combine == "b" ? RIMC_ALT : (A.combine == "a" ? RIMC_SUM : RIMC_SUM3D)); rimO.combine = l3dCombine;
        if (A.combine == "line") L.add("[run3] S2 --combine line: lines only (every session EXTRA: no cloud term, scale frozen at a0)");
        if (A.line3dMute) L.add(A.combine == "line" ? "[run3] S2 --line3d-mute 1: silhouette only (the optimised term is RMSE_sil3d; the line term is built and logged but not optimised)"
                                                    : "[run3] S2 --line3d-mute 1 --combine sum3d: cloud + silhouette (E = RMSE_cloud + RMSE_sil3d; the line term is built and logged but not optimised)");
        BandsResult bands; const std::string bandsJson = absPath(A.r4Lines);
        if (!loadBands3(bandsJson, pt + "/" + frame6, bands, &e)) return fail("rgb_lines: " + e);
        l3dTerm = buildLine3dTerm3(P.cloudXyz, cloudPix, l3, model, bands, fi.W, fi.H, rimO, &l3dB, &e);
        if (!l3dTerm) return fail(e);
        rimNote = line3dTermText3(*l3dTerm, rimO, l3dB);
        L.add("[run3] S2 " + rimNote + "  bands=" + bandsJson);
        if (A.line3dVisible) {
            cmdr::line3d::VisCam vc; vc.fx = fi.K.fx; vc.fy = fi.K.fy; vc.cx = fi.K.cx; vc.cy = fi.K.cy; vc.W = fi.W; vc.H = fi.H; vc.off = rs.centre ? 0.5 : 0.0;
            l3dVis = std::make_shared<cmdr::line3d::Line3dVisTerm>(l3dTerm, model.liver.Vd, model.liver.F, vc);
            if (!l3dVis->ok()) return fail("line3d visible: " + l3dVis->error());
            l3dVis->setSentinelMm(9.9 * (double)P.cloudScale0);
            if (!A.viewMask.empty()) {
                int vw = 0, vh = 0, vn = 0; unsigned char* px6 = stbi_load(A.viewMask.c_str(), &vw, &vh, &vn, 1);
                if (!px6) return fail("--view-mask: cannot read " + A.viewMask);
                if (vw != fi.W || vh != fi.H) { stbi_image_free(px6); return fail(fmt("--view-mask: size %dx%d != frame %dx%d", vw, vh, fi.W, fi.H)); }
                std::vector<uint8_t> vm6((size_t)vw * vh); long nOn6 = 0;
                for (size_t q = 0; q < vm6.size(); ++q) { vm6[q] = px6[q] > 127 ? 1 : 0; nOn6 += vm6[q]; }
                stbi_image_free(px6);
                l3dVis->setViewMask(std::move(vm6));
                L.add(fmt("[run3] S2 view mask %s: %ld / %ld px valid", A.viewMask.c_str(), nOn6, (long)fi.W * fi.H));
            }
            l3dVis->setGuards(A.line3dVisSentinel, A.line3dVisMinCount);
            std::array<std::vector<cmdr::line3d::Line3dVisTerm::OrderStroke>, 3> st;
            if (A.line3dOrder || A.line3dCross) {
                if (rimO.merge) return fail(A.line3dOrder ? "--line3d-match order needs --rim-merge 0" : "--line3d-cross needs --rim-merge 0");
                const int bi[3] = {B_RIM_R, B_RIM_L, B_LIG}; const bool use[3] = {rimO.useR, rimO.useL, rimO.useF};
                for (int l = 0; l < 3; ++l) {
                    if (!use[l]) continue;
                    const Band& bd = bands.band[bi[l]];
                    if (!bd.present || bd.absent) continue;
                    for (const auto& ln : bd.lines) { cmdr::line3d::Line3dVisTerm::OrderStroke s; for (const auto& p : ln) { s.uv.push_back(p[0]); s.uv.push_back(p[1]); } st[(size_t)l].push_back(std::move(s)); }
                }
                if (!(zRefOrder > 0)) return fail(A.line3dOrder ? "--line3d-match order: no median Z of the cloud" : "--line3d-cross: no median Z of the cloud");
            }
            if (A.line3dOrder) {
                std::vector<double> zs{zRefOrder};
                std::string oe;
                if (!l3dVis->setOrder(st, A.line3dOrderStepPx, A.line3dOrderTauPx, zs[0], &oe)) return fail("--line3d-match order: " + oe);
                L.add(fmt("[run3] S2 3D line term (order): line-to-line matching (one to one, order kept). Hand-drawn strokes sampled every %g px (R %ld / L %ld / F %ld points), visible curves resampled at the same spacing. "
                          "Distances in the image x zRef %.3f mm; unmatched hand-drawn points tau %g px (%.3f mm); a layer without visible parts gets tau for all points", A.line3dOrderStepPx,
                          l3dVis->orderHandCount(0), l3dVis->orderHandCount(1), l3dVis->orderHandCount(2), zs[0], A.line3dOrderTauPx, A.line3dOrderTauPx * zs[0] / fi.K.fx));
            }
            if (A.line3dCross) {
                std::string ce;
                if (!l3dVis->setCross(st, A.line3dCrossDPx, A.line3dCrossWMm, A.line3dOrderStepPx, zRefOrder, &ce, A.line3dCrossVis)) return fail("--line3d-cross: " + ce);
                const char* nm2[3] = {"R", "L", "F"}; std::string hl, sl;
                for (int l = 0; l < 3; ++l) { if (l3dVis->crossHandLayer(l)) hl += nm2[l]; if (l3dVis->crossLayerActive(l)) sl += nm2[l]; }
                L.add(fmt("[run3] S2 3D line term (cross): layer collisions d %g px, w %g mm (zRef %.3f mm), layers with hand-drawn lines %s, sampled layers %s (hand-drawn segments R %ld / L %ld / F %ld). "
                          "%s (--line3d-cross-vis %d) resampled every %g px; a sample within d of another layer's hand-drawn line and farther than d from its own is a collision; RMSE_line3D' = RMSE_line3D + w x (collisions k / samples n) (n = samples of all layers; nothing added when n = 0). The guards are unchanged",
                          A.line3dCrossDPx, A.line3dCrossWMm, zRefOrder, hl.empty() ? "none" : hl.c_str(), sl.empty() ? "none" : sl.c_str(),
                          l3dVis->crossSegments(0), l3dVis->crossSegments(1), l3dVis->crossSegments(2), A.line3dCrossVis ? "the visible parts" : "all samples in front of the camera and inside the image (no visibility test)", A.line3dCrossVis ? 1 : 0, A.line3dOrderStepPx));
                if (l3dVis->crossHandLayers() == 0) L.add("[run3] S2 3D line term (cross): no layer with hand-drawn lines in this frame; collisions are always 0 (no effect)");
            }
            if (rimO.useG) {
                const Band& gbd = bands.band[B_GB];
                const bool hasHand = gbd.present && !gbd.absent && !gbd.lines.empty();
                if (!hasHand || l3.gbBed.empty()) L.add(fmt("[run3] S2 3D line term (gb): gallbladder G not used (%s)", !hasHand ? "no hand-drawn gallbladder (gb) in this frame" : "no gb_bed in labels.json"));
                else {

                    const int W = fi.W, H = fi.H; const double kNearPx = 15.0; const int R = (int)kNearPx;
                    std::vector<uint8_t> liv((size_t)W * H, 0);
                    for (int pk : cloudPix) if (pk >= 0) liv[(size_t)pk] = 1;
                    std::vector<double> hp; long nAllS = 0;
                    for (const auto& ln : gbd.lines) {
                        std::vector<double> uv; for (const auto& q : ln) { uv.push_back(q[0]); uv.push_back(q[1]); }
                        std::vector<double> sp; cmdr::ordalign::resample2(uv.data(), uv.size() / 2, A.line3dOrderStepPx, sp);
                        for (size_t k = 0; k + 1 < sp.size(); k += 2) {
                            ++nAllS;
                            const int x = (int)std::floor(sp[k]), y = (int)std::floor(sp[k + 1]);
                            bool nearL = false;
                            for (int dy = -R; dy <= R && !nearL; ++dy) for (int dx = -R; dx <= R; ++dx) {
                                if (dx * dx + dy * dy > R * R) continue;
                                const int xx = x + dx, yy = y + dy;
                                if (xx >= 0 && yy >= 0 && xx < W && yy < H && liv[(size_t)yy * W + xx]) { nearL = true; break; }
                            }
                            if (nearL) { hp.push_back(sp[k]); hp.push_back(sp[k + 1]); }
                        }
                    }

                    const size_t nV = model.liver.nV();
                    std::vector<uint8_t> inG(nV, 0); for (int vi : l3.gbBed) if (vi >= 0 && (size_t)vi < nV) inG[(size_t)vi] = 1;
                    std::vector<uint64_t> ek; std::vector<uint8_t> used(nV, 0);
                    const auto& F = model.liver.F;
                    for (size_t f = 0; f + 2 < F.size(); f += 3) for (int j = 0; j < 3; ++j) {
                        uint32_t a = F[f + (size_t)j], b = F[f + (size_t)((j + 1) % 3)];
                        if (a >= nV || b >= nV || !inG[a] || !inG[b]) continue;
                        if (a > b) std::swap(a, b);
                        ek.push_back(((uint64_t)a << 32) | b);
                    }
                    std::sort(ek.begin(), ek.end()); ek.erase(std::unique(ek.begin(), ek.end()), ek.end());
                    std::vector<double> seg;
                    auto pushV = [&](uint32_t v) { const double* p = &model.liver.Vd[(size_t)v * 3]; seg.insert(seg.end(), {p[0], p[1], p[2]}); };
                    for (uint64_t e : ek) { const uint32_t a = (uint32_t)(e >> 32), b = (uint32_t)(e & 0xffffffffu); pushV(a); pushV(b); used[a] = used[b] = 1; }
                    long nIso = 0;
                    for (size_t v = 0; v < nV; ++v) if (inG[v] && !used[v]) { pushV((uint32_t)v); pushV((uint32_t)v); ++nIso; }
                    double zg = zRefOrder;
                    if (!(zg > 0)) {
                        std::vector<double> zs; zs.reserve(P.cloudXyz.size() / 3);
                        for (size_t q = 2; q < P.cloudXyz.size(); q += 3) zs.push_back(P.cloudXyz[q]);
                        if (!zs.empty()) { std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end()); zg = zs[zs.size() / 2]; }
                    }
                    if (hp.empty()) L.add(fmt("[run3] S2 3D line term (gb): gallbladder G not used (none of the %ld hand-drawn samples within %.0f px of the liver)", nAllS, kNearPx));
                    else {
                        std::string ge;
                        if (!l3dVis->setGb(hp, seg, zg, &ge)) return fail("gallbladder G: " + ge);
                        L.add(fmt("[run3] S2 3D line term (gb): gallbladder G = hand-drawn gb (%zu lines) sampled every %g px: %ld points; within %.0f px of the liver: %ld points <-> gallbladder bed gb_bed %zu vertices, %zu edges + %ld isolated vertices. "
                                  "distance to the nearest segment in the image x zRef %.3f mm (no visibility), added to all points of RMSE_line3D", gbd.lines.size(), A.line3dOrderStepPx, nAllS, kNearPx, l3dVis->gbHandCount(),
                                  l3.gbBed.size(), ek.size(), nIso, zg));
                    }
                }
            }
            L.add("[run3] S2 3D line term: " + l3dVis->text());
        }
        l3dTerm->setBatchThreads(A.threads);
        if (A.gpu) {
            auto g = std::make_shared<cmdr::line3d::Line3dGpu>(); l3dGpuLog = g; g->profile = std::getenv("CMDR_PROF") != nullptr;
            std::string ge;
            if (!g->init()) L.add("[GPU] 3D line term: no GPU -> evaluated on the CPU (" + g->info() + ")");
            else if (!l3dTerm->setBackend(g, &ge)) L.add("[GPU] 3D line term: setup failed -> evaluated on the CPU (" + ge + ")");
            else L.add("[GPU] 3D line term: nearest vertices on the GPU (" + g->info() + "), distances and sums on the CPU (same values as the CPU)");
            auto gg = std::make_shared<cmdr::GpuGen>(); gpuGenLog = gg; gg->profile = std::getenv("CMDR_PROF") != nullptr;
            if (!gg->init()) L.add("[GPU] generation evaluation: no GPU -> CPU (" + gg->info() + ")");
            else if (!gg->setLine(*l3dTerm)) L.add("[GPU] generation evaluation: line term setup failed -> CPU (" + gg->info() + ")");
            else { line3dGenGpu3() = gg; L.add("[GPU] generation evaluation: cloud term and 3D line term on the GPU (" + gg->info() + "), final division and square root on the CPU (same values as the CPU)");
                   L.add("[GPU] full RMSE: fixed summation order (same values as CMDR_FULLRMSE_DET=1; compare with a CPU run that also sets CMDR_FULLRMSE_DET=1)"); }
            if (l3dVis) L.add("[GPU] 3D line term on visible parts only (--line3d-visible 1): no GPU generation evaluation for Line3dTerm (nearest neighbours of the full cloud RMSE on the GPU). "
                              "When the sample z-buffer is computed on the GPU (the [GPU] line3d-vis line below), the engine evaluates one generation at a time (lockstep)");
        }
        rimDInit = l3dEvalD(P.pose0, l3dInit, &l3dVisInit);
        L.add("[run3] S2 initial pose (RMSE_cloud = start value of run 1): " + line3dDetailText3(0.0, l3dInit, *l3dTerm, rimO.merge));
        if (l3dVis) L.add("[run3] S2 initial pose " + visText(l3dVisInit));

        auto setupGpuV3 = [&]() {
            if (!A.gpu) return;
            const bool outl = silTerm && silTerm->outlineMode();
            if (!l3dVis && !outl) return;
            auto off0 = [](const char* n) { const char* e = std::getenv(n); return e && std::strcmp(e, "0") == 0; };
            const bool useLine = l3dVis && !off0("CMDR_GPU_LINE3D_VIS"), useOut = outl && !off0("CMDR_GPU_SIL3D_OUTLINE");
            if (l3dVis && !useLine) L.add("[GPU] line3d-vis: CMDR_GPU_LINE3D_VIS=0 -> line term on visible parts evaluated on the CPU");
            if (outl && !useOut) L.add("[GPU] sil3d-outline: CMDR_GPU_SIL3D_OUTLINE=0 -> outline sil3d evaluated on the CPU");
            if (!useLine && !useOut) return;
            auto g = std::make_shared<cmdr::gpuv3::GpuZbuf>(); g->profile = std::getenv("CMDR_PROF") != nullptr;
            cmdr::gpuv3::ZCam zc; zc.fx = fi.K.fx; zc.fy = fi.K.fy; zc.cx = fi.K.cx; zc.cy = fi.K.cy; zc.W = fi.W; zc.H = fi.H; zc.off = rs.centre ? 0.5 : 0.0;
            if (!g->init()) { L.add("[GPU] sil3d-outline / line3d-vis: no GPU -> evaluated on the CPU (" + g->info() + ")"); return; }
            if (!g->setMesh(model.liver.Vd, model.liver.F, zc)) { L.add("[GPU] sil3d-outline / line3d-vis: mesh setup failed -> evaluated on the CPU"); return; }
            auto sh = std::make_shared<cmdr::gpuv3::Shared>(); sh->gpu = g; sh->rays = !off0("CMDR_GPU_RAYCAST");
            if (const char* fa = std::getenv("CMDR_GPU_OUTLINE_FAIL_AFTER")) sh->failAfter = std::atol(fa);
            std::string se;
            bool any = false;
            if (useOut) {
                if (!silTerm->setOutlineGpu(sh, &se)) L.add("[GPU] sil3d-outline: setup failed -> evaluated on the CPU (" + se + ")");
                else { any = true; L.add("[GPU] sil3d-outline: z-buffer coverage (float pre-test + double near edges) and the frontmost of the outline candidate pixels (double, the CPU formula, divRN) on the GPU (" + g->info() + "). "
                                         "AAA ray cast of the outline points: " + std::string(silTerm->outlineGpuRays() ? "GPU (float, the glm formula and order, rounding of division and square root checked; used only when point and camera equal the CPU bits)" : "CPU (CMDR_GPU_RAYCAST=0)") +
                                         ". Outer background, 3D points (reference), RIM, zones, polylines, distances and sums in CPU double (same values as the CPU). Poses near the near plane (Z < 1 mm) etc. on the CPU"); }
            }
            if (useLine) {
                if (!l3dVis->setGpu(sh, &se)) L.add("[GPU] line3d-vis: setup failed -> evaluated on the CPU (" + se + ")");
                else { any = true; L.add("[GPU] line3d-vis: z-buffer of the sample pixels (frontmost 1/Z, double, the CPU formula, divRN) on the GPU" + std::string(useOut && silTerm->hasOutlineGpu() ? " (z-buffer shared with the outline at the same pose)" : "") +
                                         ". AAA ray cast of the samples: " + std::string(l3dVis->gpuRays() ? "GPU (as for the outline)" : "CPU (CMDR_GPU_RAYCAST=0)") +
                                         ". Projection, nearest neighbours and sums on the CPU (same values as the CPU). The engine evaluates one generation (10 runs x lambda) at a time (lockstep)"); }
            }
            if (any) gpuV3 = sh;
            if (any && std::getenv("CMDR_GPU_CHECK")) L.add("[GPU] sil3d-outline / line3d-vis: CMDR_GPU_CHECK -> compared with the CPU bit for bit every time (the CPU values are used)");
        };
        if (!A.sil3d) setupGpuV3();
        if (A.sil3d) {
            const auto tS = std::chrono::steady_clock::now();
            silTerm = buildSil3dTerm(fi, std::string("(none: instruments are not used)"), dm, bands, P.cloudXyz, cloudPix, rs.centre, (double)P.cloudScale0, model, l3, A.sil3dDepth, silB, &e, A.sil3dModel, silEx);
            if (!silTerm) return fail("sil3d: " + e);
            L.add(fmt("[run3] S2 sil3d (%.1f s): ", std::chrono::duration<double>(std::chrono::steady_clock::now() - tS).count()) + sil3dBuildText(*silTerm, silB) + "  instrument=" + silB.instPath);
            silTerm->evalDetail(P.pose0, silInit);
            L.add(fmt("[run3] S2 sil3d initial pose: RMSE_sil3D %.4f mm (n %ld, mean %.3f, max %.2f, contour segments %d)  E = RMSE_cloud + RMSE_line3D + RMSE_sil3D (no weights). "
                      "In the 'line3D' lines below, RMSE_line3D / E and rmse_line3d0/after of json line3d.trajectory are D = line3D + sil3D", silInit.rmse, silInit.n, silInit.mean, silInit.max, silInit.segs));
            if (A.gpu) {
                const char* ev = std::getenv("CMDR_GPU_SIL3D");
                if (ev && std::strcmp(ev, "0") == 0) L.add("[GPU] sil3d: CMDR_GPU_SIL3D=0 -> evaluated on the CPU");
                else if (silTerm->outlineMode()) L.add("[GPU] sil3d: the outline model (--sil3d-model outline) uses the z-buffer path, not the edge path (the [GPU] sil3d-outline line below)");
                else {
                    auto sg = std::make_shared<cmdr::sil3d::Sil3dGpu>(); std::string se; sg->profile = std::getenv("CMDR_PROF") != nullptr;
                    if (!sg->init()) L.add("[GPU] sil3d: no GPU -> evaluated on the CPU (" + sg->info() + ")");
                    else if (!silTerm->setBackend(sg, &se)) L.add("[GPU] sil3d: setup failed -> evaluated on the CPU (" + se + ")");
                    else {
                        silGpuLog = sg;
                        L.add("[GPU] sil3d: nearest contour segment candidates on the GPU (" + sg->info() + "), distances and sums in CPU double (same values as the CPU). "
                              + std::string(line3dGenGpu3() ? "one generation evaluated at a time inside the generation evaluation" : "[note] the generation evaluation is not on the GPU, so it is not used inside the engine (evaluated on the CPU)"));
                    }
                }
            }
            setupGpuV3();
            if (!A.sil3dEval.empty()) {
                double v[13]; int nv = 0;
                if (A.sil3dEval == "init") {
                    v[0] = P.cloudScale0; for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) v[1 + r * 3 + c] = P.pose0.at(r, c); v[10 + r] = P.pose0.at(r, 3); } nv = 13;
                } else { std::ifstream pf(A.sil3dEval); while (nv < 13 && (pf >> v[nv])) ++nv; }
                if (nv != 13 || !(v[0] > 0)) return fail("--sil3d-eval: cannot read 13 numbers (a, sR 3x3, t 3): " + A.sil3dEval);
                const double aE = v[0], k = (double)P.cloudScale0 / aE;
                cmdr::mm::Mat4f Me;
                for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) Me.at(r, c) = (float)(k * v[1 + r * 3 + c]); Me.at(r, 3) = (float)(k * v[10 + r]); }
                cmdr::line3d::Line3dDetail dE; cmdr::line3d::Line3dVisDetail vE; l3dEvalD(Me, dE, &vE);
                cmdr::sil3d::Sil3dDetail sE; std::vector<double> perPt, segs; std::vector<int> perIdxS;
                silTerm->evalDetail(Me, sE, &perPt, &segs, &perIdxS);

                const int nRep = std::getenv("CMDR_EVAL_NOTIMING") ? 1 : 200;
                const auto t0s = std::chrono::steady_clock::now();
                double acc = 0; for (int q = 0; q < nRep; ++q) acc += silTerm->eval(Me, 0);
                const double msSil = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0s).count() / nRep;
                const auto t0l = std::chrono::steady_clock::now();
                for (int q = 0; q < nRep; ++q) acc += l3dVis ? l3dVis->eval(Me, 0) : l3dTerm->eval(Me, 0);
                const double msLine = 1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0l).count() / nRep;
                std::ofstream ef(joinPath(runDir, frame6 + "_sil3d_eval.txt"), std::ios::binary);
                auto both = [&](const std::string& s) { L.add(s); ef << s << "\n"; };
                both(fmt("[sil3d-eval] pose=%s a=%.6f a0=%.6f (session = (a0/a) * pose; '_a' = session * a/a0)  depth=%s", A.sil3dEval.c_str(), aE, (double)P.cloudScale0, A.sil3dDepth.c_str()));
                both(fmt("[sil3d-eval] RMSE_line3d  session %.6f mm  a %.6f mm  (n %ld)", dE.rmse, dE.rmse / k, dE.n));
                if (l3dVis) {
                    const char* nm[3] = {"RIM_R", "RIM_L", "FALC"};
                    both("[sil3d-eval] line3d visible-only (--line3d-visible 1): " + visText(vE));
                    for (int l = 0; l < 3; ++l) if (l3dTerm->layerPresent(l))
                        both(fmt("[sil3d-eval] line3d layer %d %s visible_len %.3f / total %.3f mm (CT)  samples %ld / %ld  rmse_session %.6f  rmse_a %.6f  n %ld%s", l, nm[l], vE.visLenMm[(size_t)l], vE.lenMm[(size_t)l],
                                 vE.visSamples[(size_t)l], vE.samples[(size_t)l], dE.rmseLayer[(size_t)l], dE.rmseLayer[(size_t)l] / k, dE.nLayer[(size_t)l], vE.skipped[(size_t)l] ? "  SKIPPED (no visible part)" : ""));
                }
                if (l3dVis && l3dVis->crossOn()) {
                    cmdr::line3d::Line3dVisDetail vI; l3dVis->evalDetailImageOnly(Me, vI);
                    auto ct = [&](const cmdr::line3d::Line3dVisDetail& v) { const char* nm2[3] = {"R", "L", "F"}; std::string s = fmt("collisions total %ld / %ld (penalty %.4f mm):", v.crossKAll, v.crossNAll, v.crossPenaltyMm);
                        for (int l = 0; l < 3; ++l) { if (!l3dVis->crossLayerActive(l)) continue; s += fmt("  %s%s %ld / %ld samples (->R %ld, ->L %ld, ->F %ld)", nm2[l], l3dVis->crossHandLayer(l) ? "" : "(no hand-drawn line)", v.crossK[(size_t)l], v.crossN[(size_t)l], v.crossTo[(size_t)l][0], v.crossTo[(size_t)l][1], v.crossTo[(size_t)l][2]); }
                        return s; };
                    both(fmt("[sil3d-eval] cross d=%g px  as in the engine (--line3d-cross-vis %d: %s): ", l3dVis->crossDPx(), l3dVis->crossVisOnly() ? 1 : 0, l3dVis->crossVisOnly() ? "in the image + ray cast + z-buffer" : "all samples in the image") + ct(vE));
                    both(fmt("[sil3d-eval] cross d=%g px  no visibility test (all samples in front of the camera and inside the image): ", l3dVis->crossDPx()) + ct(vI) + fmt("  [samples in the image R %ld / L %ld / F %ld]", vI.visSamples[0], vI.visSamples[1], vI.visSamples[2]));
                }
                both(fmt("[sil3d-eval] RMSE_sil3d   session %.6f mm  a %.6f mm  (n %ld, mean %.4f, max %.3f, contour segments %d / candidate edges %d)", sE.rmse, sE.rmse / k, sE.n, sE.mean, sE.max, sE.segs, silTerm->edgesCandidate()));
                both(fmt("[sil3d-eval] line3d + sil3d = %.6f mm (session)  (RMSE_cloud is not computed for this pose: it needs the engine's full RMSE; for the final T1 pose see rmse_mm.last_after in the run json)", dE.rmse + sE.rmse));
                both(fmt("[sil3d-eval] one evaluation (1 thread, mean of %d): sil3d %.3f ms  line3d %.3f ms  (chk %.3g)", nRep, msSil, msLine, acc));
                both(fmt("[sil3d-eval] model=%s  RMSE_sil3d / sigma: sigma = a0/a = %.6f -> %.6f mm (a frame)", A.sil3dModel.c_str(), k, sE.rmse / k));
                both(fmt("[sil3d-eval] rim_excl_mm R=%g L=%g  exclude_back=%d  (model side: no contour within this distance (CT mm) of rim_paths R / L; posterior right, posterior middle, posterior left and caudate (labels_region 2..5): %s; "
                         "--sil3d-rim-excl-mm-r / -l / --sil3d-exclude-back)", A.sil3dRimR, A.sil3dRimL, A.sil3dBack ? 1 : 0, A.sil3dBack ? "removed (after the RIM test, from the remaining points)" : "kept"));
                if (silTerm->outlineMode()) {
                    cmdr::sil3d::OutlineResult oR; silTerm->outlineAt(Me, oR, true);
                    const auto& st = oR.st;
                    const long nUsed = st.vUsed, nRimV = st.vRimExcl;
                    long nPolyPts = 0; for (auto& pl : oR.polylines) nPolyPts += (long)pl.size();
                    both(fmt("[sil3d-eval] outline: rendered liver %ld px (x %d..%d, y %d..%d)  outer boundary %ld px (image border %ld excluded; hole edges %ld px not used)  "
                             "ray cast occluded (disagrees with the z-buffer) %ld / visible but another nearest-hit triangle %ld  removed near the RIM %ld  points used %ld",
                             st.liverPx, st.bx0, st.bx1, st.by0, st.by1, st.outerPx, st.borderDropped, st.holeBoundaryPx, st.rayHidden, st.rayOtherTri, st.rimExcluded, st.kept));
                    both(fmt("[sil3d-eval] outline counts (R %g mm / L %g mm, posterior and caudate %s): points used %ld / removed by RIM %ld / removed as posterior or caudate %ld  "
                             "vertices: used %ld / removed by RIM %ld / removed as posterior or caudate %ld  posterior and caudate polylines %d",
                             A.sil3dRimR, A.sil3dRimL, A.sil3dBack ? "excluded" : "kept", st.kept, st.rimExcluded, st.backExcluded, st.vUsed, st.vRimExcl, st.vBackExcl, st.backPolylines));
                    both(fmt("[sil3d-eval] outline: polylines %d (points %ld, cut at 3D gaps > %.0f mm: %d, ends joined %d (closed contours %d), isolated single points %d)  RIM polylines %d  segments %d  "
                             "vertices used %ld (hidden in the ray cast %ld)  outline vertices removed by RIM %ld (overlap with used vertices %ld counted as used)  triangles clipped at the near plane (%.0f mm) %d / not drawn %d  "
                             "z-buffer vs ray cast (liver pixels every 4 px, %ld points): equal %ld (%.3f%%)",
                             st.polylines, nPolyPts, cmdr::sil3d::kOutlineGapMm, st.gapBreaks, st.joins, st.closures, st.singles, st.rimPolylines, st.segments,
                             nUsed, st.vUsedHidden, nRimV, st.vOverlap, cmdr::sil3d::kOutlineNearMm, st.trisClipped, st.trisSkippedBehind,
                             oR.sampleN, oR.sampleAgree, oR.sampleN ? 100.0 * oR.sampleAgree / oR.sampleN : 0.0));
                    std::ofstream of(joinPath(runDir, frame6 + "_sil3d_eval_outline.csv"), std::ios::binary);
                    of << "px,py,status,polyline,order,tri,x_ct,y_ct,z_ct,t_hit_ct,dist_ct,hit_tri,side\n";
                    std::vector<int> polyOf(oR.pts.size(), -1), ordOf(oR.pts.size(), -1);
                    for (size_t q = 0; q < oR.polylines.size(); ++q) for (size_t o = 0; o < oR.polylines[q].size(); ++o) { polyOf[(size_t)oR.polylines[q][o]] = (int)q; ordOf[(size_t)oR.polylines[q][o]] = (int)o; }
                    for (size_t q = 0; q < oR.pts.size(); ++q) { const auto& pp = oR.pts[q];
                        of << fmt("%d,%d,%d,%d,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%d\n", pp.px, pp.py, (int)pp.status, polyOf[q], ordOf[q], pp.tri, pp.X[0], pp.X[1], pp.X[2], (double)pp.tHit, (double)pp.dist, pp.hitTri, (int)pp.side); }
                    std::ofstream vf(joinPath(runDir, frame6 + "_sil3d_eval_vertices.csv"), std::ios::binary);
                    vf << "vertex,kind\n";
                    for (size_t q = 0; q < oR.vUsed.size(); ++q) { if (oR.vUsed[q]) vf << q << (oR.vUsedHidden[q] ? ",used_hidden\n" : ",used\n"); if (oR.vRimExcl[q]) vf << q << ",rim_excluded\n"; if (oR.vBackExcl[q]) vf << q << ",back_excluded\n"; }
                }
                std::ofstream cf(joinPath(runDir, frame6 + "_sil3d_eval_points.csv"), std::ios::binary);
                cf << "px,py,x_a0,y_a0,z_a0,dist_session_mm,side,seg_idx\n";
                const auto& pts = silTerm->points(); const auto& sides = silTerm->pointSides();
                for (size_t i = 0; i < silB.px.size(); ++i)
                    cf << fmt("%d,%d,%.6f,%.6f,%.6f,%.6f,%d,%d\n", silB.px[i] % fi.W, silB.px[i] / fi.W, pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2], i < perPt.size() ? perPt[i] : -1.0,
                              i < sides.size() ? (int)sides[i] : 0, i < perIdxS.size() ? perIdxS[i] : -1);
                if (silTerm->orderOn()) {
                    std::array<std::vector<double>, 2> hu, mu; silTerm->orderPairs(Me, hu, mu);
                    std::ofstream of(joinPath(runDir, frame6 + "_sil3d_eval_order.csv"), std::ios::binary);
                    of << "side,hu,hv,mu,mv\n";
                    for (int sd = 0; sd < 2; ++sd) for (size_t q = 0; q + 1 < hu[(size_t)sd].size(); q += 2)
                        of << fmt("%d,%.3f,%.3f,%.3f,%.3f\n", sd, hu[(size_t)sd][q], hu[(size_t)sd][q + 1], mu[(size_t)sd][q], mu[(size_t)sd][q + 1]);
                }
                std::ofstream sf(joinPath(runDir, frame6 + "_sil3d_eval_segments.csv"), std::ios::binary);
                sf << "x0,y0,z0,x1,y1,z1\n";
                for (size_t i = 0; i + 5 < segs.size(); i += 6) sf << fmt("%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n", segs[i], segs[i + 1], segs[i + 2], segs[i + 3], segs[i + 4], segs[i + 5]);
                {
                    std::ofstream pc(joinPath(runDir, frame6 + "_eval_cloud.csv"), std::ios::binary);
                    pc << "px,py,x,y,z,label\n";
                    for (size_t i = 0; i < nCloud; i += 20) pc << fmt("%d,%d,%.4f,%.4f,%.4f,%d\n", cloudPix[i] % fi.W, cloudPix[i] / fi.W, P.cloudXyz[i * 3], P.cloudXyz[i * 3 + 1], P.cloudXyz[i * 3 + 2], (int)P.cloudLabel[i]);
                    std::ofstream mc(joinPath(runDir, frame6 + "_eval_model.csv"), std::ios::binary);
                    mc << "kind,x,y,z,label\n";
                    auto posed = [&](const double* X, double* q) { for (int r = 0; r < 3; ++r) q[r] = Me.at(r, 0) * X[0] + Me.at(r, 1) * X[1] + Me.at(r, 2) * X[2] + Me.at(r, 3); };
                    for (size_t i = 0; i < nV; ++i) { double q[3]; posed(&model.liver.Vd[i * 3], q); mc << fmt("0,%.4f,%.4f,%.4f,%d\n", q[0], q[1], q[2], (int)P.modelLabel[i]); }
                    for (size_t i = 0; i < model.tumor.nV(); ++i) { double q[3]; posed(&model.tumor.Vd[i * 3], q); mc << fmt("1,%.4f,%.4f,%.4f,255\n", q[0], q[1], q[2]); }
                }
                L.add(fmt("[run3] --sil3d-eval: evaluation only, done (%.1f s)", secs()));
                return 0;
            }
            if (!A.sil3dCheck.empty()) {
                if (!silTerm->hasBackend()) return fail("--sil3d-check: no GPU for sil3d (needs --gpu)");
                std::string txt; if (!readTextFile(A.sil3dCheck, txt)) return fail("--sil3d-check: cannot read: " + A.sil3dCheck);
                JsonValue jv; try { jv = JsonParser::parse(txt); } catch (const std::exception& ex) { return fail(std::string("--sil3d-check: JSON: ") + ex.what()); }
                std::vector<cmdr::mm::Mat4f> base;
                for (const JsonValue& sn : jv["snapshots"].arr) {
                    const JsonValue& m = sn["similarity"]; if (m.size() != 4) continue;
                    cmdr::mm::Mat4f M; for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) M.at(r, c) = (float)m[(size_t)r][(size_t)c].asNum();
                    base.push_back(M);
                }
                if (base.empty()) return fail("--sil3d-check: no similarity in the snapshots");

                std::vector<cmdr::mm::Mat4f> poses;
                std::mt19937 rng(12345u); std::uniform_real_distribution<double> U(-1.0, 1.0);
                for (const auto& M : base) {
                    poses.push_back(M);
                    for (int k = 0; k < A.checkN; ++k) {
                        double ax[3] = {U(rng), U(rng), U(rng)}; const double nn = std::sqrt(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2]) + 1e-12; for (double& v : ax) v /= nn;
                        const double ang = U(rng) * A.checkRotDeg * M_PI / 180.0, sc = 1.0 + U(rng) * A.checkScale;
                        const double tt[3] = {U(rng) * A.checkTransMm, U(rng) * A.checkTransMm, U(rng) * A.checkTransMm};
                        const double c = std::cos(ang), sn = std::sin(ang), C = 1 - c;
                        const double R[3][3] = {{c + ax[0]*ax[0]*C, ax[0]*ax[1]*C - ax[2]*sn, ax[0]*ax[2]*C + ax[1]*sn},
                                                {ax[1]*ax[0]*C + ax[2]*sn, c + ax[1]*ax[1]*C, ax[1]*ax[2]*C - ax[0]*sn},
                                                {ax[2]*ax[0]*C - ax[1]*sn, ax[2]*ax[1]*C + ax[0]*sn, c + ax[2]*ax[2]*C}};
                        cmdr::mm::Mat4f P;
                        for (int r = 0; r < 3; ++r) { for (int cc = 0; cc < 3; ++cc) P.at(r, cc) = (float)(sc * R[r][cc]); P.at(r, 3) = (float)tt[r]; }
                        poses.push_back(cmdr::mm::mul(P, M));
                    }
                }
                const long nP = (long)poses.size();
                long badPose = 0, badPoint = 0, nPoints = 0, idxDiffSameD = 0, nDegen = 0, segMin = -1, segMax = 0; double tCpu = 0, tBatch = 0, maxAbsDiff = 0;
                const cmdr::sil3d::Sil3dBatchStats st0 = silTerm->batchStats();
                for (long i0 = 0; i0 < nP; i0 += 90) {
                    const long i1 = std::min(nP, i0 + 90);
                    std::vector<cmdr::mm::Mat4f> chunk(poses.begin() + i0, poses.begin() + i1);
                    std::vector<cmdr::sil3d::Sil3dDetail> db; std::vector<std::vector<double>> pb; std::vector<std::vector<int>> ib;
                    const auto t0 = std::chrono::steady_clock::now();
                    if (!silTerm->evalBatchDetail(chunk, db, &pb, &ib, nullptr)) return fail("--sil3d-check: batched GPU evaluation failed");
                    tBatch += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    std::vector<double> mdV(chunk.size(), 0.0); std::vector<long> smV(chunk.size(), 0);
                    #pragma omp parallel for schedule(dynamic, 1) num_threads(A.threads) reduction(+:badPose, badPoint, nPoints, idxDiffSameD, nDegen, tCpu)
                    for (long j = 0; j < (long)chunk.size(); ++j) {
                        double& maxAbsDiff = mdV[(size_t)j]; long& segMax = smV[(size_t)j];
                        cmdr::sil3d::Sil3dDetail a; std::vector<double> pa; std::vector<int> ia;
                        const auto c0 = std::chrono::steady_clock::now();
                        silTerm->evalDetail(chunk[(size_t)j], a, &pa, nullptr, &ia);
                        tCpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
                        const auto& b = db[(size_t)j]; const auto& qb = pb[(size_t)j]; const auto& jb = ib[(size_t)j];
                        long bp = 0;
                        if (pa.size() != qb.size()) bp = (long)std::max(pa.size(), qb.size());
                        else for (size_t q = 0; q < pa.size(); ++q) {
                            if (std::memcmp(&pa[q], &qb[q], sizeof(double)) != 0) { ++bp; maxAbsDiff = std::max(maxAbsDiff, std::fabs(pa[q] - qb[q])); }
                            else if (q < ia.size() && q < jb.size() && ia[q] != jb[q]) ++idxDiffSameD;
                        }
                        const bool same = bp == 0 && std::memcmp(&a.rmse, &b.rmse, sizeof(double)) == 0 && std::memcmp(&a.mean, &b.mean, sizeof(double)) == 0
                            && std::memcmp(&a.max, &b.max, sizeof(double)) == 0 && a.n == b.n && a.segs == b.segs && a.degenerate == b.degenerate;
                        badPose += same ? 0 : 1; badPoint += bp; nPoints += (long)pa.size(); nDegen += a.degenerate ? 1 : 0;
                        segMax = std::max(segMax, (long)a.segs);
                    }
                    for (size_t j = 0; j < chunk.size(); ++j) { maxAbsDiff = std::max(maxAbsDiff, mdV[j]); segMax = std::max(segMax, smV[j]); }
                    for (const auto& d : db) if (!d.degenerate) segMin = segMin < 0 ? d.segs : std::min(segMin, (long)d.segs);
                }
                const cmdr::sil3d::Sil3dBatchStats& st1 = silTerm->batchStats();
                const long nq = st1.points - st0.points, ncpu = st1.cpuSearched - st0.cpuSearched, ncand = st1.candidates - st0.candidates;
                L.add(fmt("[sil3d-check] %s: poses %ld (recorded %zu + %d perturbations each: rotation <= %.1f deg, translation <= %.1f mm, scale +-%.0f%%)  points %ld (per pose %ld)  contour segments %ld-%ld  degenerate %ld",
                          A.sil3dCheck.c_str(), nP, base.size(), A.checkN, A.checkRotDeg, A.checkTransMm, 100 * A.checkScale, nPoints, silTerm->nPoints(), segMin, segMax, nDegen));
                L.add(fmt("[sil3d-check] GPU (batched) vs CPU (BVH): mismatching poses %ld points %ld (max difference %.3g mm)  / points with another segment at the same distance %ld (same value)  / points undecided on the GPU and searched over all segments on the CPU %ld / %ld (%.3f%%)  candidates per point %.3f  poses computed on the CPU because the facing was uncertain %ld",
                          badPose, badPoint, maxAbsDiff, idxDiffSameD, ncpu, nq, nq ? 100.0 * ncpu / nq : 0.0, (nq - ncpu) > 0 ? (double)ncand / (double)(nq - ncpu) : 0.0, st1.unsurePoses - st0.unsurePoses));
                L.add(fmt("[sil3d-check] per pose: CPU (BVH, 1 thread) %.3f ms  GPU batched %.3f ms (90 poses per batch; setup %.2f s, GPU %.2f s, finish %.2f s in total)",
                          1e3 * tCpu / nP, 1e3 * tBatch / nP, st1.tPrep - st0.tPrep, st1.tGpu - st0.tGpu, st1.tFinish - st0.tFinish));
                if (silGpuLog) L.add(fmt("[GPU] sil3d: calls %ld, poses %ld  upload %.3f s  compute and read back %.3f s (waiting for compute %.3f s)", silGpuLog->calls, silGpuLog->poses, silGpuLog->tUp, silGpuLog->tGpu, silGpuLog->tCompute));
                L.add(fmt("[run3] --sil3d-check: %s (%.1f s)", badPose == 0 ? "equal" : "mismatches", secs()));
                return badPose == 0 ? 0 : 1;
            }
        }
        if (!A.line3dCheck.empty()) {
            std::string txt; if (!readTextFile(A.line3dCheck, txt)) return fail("--line3d-check: cannot read: " + A.line3dCheck);
            JsonValue jv; try { jv = JsonParser::parse(txt); } catch (const std::exception& ex) { return fail(std::string("--line3d-check: JSON: ") + ex.what()); }
            std::vector<cmdr::mm::Mat4f> base;
            for (const JsonValue& sn : jv["snapshots"].arr) {
                const JsonValue& m = sn["similarity"]; if (m.size() != 4) continue;
                cmdr::mm::Mat4f M; for (int r = 0; r < 4; ++r) for (int c = 0; c < 4; ++c) M.at(r, c) = (float)m[(size_t)r][(size_t)c].asNum();
                base.push_back(M);
            }
            if (base.empty()) return fail("--line3d-check: no similarity in the snapshots");

            std::vector<cmdr::mm::Mat4f> poses;
            std::mt19937 rng(12345u); std::uniform_real_distribution<double> U(-1.0, 1.0);
            for (const auto& M : base) {
                poses.push_back(M);
                for (int k = 0; k < A.checkN; ++k) {
                    double ax[3] = {U(rng), U(rng), U(rng)}; const double nn = std::sqrt(ax[0]*ax[0] + ax[1]*ax[1] + ax[2]*ax[2]) + 1e-12; for (double& v : ax) v /= nn;
                    const double ang = U(rng) * A.checkRotDeg * M_PI / 180.0, sc = 1.0 + U(rng) * A.checkScale;
                    const double tt[3] = {U(rng) * A.checkTransMm, U(rng) * A.checkTransMm, U(rng) * A.checkTransMm};
                    const double c = std::cos(ang), sn = std::sin(ang), C = 1 - c;
                    const double R[3][3] = {{c + ax[0]*ax[0]*C, ax[0]*ax[1]*C - ax[2]*sn, ax[0]*ax[2]*C + ax[1]*sn},
                                            {ax[1]*ax[0]*C + ax[2]*sn, c + ax[1]*ax[1]*C, ax[1]*ax[2]*C - ax[0]*sn},
                                            {ax[2]*ax[0]*C - ax[1]*sn, ax[2]*ax[1]*C + ax[0]*sn, c + ax[2]*ax[2]*C}};
                    cmdr::mm::Mat4f P;
                    for (int r = 0; r < 3; ++r) { for (int cc = 0; cc < 3; ++cc) P.at(r, cc) = (float)(sc * R[r][cc]); P.at(r, 3) = (float)tt[r]; }
                    poses.push_back(cmdr::mm::mul(P, M));
                }
            }
            using S3 = cmdr::line3d::Line3dTerm::Search;
            const long nP = (long)poses.size(); long badPose = 0, badPoint = 0, nPoints = 0; double tKd = 0, tFast = 0;
            const long tie0 = l3dTerm->tieFallbacks();
            #pragma omp parallel for schedule(dynamic, 4) num_threads(A.threads) reduction(+:badPose, badPoint, nPoints, tKd, tFast)
            for (long i = 0; i < nP; ++i) {
                cmdr::line3d::Line3dDetail a, b; std::vector<double> pa, pb;
                const auto t0 = std::chrono::steady_clock::now();
                l3dTerm->evalDetailWith(poses[(size_t)i], a, S3::KD, &pa);
                const auto t1 = std::chrono::steady_clock::now();
                l3dTerm->evalDetailWith(poses[(size_t)i], b, S3::FAST, &pb);
                const auto t2 = std::chrono::steady_clock::now();
                tKd += std::chrono::duration<double>(t1 - t0).count(); tFast += std::chrono::duration<double>(t2 - t1).count();
                long bp = 0;
                if (pa.size() != pb.size()) bp = (long)std::max(pa.size(), pb.size());
                else for (size_t q = 0; q < pa.size(); ++q) if (std::memcmp(&pa[q], &pb[q], sizeof(double)) != 0) ++bp;
                const bool same = bp == 0 && std::memcmp(&a.rmse, &b.rmse, sizeof(double)) == 0 && a.n == b.n
                    && std::memcmp(a.rmseLayer.data(), b.rmseLayer.data(), sizeof(double) * 3) == 0 && std::memcmp(a.meanLayer.data(), b.meanLayer.data(), sizeof(double) * 3) == 0
                    && std::memcmp(a.maxLayer.data(), b.maxLayer.data(), sizeof(double) * 3) == 0 && a.nLayer == b.nLayer;
                badPose += same ? 0 : 1; badPoint += bp; nPoints += (long)pa.size();
            }
            L.add(fmt("[line3d-check] %s: poses %ld (recorded %zu + %d perturbations each: rotation <= %.1f deg, translation <= %.1f mm, scale +-%.0f%%)  points %ld",
                      A.line3dCheck.c_str(), nP, base.size(), A.checkN, A.checkRotDeg, A.checkTransMm, 100 * A.checkScale, nPoints));
            L.add(fmt("[line3d-check] mismatches: poses %ld  points %ld  (ties resolved with the original KD tree %ld)", badPose, badPoint, l3dTerm->tieFallbacks() - tie0));
            L.add(fmt("[line3d-check] one evaluation: KD %.3f ms  FAST %.3f ms  (x %.2f, per thread)", 1e3 * tKd / nP, 1e3 * tFast / nP, tFast > 0 ? tKd / tFast : 0.0));
            if (l3dTerm->hasBackend() && cmdr::line3d::Line3dTerm::defaultSearch() == S3::KD)
                L.add("[line3d-check] GPU comparison skipped: with CMDR_LINE3D_SEARCH=kd the GPU answer is not used (it would compare the KD tree with itself)");
            else if (l3dTerm->hasBackend()) {
                long badB = 0, badBP = 0; const long un0 = l3dTerm->backendUnproven(), q0 = l3dTerm->backendQueries(); double tB = 0;
                for (long i0 = 0; i0 < nP; i0 += 90) {
                    const long i1 = std::min(nP, i0 + 90);
                    std::vector<cmdr::mm::Mat4f> chunk(poses.begin() + i0, poses.begin() + i1);
                    std::vector<cmdr::line3d::Line3dDetail> db; std::vector<std::vector<double>> pb;
                    const auto t0 = std::chrono::steady_clock::now();
                    l3dTerm->evalBatchDetail(chunk, db, &pb);
                    tB += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    #pragma omp parallel for schedule(dynamic, 4) num_threads(A.threads) reduction(+:badB, badBP)
                    for (long j = 0; j < (long)chunk.size(); ++j) {
                        cmdr::line3d::Line3dDetail a; std::vector<double> pa;
                        l3dTerm->evalDetailWith(chunk[(size_t)j], a, S3::KD, &pa);
                        const auto& b = db[(size_t)j]; const auto& qb = pb[(size_t)j];
                        long bp = 0;
                        if (pa.size() != qb.size()) bp = (long)std::max(pa.size(), qb.size());
                        else for (size_t q = 0; q < pa.size(); ++q) if (std::memcmp(&pa[q], &qb[q], sizeof(double)) != 0) ++bp;
                        const bool same = bp == 0 && std::memcmp(&a.rmse, &b.rmse, sizeof(double)) == 0 && a.n == b.n
                            && std::memcmp(a.rmseLayer.data(), b.rmseLayer.data(), sizeof(double) * 3) == 0 && std::memcmp(a.meanLayer.data(), b.meanLayer.data(), sizeof(double) * 3) == 0
                            && std::memcmp(a.maxLayer.data(), b.maxLayer.data(), sizeof(double) * 3) == 0 && a.nLayer == b.nLayer;
                        badB += same ? 0 : 1; badBP += bp;
                    }
                }
                const long nq = l3dTerm->backendQueries() - q0, nu = l3dTerm->backendUnproven() - un0;
                L.add(fmt("[line3d-check] GPU (batched) vs the original KD tree: mismatching poses %ld points %ld  / points undecided on the GPU and searched on the CPU %ld / %ld (%.3f%%)  batched %.3f ms/pose (GPU + CPU %d threads)",
                          badB, badBP, nu, nq, nq ? 100.0 * nu / nq : 0.0, 1e3 * tB / nP, A.threads));
                if (l3dGpuLog) L.add(fmt("[GPU] calls %ld, poses %ld: setup and upload %.3f s, compute and read back %.3f s (compute %.3f s, with CMDR_PROF)", l3dGpuLog->calls, l3dGpuLog->poses, l3dGpuLog->tUp, l3dGpuLog->tGpu, l3dGpuLog->tCompute));
                badPose += badB;
            }
            L.add(fmt("[run3] --line3d-check: %s (%.1f s)", badPose == 0 ? "equal" : "mismatches", secs()));
            return badPose == 0 ? 0 : 1;
        }
        if (!A.line3dEval.empty()) {
            double v[13]; int nv = 0;
            if (A.line3dEval == "init") {
                v[0] = P.cloudScale0; for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) v[1 + r * 3 + c] = P.pose0.at(r, c); v[10 + r] = P.pose0.at(r, 3); } nv = 13;
            } else { std::ifstream pf(A.line3dEval); while (nv < 13 && (pf >> v[nv])) ++nv; }
            if (nv != 13 || !(v[0] > 0)) return fail("--line3d-eval: cannot read 13 numbers (a, sR 3x3, t 3): " + A.line3dEval);
            const double aE = v[0], k = (double)P.cloudScale0 / aE;
            cmdr::mm::Mat4f Me;
            for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) Me.at(r, c) = (float)(k * v[1 + r * 3 + c]); Me.at(r, 3) = (float)(k * v[10 + r]); }
            cmdr::line3d::Line3dDetail dE; cmdr::line3d::Line3dVisDetail vE; std::array<std::vector<uint8_t>, 3> visE;
            if (l3dVis) { l3dVis->evalDetail(Me, vE, nullptr, &visE); dE = vE.d; } else l3dTerm->evalDetail(Me, dE);
            const char* nm[3] = {rimO.merge ? "RIM" : "RIM_R", "RIM_L", "FALC"};
            std::ofstream ef(joinPath(runDir, frame6 + "_line3d_eval.txt"), std::ios::binary);
            auto both = [&](const std::string& s) { L.add(s); ef << s << "\n"; };
            both(fmt("[line3d-eval] pose=%s a=%.6f a0=%.6f (session = (a0/a) * pose; column 'a' = session value * a/a0 = mm of the cloud depth*a)", A.line3dEval.c_str(), aE, (double)P.cloudScale0));
            both(fmt("[line3d-eval] pooled n %ld  rmse_session %.6f  rmse_a %.6f", dE.n, dE.rmse, dE.rmse / k));
            for (int l = 0; l < 3; ++l) {
                if (!l3dTerm->layerPresent(l)) { both(fmt("[line3d-eval] layer %d %s absent (targets %ld, curves %d)", l, nm[l], l3dTerm->targetCount(l), l3dTerm->sourceCurves(l))); continue; }
                both(fmt("[line3d-eval] layer %d %s n %ld  rmse_session %.6f  mean_session %.6f  max_session %.6f  rmse_a %.6f  mean_a %.6f  max_a %.6f  maskPx %ld rasterPx %ld  curves %d len %.3f mm (%d v)",
                         l, nm[l], dE.nLayer[(size_t)l], dE.rmseLayer[(size_t)l], dE.meanLayer[(size_t)l], dE.maxLayer[(size_t)l],
                         dE.rmseLayer[(size_t)l] / k, dE.meanLayer[(size_t)l] / k, dE.maxLayer[(size_t)l] / k, l3dB.maskPx[(size_t)l], l3dB.rasterPx[(size_t)l],
                         l3dTerm->sourceCurves(l), l3dTerm->sourceLengthMm(l), l3dTerm->sourceVertices(l)));
            }
            if (l3dVis) {
                both("[line3d-eval] visible-only (--line3d-visible 1): the rmse above is over the visible parts only." + visText(vE));
                for (int l = 0; l < 3; ++l) if (l3dTerm->layerPresent(l))
                    both(fmt("[line3d-eval] layer %d %s visible_len %.3f / total %.3f mm (CT, %.1f%%)  samples visible %ld / %ld  outside_image %ld  occluded %ld (zbuffer_only %ld, raycast_only %ld)%s", l, nm[l], vE.visLenMm[(size_t)l], vE.lenMm[(size_t)l],
                             vE.lenMm[(size_t)l] > 0 ? 100.0 * vE.visLenMm[(size_t)l] / vE.lenMm[(size_t)l] : 0.0, vE.visSamples[(size_t)l], vE.samples[(size_t)l], vE.outside[(size_t)l], vE.occluded[(size_t)l], vE.zbOnly[(size_t)l], vE.rayOnly[(size_t)l],
                             vE.skipped[(size_t)l] ? (l3dVis->sentinelOn() ? fmt("  SENTINEL (no visible part): rmse_session = sentinel %.3f mm", l3dVis->sentinelMm())
                                                                           : std::string("  SKIPPED (no visible part, --line3d-vis-sentinel 0): not in pooled rmse")).c_str() : ""));
                cmdr::line3d::Line3dDetail dFull; l3dTerm->evalDetail(Me, dFull);
                both(fmt("[line3d-eval] full curves (T1 / --line3d-visible 0): pooled rmse_session %.6f  rmse_a %.6f  layers R/L/F rmse_a %.6f / %.6f / %.6f", dFull.rmse, dFull.rmse / k,
                         dFull.rmseLayer[0] / k, dFull.rmseLayer[1] / k, dFull.rmseLayer[2] / k));
                cmdr::line3d::Line3dVisDetail vAll; std::vector<double> pAll, pKd; l3dVis->evalDetail(Me, vAll, &pAll, nullptr, nullptr, true);
                cmdr::line3d::Line3dDetail dKd; l3dTerm->evalDetailWith(Me, dKd, cmdr::line3d::Line3dTerm::Search::KD, &pKd);
                long bad = pAll.size() != pKd.size() ? (long)std::max(pAll.size(), pKd.size()) : 0;
                if (!bad) for (size_t q = 0; q < pAll.size(); ++q) if (std::memcmp(&pAll[q], &pKd[q], sizeof(double)) != 0) ++bad;
                both(fmt("[line3d-eval] check: visible term with all samples forced visible vs Line3dTerm (KD): points %zu  bit-different %ld  rmse %s", pAll.size(), bad,
                         std::memcmp(&vAll.d.rmse, &dKd.rmse, sizeof(double)) == 0 ? "identical" : "DIFFERENT"));
                std::ofstream vf(joinPath(runDir, frame6 + "_line3d_eval_visible.csv"), std::ios::binary);
                vf << "layer,curve,k,x_ct,y_ct,z_ct,visible\n";
                for (int l = 0; l < 3; ++l) { if (!l3dTerm->layerPresent(l)) continue; size_t o = 0; const auto& cs = l3dTerm->curves(l);
                    for (size_t ci = 0; ci < cs.size(); ++ci) for (size_t kk = 0; kk < cs[ci].size(); ++kk, ++o)
                        vf << fmt("%d,%zu,%zu,%.5f,%.5f,%.5f,%d\n", l, ci, kk, cs[ci][kk][0], cs[ci][kk][1], cs[ci][kk][2], o < visE[(size_t)l].size() ? (int)visE[(size_t)l][o] : -1); }
                if (l3dVis->orderOn()) {
                    std::array<std::vector<double>, 3> hu, mu; l3dVis->orderPairs(Me, hu, mu);
                    std::ofstream of(joinPath(runDir, frame6 + "_line3d_eval_order.csv"), std::ios::binary);
                    of << "layer,hu,hv,mu,mv\n";
                    for (int l = 0; l < 3; ++l) for (size_t q = 0; q + 1 < hu[(size_t)l].size(); q += 2)
                        of << fmt("%d,%.3f,%.3f,%.3f,%.3f\n", l, hu[(size_t)l][q], hu[(size_t)l][q + 1], mu[(size_t)l][q], mu[(size_t)l][q + 1]);
                }
            }
            std::ofstream cf(joinPath(runDir, frame6 + "_line3d_eval_targets.csv"), std::ios::binary);
            cf << "layer,cloud_idx,px,py,x_a0,y_a0,z_a0\n";
            for (int l = 0; l < 3; ++l) for (int ci : l3dB.idx[(size_t)l]) {
                const int pp = cloudPix[(size_t)ci];
                cf << fmt("%d,%d,%d,%d,%.6f,%.6f,%.6f\n", l, ci, pp % fi.W, pp / fi.W, P.cloudXyz[(size_t)ci * 3], P.cloudXyz[(size_t)ci * 3 + 1], P.cloudXyz[(size_t)ci * 3 + 2]);
            }
            L.add(fmt("[run3] --line3d-eval: evaluation only, done (%.1f s)", secs()));
            return 0;
        }
    }
    if (s2 && !line3d) {
        rimO.enabled = true; rimO.combine = A.combine == "b" ? RIMC_ALT : RIMC_SUM; rimO.rMm = A.rimR; rimO.merge = A.rimMerge;
        rimO.useR = A.rimLayers.find('R') != std::string::npos; rimO.useL = A.rimLayers.find('L') != std::string::npos; rimO.useF = A.rimLayers.find('F') != std::string::npos;
        rimO.kernel = rimKernelCli3().kernel; rimO.gmSFullPx = rimKernelCli3().sFullPx;
        BandsResult bands; const std::string bandsJson = absPath(A.r4Lines);
        if (!loadBands3(bandsJson, pt + "/" + frame6, bands, &e)) return fail("rgb_lines: " + e);
        rimTerm = buildRimTerm3(model, l3, bands, fi.K, fi.W, fi.H, rimO, &e);
        if (!rimTerm) return fail(e);
        rimNote = rimTermText3(*rimTerm, rimO);
        L.add("[run3] S2 " + rimNote + "  bands=" + bandsJson);
        RimOverlay3 ov; rimOverlayAt3(*rimTerm, P.pose0, 0, ov); rimDInit = ov.D;
        const std::string png = joinPath(runDir, frame6 + "_rim_s000.png");
        if (writeRimOverlayPng3(png, fi.rgb, fi.W, fi.H, ov, fmt("%s f%d S2%s r=%g init D_rim=%.3f", pt.c_str(), A.frame, A.combine.c_str(), A.rimR, ov.D))) rimPngs.push_back(png);
        L.add(fmt("[run3] S2 initial pose D_line = %.4f px (layers %s: RIM right d %.3f line %ld px / RIM left d %.3f line %ld px / falciform d %.3f line %ld px)", ov.D, rimO.layersTag().c_str(), ov.d[0], ov.linePx[0], ov.d[1], ov.linePx[1], ov.d[2], ov.linePx[2]));
    }

    cmdr::mm::Settings S = eb::mmSettingsFromStage2(*ses);
    S.cmaSeedOffset = A.cmaSeedOffset;
    S.trialSeed = (uint32_t)A.seed; S.fullRmseThreads = A.threads; S.optimiseScale = A.optimiseScale; S.verbose = A.verbose;
    S.sigmaTotalLo = A.scaleRangeLo; S.sigmaTotalHi = A.scaleRangeHi;
    S.scalePriorKappaMm = A.scalePriorKappa;
    if (A.scalePriorKappa > 0) L.add(fmt("[run3] 7 mm engine: --scale-prior %.4f mm (pen = kappa (ln sigma_total / ln 1.1)^2, sigma_total = a0 / a)", (double)A.scalePriorKappa));
    if (A.scaleRangeHi > 0) L.add(fmt("[run3] 7 mm engine: --scale-range %.4f %.4f (candidates with sigma_total outside are not chosen)", (double)A.scaleRangeLo, (double)A.scaleRangeHi));
    CandResult cand;
    const std::string gt = ((A.r4NoTre || r4NoEval) ? std::string() : joinPath(joinPath(absPath(A.r4EvalDir), "gt_profiles"), pt + "_" + frame6 + "_gt_profile_cam.txt"));
    if (gt.empty()) L.add(r4NoEval ? "[run3] TRE not computed (no --eval-dir): no GT profile, no tumour" : "[run3] TRE off (--no-tre): the GT profile is not read");
    else if (loadGtProfile(gt, cand.gtPts, &e)) cand.gtPath = gt; else L.add("[run3] GT profile missing (app TRE skipped): " + e);
    if (extInit) L.add(fmt("[run3] 7 mm engine: %d sessions, seed %d, threads %d, %s, init = --init-poses (%s, a0=%.6f)", A.sessions, A.seed, A.threads, A.optimiseScale ? "7 DoF" : "6 DoF", extSrc.c_str(), a0));
    else L.add(fmt("[run3] 7 mm engine: %d sessions, seed %d, threads %d, %s, init = AAA preset %d (prealign s=%.8f, a0=%.6f)", A.sessions, A.seed, A.threads, A.optimiseScale ? "7 DoF" : "6 DoF", preset, ir.prealignS, a0));
    MmResult3 r; r.r6A0Frame = r6A0Frame_; r.r6AGroup = r6AGroup_; r.r6K = r6K_;
    r.initMode = extInit ? S3I_CAND : S3I_PRESET; r.presetUsed = extInit ? -1 : lr.initRotPreset; r.a0 = a0; r.a0Diag = cloudScaleDiag3(model, PointCloud());
    r.nCloud = nCloud; r.nModel = nV; r.nCloudLabeled = (int)nCloudLabeled; r.poseInit = poseInit; r.initSeconds = initSec; r.compatDesc = compatDesc;
    for (int c = 0; c < 256; ++c) { r.cloudLabelHist[c] = cloudHist[c]; r.modelLabelHist[c] = modelHist[c]; }
    r.initNote = fmt("AAA preset (orient=%d, prealign s=%.8f, a0=%.6f, t_pos=(%.5f, %.5f, %.5f), source=%s)", lr.initRotPreset, ir.prealignS, a0, ir.initTPosM[0], ir.initTPosM[1], ir.initTPosM[2], lr.usedArchivedObj ? "archived obj" : "regenerated obj");
    if (extInit) r.initNote = fmt("--init-poses %s frames[%s][0] (source: %s; a0 = %.6f from %ld z-buffer samples; session a0 %.6f)", A.initPoses.c_str(), frame6.c_str(), extSrc.c_str(), a0, extA0Samples, a0Session);
    eb::MmRefineResult R; std::atomic<bool> cancel{false};
    const auto tEng = std::chrono::steady_clock::now();
    auto onLine = [&](const cmdr::mm::SessionLine& Ln) {
        MmTraj3 t; t.session = Ln.session; t.rmseBeforeMm = Ln.rmseBeforeMm; t.rmseAfterMm = Ln.rmseAfterMm; t.rmseBefore = Ln.rmseBefore; t.rmseAfter = Ln.rmseAfter;
        t.bestRun = Ln.bestRun; t.totalGens = Ln.totalGens; t.improved = Ln.improved; t.accepted = Ln.accepted; t.srcVox = Ln.srcVoxels; t.tgtVox = Ln.tgtVoxels; t.seconds = Ln.seconds;
        t.eAccBefore = Ln.eAccBefore; t.eAccAfter = Ln.eAccAfter; t.eAccState = Ln.eAccState; t.eAccN = Ln.eAccN; t.sigmaKept = Ln.sigmaKept;
        r.traj.push_back(t);
        L.add("[run3]   " + mmTrajText3(t));
    };
    std::vector<cmdr::mm::ExtraLine> xtraj;
    std::vector<std::array<double, 4>> l3dPerSession;

    struct L3Snap { int session; cmdr::mm::Pose pose; double rmseCloud; bool accepted; cmdr::line3d::Line3dDetail d; cmdr::sil3d::Sil3dDetail sd; std::vector<double> segs; cmdr::line3d::Line3dVisDetail vd; std::array<std::vector<uint8_t>, 3> vis; };
    std::vector<std::array<double, 3>> silPerSession;
    std::vector<L3Snap> l3dSnaps;
    std::vector<cmdr::line3d::Line3dVisDetail> l3dVisPerSession;

    const bool l3dSnapAll = [] { const char* e = std::getenv("CMDR_SNAP_ALL"); return e && std::strcmp(e, "1") == 0; }();
    auto l3dSnapWanted = [&](int s) { return l3dSnapAll || s == 1 || s == 2 || s == 3 || s == 5 || s == 10 || s == 20 || s == 50 || s == 100 || s == A.sessions; };
    bool searchStopped = false;
    auto searchHook = [&](const cmdr::mm::SessionLine& Ln, const cmdr::mm::Pose* Pq, double lineRmse, const cmdr::mm::ExtraLine* X) {
        if (!A.searchLog.empty()) { const Pose Pr = Pq ? poseFromMmMat(Pq->rigid) : Pose(); writeSearchSnap(A.searchLog, Ln.session, "search", &Ln, Pq ? &Pr : nullptr, Pq ? Pq->a : std::nan(""), Pq ? Pq->sigmaTotal : std::nan(""), lineRmse, a0, X); }
        if (!A.searchGate.empty() && Ln.session < A.sessions && !waitSearchGate(A.searchGate, Ln.session + 1)) { searchStopped = true; cancel = true; }
    };
    auto onLineS1 = [&](const cmdr::mm::SessionLine& Ln) { onLine(Ln); searchHook(Ln, nullptr, std::nan(""), nullptr); };
    if (!A.searchLog.empty()) writeSearchSnap(A.searchLog, 0, "initial", nullptr, &poseInit, a0, 1.0, std::nan(""), a0);
    if (!A.searchGate.empty() && !waitSearchGate(A.searchGate, 1)) return fail("stopped by the window before search 1");
    const bool ok = !s2 ? eb::runMmRefine(P, S, A.sessions, onLineS1, &cancel, R, stlPath, &tumorFaces, lr.originalLiverDiagMm)
                  : line3d ? runMmRefineHook3(P, S, A.sessions, (A.line3dMute && silTerm) ? std::shared_ptr<const cmdr::mm::ExtraTerm>(silTerm) : l3dVis ? std::shared_ptr<const cmdr::mm::ExtraTerm>(l3dVis) : std::shared_ptr<const cmdr::mm::ExtraTerm>(l3dTerm), hookCombine3(l3dCombine),     [&](const cmdr::mm::SessionLine& Ln, const cmdr::mm::ExtraLine& X, const cmdr::mm::Pose& Pq) {
        onLine(Ln);
        RimTraj3 rt = rimTrajFrom3(X); rt.session = Ln.session; rimTraj.push_back(rt);
        L.add("[run3]   line3D " + line3dTrajText3(rt));
        cmdr::line3d::Line3dDetail d; cmdr::line3d::Line3dVisDetail vd; std::array<std::vector<uint8_t>, 3> vis;
        if (l3dVis) { l3dVis->evalDetail(Pq.similarity, vd, nullptr, l3dSnapWanted(Ln.session) ? &vis : nullptr); d = vd.d; } else l3dTerm->evalDetail(Pq.similarity, d);
        l3dPerSession.push_back({d.rmse, d.rmseLayer[0], d.rmseLayer[1], d.rmseLayer[2]});
        if (l3dSnapWanted(Ln.session)) { l3dSnaps.push_back({Ln.session, Pq, Ln.rmseAfterMm, Ln.accepted, d}); if (l3dVis) { l3dSnaps.back().vd = vd; l3dSnaps.back().vis = std::move(vis); } }
        if (l3dVis) l3dVisPerSession.push_back(vd);
        L.add(fmt("[run3]   line3D after run %d: ", Ln.session) + line3dDetailText3(Ln.rmseAfterMm, d, *l3dTerm, rimO.merge));
        if (l3dVis) L.add(fmt("[run3]   line3D after run %d ", Ln.session) + visText(vd));
        if (silTerm) {
            cmdr::sil3d::Sil3dDetail sd; std::vector<double> sg;
            silTerm->evalDetail(Pq.similarity, sd, nullptr, l3dSnapWanted(Ln.session) ? &sg : nullptr);
            silPerSession.push_back({sd.rmse, (double)sd.n, (double)sd.segs});
            if (l3dSnapWanted(Ln.session) && !l3dSnaps.empty()) { l3dSnaps.back().sd = sd; l3dSnaps.back().segs = std::move(sg); }
            L.add(fmt("[run3]   sil3D after run %d: RMSE_sil3D %.4f mm (n %ld, mean %.3f, max %.2f, contour segments %d)  RMSE_line3D %.4f  RMSE_cloud %.4f  E = %.4f mm  (D = line3D + sil3D = %.4f, ExtraLine dAfter %.4f)",
                      Ln.session, sd.rmse, sd.n, sd.mean, sd.max, sd.segs, d.rmse, Ln.rmseAfterMm, Ln.rmseAfterMm + d.rmse + sd.rmse, d.rmse + sd.rmse, X.dAfter));
        }
        searchHook(Ln, &Pq, d.rmse, &X);
    }, &cancel, R, xtraj, stlPath, &tumorFaces, lr.originalLiverDiagMm, A.line3dMute ? std::shared_ptr<cmdr::sil3d::Sil3dTerm>() : silTerm)
                        : runMmRefineRim3(P, S, A.sessions, rimTerm, rimO.combine, [&](const cmdr::mm::SessionLine& Ln, const cmdr::mm::ExtraLine& X, const cmdr::mm::Pose& Pq) {
        onLine(Ln);
        RimTraj3 rt = rimTrajFrom3(X); rt.session = Ln.session; rimTraj.push_back(rt);
        L.add("[run3]   RIM " + rimTrajText3(rt));
        if (Ln.session == 1 || Ln.session == 10 || Ln.session == 50 || Ln.session == 100 || Ln.session == A.sessions) {
            RimOverlay3 ov; rimOverlayAt3(*rimTerm, Pq.similarity, Ln.session, ov);
            const std::string png = joinPath(runDir, fmt("%s_rim_s%03d.png", frame6.c_str(), Ln.session));
            if (writeRimOverlayPng3(png, fi.rgb, fi.W, fi.H, ov, fmt("%s f%d S2%s r=%g session %d D_rim=%.3f RMSE=%.4f mm", pt.c_str(), A.frame, A.combine.c_str(), A.rimR, Ln.session, ov.D, Ln.rmseAfterMm))) rimPngs.push_back(png);
        }
        searchHook(Ln, &Pq, X.dAfter, &X);
    }, &cancel, R, xtraj, stlPath, &tumorFaces, lr.originalLiverDiagMm);
    r.engineSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - tEng).count();
    ses.reset();
    {
        for (const char* n : {"pc_metric_pinhole_masked.obj", "pc_metric_pinhole_masked.mtl"}) { const std::string f = joinPath(workDir, n); if (fileExists(f)) std::remove(f.c_str()); }
    }
    if (searchStopped) return fail("stopped by the window after search " + std::to_string(r.traj.size()));
    if (!ok) return fail("runMmRefine: " + (R.err.empty() ? std::string("failed") : R.err));
    if (R.stlPath.empty() && !r4NoEval) return fail("tumour STL not written: " + R.err);
    r.stlPath = R.stlPath; r.stlScale = R.stlScale; r.sceneDiagMm = R.sceneDiagMm;
    r.sigmaTotal = R.pose.sigmaTotal; r.aFinal = R.pose.a;
    r.poseFinal = poseFromMmMat(R.pose.rigid); r.poseFinalSim = poseFromMmMat(R.pose.similarity);
    for (auto& t : r.traj) if (t.improved && t.accepted) ++r.improvedSessions;
    {
        double zmin6 = std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < model.liver.nV(); ++i) { double q[3]; transformPoint(r.poseFinal, &model.liver.Vd[i * 3], q); zmin6 = std::min(zmin6, q[2]); }
        r.r6ZminFinalMm = zmin6; r.r6FailZ5 = !(zmin6 >= 5.0);
        const double eL6 = r.traj.empty() ? -1.0 : r.traj.back().eAccState;
        L.add(fmt("[run3] final: never accepted %s (improved and accepted sessions %d); E_acc first %.6f -> kept %.6f mm (session system), %.6f mm (CT, / sigma %.6f); nearest liver vertex z %.3f mm%s",
                  r.improvedSessions == 0 ? "YES" : "no", r.improvedSessions, r.traj.empty() ? -1.0 : r.traj.front().eAccBefore, eL6, eL6 / r.sigmaTotal, r.sigmaTotal, zmin6, r.r6FailZ5 ? "  FAILURE (z < 5 mm)" : ""));
    }
    if (!r.traj.empty()) { r.rmseFirstBeforeMm = r.traj.front().rmseBeforeMm; r.rmseLastAfterMm = r.traj.back().rmseAfterMm; }
    if (!cand.gtPts.empty()) { r.treBefore = treAtPose(model, r.poseInit, cand.gtPts); r.treAfter = treAtPose(model, r.poseFinal, cand.gtPts); }
    r.seconds = secs(); r.ok = true;
    if (!writeMmTrajectoryCsv3(csvPath, r, &e)) L.add("[run3] traj csv not written: " + e); else r.csvPath = csvPath;
    const double total = secs();
    L.add(fmt("[run3] done: a0 %.4f -> a %.4f (sigma %.6f)  RMSE %.4f -> %.4f mm (improved %d / %zu)  TRE %s  init %.1f s engine %.1f s total %.1f s  stl=%s (scale %.6f)",
              r.a0, r.aFinal, r.sigmaTotal, r.rmseFirstBeforeMm, r.rmseLastAfterMm, r.improvedSessions, r.traj.size(), (r4NoEval ? std::string("not computed (no --eval-dir)") : fmt("%.4f -> %.4f", r.treBefore, r.treAfter)).c_str(), r.initSeconds, r.engineSeconds, total, r.stlPath.c_str(), r.stlScale));

    std::ofstream j(jsonPath, std::ios::binary);
    if (!j) return fail("cannot write " + jsonPath);
    const std::string src = fmt("stage3_%s_s%d_preset", armDir.c_str(), A.seed);
    auto hist8 = [](const std::array<int, eb::kClasses>& h, int unl) { std::string s = "{"; for (int c = 0; c < eb::kClasses; ++c) s += fmt("%s\"%d\": %d", c ? ", " : "", c, h[(size_t)c]); return s + fmt(", \"255\": %d}", unl); };
    j << "{\n";
    j << "  \"format\": \"stage3-run3\", \"version\": 2,\n";
    j << fmt("  \"arm\": \"%s\", \"arm_dir\": \"%s\", \"seed\": %d, \"patient\": \"%s\", \"frame\": \"%s\", \"frame_idx\": %d, \"stem\": \"%s\",\n", A.arm.c_str(), armDir.c_str(), A.seed, pt.c_str(), frame6.c_str(), A.frame, stem.c_str());
    j << fmt("  \"sessions\": %d, \"sessions_done\": %zu, \"threads\": %d, \"optimise_scale\": %s, \"cancelled\": false,\n", A.sessions, r.traj.size(), A.threads, A.optimiseScale ? "true" : "false");
    j << "  \"pose_convention\": \"p_cam = R p_model + t, OpenCV camera mm (x right, y down, z forward), p_model = liver.obj / tumor.obj CT mm; rigid = mm::Pose.rigid (R, t/sigma_total, cloud at a = a0/sigma_total); similarity = mm::Pose.similarity (sR includes sigma_total, cloud at a0)\",\n";
    j << fmt("  \"init\": {\"mode\": \"%s\", \"preset\": %d, \"cand_idx\": -1, \"note\": \"%s\", \"a0\": %s, \"a0_diag\": null, \"a0_samples\": %ld, \"prealign_s\": %s, \"src_diag_mm\": %s, \"tgt_diag_m\": %s, \"pose\": {\"R\": %s, \"t\": %s}},\n",
             extInit ? "poses" : "preset", r.presetUsed, jsonEsc(r.initNote).c_str(), jnum(r.a0).c_str(), extA0Samples, jnum(ir.prealignS).c_str(), jnum(ir.srcDiagMm).c_str(), jnum(ir.tgtDiagM).c_str(), jmat3(r.poseInit.R).c_str(), jvec3(r.poseInit.t).c_str());
    j << fmt("  \"scale\": {\"a0\": %s, \"a_final\": %s, \"sigma_total\": %s, \"scene_diag_mm\": %s},\n", jnum(r.a0).c_str(), jnum(r.aFinal).c_str(), jnum(r.sigmaTotal).c_str(), jnum(r.sceneDiagMm).c_str());
    j << fmt("  \"final\": {\"rigid\": {\"R\": %s, \"t\": %s}, \"similarity\": {\"sR\": %s, \"t\": %s, \"sigma_total\": %s}},\n",
             jmat3(r.poseFinal.R).c_str(), jvec3(r.poseFinal.t).c_str(), jmat3(r.poseFinalSim.R).c_str(), jvec3(r.poseFinalSim.t).c_str(), jnum(r.sigmaTotal).c_str());
    j << fmt("  \"cand_v1\": {\"format\": \"classmatch-candidates\", \"version\": 1, \"patient\": \"%s\", \"frames\": {\"%s\": [{\"R\": %s, \"t\": %s, \"source\": \"%s\", \"conf\": 1.0, \"view\": 0, \"inp\": 0, \"tre\": %s}]}},\n",
             pt.c_str(), frame6.c_str(), jmat3(r.poseFinal.R).c_str(), jvec3(r.poseFinal.t).c_str(), src.c_str(), (r4NoEval ? std::string("null") : jnum(r.treAfter)).c_str());
    {
        const double eF6 = r.traj.empty() ? -1.0 : r.traj.front().eAccBefore, eL6 = r.traj.empty() ? -1.0 : r.traj.back().eAccState;
        const long eN6 = r.traj.empty() ? -1L : r.traj.front().eAccN;
        j << fmt("  \"result\": {\"never_accepted\": %s, \"e_acc_mm\": {\"first_before\": %s, \"last_kept\": %s, \"n\": %ld}, \"e_acc_ct_mm_last\": %s, \"rmse_full_ct_mm_last\": %s, \"sigma_total\": %s, \"a0_frame\": %s, \"a_group\": %s, \"k\": %s, \"min_vertex_z_mm\": %s, \"fail_z_below_5mm\": %s, \"cma_seed_offset\": %u, \"view_mask\": \"%s\"},\n",
                 r.improvedSessions == 0 ? "true" : "false", jnum(eF6).c_str(), jnum(eL6).c_str(), eN6, jnum(eL6 / r.sigmaTotal).c_str(), jnum(r.rmseLastAfterMm / r.sigmaTotal).c_str(), jnum(r.sigmaTotal).c_str(),
                 jnum(r.r6A0Frame).c_str(), jnum(r.r6AGroup).c_str(), jnum(r.r6K).c_str(), jnum(r.r6ZminFinalMm).c_str(), r.r6FailZ5 ? "true" : "false", A.cmaSeedOffset, jsonEsc(A.viewMask).c_str());
    }
    j << fmt("  \"rmse_mm\": {\"first_before\": %s, \"last_after\": %s, \"improved_sessions\": %d},\n", jnum(r.rmseFirstBeforeMm).c_str(), jnum(r.rmseLastAfterMm).c_str(), r.improvedSessions);
    if (r4NoEval) j << "  \"tre_app\": \"not computed (no --eval-dir)\",\n"; else
    j << fmt("  \"tre_app\": {\"before\": %s, \"after\": %s, \"gt_points\": %zu, \"gt_path\": \"%s\", \"method\": \"stage1 treFrame (tumor.obj at pose, ICP 10, GT profile cam mm)\"},\n",
             jnum(r.treBefore).c_str(), jnum(r.treAfter).c_str(), cand.gtPts.size() / 3, jsonEsc(cand.gtPath).c_str());
    j << fmt("  \"timings_s\": {\"depth\": %.3f, \"init\": %.3f, \"engine\": %.3f, \"refine_total\": %.3f, \"total\": %.3f},\n", depthSec, r.initSeconds, r.engineSeconds, r.initSeconds + r.engineSeconds, total);
    j << fmt("  \"depth\": {\"path\": \"%s\", \"from_cache\": %s, \"dmin_m\": %s, \"dmax_m\": %s},\n", jsonEsc(depthPath).c_str(), dm.fromCache ? "true" : "false", jnum(dm.dmin).c_str(), jnum(dm.dmax).c_str());
    if (r4) j << fmt("  \"r4_inputs\": {\"dataset\": \"%s\", \"lines\": \"%s\", \"depth_dir\": \"%s\", \"eval_dir\": \"%s\", \"zones\": \"%s\", \"mask\": \"%s\", \"model_dir\": \"%s\", \"init_poses\": \"%s\", \"tumor\": \"%s\", \"gt_profile\": \"%s\", \"no_tre\": %s, \"instrument\": \"none\"},\n",
                     jsonEsc(datasetRoot).c_str(), jsonEsc(absPath(A.r4Lines)).c_str(), jsonEsc(absPath(A.r4DepthDir)).c_str(), jsonEsc(absPath(A.r4EvalDir)).c_str(), jsonEsc(joinPath(frameDir, "label_gt.png")).c_str(),
                     jsonEsc(joinPath(frameDir, "mask.png")).c_str(), jsonEsc(modelDir).c_str(), jsonEsc(A.initPoses).c_str(), jsonEsc(tumorEval).c_str(), jsonEsc(gt).c_str(), A.r4NoTre ? "true" : "false");
    j << fmt("  \"session\": {\"source\": \"%s\", \"obj\": \"%s\", \"obj_verts\": %d, \"obj_faces\": %d, \"mask_fg\": %ld, \"label_png\": \"%s\", \"label_px\": %s, \"cleanup_verts\": %d, \"cleanup_tris\": %d, \"boundary_px\": %d, \"kept\": %d, \"z_filtered\": %d, \"out_of_frame\": %d, \"out_of_mask\": %d, \"cloud_hist8\": %s, \"scene_diag_m\": %s, \"prealign_s\": %s, \"orig_liver_diag_mm\": %s, \"preset\": %d},\n",
             A.source.c_str(), lr.usedArchivedObj ? "archived" : "regenerated", lr.objVerts, lr.objFaces, lr.maskForeground, jsonEsc(in.labelPng).c_str(), hist8(lr.labelPx, lr.labelUnlabeled).c_str(),
             tr.cleanupVertsAfter, tr.cleanupTrisAfter, tr.boundaryPixels, tr.kept, tr.zFiltered, tr.outOfFrame, tr.outOfMask, hist8(tr.cloudHist, tr.cloudUnlabeled).c_str(), jnum(tr.sceneDiagM).c_str(), jnum(ir.prealignS).c_str(), jnum(lr.originalLiverDiagMm).c_str(), lr.initRotPreset);
    j << fmt("  \"labels\": {\"label_2d_path\": \"%s\", \"label_2d_note\": \"%s\", \"label_2d_raw_hist\": %s, \"label_2d_hist\": %s, \"coerced_ge8\": %ld, \"coerced_rim67\": %ld, \"coerced_mask_out\": %ld, \"in_mask_unlabeled\": %ld,\n",
             jsonEsc(labelSrc).c_str(), jsonEsc(labelNote).c_str(), jhist(labRawHist).c_str(), jhist(labHist).c_str(), coercedGe8, coercedRim, coercedMaskOut, inMaskUnlabeled);
    j << fmt("             \"reproject\": {\"convention\": \"%s\", \"max_dev_px\": %s, \"out_of_image\": %ld, \"bad_z\": %ld, \"mismatch_vs_session\": %s},\n",
             rs.centre ? "pixel-centre" : "pixel-corner", jnum(rs.maxDevPx).c_str(), rs.outOfImage, rs.badZ, s1 ? "null" : std::to_string(reprojMismatch).c_str());
    j << fmt("             \"label_3d_note\": \"%s\", \"rim_separate\": false,\n", jsonEsc(mlabNote).c_str());
    j << fmt("             \"cloud_n\": %zu, \"cloud_labeled\": %ld, \"cloud_hist\": %s, \"model_n\": %zu, \"model_hist\": %s, \"compat\": \"%s\"},\n",
             nCloud, nCloudLabeled, jhist(cloudHist).c_str(), nV, jhist(modelHist).c_str(), jsonEsc(compatDesc).c_str());
    j << fmt("  \"stl\": {\"path\": \"%s\", \"scale\": %s, \"convention\": \"AAA section 7: binary STL of tumor.obj faces, vertex = SCALE*(-x,y,-z) of the engine frame = SCALE*(x_cv,-y_cv,-z_cv); SCALE = original liver diag (CT mm) / aabb diag (model at final pose)\"},\n",
             jsonEsc(r.stlPath).c_str(), jnum(r.stlScale).c_str());
    j << fmt("  \"traj_csv\": \"%s\", \"log\": \"%s\",\n", jsonEsc(csvPath).c_str(), jsonEsc(logPath).c_str());
    if (s2 && line3d) {
        long ev = 0; double evs = 0; for (auto& t : rimTraj) { ev += t.evals; evs += t.evalSeconds; }
        cmdr::line3d::Line3dDetail dF; cmdr::line3d::Line3dVisDetail vF; l3dEvalD(R.pose.similarity, dF, &vF);
        int nAcc = 0; for (auto& t : rimTraj) if (t.accepted) ++nAcc;
        const char* cn = l3dCombine == RIMC_ALT ? "b" : (l3dCombine == RIMC_SUM ? "a" : "sum3d");
        j << fmt("  \"line3d\": {\"line_mode\": \"3d\", \"combine\": \"%s\", \"merge\": %s, \"layers\": \"%s\", \"layers_present\": %d, \"max_seg_mm\": %s, \"dilate_px\": 1, \"note\": \"%s\",\n",
                 cn, A.rimMerge ? "true" : "false", rimO.layersTag().c_str(), l3dTerm->nLayersPresent(), jnum(l3dTerm->maxSegMm()).c_str(), jsonEsc(rimNote).c_str());
        j << fmt("    \"targets\": [%ld, %ld, %ld], \"line_px\": [%ld, %ld, %ld], \"source_vertices\": [%d, %d, %d], \"source_length_mm\": [%s, %s, %s], \"cloud_outside\": %ld,\n",
                 l3dTerm->targetCount(0), l3dTerm->targetCount(1), l3dTerm->targetCount(2), l3dB.maskPx[0], l3dB.maskPx[1], l3dB.maskPx[2], l3dTerm->sourceVertices(0), l3dTerm->sourceVertices(1), l3dTerm->sourceVertices(2),
                 jnum(l3dTerm->sourceLengthMm(0)).c_str(), jnum(l3dTerm->sourceLengthMm(1)).c_str(), jnum(l3dTerm->sourceLengthMm(2)).c_str(), l3dB.cloudOutside);
        j << fmt("    \"rmse_line3d_init\": %s, \"rmse_line3d_final\": %s, \"rmse_layer_init\": [%s, %s, %s], \"rmse_layer_final\": [%s, %s, %s], \"accepted_sessions\": %d,\n",
                 jnum(l3dInit.rmse).c_str(), jnum(dF.rmse).c_str(), jnum(l3dInit.rmseLayer[0]).c_str(), jnum(l3dInit.rmseLayer[1]).c_str(), jnum(l3dInit.rmseLayer[2]).c_str(),
                 jnum(dF.rmseLayer[0]).c_str(), jnum(dF.rmseLayer[1]).c_str(), jnum(dF.rmseLayer[2]).c_str(), nAcc);
        j << fmt("    \"evals\": %ld, \"eval_seconds\": %s, \"ms_per_eval\": %s, \"engine_seconds\": %s,\n", ev, jnum(evs).c_str(), jnum(ev ? 1e3 * evs / ev : 0.0).c_str(), jnum(r.engineSeconds).c_str());
        j << "    \"trajectory\": [\n";
        for (size_t i = 0; i < rimTraj.size(); ++i) {
            const RimTraj3& t = rimTraj[i];
            const std::array<double, 4> ps = i < l3dPerSession.size() ? l3dPerSession[i] : std::array<double, 4>{-1, -1, -1, -1};
            std::string sx;
            if (silTerm) sx = fmt(" \"D_line3d_only_after_mm\": %s, \"D_sil3d_after_mm\": %s,", jnum(ps[0]).c_str(), jnum(i < silPerSession.size() ? silPerSession[i][0] : -1.0).c_str());
            j << fmt("      {\"session\": %d, \"kind\": \"%s\", \"rmse_cloud0_mm\": %s, \"rmse_cloud_after_mm\": %s, \"rmse_line3d0_mm\": %s, \"rmse_line3d_after_mm\": %s, \"rmse_layer_after_mm\": [%s, %s, %s],%s \"E_before\": %s, \"E_after\": %s, \"best_run_rmse_mm\": %s, \"best_run_D\": %s, \"improved\": %s, \"accepted\": %s, \"evals\": %ld, \"ms_per_eval\": %s}%s\n",
                     t.session, t.kind == 0 ? "cloud" : (t.kind == 1 ? "sum" : (t.kind == 3 ? "sum3d" : "line")), jnum(t.rmse0Mm).c_str(), jnum(t.rmseAfterMm).c_str(), jnum(t.d0).c_str(), jnum(t.dAfter).c_str(),
                     jnum(ps[1]).c_str(), jnum(ps[2]).c_str(), jnum(ps[3]).c_str(), sx.c_str(), jnum(t.eBefore).c_str(), jnum(t.eAfter).c_str(), jnum(t.bestRunRmseMm).c_str(), jnum(t.bestRunD).c_str(),
                     t.improved ? "true" : "false", t.accepted ? "true" : "false", t.evals, jnum(t.evals ? 1e3 * t.evalSeconds / t.evals : 0.0).c_str(), i + 1 < rimTraj.size() ? "," : "");
        }
        j << "    ]";
        if (l3dVis) {
            auto arr3d = [&](const std::array<double, 3>& v) { return fmt("[%s, %s, %s]", jnum(v[0]).c_str(), jnum(v[1]).c_str(), jnum(v[2]).c_str()); };
            auto arr3l = [&](const std::array<long, 3>& v) { return fmt("[%ld, %ld, %ld]", v[0], v[1], v[2]); };
            auto arr3b = [&](const std::array<bool, 3>& v) { return fmt("[%s, %s, %s]", v[0] ? "true" : "false", v[1] ? "true" : "false", v[2] ? "true" : "false"); };
            j << ",\n    \"visible\": {\"enabled\": true, \"note\": \"" << jsonEsc(l3dVis->text()) << "\", \"length_unit\": \"CT mm\",\n";
            j << fmt("      \"init\": {\"visible_len_mm\": %s, \"total_len_mm\": %s, \"samples_visible\": %s, \"samples\": %s, \"skipped\": %s},\n", arr3d(l3dVisInit.visLenMm).c_str(), arr3d(l3dVisInit.lenMm).c_str(), arr3l(l3dVisInit.visSamples).c_str(), arr3l(l3dVisInit.samples).c_str(), arr3b(l3dVisInit.skipped).c_str());
            j << fmt("      \"final\": {\"visible_len_mm\": %s, \"total_len_mm\": %s, \"samples_visible\": %s, \"samples\": %s, \"skipped\": %s},\n", arr3d(vF.visLenMm).c_str(), arr3d(vF.lenMm).c_str(), arr3l(vF.visSamples).c_str(), arr3l(vF.samples).c_str(), arr3b(vF.skipped).c_str());
            j << fmt("      \"engine_evals\": %ld, \"engine_eval_seconds\": %s, \"skipped_evals\": [%ld, %ld, %ld], \"all_skipped_evals\": %ld,\n", l3dVis->evalCount(), jnum(l3dVis->evalSeconds()).c_str(),
                     l3dVis->skippedCount(0), l3dVis->skippedCount(1), l3dVis->skippedCount(2), l3dVis->allSkippedCount());
            if (!l3dVis->sentinelOn() || !l3dVis->minCountOn())
                j << fmt("      \"sentinel_on\": %s, \"mincount_on\": %s,\n", l3dVis->sentinelOn() ? "true" : "false", l3dVis->minCountOn() ? "true" : "false");
            j << fmt("      \"sentinel_mm\": %s, \"guard\": {\"ratio\": %s, \"abs\": %ld, \"checks\": %ld, \"rejects\": %ld, \"rejects_layer\": [%ld, %ld, %ld]},\n", jnum(l3dVis->sentinelMm()).c_str(),
                     jnum(cmdr::line3d::kVisGuardRatio).c_str(), cmdr::line3d::kVisGuardAbs, l3dVis->guardChecks(), l3dVis->guardRejects(), l3dVis->guardRejectsLayer(0), l3dVis->guardRejectsLayer(1), l3dVis->guardRejectsLayer(2));
            j << "      \"per_session_visible_len_mm\": [";
            for (size_t i = 0; i < l3dVisPerSession.size(); ++i) j << (i ? ", " : "") << arr3d(l3dVisPerSession[i].visLenMm);
            j << "]";
            if (l3dVis->crossOn()) {
                auto crossJ = [&](const cmdr::line3d::Line3dVisDetail& v) { return fmt("{\"n\": %s, \"k\": %s, \"k_all\": %ld, \"n_all\": %ld, \"penalty_mm\": %s, \"to\": [%s, %s, %s]}", arr3l(v.crossN).c_str(), arr3l(v.crossK).c_str(), v.crossKAll, v.crossNAll, jnum(v.crossPenaltyMm).c_str(), arr3l(v.crossTo[0]).c_str(), arr3l(v.crossTo[1]).c_str(), arr3l(v.crossTo[2]).c_str()); };
                auto b3 = [&](bool (cmdr::line3d::Line3dVisTerm::*f)(int) const) { return fmt("[%s, %s, %s]", ((*l3dVis).*f)(0) ? "true" : "false", ((*l3dVis).*f)(1) ? "true" : "false", ((*l3dVis).*f)(2) ? "true" : "false"); };
                j << fmt(",\n      \"cross\": {\"d_px\": %s, \"w_mm\": %s, \"vis\": %d, \"form\": \"rmse_line3d + w_mm * k_all / n_all\", \"zref_mm\": %s, \"step_px\": %s, \"hand_layers\": %s, \"sample_layers\": %s, \"hand_segments\": [%ld, %ld, %ld], \"hits_total\": %ld,\n",
                         jnum(l3dVis->crossDPx()).c_str(), jnum(l3dVis->crossWMm()).c_str(), l3dVis->crossVisOnly() ? 1 : 0, jnum(l3dVis->crossZRef()).c_str(), jnum(A.line3dOrderStepPx).c_str(),
                         b3(&cmdr::line3d::Line3dVisTerm::crossHandLayer).c_str(), b3(&cmdr::line3d::Line3dVisTerm::crossLayerActive).c_str(), l3dVis->crossSegments(0), l3dVis->crossSegments(1), l3dVis->crossSegments(2), l3dVis->crossHits());
                j << "        \"init\": " << crossJ(l3dVisInit) << ",\n        \"final\": " << crossJ(vF) << ",\n        \"per_session_k\": [";
                for (size_t i = 0; i < l3dVisPerSession.size(); ++i) j << (i ? ", " : "") << arr3l(l3dVisPerSession[i].crossK);
                j << "]}";
            }
            j << "}";
        }
        j << "\n  },\n";
        if (silTerm) {
            cmdr::sil3d::Sil3dDetail sF; silTerm->evalDetail(R.pose.similarity, sF);
            j << fmt("  \"sil3d\": {\"depth\": \"%s\", \"inner_r_px\": %d, \"combine\": \"E = RMSE_cloud + RMSE_line3d + RMSE_sil3d (mm, session frame, no weights); line3d.trajectory rmse_line3d0/after_mm and E_before/E_after use D = line3d + sil3d (split: D_line3d_only_after_mm / D_sil3d_after_mm); evals / eval_seconds / degenerate_evals count engine evaluations only; degenerate pose (det~0 or 0 contour segments) -> RMSE_sil3d = penalty_mm\", \"visibility_test\": %s, \"model\": \"%s\", \"rim_excl_mm_r\": %s, \"rim_excl_mm_l\": %s, \"exclude_back\": %s,\n",
                     A.sil3dDepth.c_str(), silB.innerR, silTerm->outlineMode() ? "true" : "false",
                     (silTerm->outlineMode() ? fmt("outline (visible outer outline: CPU z-buffer + AAA BVH ray cast, %srim_paths R %g mm / L %g mm excluded)", A.sil3dBack ? "back/caudate regions (labels_region 2..5) excluded, " : "", A.sil3dRimR, A.sil3dRimL) : fmt("edges (v1: front/back edges, no visibility, rim_paths R %g mm / L %g mm excluded)", A.sil3dRimR, A.sil3dRimL)).c_str(),
                     jnum(A.sil3dRimR).c_str(), jnum(A.sil3dRimL).c_str(), A.sil3dBack ? "true" : "false");
            j << fmt("    \"penalty_mm\": %s, \"degenerate_evals\": %ld, \"mask_component_areas\": [%s], \"min_component_px\": %ld, \"islands_removed\": %d, \"island_px_removed\": %ld, \"instrument_missing\": %s,\n",
                     jnum(cmdr::sil3d::kDegeneratePenaltyMm).c_str(), silTerm->degenerateCount(), [&] { std::string a; for (size_t k = 0; k < silB.componentAreas.size(); ++k) a += fmt("%s%ld", k ? ", " : "", silB.componentAreas[k]); return a; }().c_str(),
                     kMinComponentPx, silB.islandsRemoved, silB.islandPxRemoved, silB.instMissing ? "true" : "false");
            j << fmt("    \"contour_px\": %ld, \"true_edge_px\": %ld, \"excluded_border_px\": %ld, \"excluded_instrument_px\": %ld, \"excluded_rim_px\": %ld, \"no_depth_px\": %ld, \"points\": %ld, \"mask_components\": %d, \"pixel_check_max_mm\": %s,\n",
                     silB.contourPx, silB.nTrue, silB.nBorder, silB.nInst, silB.nRim, silB.noDepth, silB.nPoints, silB.maskComponents, jnum(silB.pixelCheckMaxMm).c_str());
            j << fmt("    \"edges_manifold\": %d, \"edges_same_orientation\": %d, \"edges_non_manifold\": %d, \"vertices_rim_excluded\": %ld, \"edges_candidate\": %d,\n",
                     silTerm->edgesManifold(), silTerm->edgesSameOrient(), silTerm->edgesNonManifold(), silTerm->verticesExcluded(), silTerm->edgesCandidate());
            j << fmt("    \"rmse_sil3d_init\": %s, \"rmse_sil3d_final\": %s, \"segments_init\": %d, \"segments_final\": %d, \"evals\": %ld, \"eval_seconds\": %s, \"ms_per_eval\": %s,\n",
                     jnum(silInit.rmse).c_str(), jnum(sF.rmse).c_str(), silInit.segs, sF.segs, silTerm->evalCount(), jnum(silTerm->evalSeconds()).c_str(), jnum(silTerm->evalCount() ? 1e3 * silTerm->evalSeconds() / silTerm->evalCount() : 0.0).c_str());
            j << "    \"trajectory\": [";
            for (size_t i = 0; i < silPerSession.size(); ++i)
                j << fmt("%s{\"session\": %zu, \"rmse_sil3d_after_mm\": %s, \"rmse_line3d_after_mm\": %s, \"n\": %ld, \"segments\": %d}", i ? ", " : "", i + 1, jnum(silPerSession[i][0]).c_str(),
                         jnum(i < l3dPerSession.size() ? l3dPerSession[i][0] : -1.0).c_str(), (long)silPerSession[i][1], (int)silPerSession[i][2]);
            j << "]\n  },\n";
            L.add(fmt("[run3] S2 sil3D: RMSE_sil3D %.4f -> %.4f mm  evaluations %ld, %.1f s (%.3f ms each, all threads, engine evaluations only)  degenerate (det~0 / no contour segment -> %.0f mm) %ld", silInit.rmse, sF.rmse, silTerm->evalCount(), silTerm->evalSeconds(),
                      silTerm->evalCount() ? 1e3 * silTerm->evalSeconds() / silTerm->evalCount() : 0.0, cmdr::sil3d::kDegeneratePenaltyMm, silTerm->degenerateCount()));
        }
        L.add(fmt("[run3] S2 3D: RMSE_line3D %.4f -> %.4f mm  accepted %d / %zu runs  line term evaluations %ld, %.1f s (%.3f ms each, all threads)", l3dInit.rmse, dF.rmse, nAcc, rimTraj.size(), ev, evs, ev ? 1e3 * evs / ev : 0.0));
        if (gpuGenLog) L.add(fmt("[GPU] generation evaluation: calls %ld, candidates %ld  setup and upload %.2f s  GPU and read back %.2f s  (CMDR_PROF: cloud %.2f pruning %.2f distances %.2f sums %.2f s)", gpuGenLog->calls, gpuGenLog->tasks, gpuGenLog->tPrep, gpuGenLog->tGpu, gpuGenLog->tK[0], gpuGenLog->tK[1], gpuGenLog->tK[2], gpuGenLog->tK[3]));
        if (silGpuLog) {
            const cmdr::sil3d::Sil3dBatchStats& bs = silTerm->batchStats();
            L.add(fmt("[GPU] sil3d: batched evaluations %ld, poses %ld (failed %ld)  setup (contour segments, CPU) %.2f s  GPU (upload, compute, read back) %.2f s  finish (double distances and sums, CPU) %.2f s  "
                      "points undecided on the GPU and searched over all segments on the CPU %ld / %ld (%.4f%%)  candidates per point %.3f  poses computed on the CPU because the facing was uncertain %ld%s",
                      bs.calls, bs.poses, bs.failures, bs.tPrep, bs.tGpu, bs.tFinish, bs.cpuSearched, bs.points, bs.points ? 100.0 * bs.cpuSearched / bs.points : 0.0,
                      (bs.points - bs.cpuSearched) > 0 ? (double)bs.candidates / (double)(bs.points - bs.cpuSearched) : 0.0, bs.unsurePoses,
                      silTerm->hasBackend() ? "" : "  [switched from the GPU back to the CPU during the run]"));
            L.add(fmt("[GPU] sil3d: GPU breakdown upload %.2f s  compute and read back %.2f s (waiting for compute %.2f s)", silGpuLog->tUp, silGpuLog->tGpu, silGpuLog->tCompute));
        }
        if (gpuV3) {
            const cmdr::gpuv3::GpuZbuf& G = *gpuV3->gpu;
            if (silTerm && silTerm->outlineMode()) {
                const auto& s = silTerm->outlineGpuStats();
                L.add(fmt("[GPU] sil3d-outline: batched evaluations %ld, poses %ld (failed %ld)  poses computed on the CPU %ld (GPU result not used in the finish %ld)  ray casts of outline points GPU %ld / CPU %ld  "
                          "time waiting for the GPU (setup, upload, compute, read back; generations shared with the line term counted there) %.2f s  CPU finish %.2f s (sum over poses %.1f s)%s",
                          s.calls, s.poses, s.failures, s.cpuPoses, s.finishFail, s.raysGpu, s.rays, s.tGpu, s.tFinish, s.tPoseCpu, silTerm->hasOutlineGpu() ? "" : "  [switched from the GPU back to the CPU during the run]"));
                if (s.chkPoses) L.add(fmt("[GPU check] sil3d-outline: poses %ld  coverage mismatches %ld / %lld pixels  candidate pixel set mismatches %ld  candidate pixel triangle id mismatches %ld  "
                                          "of %ld outline points: position / triangle / 3D point mismatches %ld / state mismatches %ld  of %ld GPU ray casts different from the CPU %ld  segment mismatches %ld poses  value mismatches %ld poses",
                                          s.chkPoses, s.chkCovBad, s.chkCovPx, s.chkCandBad, s.chkTriBad, s.chkPts, s.chkPtsBad, s.chkStatusBad, s.chkRays, s.chkRayBad, s.chkSegBad, s.chkValBad));
            }
            if (l3dVis) {
                const auto& s = l3dVis->gpuStats();
                L.add(fmt("[GPU] line3d-vis: batched evaluations %ld, poses %ld (failed %ld)  poses computed on the CPU %ld  poses with pixels missing on the GPU (CPU z-buffer) %ld  sample ray casts using the GPU answer %ld  nearest: KD tree of visible vertices %ld / ties with the original search %ld  time waiting for the GPU %.2f s  CPU finish %.2f s (sum over poses %.1f s = projection and z-buffer %.1f + visibility %.1f + nearest %.1f + other)%s",
                          s.calls, s.poses, s.failures, s.cpuPoses, s.zMiss, s.raysGpu, s.nnFast, s.nnTie, s.tGpu, s.tFinish, s.tPoseCpu, l3dVis->phaseSeconds(0), l3dVis->phaseSeconds(1), l3dVis->phaseSeconds(2), l3dVis->hasGpu() ? "" : "  [switched from the GPU back to the CPU during the run]"));
                if (s.chkPoses) L.add(fmt("[GPU check] line3d-vis: poses %ld  sample pixel 1/Z mismatches %ld / %ld  of %ld GPU ray casts different from the CPU %ld  sample visibility mismatches %ld  of %ld nearest points different from the original search %ld  value mismatches %ld poses", s.chkPoses, s.chkZBad, s.chkZ, s.chkRays, s.chkRayBad, s.chkVisBad, s.chkNn, s.chkNnBad, s.chkValBad));
            }
            L.add(fmt("[GPU] sil3d-outline / line3d-vis GPU: calls %ld, poses %ld (shared reuse %ld)  setup (CPU) %.2f s  upload %.2f s  compute %.2f s  read back and sort %.2f s  "
                      "CPU near the near plane %ld poses  CPU for uncertain divisions %ld poses  list overflows %ld  tile list max %ld  queries %lld (candidate pixels %lld)  rays candidates %lld + samples %lld (uncertain %lld)  sorting %.2f s%s",
                      G.calls, G.poses, gpuV3->cacheHits, gpuV3->tPrep, G.tUp, G.tGpu, G.tRead, G.nearPoses, G.unsurePoses, G.overflowCalls, G.maxTileList, G.queries, G.cands, G.raysCand, G.raysLine, G.raysUnsure, G.tSort,
                      G.profile ? fmt("  [CMDR_PROF] projection %.2f  ranges and prefix sums (incl. line sample rays) %.2f  packing %.2f  coverage %.2f  candidates %.2f  frontmost %.2f  candidate rays %.2f s", G.tK[0], G.tK[1], G.tK[2], G.tK[3], G.tK[4], G.tK[5], G.tK[6]).c_str() : ""));
        }
        if (gpuGenLog) L.add(fmt("[GPU] nearest (full RMSE / Phase A,F): candidate tables %ld, %.2f s (mean %.1f points per cell)  queries %ld, %.2f s", gpuGenLog->nnBuilds, gpuGenLog->tNnBuild, gpuGenLog->nnAvgCand, gpuGenLog->nnQueries, gpuGenLog->tNnQuery));
        L.add("[run3] S2 3D final pose: " + line3dDetailText3(r.rmseLastAfterMm, dF, *l3dTerm, rimO.merge));
        if (l3dVis) {
            L.add("[run3] S2 3D final pose " + visText(vF));
            if (l3dVis->crossOn())
                L.add(fmt("[run3] S2 3D layer collisions: d %g px w %g mm vis %d  penalty initial %.4f -> final %.4f mm  collisions initial %ld / %ld -> final %ld / %ld (R %ld->%ld, L %ld->%ld, F %ld->%ld)  total collisions counted in evaluations %ld",
                          l3dVis->crossDPx(), l3dVis->crossWMm(), l3dVis->crossVisOnly() ? 1 : 0, l3dVisInit.crossPenaltyMm, vF.crossPenaltyMm, l3dVisInit.crossKAll, l3dVisInit.crossNAll, vF.crossKAll, vF.crossNAll, l3dVisInit.crossK[0], vF.crossK[0], l3dVisInit.crossK[1], vF.crossK[1], l3dVisInit.crossK[2], vF.crossK[2], l3dVis->crossHits()));
            L.add(fmt("[run3] S2 3D line term on visible parts: engine evaluations %ld, %.1f s (%.3f ms each, all threads)  evaluations with the sentinel (%.3f mm) for no visible part R %ld / L %ld / F %ld  all layers %ld",
                      l3dVis->evalCount(), l3dVis->evalSeconds(), l3dVis->evalCount() ? 1e3 * l3dVis->evalSeconds() / l3dVis->evalCount() : 0.0, l3dVis->sentinelMm(),
                      l3dVis->skippedCount(0), l3dVis->skippedCount(1), l3dVis->skippedCount(2), l3dVis->allSkippedCount()));
            if (!l3dVis->sentinelOn() || !l3dVis->minCountOn())
            L.add(fmt("[run3] S2 3D sentinel %s (--line3d-vis-sentinel %d)  minimum-count guard %s (--line3d-vis-mincount %d)", l3dVis->sentinelOn() ? "ON" : "OFF (layers without visible parts are skipped)", l3dVis->sentinelOn() ? 1 : 0,
                      l3dVis->minCountOn() ? "ON" : "OFF", l3dVis->minCountOn() ? 1 : 0));
            L.add(fmt("[run3] S2 3D minimum-count guard: tests %ld, rejections %ld (layers R %ld / L %ld / F %ld)  n0 of the last run R %ld / L %ld / F %ld",
                      l3dVis->guardChecks(), l3dVis->guardRejects(), l3dVis->guardRejectsLayer(0), l3dVis->guardRejectsLayer(1), l3dVis->guardRejectsLayer(2),
                      l3dVis->guardN0()[0], l3dVis->guardN0()[1], l3dVis->guardN0()[2]));
        }
        {
            const std::string snapPath = joinPath(runDir, frame6 + "_snapshots.json");
            std::ofstream sj(snapPath, std::ios::binary);
            auto m4 = [](const cmdr::mm::Mat4f& M) { std::string s = "["; for (int r = 0; r < 4; ++r) { s += r ? ", [" : "["; for (int c = 0; c < 4; ++c) s += fmt("%s%.9g", c ? ", " : "", (double)M.at(r, c)); s += "]"; } return s + "]"; };
            auto curvesAt = [&](const cmdr::mm::Mat4f& M) {
                std::string s = "[";
                for (int l = 0; l < 3; ++l) {
                    s += l ? ", [" : "[";
                    const auto& cs = l3dTerm->curves(l);
                    for (size_t ci = 0; ci < cs.size(); ++ci) {
                        s += ci ? ", [" : "[";
                        const auto& cv = cs[ci]; bool first = true;
                        for (size_t k = 0; k < cv.size(); ++k) {
                            if (k % 2 && k + 1 != cv.size()) continue;
                            double q[3]; for (int r = 0; r < 3; ++r) q[r] = M.at(r, 0) * cv[k][0] + M.at(r, 1) * cv[k][1] + M.at(r, 2) * cv[k][2] + M.at(r, 3);
                            s += fmt("%s[%.2f, %.2f, %.2f]", first ? "" : ", ", q[0], q[1], q[2]); first = false;
                        }
                        s += "]";
                    }
                    s += "]";
                }
                return s + "]";
            };
            sj << "{\n  \"format\": \"p4e-line3d-snapshots\", \"version\": 1,\n";
            sj << fmt("  \"patient\": \"%s\", \"frame\": \"%s\", \"seed\": %d, \"arm_dir\": \"%s\", \"layers\": \"%s\", \"merge\": %s, \"sessions\": %d,\n", pt.c_str(), frame6.c_str(), A.seed, armDir.c_str(), rimO.layersTag().c_str(), A.rimMerge ? "true" : "false", A.sessions);
            sj << fmt("  \"K\": {\"fx\": %.9g, \"fy\": %.9g, \"cx\": %.9g, \"cy\": %.9g, \"W\": %d, \"H\": %d}, \"a0\": %s,\n", fi.K.fx, fi.K.fy, fi.K.cx, fi.K.cy, fi.W, fi.H, jnum(r.a0).c_str());
            sj << "  \"convention\": \"curves = posed model curves in the session frame (OpenCV camera mm, cloud at a0; similarity applied to labels.json rim_paths R / L / falc_paths, subdivided <= 0.5 mm then every 2nd vertex). Layers [0 RIM_R (merged RIM), 1 RIM_L, 2 FALC]. Project with K (scale-free). similarity = 4x4 row-major CT mm -> session frame; rigid = scale removed (cloud at a = a0/sigma_total), same as run json final.rigid. rmse values in session-frame mm (cloud at a0). targets = [layer, px, py, x, y, z] session frame.\",\n";
            sj << "  \"targets\": [";
            { bool first = true; for (int l = 0; l < 3; ++l) for (int ci : l3dB.idx[(size_t)l]) { const int pp = cloudPix[(size_t)ci];
                sj << fmt("%s[%d, %d, %d, %.2f, %.2f, %.2f]", first ? "" : ", ", l, pp % fi.W, pp / fi.W, P.cloudXyz[(size_t)ci * 3], P.cloudXyz[(size_t)ci * 3 + 1], P.cloudXyz[(size_t)ci * 3 + 2]); first = false; } }
            sj << "],\n";
            if (silTerm) {
                sj << "  \"sil3d_depth\": \"" << A.sil3dDepth << "\", \"sil3d_note\": \"sil3d_points = [px, py, x, y, z] session frame mm (cloud at a0); per snapshot sil3d_segments = posed occluding-contour segments [x0, y0, z0, x1, y1, z1] session frame mm (rim_paths R " << A.sil3dRimR << " mm / L " << A.sil3dRimL << " mm excluded" << (A.sil3dBack ? ", back/caudate regions excluded" : "") << (silTerm->outlineMode() ? ", visible outer outline" : ", no visibility test") << "), all segments\",\n  \"sil3d_points\": [";
                const auto& sp = silTerm->points();
                for (size_t i = 0; i < silB.px.size(); ++i) sj << fmt("%s[%d, %d, %.2f, %.2f, %.2f]", i ? ", " : "", silB.px[i] % fi.W, silB.px[i] / fi.W, sp[i * 3], sp[i * 3 + 1], sp[i * 3 + 2]);
                sj << "],\n";
            }
            sj << "  \"snapshots\": [\n";
            std::vector<L3Snap> all; { cmdr::mm::Pose p0; p0.similarity = P.pose0; p0.rigid = P.pose0; p0.sigmaTotal = 1; p0.a = r.a0; all.push_back({0, p0, r.rmseFirstBeforeMm, true, l3dInit}); }
            if (silTerm) silTerm->evalDetail(P.pose0, all[0].sd, nullptr, &all[0].segs);
            if (l3dVis) l3dVis->evalDetail(P.pose0, all[0].vd, nullptr, &all[0].vis);
            for (auto& s : l3dSnaps) all.push_back(s);
            for (size_t i = 0; i < all.size(); ++i) {
                const L3Snap& s = all[i];
                sj << fmt("    {\"session\": %d, \"accepted\": %s, \"sigma_total\": %s, \"a\": %s, \"rmse_cloud_mm\": %s, \"rmse_line3d_mm\": %s, \"rmse_layer_mm\": [%s, %s, %s], \"n_layer\": [%ld, %ld, %ld],\n",
                          s.session, s.accepted ? "true" : "false", jnum(s.pose.sigmaTotal).c_str(), jnum(s.pose.a).c_str(), jnum(s.rmseCloud).c_str(), jnum(s.d.rmse).c_str(),
                          jnum(s.d.rmseLayer[0]).c_str(), jnum(s.d.rmseLayer[1]).c_str(), jnum(s.d.rmseLayer[2]).c_str(), s.d.nLayer[0], s.d.nLayer[1], s.d.nLayer[2]);
                sj << "     \"similarity\": " << m4(s.pose.similarity) << ", \"rigid\": " << m4(s.pose.rigid) << ",\n";
                sj << "     \"curves\": " << curvesAt(s.pose.similarity);
                if (l3dVis) {
                    std::string v = "[";
                    for (int l = 0; l < 3; ++l) { v += l ? ", [" : "["; const auto& cs = l3dTerm->curves(l); size_t o = 0;
                        for (size_t ci = 0; ci < cs.size(); ++ci) { v += ci ? ", [" : "["; bool first = true;
                            for (size_t kk = 0; kk < cs[ci].size(); ++kk, ++o) { if (kk % 2 && kk + 1 != cs[ci].size()) continue;
                                v += fmt("%s%d", first ? "" : ", ", o < s.vis[(size_t)l].size() ? (int)s.vis[(size_t)l][o] : 0); first = false; }
                            v += "]"; }
                        v += "]"; }
                    sj << ",\n     \"curves_visible\": " << v << "]";
                    sj << fmt(", \"visible_len_mm\": [%.3f, %.3f, %.3f], \"total_len_mm\": [%.3f, %.3f, %.3f], \"skipped\": [%d, %d, %d]", s.vd.visLenMm[0], s.vd.visLenMm[1], s.vd.visLenMm[2],
                              s.vd.lenMm[0], s.vd.lenMm[1], s.vd.lenMm[2], (int)s.vd.skipped[0], (int)s.vd.skipped[1], (int)s.vd.skipped[2]);
                }
                if (silTerm) {
                    sj << fmt(",\n     \"rmse_sil3d_mm\": %s, \"n_sil3d\": %ld, \"sil3d_segments\": [", jnum(s.sd.rmse).c_str(), s.sd.n);
                    for (size_t q = 0; q + 5 < s.segs.size(); q += 6) sj << fmt("%s[%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]", q ? ", " : "", s.segs[q], s.segs[q + 1], s.segs[q + 2], s.segs[q + 3], s.segs[q + 4], s.segs[q + 5]);
                    sj << "]";
                }
                sj << "}" << (i + 1 < all.size() ? "," : "") << "\n";
            }
            sj << "  ]\n}\n";
            L.add(sj ? "[run3] snapshots: " + snapPath + fmt(" (%zu)", all.size()) : "[run3] snapshots not written: " + snapPath);
        }
    }
    if (s2 && !line3d) {
        long ev = 0; double evs = 0; for (auto& t : rimTraj) { ev += t.evals; evs += t.evalSeconds; }
        RimOverlay3 ovF; rimOverlayAt3(*rimTerm, mat4fFromPose3(r.poseFinalSim), -1, ovF);
        int nAcc = 0; for (auto& t : rimTraj) if (t.accepted) ++nAcc;
        j << fmt("  \"rim\": {\"combine\": \"%s\", \"r_mm\": %s, \"merge\": %s, \"tau_px\": %s, \"div\": %d, \"faces_R\": %d, \"faces_L\": %d, \"faces_F\": %d, \"samples_R\": %d, \"samples_L\": %d, \"samples_F\": %d, \"layers\": \"%s\", \"layers_present\": %d, \"kernel\": \"%s\", \"gm_s_full_px\": %s, \"note\": \"%s\",\n",
                 A.combine.c_str(), jnum(A.rimR).c_str(), A.rimMerge ? "true" : "false", jnum(rimTerm->tau()).c_str(), rimTerm->div(), rimTerm->facesR(), rimTerm->facesL(), rimTerm->facesF(), rimTerm->samples(0), rimTerm->samples(1), rimTerm->samples(2),
                 rimO.layersTag().c_str(), rimTerm->nSides(), rimO.kernel == 1 ? "gm" : "trunc", rimO.kernel == 1 ? jnum(rimO.gmSFullPx).c_str() : "null", jsonEsc(rimNote).c_str());
        j << fmt("    \"D_init\": %s, \"D_final\": %s, \"d_final\": [%s, %s, %s], \"line_px_final\": [%ld, %ld, %ld], \"accepted_sessions\": %d,\n", jnum(rimDInit).c_str(), jnum(ovF.D).c_str(), jnum(ovF.d[0]).c_str(), jnum(ovF.d[1]).c_str(), jnum(ovF.d[2]).c_str(), ovF.linePx[0], ovF.linePx[1], ovF.linePx[2], nAcc);
        j << fmt("    \"evals\": %ld, \"eval_seconds\": %s, \"ms_per_eval\": %s, \"engine_seconds\": %s,\n", ev, jnum(evs).c_str(), jnum(ev ? 1e3 * evs / ev : 0.0).c_str(), jnum(r.engineSeconds).c_str());
        j << "    \"png\": [";
        for (size_t i = 0; i < rimPngs.size(); ++i) j << (i ? ", " : "") << "\"" << jsonEsc(rimPngs[i]) << "\"";
        j << "],\n    \"trajectory\": [\n";
        for (size_t i = 0; i < rimTraj.size(); ++i) {
            const RimTraj3& t = rimTraj[i];
            j << fmt("      {\"session\": %d, \"kind\": \"%s\", \"rmse0_mm\": %s, \"rmse_after_mm\": %s, \"D0\": %s, \"D_after\": %s, \"E_before\": %s, \"E_after\": %s, \"best_run_rmse_mm\": %s, \"best_run_D\": %s, \"improved\": %s, \"accepted\": %s, \"evals\": %ld, \"eval_seconds\": %s, \"ms_per_eval\": %s}%s\n",
                     t.session, t.kind == 0 ? "cloud" : (t.kind == 1 ? "sum" : "rim"), jnum(t.rmse0Mm).c_str(), jnum(t.rmseAfterMm).c_str(), jnum(t.d0).c_str(), jnum(t.dAfter).c_str(), jnum(t.eBefore).c_str(), jnum(t.eAfter).c_str(),
                     jnum(t.bestRunRmseMm).c_str(), jnum(t.bestRunD).c_str(), t.improved ? "true" : "false", t.accepted ? "true" : "false", t.evals, jnum(t.evalSeconds).c_str(), jnum(t.evals ? 1e3 * t.evalSeconds / t.evals : 0.0).c_str(), i + 1 < rimTraj.size() ? "," : "");
        }
        j << "    ]\n  },\n";
        L.add(fmt("[run3] S2: D_rim %.4f -> %.4f px  accepted %d / %zu runs  RIM evaluations %ld, %.1f s (%.3f ms each, all threads)", rimDInit, ovF.D, nAcc, rimTraj.size(), ev, evs, ev ? 1e3 * evs / ev : 0.0));
    }
    j << "  \"trajectory\": [\n";
    for (size_t i = 0; i < r.traj.size(); ++i) {
        const MmTraj3& t = r.traj[i];
        j << fmt("    {\"session\": %d, \"e_acc_before_mm\": %s, \"e_acc_after_mm\": %s, \"e_acc_kept_mm\": %s, \"e_acc_n\": %ld, \"sigma_kept\": %s, \"rmse_before_mm\": %s, \"rmse_after_mm\": %s, \"rmse_before\": %s, \"rmse_after\": %s, \"best_run\": %d, \"total_gens\": %d, \"improved\": %s, \"accepted\": %s, \"src_voxels\": %d, \"tgt_voxels\": %d, \"seconds\": %.3f}%s\n",
                 t.session, jnum(t.eAccBefore).c_str(), jnum(t.eAccAfter).c_str(), jnum(t.eAccState).c_str(), t.eAccN, jnum(t.sigmaKept).c_str(), jnum(t.rmseBeforeMm).c_str(), jnum(t.rmseAfterMm).c_str(), jnum(t.rmseBefore).c_str(), jnum(t.rmseAfter).c_str(), t.bestRun + 1, t.totalGens, t.improved ? "true" : "false", t.accepted ? "true" : "false", t.srcVox, t.tgtVox, t.seconds, i + 1 < r.traj.size() ? "," : "");
    }
    j << "  ]\n}\n";
    j.close();
    L.add("[run3] wrote " + jsonPath);
    if (r4) {

        auto g17 = [](double v) { return std::isfinite(v) ? fmt("%.17g", v) : std::string("null"); };
        auto m3 = [&](const double M[9]) { return fmt("[[%s, %s, %s], [%s, %s, %s], [%s, %s, %s]]", g17(M[0]).c_str(), g17(M[1]).c_str(), g17(M[2]).c_str(), g17(M[3]).c_str(), g17(M[4]).c_str(), g17(M[5]).c_str(), g17(M[6]).c_str(), g17(M[7]).c_str(), g17(M[8]).c_str()); };
        auto v3 = [&](const double v[3]) { return fmt("[%s, %s, %s]", g17(v[0]).c_str(), g17(v[1]).c_str(), g17(v[2]).c_str()); };
        const std::string posePath = joinPath(runDir, frame6 + "_pose.json");
        const std::string initMd5 = A.initPoses.empty() ? std::string() : md5File(A.initPoses);
        if (!A.initPoses.empty() && initMd5.empty()) return fail("init poses md5: cannot read " + A.initPoses);
        std::ofstream pj(posePath, std::ios::binary);
        pj << "{\n  \"format\": \"classmatch-candidates\", \"version\": 1,\n";
        pj << fmt("  \"patient\": \"%s\",\n", pt.c_str());
        pj << "  \"note\": \"final pose of the registration. frames[f6][0] = rigid pose (R, t / sigma_total): p_cam = R p_model + t, OpenCV camera mm, p_model = CT mm. similarity = sR (including sigma_total) and t at the scale of the depth cloud (a0). Numbers %.17g. No timings.\",\n";
        pj << fmt("  \"frames\": {\"%s\": [{\"R\": %s, \"t\": %s, \"source\": \"%s\"}]},\n", frame6.c_str(), m3(r.poseFinal.R).c_str(), v3(r.poseFinal.t).c_str(), jsonEsc(src).c_str());
        pj << fmt("  \"similarity\": {\"sR\": %s, \"t\": %s},\n", m3(r.poseFinalSim.R).c_str(), v3(r.poseFinalSim.t).c_str());
        pj << fmt("  \"sigma_total\": %s, \"a0\": %s, \"a_final\": %s,\n", g17(r.sigmaTotal).c_str(), g17(r.a0).c_str(), g17(r.aFinal).c_str());
        pj << fmt("  \"arm\": \"%s\", \"arm_dir\": \"%s\", \"seed\": %d, \"sessions\": %d, \"sessions_done\": %zu, \"frame\": \"%s\", \"frame_idx\": %d,\n", A.arm.c_str(), armDir.c_str(), A.seed, A.sessions, r.traj.size(), frame6.c_str(), A.frame);
        pj << fmt("  \"init_poses\": {\"path\": \"%s\", \"md5\": \"%s\"}\n}\n", jsonEsc(A.initPoses).c_str(), initMd5.c_str());
        pj.close();
        if (!pj) return fail("cannot write " + posePath);
        L.add("[run3] wrote " + posePath + " (init poses md5 " + initMd5 + ")");
    }
    L.add(fmt("[run3] exit 0 (%.1f s)", secs()));
    return 0;
}

}

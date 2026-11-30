#include "AppState.h"
#include "Stage3Rim.h"
#include "Stage3Logic.h"
#include "MiniJson.h"
#include "stb_image_write.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>

namespace cm {

RimTraj3 rimTrajFrom3(const cmdr::mm::ExtraLine& x) {
    RimTraj3 t;
    t.session = x.session; t.kind = (int)x.kind;
    t.rmse0Mm = x.rmse0Mm; t.rmseAfterMm = x.rmseAfterMm; t.d0 = x.d0; t.dAfter = x.dAfter; t.eBefore = x.eBefore; t.eAfter = x.eAfter;
    t.bestRunRmseMm = x.bestRunRmseMm; t.bestRunD = x.bestRunD; t.improved = x.improved; t.accepted = x.accepted;
    t.evals = x.evals; t.evalSeconds = x.evalSeconds;
    return t;
}
std::string rimTrajText3(const RimTraj3& t) {
    return fmt("%d [%s]: RMSE %.4f -> %.4f mm  D_line %.3f -> %.3f px  criterion %.5g -> %.5g  %s  RIM evaluations %ld (%.3f ms each)", t.session, rimKindName3(t.kind),
               t.rmse0Mm, t.rmseAfterMm, t.d0, t.dAfter, t.eBefore, t.eAfter, t.improved ? (t.accepted ? "[accepted]" : "[rejected]") : "[unchanged]",
               t.evals, t.evals ? 1e3 * t.evalSeconds / (double)t.evals : 0.0);
}

cmdr::mm::Mat4f mat4fFromPose3(const Pose& P) {
    cmdr::mm::Mat4f M;
    for (int r = 0; r < 3; ++r) { for (int c = 0; c < 3; ++c) M.at(r, c) = (float)(P.s * P.R[r * 3 + c]); M.at(r, 3) = (float)P.t[r]; }
    return M;
}

std::shared_ptr<cmdr::rim::RimTerm> buildRimTerm3(const LiverModel& model, const Labels3DResult& l3, const BandsResult& bands,
                                                  const Intrinsics& K, int W, int H, const RimOpts3& o, std::string* err) {
    auto fail = [&](const std::string& e) { if (err) *err = e; return std::shared_ptr<cmdr::rim::RimTerm>(); };
    if (!model.hasLiver || model.liver.nV() == 0) return fail("no liver model");
    if (!l3.ok) return fail("no labels.json (rim_paths)");
    if (!bands.ok) return fail("no rgb_lines (rim_R / rim_L / lig)");
    if (!o.useR && !o.useL && !o.useF) return fail("no line layer is on (RIM right / RIM left / falciform)");
    if (!K.ok() && !(K.fx > 0)) return fail("no K");
    cmdr::rim::RimSpec s;
    s.vertsCt = model.liver.Vd; s.faces = model.liver.F;
    s.rimPathR = l3.rimR; s.rimPathL = l3.rimL; s.falcPath = l3.falc;
    auto hand = [&](int b, std::vector<std::vector<std::array<double, 2>>>& out) {
        const Band& bd = bands.band[b];
        if (!bd.present || bd.absent) return;
        for (auto& l : bd.lines) if (l.size() >= 2) out.push_back(l);
    };
    hand(B_RIM_R, s.handR); hand(B_RIM_L, s.handL); hand(B_LIG, s.handF);
    s.useR = o.useR; s.useL = o.useL; s.useF = o.useF;
    s.K.fx = K.fx; s.K.fy = K.fy; s.K.cx = K.cx; s.K.cy = K.cy; s.W = W; s.H = H;
    s.rMm = o.rMm; s.merge = o.merge;
    s.kernel = o.kernel == 1 ? cmdr::rim::KERNEL_GM : cmdr::rim::KERNEL_TRUNC; s.gmSPx = o.gmSFullPx / s.div;
    auto t = std::make_shared<cmdr::rim::RimTerm>(s);
    if (!t->ok()) return fail("RimTerm: " + t->error());
    return t;
}

std::string rimTermText3(const cmdr::rim::RimTerm& t, const RimOpts3& o) {
    auto lay = [&](int k, const char* nm, int faces) {
        if (!t.layerOn(k)) return fmt("%s OFF", nm);
        return fmt("%s %d triangles / path %d segments / hand-drawn samples %d points%s", nm, faces, t.pathSegments(k), t.samples(k), t.sidePresent(k) ? "" : " (no hand-drawn line -> unused)");
    };
    std::string s = fmt("line term: r = %.1f mm, layers %s%s (%d triangles in total): ", o.rMm, o.layersTag().c_str(), t.merged() ? " right and left merged" : "", t.nFaces());
    if (t.merged()) s += lay(0, "RIM (merged)", t.facesR());
    else s += lay(0, "RIM right", t.facesR()) + ", " + lay(1, "RIM left", t.facesL());
    s += ", " + lay(2, "falciform", t.facesF());
    if (t.kernel() == cmdr::rim::KERNEL_GM)
        s += fmt("  (1/4 resolution %dx%d, penalty = Geman-McClure s = %.4g px @1/4 (= %.4g px in the original image), distances not truncated, d in 0..1, D = mean of the %d active layers)", t.w(), t.h(), t.gmS(), t.gmS() * t.div(), t.nSides());
    else
    s += fmt("  (1/4 resolution %dx%d, tau = %.0f px, D = mean of the %d active layers)", t.w(), t.h(), t.tau(), t.nSides());
    return s;
}

void rimOverlayAt3(const cmdr::rim::RimTerm& t, const cmdr::mm::Mat4f& M, int session, RimOverlay3& out) {
    cmdr::rim::EvalDetail det;
    out = RimOverlay3();
    out.D = t.evalDetail(M, cmdr::mm::kNumStarts + 1, det, true, false);
    out.session = session; out.w = det.w; out.h = det.h; out.div = t.div(); out.merged = t.merged();
    out.line = std::move(det.line); out.region = std::move(det.region);
    for (int s = 0; s < 3; ++s) { out.d[s] = det.side[s].d; out.linePx[s] = det.side[s].linePx; out.present[s] = det.side[s].present; out.hand[s] = t.sampleXY(s); }
    if (t.merged()) out.hand[1].clear();
}

namespace {
const uint8_t kRimLineRgb[3][3] = {{255, 70, 160}, {60, 220, 90}, {255, 150, 0}};
const uint8_t kRimHandRgb[3][3] = {{255, 255, 0}, {0, 230, 255}, {190, 120, 255}};
}

bool writeRimOverlayPng3(const std::string& path, const std::vector<uint8_t>& rgba, int W, int H, const RimOverlay3& ov, const std::string& caption) {
    if (!ov.ok() || W <= 0 || H <= 0) return false;
    const int f = 2, w2 = W / f, h2 = H / f, s = ov.div / f;
    std::vector<uint8_t> img((size_t)w2 * h2 * 3, 40);
    for (int y = 0; y < h2; ++y) for (int x = 0; x < w2; ++x) {
        uint8_t* p = &img[((size_t)y * w2 + x) * 3];
        if (rgba.size() == (size_t)W * H * 4) { const uint8_t* q = &rgba[((size_t)(y * f) * W + x * f) * 4]; for (int c = 0; c < 3; ++c) p[c] = (uint8_t)(q[c] * 0.55); }
        const int qx = x / s, qy = y / s;
        if (qx < ov.w && qy < ov.h) {
            const uint8_t r = ov.region[(size_t)qy * ov.w + qx];
            if (r) for (int c = 0; c < 3; ++c) p[c] = (uint8_t)std::min(255, p[c] + 25);
        }
    }
    auto put = [&](int x, int y, const uint8_t* c) { if (x >= 0 && y >= 0 && x < w2 && y < h2) std::memcpy(&img[((size_t)y * w2 + x) * 3], c, 3); };

    for (int qy = 0; qy < ov.h; ++qy) for (int qx = 0; qx < ov.w; ++qx) {
        const uint8_t L = ov.line[(size_t)qy * ov.w + qx]; if (!L) continue;
        const int sd = (L & 1) ? 0 : ((L & 2) ? 1 : 2);
        for (int dy = -1; dy <= s; ++dy) for (int dx = -1; dx <= s; ++dx) put(qx * s + dx, qy * s + dy, kRimLineRgb[sd]);
    }

    for (int sd = 0; sd < 3; ++sd) for (auto& p : ov.hand[sd]) {
        const int x = (int)std::floor(p[0] * s), y = (int)std::floor(p[1] * s);
        for (int dy = 0; dy <= 1; ++dy) for (int dx = 0; dx <= 1; ++dx) put(x + dx, y + dy, (ov.merged && sd < 2) ? kRimHandRgb[0] : kRimHandRgb[sd]);
    }
    makeDirs(dirName(path));
    const bool ok = stbi_write_png(path.c_str(), w2, h2, 3, img.data(), w2 * 3) != 0;
    if (ok && !caption.empty()) { std::ofstream c(path + ".txt", std::ios::binary); c << caption << "\n"; }
    return ok;
}

bool runMmRefineRim3(const cmdr::mm::Problem& P, const cmdr::mm::Settings& S, int sessions,
                     std::shared_ptr<const cmdr::rim::RimTerm> term, int combine,
                     const std::function<void(const cmdr::mm::SessionLine&, const cmdr::mm::ExtraLine&, const cmdr::mm::Pose&)>& cb,
                     std::atomic<bool>* cancel, eb::MmRefineResult& out, std::vector<cmdr::mm::ExtraLine>& xtraj,
                     const std::string& stlPath, const std::vector<uint32_t>* tumorFaces, float originalLiverDiagMm) {
    const auto t0 = std::chrono::steady_clock::now();
    out = eb::MmRefineResult(); xtraj.clear();
    try {
        cmdr::mm::Engine E(P, S);
        if (!E.ok()) { out.err = E.error(); return false; }
        cmdr::mm::ExtraHook hk; hk.term = term; hk.combine = combine == RIMC_ALT ? cmdr::mm::Combine::ALTERNATE_SESSIONS : cmdr::mm::Combine::SUM;
        E.setExtraHook(hk);
        out.a0 = E.cloudScale0(); out.sceneDiagMm = E.sceneDiagMm();
        for (int k = 0; k < sessions; ++k) {
            if (cancel && cancel->load()) break;
            out.trajectory.push_back(E.runSession());
            const auto& xt = E.extraTrajectory();
            if (cb) cb(out.trajectory.back(), xt.empty() ? cmdr::mm::ExtraLine() : xt.back(), E.pose());
        }
        xtraj = E.extraTrajectory();
        out.pose = E.pose();
        E.modelXyzCurrent(out.modelXyzMm);
        if (!P.extraXyz.empty()) E.extraXyzCurrent(0, out.tumorXyzMm);
        if (!stlPath.empty() && tumorFaces && !P.extraXyz.empty()) {
            std::string e;
            if (E.exportStl(0, *tumorFaces, originalLiverDiagMm, stlPath, &out.stlScale, &e)) out.stlPath = stlPath;
            else out.err = e;
        }
        out.ok = true;
    } catch (const std::exception& e) { out.err = e.what(); out.ok = false; }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out.ok;
}

}

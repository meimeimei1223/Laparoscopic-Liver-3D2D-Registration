#include "AppState.h"
#include "Stage3Line3d.h"
#include "Stage3Logic.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

namespace cm {

void rasterHandLines3(const BandsResult& bands, int W, int H, const RimOpts3& o, std::vector<uint8_t>& mask, Line3dBuild3* info) {
    std::vector<uint8_t> raw((size_t)W * H, 0);
    mask.assign((size_t)W * H, 0);
    const int bandOf[3] = {B_RIM_R, B_RIM_L, B_LIG};
    const bool on[3] = {o.useR, o.useL, o.useF};
    for (int k = 0; k < 3; ++k) {
        if (!on[k]) continue;
        const Band& bd = bands.band[bandOf[k]];
        if (!bd.present || bd.absent) continue;
        const uint8_t bit = (uint8_t)(1u << ((o.merge && k == 1) ? 0 : k));
        auto put = [&](double x, double y) {
            const int px = (int)std::lround(x), py = (int)std::lround(y);
            if (px >= 0 && py >= 0 && px < W && py < H) raw[(size_t)py * W + px] |= bit;
        };
        for (const auto& l : bd.lines) {
            if (l.size() == 1) put(l[0][0], l[0][1]);
            for (size_t j = 1; j < l.size(); ++j) {
                const double x0 = l[j - 1][0], y0 = l[j - 1][1], x1 = l[j][0], y1 = l[j][1];
                const double L = std::max(std::fabs(x1 - x0), std::fabs(y1 - y0));
                const int ns = std::max(1, (int)std::ceil(L / 0.25));
                for (int s = 0; s <= ns; ++s) { const double t = (double)s / ns; put(x0 + t * (x1 - x0), y0 + t * (y1 - y0)); }
            }
        }
    }

    for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) {
        const uint8_t b = raw[(size_t)y * W + x]; if (!b) continue;
        for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
            const int xx = x + dx, yy = y + dy;
            if (xx >= 0 && yy >= 0 && xx < W && yy < H) mask[(size_t)yy * W + xx] |= b;
        }
    }
    if (info) {
        info->maskPx = {0, 0, 0}; info->rasterPx = {0, 0, 0};
        for (size_t i = 0; i < raw.size(); ++i) for (int k = 0; k < 3; ++k) { if (raw[i] & (1u << k)) ++info->rasterPx[(size_t)k]; if (mask[i] & (1u << k)) ++info->maskPx[(size_t)k]; }
    }
}

std::shared_ptr<cmdr::line3d::Line3dTerm> buildLine3dTerm3(const std::vector<float>& cloudXyzMm, const std::vector<int>& pix,
                                                           const Labels3DResult& l3, const LiverModel& model, const BandsResult& bands,
                                                           int W, int H, const RimOpts3& o, Line3dBuild3* infoOut, std::string* err) {
    auto fail = [&](const std::string& e) { if (err) *err = e; return std::shared_ptr<cmdr::line3d::Line3dTerm>(); };
    if (!model.hasLiver || model.liver.nV() == 0) return fail("no liver model");
    if (!l3.ok) return fail("no labels.json (rim_paths / falc_paths)");
    if (!bands.ok) return fail("no rgb_lines (rim_R / rim_L / lig)");
    if (!o.useR && !o.useL && !o.useF) return fail("no line layer is on (RIM right / RIM left / falciform)");
    const size_t n = cloudXyzMm.size() / 3;
    if (pix.size() != n) return fail(fmt("point-cloud pixel map count %zu != point count %zu", pix.size(), n));
    Line3dBuild3 info;
    std::vector<uint8_t> mask;
    rasterHandLines3(bands, W, H, o, mask, &info);
    cmdr::line3d::Line3dSpec spec;
    spec.maxSegMm = 0.5;
    for (size_t i = 0; i < n; ++i) {
        if (pix[i] < 0) { ++info.cloudOutside; continue; }
        const uint8_t b = mask[(size_t)pix[i]];
        if (!b) continue;
        for (int k = 0; k < 3; ++k) if (b & (1u << k)) {
            info.idx[(size_t)k].push_back((int)i);
            auto& T = spec.targetXyz[(size_t)k];
            T.insert(T.end(), {cloudXyzMm[i * 3], cloudXyzMm[i * 3 + 1], cloudXyzMm[i * 3 + 2]});
        }
    }
    const size_t nV = model.liver.nV();
    auto addPaths = [&](const std::vector<std::vector<int>>& paths, int layer) {
        for (const auto& p : paths) {
            cmdr::line3d::Curve c;
            for (int vi : p) { if (vi < 0 || (size_t)vi >= nV) continue; const double* v = &model.liver.Vd[(size_t)vi * 3]; c.push_back({v[0], v[1], v[2]}); }
            if (!c.empty()) spec.sourceCurves[(size_t)layer].push_back(std::move(c));
        }
    };
    if (o.useR) addPaths(l3.rimR, 0);
    if (o.useL) addPaths(l3.rimL, o.merge ? 0 : 1);
    if (o.useF) addPaths(l3.falc, 2);
    auto t = std::make_shared<cmdr::line3d::Line3dTerm>(spec);
    if (infoOut) *infoOut = info;
    if (!t->ok()) return fail("Line3dTerm: " + t->error());
    return t;
}

std::string line3dTermText3(const cmdr::line3d::Line3dTerm& t, const RimOpts3& o, const Line3dBuild3& b) {
    auto lay = [&](int k, const char* nm) {
        if (t.sourceCurves(k) == 0 && t.targetCount(k) == 0) return fmt("%s OFF", nm);
        return fmt("%s target points %ld (line %ld px, before dilation %ld px) / curves %d, %.1f mm (%d points)%s", nm, t.targetCount(k), b.maskPx[(size_t)k], b.rasterPx[(size_t)k],
                   t.sourceCurves(k), t.sourceLengthMm(k), t.sourceVertices(k), t.layerPresent(k) ? "" : " (unused)");
    };
    std::string s = fmt("3D line term: layers %s%s: ", o.layersTag().c_str(), o.merge ? " right and left merged" : "");
    if (o.merge) s += lay(0, "RIM (merged)"); else s += lay(0, "RIM right") + ", " + lay(1, "RIM left");
    s += ", " + lay(2, "falciform");
    s += fmt("  (curves split into pieces of at most %.2f mm, distances not truncated, RMSE_line3D = RMSE over all points of the %d active layers, mm; points outside the image %ld)", t.maxSegMm(), t.nLayersPresent(), b.cloudOutside);
    return s;
}

std::string line3dDetailText3(double rmseCloudMm, const cmdr::line3d::Line3dDetail& d, const cmdr::line3d::Line3dTerm& t, bool merged) {
    const char* nm[3] = {merged ? "RIM" : "RIM right", "RIM left", "falciform"};
    std::string s = fmt("RMSE_cloud %.4f mm  RMSE_line3D %.4f mm (%ld points)  E = %.4f mm  |", rmseCloudMm, d.rmse, d.n, rmseCloudMm + d.rmse);
    for (int k = 0; k < 3; ++k) {
        if (!t.layerPresent(k)) { if (!(merged && k == 1)) s += fmt("  %s -", nm[k]); continue; }
        s += fmt("  %s %.4f mm (n %ld, mean %.3f, max %.2f)", nm[k], d.rmseLayer[(size_t)k], d.nLayer[(size_t)k], d.meanLayer[(size_t)k], d.maxLayer[(size_t)k]);
    }
    return s;
}

std::string line3dTrajText3(const RimTraj3& t) {
    return fmt("%d [%s]: RMSE_cloud %.4f -> %.4f mm  RMSE_line3D %.4f -> %.4f mm  E %.5g -> %.5g  %s  line term evaluations %ld (%.3f ms each)", t.session, rimKindName3(t.kind),
               t.rmse0Mm, t.rmseAfterMm, t.d0, t.dAfter, t.eBefore, t.eAfter, t.improved ? (t.accepted ? "[accepted]" : "[rejected]") : "[unchanged]",
               t.evals, t.evals ? 1e3 * t.evalSeconds / (double)t.evals : 0.0);
}

std::shared_ptr<cmdr::mm::GenGpu>& line3dGenGpu3() { static std::shared_ptr<cmdr::mm::GenGpu> g; return g; }

cmdr::mm::Combine hookCombine3(int c) {
    if (c == RIMC_LINE) return cmdr::mm::Combine::LINE_ONLY;
    return c == RIMC_ALT ? cmdr::mm::Combine::ALTERNATE_SESSIONS : (c == RIMC_SUM3D ? cmdr::mm::Combine::SUM3D : cmdr::mm::Combine::SUM);
}
const char* line3dCombineName3(int c) { return kRimCombineNames3[c == RIMC_ALT ? 1 : (c == RIMC_SUM3D ? 2 : 0)]; }

bool runMmRefineHook3(const cmdr::mm::Problem& P, const cmdr::mm::Settings& S, int sessions,
                      std::shared_ptr<const cmdr::mm::ExtraTerm> term, cmdr::mm::Combine combine,
                      const std::function<void(const cmdr::mm::SessionLine&, const cmdr::mm::ExtraLine&, const cmdr::mm::Pose&)>& cb,
                      std::atomic<bool>* cancel, eb::MmRefineResult& out, std::vector<cmdr::mm::ExtraLine>& xtraj,
                      const std::string& stlPath, const std::vector<uint32_t>* tumorFaces, float originalLiverDiagMm,
                      std::shared_ptr<const cmdr::mm::ExtraTerm> add) {
    const auto t0 = std::chrono::steady_clock::now();
    out = eb::MmRefineResult(); xtraj.clear();
    try {
        cmdr::mm::Engine E(P, S);
        if (!E.ok()) { out.err = E.error(); return false; }
        cmdr::mm::ExtraHook hk; hk.term = term; hk.combine = combine; hk.gpu = line3dGenGpu3(); hk.add = add;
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

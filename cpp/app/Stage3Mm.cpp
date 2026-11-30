#include "AppState.h"
#include "Stage3Mm.h"
#include "Stage3Logic.h"
#include "Stage3Rim.h"
#include "Stage3Line3d.h"
#include "Line3dVis.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>

namespace cm {

namespace {

void setErr(std::string* err, const std::string& s) { if (err) *err = s; }

void rasterLiverZ(const LiverModel& model, const Pose& P, const Intrinsics& K, int W, int H, std::vector<float>& zbuf, long& liverPx) {
    const Mesh& M = model.liver; const size_t nV = M.nV(), nF = M.nF(), N = size_t(W) * H;
    zbuf.assign(N, std::numeric_limits<float>::infinity()); liverPx = 0;
    std::vector<double> Pw(nV * 3), U(nV), V(nV); std::vector<uint8_t> okv(nV, 0);
    for (size_t i = 0; i < nV; ++i) { transformPoint(P, &M.Vd[i * 3], &Pw[i * 3]); okv[i] = projectCv(K, &Pw[i * 3], U[i], V[i]) ? 1 : 0; }
    for (size_t f = 0; f < nF; ++f) {
        const uint32_t id[3] = {M.F[f * 3], M.F[f * 3 + 1], M.F[f * 3 + 2]};
        if (id[0] >= nV || id[1] >= nV || id[2] >= nV || !okv[id[0]] || !okv[id[1]] || !okv[id[2]]) continue;
        const double u[3] = {U[id[0]], U[id[1]], U[id[2]]}, v[3] = {V[id[0]], V[id[1]], V[id[2]]};
        const double z[3] = {Pw[id[0] * 3 + 2], Pw[id[1] * 3 + 2], Pw[id[2] * 3 + 2]};
        const int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(W - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
        const int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(H - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
        if (x0 > x1 || y0 > y1 || (long)(x1 - x0) * (y1 - y0) > (long)W * H / 4) continue;
        const double area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
        if (std::fabs(area) < 1e-9) continue;
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            const double px = x, py = y;
            const double w0 = ((u[1] - px) * (v[2] - py) - (u[2] - px) * (v[1] - py)) / area;
            const double w1 = ((u[2] - px) * (v[0] - py) - (u[0] - px) * (v[2] - py)) / area;
            const double w2 = 1.0 - w0 - w1;
            if (w0 < -1e-6 || w1 < -1e-6 || w2 < -1e-6) continue;
            const float zz = (float)(1.0 / (w0 / z[0] + w1 / z[1] + w2 / z[2]));
            float& zb = zbuf[size_t(y) * W + x];
            if (zz < zb) { if (!std::isfinite(zb)) ++liverPx; zb = zz; }
        }
    }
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

}

bool estimateCloudScale3(const LiverModel& model, const Pose& P, const Intrinsics& K, int W, int H, const PointCloud& pc, float& a0, long& samples) {
    a0 = 0; samples = 0;
    if (!model.hasLiver || !K.ok() || W <= 0 || H <= 0 || pc.n() == 0 || pc.pix.size() != pc.n()) return false;
    std::vector<float> zb; long liverPx = 0;
    rasterLiverZ(model, P, K, W, H, zb, liverPx);
    std::vector<float> ratio; ratio.reserve(pc.n() / 4);
    for (size_t i = 0; i < pc.n(); ++i) {
        const int32_t pix = pc.pix[i]; if (pix < 0 || (size_t)pix >= zb.size()) continue;
        if (pc.label[i] == kUnlabeled) continue;
        const float zl = zb[(size_t)pix]; if (!std::isfinite(zl) || zl <= 0) continue;
        const float zc = pc.xyz[i * 3 + 2] * 0.001f;
        if (!(zc > 1e-6f)) continue;
        ratio.push_back(zl / zc);
    }
    if (ratio.empty()) return false;
    std::nth_element(ratio.begin(), ratio.begin() + ratio.size() / 2, ratio.end());
    a0 = ratio[ratio.size() / 2]; samples = (long)ratio.size();
    return a0 > 0;
}

float cloudScaleDiag3(const LiverModel& model, const PointCloud& pc) {
    if (pc.n() == 0 || model.aabbDiag <= 0) return 0;
    double d = 0; for (int k = 0; k < 3; ++k) { const double e = (pc.bboxMax[k] - pc.bboxMin[k]) * 0.001; d += e * e; }
    d = std::sqrt(d);
    return d > 1e-9 ? (float)(model.aabbDiag / d) : 0.0f;
}

std::string mmTrajText3(const MmTraj3& t) {
    return fmt("%d: %.4f -> %.4f mm (%.7f -> %.7f)  run=%s gens=%d  vox %d/%d  %s%s  %.2f s", t.session, t.rmseBeforeMm, t.rmseAfterMm, t.rmseBefore, t.rmseAfter,
               t.bestRun >= 0 ? std::to_string(t.bestRun + 1).c_str() : "none", t.totalGens, t.srcVox, t.tgtVox,
               t.improved ? "[IMPROVED]" : "[NO CHANGE]", t.accepted ? "" : " [REJECTED]", t.seconds);
}

bool writeMmTrajectoryCsv3(const std::string& path, const MmResult3& r, std::string* err) {
    makeDirs(dirName(path));
    std::ofstream f(path, std::ios::binary);
    if (!f) { setErr(err, "cannot write: " + path); return false; }
    f << "session,rmse_before_mm,rmse_after_mm,rmse_before,rmse_after,best_run,total_gens,improved,accepted,src_voxels,tgt_voxels,seconds\n";
    for (const auto& t : r.traj)
        f << t.session << "," << fmt("%.6f,%.6f,%.9f,%.9f", t.rmseBeforeMm, t.rmseAfterMm, t.rmseBefore, t.rmseAfter) << "," << (t.bestRun >= 0 ? std::to_string(t.bestRun + 1) : "none")
          << "," << t.totalGens << "," << (t.improved ? 1 : 0) << "," << (t.accepted ? 1 : 0) << "," << t.srcVox << "," << t.tgtVox << "," << fmt("%.3f", t.seconds) << "\n";
    f << fmt("# a0=%.6f a0_diag=%.6f sigma_total=%.6f a_final=%.6f tre_before=%.4f tre_after=%.4f init=%s\n", r.a0, r.a0Diag, r.sigmaTotal, r.aFinal, r.treBefore, r.treAfter, r.initNote.c_str());
    return true;
}

}

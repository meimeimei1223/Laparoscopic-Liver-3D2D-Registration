#include "engine/Bridge.h"
#include "engine/ObjCache.h"
#include "engine/Validate.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <omp.h>

namespace fs = std::filesystem;

namespace cmdr {
namespace bridge {

namespace {

using Clock = std::chrono::steady_clock;
double secondsSince(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

Mat4f toMat4f(const Mat4& M)
{
    Mat4f o;
    for (int c = 0; c < 4; ++c) for (int r = 0; r < 3 + 1; ++r) o.m[(size_t)c * 4 + (size_t)r] = M[c][r];
    return o;
}

Mat4 flipMat(float k)
{
    Mat4 F(1.0f);
    F[0][0] = -k; F[1][1] = -k; F[2][2] = k;
    return F;
}
inline void pushCv(std::vector<float>& v, const Vec3& p, float k)
{
    v.push_back(-k * p.x); v.push_back(-k * p.y); v.push_back(k * p.z);
}
void flatToCv(const std::vector<float>& flat, float k, std::vector<float>& out)
{
    out.clear(); out.reserve(flat.size());
    for (size_t i = 0; i + 2 < flat.size(); i += 3) { out.push_back(-k * flat[i]); out.push_back(-k * flat[i + 1]); out.push_back(k * flat[i + 2]); }
}
LadderRow toRow(const CheckRow& r)
{
    LadderRow o;
    o.stage = stageName(r.stage); o.name = r.name; o.ref = r.ref; o.got = r.got; o.tolerance = r.tolerance;
    o.pass = r.pass; o.skipped = r.skipped; o.advisory = r.advisory;
    return o;
}
void finishRows(StageResult& res, const std::vector<CheckRow>& rows)
{
    res.rows.clear(); res.passed = res.failed = res.skippedRows = 0;
    for (const auto& r : rows) {
        res.rows.push_back(toRow(r));
        if (r.skipped) res.skippedRows++;
        else if (r.advisory) continue;
        else if (r.pass) res.passed++; else res.failed++;
    }
    res.ladderPass = res.ok && res.failed == 0;
}
void failStage(StageResult& res, const std::string& err, Clock::time_point t0)
{
    res.ok = false; res.err = err; res.ladderPass = false; res.seconds = secondsSince(t0); res.summary = err;
}
SessionLine toLine(const BestLine& b)
{
    SessionLine l;
    l.session = b.session; l.callIdx = b.callIdx; l.outerSeed = b.outerSeed; l.cmaBase = b.cmaBase;
    l.rmseBefore = b.rmseBefore; l.rmseAfter = b.rmseAfter; l.bestFull = b.bestFull; l.bestRun = b.bestRun;
    l.totalGens = b.totalGens; l.improved = b.improved; l.accepted = b.accepted; l.srcVoxels = b.srcVoxels; l.tgtVoxels = b.tgtVoxels;
    return l;
}

struct TraceScope {
    explicit TraceScope(SessionTrace* t) { setSessionTrace(t); }
    ~TraceScope() { setSessionTrace(nullptr); }
};

bool makeDirsNoThrow(const fs::path& p, std::string* err)
{
    if (p.empty()) return true;
    std::error_code ec;
    fs::create_directories(p, ec);
    if (ec && !fs::is_directory(p, ec)) { if (err) *err = "cannot create directory " + p.string() + ": " + ec.message(); return false; }
    return true;
}
std::string f6(float v) { std::ostringstream o; o << std::setprecision(7) << v; return o.str(); }
int stageOrder(const std::string& s)
{
    static const char* order[] = { "IN", "E0", "E1", "E1'", "E2", "E3", "E4", "E5", "E6" };
    for (int i = 0; i < 9; ++i) if (s == order[i]) return i;
    return 99;
}

}

SimPose decompose(const Mat4f& M)
{
    SimPose p;
    double n[3];
    for (int c = 0; c < 3; ++c) n[c] = std::sqrt((double)M.at(0, c) * M.at(0, c) + (double)M.at(1, c) * M.at(1, c) + (double)M.at(2, c) * M.at(2, c));
    p.s = (n[0] + n[1] + n[2]) / 3.0;
    for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) p.R[r * 3 + c] = (double)M.at(r, c) / p.s;
    for (int r = 0; r < 3; ++r) p.t[r] = M.at(r, 3);
    return p;
}

struct Stage2Session::Impl {
    Inputs        in;
    Config        cfg;
    ReferenceLog  ref; bool haveRef = false;
    Step          last = Step::None;
    std::string   flagsSummary;

    Mesh          screenMeshRaw;
    OrganSet      organsRaw; float originalLiverDiagMm = 0.0f;
    bool          usedArchivedObj = true;

    Prepared      p;
    bool          haveTarget = false, haveInit = false;
    float         a = 1.0f;

    SessionState  st;
    VoxelSession  vox1; bool haveVox1 = false;
    UnifiedMetrics phaseA; bool havePhaseA = false;
    std::vector<BestLine> traj;
    SessionTrace  trace, trace1; SessionResult s1; BestLine line1; bool haveS1 = false;
    Mat4          poseEngCur = Mat4(1.0f), poseEngBest = Mat4(1.0f);
    double        ctrlGSeconds = 0.0;

    ExportStats   es; std::string stlPath; bool haveExport = false;

    std::vector<CheckRow> rowsIn, rowsE0E1, rowsE1p, rowsE2, rowsE3, rowsE4, rowsE5, rowsE6;

    bool          curVoxValid = false; VoxelSession curVox;

    float k() const { return (in.mode == Mode::AAA || !haveInit) ? 1000.0f : a; }

    void invalidateFrom(Step s)
    {
        if (s <= Step::Target)   { haveTarget = false; rowsE0E1.clear(); }
        if (s <= Step::InitPose) { haveInit = false; rowsE1p.clear(); }
        if (s <= Step::Voxel)    { haveVox1 = false; rowsE2.clear(); curVoxValid = false; }
        if (s <= Step::Rmse)     { havePhaseA = false; rowsE3.clear(); rowsE6.clear(); }
        if (s <= Step::CtrlG)    { traj.clear(); haveS1 = false; rowsE4.clear(); ctrlGSeconds = 0.0; }
        if (s <= Step::Export)   { haveExport = false; rowsE5.clear(); }
    }

    const VoxelSession& currentVoxel()
    {
        if (st.callIdx == 0 && haveVox1) return vox1;
        if (!curVoxValid) {
            const std::vector<Vec3> liverFull = toVec3(st.organs.liver().mVertices);
            curVox = voxelizeSession(liverFull, st.target->points, st.organs.liverLabels, st.target->labels, st.scale.sceneDiag, cfg);
            curVoxValid = true;
        }
        return curVox;
    }

    bool buildCorr(CorrSample& out, int maxPairs)
    {
        if (!havePhaseA && !haveVox1) return false;
        const VoxelSession& vox = currentVoxel();
        ParamsV3R params = makeParamsV3R(st.scale, st.labels, st.organs.liverLabels, st.target->labels, cfg, false);
        fillSessionIntoParams(params, vox);

        const Vec3 c = centroidOf(vox.srcVoxel);
        const SrtParams identity;
        const Mat4 Mj = buildSrtMatrix(identity, c);
        std::vector<Vec3> after; applySrt(Mj, vox.srcVoxel, after);
        int matched = 0;
        const EvalContext ctx = buildEvalContext(after, vox.tgtVoxel, params, havePhaseA ? phaseA.count : 0, &matched);
        const float kk = k();
        out = CorrSample();
        out.keepFar = cfg.labelHardKeepFar; out.matched = matched;
        out.maxDistMm = std::sqrt(ctx.max_dist_sq) * kk; out.initialRmseMm = ctx.initial_rmse * kk;
        std::vector<int> idx;
        for (size_t i = 0; i < ctx.tgt_points.size() && i < ctx.tgt_to_eval.size(); ++i) {
            const int j = ctx.tgt_to_eval[i];
            if (j < 0) continue;
            const Vec3 d = ctx.base_positions[(size_t)j] - ctx.tgt_points[i];
            const bool isFar = !(glm::dot(d, d) < ctx.max_dist_sq);
            out.nTotal++; out.nFar += isFar;
            idx.push_back((int)i);
        }
        const int n = (int)idx.size();
        const int step = (maxPairs > 0 && n > maxPairs) ? (n + maxPairs - 1) / maxPairs : 1;
        for (int q = 0; q < n; q += step) {
            const size_t i = (size_t)idx[(size_t)q];
            const int j = ctx.tgt_to_eval[i];
            const Vec3& s = ctx.base_positions[(size_t)j];
            const Vec3& t = ctx.tgt_points[i];
            const Vec3 d = s - t;
            pushCv(out.src, s, kk); pushCv(out.tgt, t, kk);
            out.cls.push_back(i < vox.labTgtVoxel.size() ? vox.labTgtVoxel[i] : kUnlabeled);
            out.farFlag.push_back(glm::dot(d, d) < ctx.max_dist_sq ? 0 : 1);
        }
        return true;
    }
};

Stage2Session::Stage2Session() : impl_(new Impl) {}
Stage2Session::~Stage2Session() { setSessionTrace(nullptr); }

void Stage2Session::reset()
{
    const Inputs keep = impl_->in;
    impl_.reset(new Impl);
    impl_->in = keep;
}
bool Stage2Session::canRun(Step s) const
{
    const Impl& I = *impl_;
    switch (s) {
    case Step::Load:     return true;
    case Step::Target:   return I.last >= Step::Load;
    case Step::InitPose: return I.haveTarget;
    case Step::Voxel:    return I.haveInit && I.st.callIdx == 0;
    case Step::Rmse:     return I.haveVox1 && I.st.callIdx == 0;
    case Step::CtrlG:    return I.havePhaseA;
    case Step::Export:   return I.haveInit;
    case Step::E6:       return I.havePhaseA;
    default:             return false;
    }
}
Mode  Stage2Session::mode() const { return impl_->in.mode; }
float Stage2Session::unitScale() const { return impl_->k(); }
float Stage2Session::scaleA() const { return impl_->a; }
const Inputs& Stage2Session::inputs() const { return impl_->in; }

LoadResult Stage2Session::loadInputs(const Inputs& in)
{
    const auto t0 = Clock::now();
    LoadResult res; res.stage = "IN";
    impl_.reset(new Impl);
    Impl& I = *impl_;
    I.in = in;
    I.cfg = Config();
    I.cfg.trialSeed = in.seed;
    I.cfg.ctrlGCount = in.ctrlG;
    if (in.threads > 0) I.cfg.fullRmseThreads = in.threads;
    std::string err;

    if (!in.refLog.empty()) {
        if (!parseReferenceLog(in.refLog, I.ref, err)) { failStage(res, err, t0); return res; }
        I.haveRef = true;
        if (applyBatchLineToConfig(in.refLog, I.cfg, &I.flagsSummary)) std::cout << "[Bridge] recorded flags from reflog: " << I.flagsSummary << std::endl;
        else { I.flagsSummary = "(no [Batch] line; Config defaults orient=" + std::to_string(I.cfg.initRotPreset) + ")"; std::cout << "[Bridge] " << I.flagsSummary << std::endl; }
    }
    if (in.presetOverride >= 0) I.cfg.initRotPreset = in.presetOverride;
    res.recordedFlags = I.flagsSummary; res.initRotPreset = I.cfg.initRotPreset;
    res.haveRefLog = I.haveRef; res.refSessions = (int)I.ref.sessions.size();

    if (!parseDatasetK(in.datasetKTxt, I.p.Kdataset)) { failStage(res, "K.txt: " + in.datasetKTxt, t0); return res; }
    if (in.intrinsicsTxt.empty() || !loadIntrinsicsTxt(in.intrinsicsTxt, I.p.Kobj)) I.p.Kobj = I.p.Kdataset;
    auto kl = [](const Intrinsics& K) { IntrinsicsLite o; o.fx = K.fx; o.fy = K.fy; o.cx = K.cx; o.cy = K.cy; o.width = K.width; o.height = K.height; return o; };
    res.Kobj = kl(I.p.Kobj); res.Kdataset = kl(I.p.Kdataset);

    if (!in.archivedObj.empty()) {
        I.screenMeshRaw = loadCanonicalObj(in.archivedObj);
        I.usedArchivedObj = true;
    } else {
        DepthBin db; int W = 0, H = 0; std::vector<uint8_t> mask;
        if (!cmdr::loadDepthMetricBin(in.depthBin, db)) { failStage(res, "depth_metric.bin: " + in.depthBin, t0); return res; }
        if (!loadMaskPng(in.maskPng, W, H, mask) || W != db.width || H != db.height) { failStage(res, "mask png size mismatch: " + in.maskPng, t0); return res; }
        if (in.workDir.empty()) { failStage(res, "workDir required to regenerate the OBJ", t0); return res; }
        if (!makeDirsNoThrow(in.workDir, &err)) { failStage(res, err, t0); return res; }
        {
            std::string note;
            I.screenMeshRaw = exportDepthToObjRoundtripCached(db, mask, I.p.Kdataset, (fs::path(in.workDir) / "pc_metric_pinhole_masked.obj").string(), I.cfg,
                                                             in.depthBin + ".objcache", &note);
            std::cout << "[ObjCache] " << note << std::endl;
        }
        I.usedArchivedObj = false;
    }
    if (I.screenMeshRaw.mVertices.empty()) { failStage(res, "screen mesh empty", t0); return res; }
    res.usedArchivedObj = I.usedArchivedObj;
    res.objVerts = (int)(I.screenMeshRaw.mVertices.size() / 3); res.objFaces = (int)(I.screenMeshRaw.mIndices.size() / 3);

    {
        int W = 0, H = 0; std::vector<uint8_t> mask;
        if (loadMaskPng(in.maskPng, W, H, mask)) { res.maskW = W; res.maskH = H; for (uint8_t m : mask) res.maskForeground += (m != 0); }
        LabelMapStats ls;
        if (loadLabelMap(in.labelPng, &ls)) { for (int c = 0; c < kClasses; ++c) res.labelPx[c] = ls.counts[c]; res.labelUnlabeled = ls.unlabeled; res.labelCoerced = ls.coerced; }
        DepthBin db;
        if (!in.depthBin.empty() && cmdr::loadDepthMetricBin(in.depthBin, db)) {
            float mn = 1e30f, mx = -1e30f; bool any = false;
            for (float d : db.depth) if (d > 0.0f && std::isfinite(d)) { mn = std::min(mn, d); mx = std::max(mx, d); any = true; }
            if (any) { res.depthMin = mn; res.depthMax = mx; res.haveDepth = true; }
        }
    }

    if (!loadOrgans(in.modelDir, I.organsRaw, I.originalLiverDiagMm, &err, &in.liverLabelsOverride, in.tumorObjOverride, in.noTumor)) { failStage(res, err, t0); return res; }
    res.liverVerts = (int)(I.organsRaw.liver().mVertices.size() / 3); res.liverFaces = (int)(I.organsRaw.liver().mIndices.size() / 3);
    res.tumorVerts = (int)(I.organsRaw.tumor().mVertices.size() / 3); res.tumorFaces = (int)(I.organsRaw.tumor().mIndices.size() / 3);
    res.originalLiverDiagMm = I.originalLiverDiagMm;
    { std::array<int, kNumClasses> h{}; int u = 0; labelHistogram(I.organsRaw.liverLabels, h, u); for (int c = 0; c < kClasses; ++c) res.liverLabelHist[c] = h[c]; }

    I.rowsIn.clear();
    if (I.haveRef) {
        auto row = [&](const std::string& n, const std::string& r, const std::string& g, bool pass, bool adv) {
            CheckRow c; c.stage = Stage::E0; c.name = n; c.ref = r; c.got = g; c.tolerance = "exact"; c.pass = pass; c.advisory = adv; I.rowsIn.push_back(c); };
        if (I.ref.objVerts > 0) {
            row("obj vertices (as loaded)", std::to_string(I.ref.objVerts), std::to_string(res.objVerts), I.ref.objVerts == res.objVerts, false);
            row("obj faces (as loaded)",    std::to_string(I.ref.objFaces), std::to_string(res.objFaces), I.ref.objFaces == res.objFaces, false);
        }
        int refN = 0; for (int c = 0; c < kNumClasses; ++c) refN += I.ref.liverLabelHist[c];
        if (refN > 0) row("liver labels n", std::to_string(refN), std::to_string(res.liverVerts), refN == res.liverVerts, false);

        std::ostringstream r, g; for (int c = 0; c < kClasses; ++c) { r << (c ? " " : "") << c << ":" << I.ref.labelHist[c]; g << (c ? " " : "") << c << ":" << res.labelPx[c]; }
        bool same = true; for (int c = 0; c < kClasses; ++c) same &= (I.ref.labelHist[c] == res.labelPx[c]);
        row("label px hist vs log cloud hist", r.str(), g.str(), same, true);
    }
    finishRows(res, I.rowsIn);
    for (auto& r : res.rows) r.stage = "IN";
    res.ok = true; res.ladderPass = res.failed == 0;
    I.last = Step::Load;
    I.invalidateFrom(Step::Target);
    res.seconds = secondsSince(t0);
    res.summary = "OBJ V:" + std::to_string(res.objVerts) + " F:" + std::to_string(res.objFaces) + (res.usedArchivedObj ? " (archived)" : " (regenerated)")
                + "  mask fg " + std::to_string(res.maskForeground) + "  liver V:" + std::to_string(res.liverVerts) + "  " + I.flagsSummary;
    return res;
}

TargetResult Stage2Session::buildTarget()
{
    const auto t0 = Clock::now();
    TargetResult res; res.stage = "E0,E1";
    Impl& I = *impl_;
    if (!canRun(Step::Target)) { failStage(res, "loadInputs first", t0); return res; }
    I.invalidateFrom(Step::Target);
    const Config& cfg = I.cfg;

    I.p.screenMesh = I.screenMeshRaw;
    I.p.cleanup = meshCleanup(I.p.screenMesh, cfg);
    if (!computeBoundaryMap(I.in.maskPng, cfg, &I.p.boundary)) { failStage(res, "boundary map: " + I.in.maskPng, t0); return res; }
    if (!loadLabelMap(I.in.labelPng, &I.p.labelMap)) { failStage(res, "label map: " + I.in.labelPng, t0); return res; }
    I.p.target = extractTarget(I.p.screenMesh, I.p.Kobj, cfg, &I.p.extract);
    if (!I.p.target || I.p.target->empty()) { failStage(res, "target cloud empty", t0); return res; }
    mirrorX(I.p.screenMesh, *I.p.target);
    I.p.sceneDiag  = sceneDiag(I.p.screenMesh, cfg);
    I.p.targetAabb = computeAabb(I.p.screenMesh.mVertices);
    I.p.scale      = makeSceneScale(I.p.sceneDiag, cfg);
    I.haveTarget = true;

    ValidationReport rep;
    evaluateE0(I.p, I.ref, rep);
    evaluateE1(I.p, I.ref, rep);
    if (!I.haveRef) rep.rows.clear();
    I.rowsE0E1 = rep.rows;
    res.cleanupDegenerate = I.p.cleanup.degenerateRemoved; res.cleanupSilhouette = I.p.cleanup.silhouetteRemoved;
    res.cleanupVertsAfter = (int)I.p.cleanup.verticesAfter; res.cleanupTrisAfter = (int)I.p.cleanup.trianglesAfter;
    res.boundaryPixels = I.p.boundary.boundaryPixels; res.occDropped = I.p.boundary.occDropped; res.holeFilled = I.p.boundary.holeFilled;
    res.kept = I.p.extract.kept; res.zFiltered = I.p.extract.z_filtered; res.outOfFrame = I.p.extract.out_of_frame; res.outOfMask = I.p.extract.out_of_mask;
    { std::array<int, kNumClasses> h{}; int u = 0; labelHistogram(I.p.target->labels, h, u); for (int c = 0; c < kClasses; ++c) res.cloudHist[c] = h[c]; res.cloudUnlabeled = u; }
    res.sceneDiagM = I.p.sceneDiag;
    const float kk = I.k();
    res.unitScale = kk;
    res.aabbCenterMm[0] = -kk * I.p.targetAabb.center.x; res.aabbCenterMm[1] = -kk * I.p.targetAabb.center.y; res.aabbCenterMm[2] = kk * I.p.targetAabb.center.z;
    res.aabbDiagMm = kk * I.p.targetAabb.diag;
    res.ok = true; finishRows(res, I.rowsE0E1);
    I.last = Step::Target;
    res.seconds = secondsSince(t0);
    res.summary = "kept=" + std::to_string(res.kept) + " z_filtered=" + std::to_string(res.zFiltered) + " out_of_frame=" + std::to_string(res.outOfFrame)
                + " out_of_mask=" + std::to_string(res.outOfMask) + "  sceneDiag=" + f6(res.sceneDiagM) + " m  unlabeled=" + std::to_string(res.cloudUnlabeled);
    return res;
}

InitPoseResult Stage2Session::initPose()
{
    const auto t0 = Clock::now();
    InitPoseResult res; res.stage = "E1'";
    Impl& I = *impl_;
    if (!canRun(Step::InitPose)) { failStage(res, "buildTarget first", t0); return res; }
    I.invalidateFrom(Step::InitPose);
    const Config& cfg = I.cfg;

    I.p.organs = I.organsRaw;
    I.p.originalLiverDiagMm = I.originalLiverDiagMm;
    prealign(I.p.organs, I.p.screenMesh, cfg, &I.p.prealign);
    I.p.initialSnapshot = snapshotOrgans(I.p.organs);
    I.p.labels  = geometricLabels(I.p.organs.liver(), I.p.originalLiverDiagMm, cfg);
    I.p.initRot = applyInitRotationPreset(I.p.organs, I.p.initialSnapshot, I.p.labels, I.p.targetAabb, cfg);
    I.a = I.p.prealign.srcDiag / I.p.prealign.tgtDiag;

    I.st = SessionState();
    I.st.organs = I.p.organs; I.st.trialSeed = I.in.seed; I.st.target = I.p.target; I.st.labels = I.p.labels; I.st.scale = I.p.scale;
    I.st.useVerbatimDriver = I.in.verbatimDriver;
    I.poseEngCur = I.poseEngBest = I.p.initRot.R * I.p.prealign.T;
    I.haveInit = true;

    ValidationReport rep;
    evaluateE1p(I.p, I.ref, rep);
    if (!I.haveRef) rep.rows.clear();
    I.rowsE1p = rep.rows;
    res.prealignS = I.p.prealign.s; res.srcDiagMm = I.p.prealign.srcDiag; res.tgtDiagM = I.p.prealign.tgtDiag;
    for (int i = 0; i < 3; ++i) { res.srcCenterMm[i] = I.p.prealign.srcCenter[i]; res.tgtCenterM[i] = I.p.prealign.tgtCenter[i]; }
    res.a = I.a;
    for (int i = 0; i < 3; ++i) { res.dLr[i] = I.p.labels.lr.d_lr[i]; res.dCc[i] = I.p.labels.cc.d_cc[i]; res.initCentroidM[i] = I.p.initRot.centroid[i]; res.initTPosM[i] = I.p.initRot.tPos[i]; }
    res.regionCore = I.p.labels.region.n_anterior; res.regionRim = I.p.labels.region.n_rim; res.regionPost = I.p.labels.region.n_posterior;
    res.lrPureR = I.p.labels.lr.n_pure_right; res.lrBoundary = I.p.labels.lr.n_boundary; res.lrPureL = I.p.labels.lr.n_pure_left;
    res.ccCranial = I.p.labels.cc.n_cranial; res.ccCaudal = I.p.labels.cc.n_caudal;
    res.unitScale = I.k();
    res.poseEng = toMat4f(I.poseEngCur); res.poseCv = toMat4f(flipMat(I.k()) * I.poseEngCur);
    res.ok = true; finishRows(res, I.rowsE1p);
    I.last = Step::InitPose;
    res.seconds = secondsSince(t0);
    char b[256];
    std::snprintf(b, sizeof b, "s=%.5f (srcDiag=%.5f -> tgtDiag=%.5f)  a=%.4f  preset=%d  t_pos=(%.5f,%.5f,%.5f)",
                  res.prealignS, res.srcDiagMm, res.tgtDiagM, res.a, cfg.initRotPreset, res.initTPosM[0], res.initTPosM[1], res.initTPosM[2]);
    res.summary = b;
    return res;
}

ExportResult Stage2Session::exportStl(const std::string& outStlPath)
{
    const auto t0 = Clock::now();
    ExportResult res; res.stage = "E5";
    Impl& I = *impl_;
    if (!canRun(Step::Export)) { failStage(res, "initPose first", t0); return res; }
    std::string path = outStlPath, derr;
    if (path.empty()) {
        if (I.in.workDir.empty()) { failStage(res, "no output path (workDir empty)", t0); return res; }
        if (!makeDirsNoThrow(I.in.workDir, &derr)) { failStage(res, derr, t0); return res; }
        path = (fs::path(I.in.workDir) / "final.stl").string();
    } else if (!makeDirsNoThrow(fs::path(path).parent_path(), &derr)) { failStage(res, derr, t0); return res; }
    if (!exportTumorStl(I.st.organs, I.p.originalLiverDiagMm, path, I.cfg, &I.es)) { failStage(res, "tumor export failed: " + path, t0); return res; }
    I.stlPath = path; I.haveExport = true;
    ValidationReport rep;
    if (I.haveRef) evaluateE5(I.traj, I.es, I.ref, rep);
    res.stlPath = path; res.scaleNum = I.es.scaleNum; res.scaleDen = I.es.scaleDen; res.scale = I.es.scale; res.triangles = I.es.triangles;
    if (!I.in.refStl.empty()) {
        const StlDiff d = compareStl(I.in.refStl, path);
        if (!d.ok) { CheckRow c; c.stage = Stage::E5; c.name = "final.stl vs reference"; c.ref = "cannot read " + I.in.refStl; c.tolerance = "-"; c.skipped = true; rep.rows.push_back(c); }
        else {

            auto add = [&](const std::string& n, const std::string& r, const std::string& g, const std::string& tol, bool pass) {
                CheckRow c; c.stage = Stage::E5; c.name = n; c.ref = r; c.got = g; c.tolerance = tol; c.pass = pass; rep.rows.push_back(c); };
            add("stl triangles (ref vs ours)", std::to_string(d.trisA), std::to_string(d.trisB), "exact", d.trisA == d.trisB);
            add("stl max |dv| (mm)", "0", fmtF(d.maxAbs, 6), "exact (0)", d.trisA == d.trisB && d.maxAbs == 0.0f);
            add("stl bit-identical vertices", std::to_string(d.trisA * 3), std::to_string(d.exactEqual), "exact", d.trisA == d.trisB && d.exactEqual == d.trisA * 3);
            const StlBytes sb = compareStlBytes(I.in.refStl, path);
            add("stl file bytes identical", std::to_string(sb.sizeA) + " B", std::to_string(sb.sizeB) + " B, first diff at " + (sb.firstDiff < 0 ? std::string("none") : std::to_string(sb.firstDiff)),
                "exact", sb.ok && sb.firstDiff < 0 && sb.sizeA == sb.sizeB);
            res.haveRefStl = true; res.refTriangles = d.trisA; res.maxAbsDiff = d.maxAbs; res.exactVertices = d.exactEqual;
            res.bytesRef = sb.sizeA; res.bytesOurs = sb.sizeB; res.firstByteDiff = sb.firstDiff; res.bytesIdentical = sb.ok && sb.firstDiff < 0 && sb.sizeA == sb.sizeB;
        }
    }
    I.rowsE5 = rep.rows;
    res.ok = true; finishRows(res, I.rowsE5);
    I.last = Step::Export;
    res.seconds = secondsSince(t0);
    char b[256];
    std::snprintf(b, sizeof b, "SCALE=%.4f (num=%.5f den=%.5f)  triangles=%d", res.scale, res.scaleNum, res.scaleDen, res.triangles);
    res.summary = std::string(b) + (res.haveRefStl ? (res.bytesIdentical ? "  STL bytes identical to reference" : "  STL differs: max|dv|=" + fmtF(res.maxAbsDiff, 6) + " mm") : "");
    return res;
}

std::vector<LadderRow> Stage2Session::ladder() const
{
    const Impl& I = *impl_;
    std::vector<LadderRow> out;
    auto put = [&](const std::vector<CheckRow>& v, const char* forceStage) { for (const auto& r : v) { LadderRow o = toRow(r); if (forceStage) o.stage = forceStage; out.push_back(o); } };
    put(I.rowsIn, "IN"); put(I.rowsE0E1, nullptr); put(I.rowsE1p, nullptr); put(I.rowsE2, nullptr); put(I.rowsE3, nullptr);
    put(I.rowsE4, nullptr); put(I.rowsE5, nullptr); put(I.rowsE6, nullptr);
    std::stable_sort(out.begin(), out.end(), [](const LadderRow& x, const LadderRow& y) { return stageOrder(x.stage) < stageOrder(y.stage); });
    return out;
}

bool Stage2Session::targetCloud(CloudView& out) const
{
    const Impl& I = *impl_;
    if (!I.haveTarget || !I.p.target) return false;
    const float kk = I.k();
    const Cloud& c = *I.p.target;
    out.xyz.clear(); out.xyz.reserve(c.points.size() * 3);
    for (const Vec3& p : c.points) pushCv(out.xyz, p, kk);
    out.label = c.labels; if (out.label.size() != c.points.size()) out.label.assign(c.points.size(), kUnlabeled);
    out.boundaryDist = c.boundaryDist;
    return true;
}
bool Stage2Session::organs(OrganView& out) const
{
    const Impl& I = *impl_;
    if (!I.haveInit) return false;
    const float kk = I.k();
    out = OrganView();
    flatToCv(I.st.organs.liver().mVertices, kk, out.liverVerts);
    out.liverFaces = I.st.organs.liver().mIndices;
    out.liverLabels = I.st.organs.liverLabels;
    if (I.st.organs.present[TUMOR]) { flatToCv(I.st.organs.tumor().mVertices, kk, out.tumorVerts); out.tumorFaces = I.st.organs.tumor().mIndices; }
    out.liverCtVerts = I.organsRaw.liver().mVertices;
    if (I.organsRaw.present[TUMOR]) out.tumorCtVerts = I.organsRaw.tumor().mVertices;
    return true;
}
bool Stage2Session::correspondences(CorrSample& out, int maxPairs) const { return impl_->haveVox1 && impl_->buildCorr(out, maxPairs); }
Mat4f Stage2Session::poseEng() const { return toMat4f(impl_->poseEngCur); }
Mat4f Stage2Session::poseCv() const { return toMat4f(flipMat(impl_->k()) * impl_->poseEngCur); }
std::vector<SessionLine> Stage2Session::trajectory() const
{
    std::vector<SessionLine> v; for (const auto& b : impl_->traj) v.push_back(toLine(b)); return v;
}

}
}

namespace cmdr {
namespace bridge {

bool mmProblemFromStage2(const Stage2Session& s, mm::Problem& out, std::vector<uint32_t>* tumorFaces,
                         float sceneDiagM, std::string* err)
{
    out = mm::Problem();
    CloudView cloud; OrganView org;
    if (!s.targetCloud(cloud) || !s.organs(org)) { if (err) *err = "initPose first (target cloud / organs not available)"; return false; }
    const float a0 = s.scaleA();
    const float k  = s.unitScale();
    if (!(a0 > 0.0f) || !(k > 0.0f)) { if (err) *err = "scaleA / unitScale invalid"; return false; }
    const float f = a0 / k;
    out.cloudScale0 = a0;
    out.sceneDiagMm = (sceneDiagM > 0.0f) ? a0 * sceneDiagM : 0.0f;
    out.cloudXyz.resize(cloud.xyz.size());
    for (size_t i = 0; i < cloud.xyz.size(); ++i) out.cloudXyz[i] = cloud.xyz[i] * f;
    out.cloudLabel = cloud.label;
    out.modelXyz.resize(org.liverVerts.size());
    for (size_t i = 0; i < org.liverVerts.size(); ++i) out.modelXyz[i] = org.liverVerts[i] * f;
    out.modelLabel = org.liverLabels;
    if (!org.tumorVerts.empty()) {
        std::vector<float> t(org.tumorVerts.size());
        for (size_t i = 0; i < t.size(); ++i) t[i] = org.tumorVerts[i] * f;
        out.extraXyz.push_back(std::move(t));
        if (tumorFaces) *tumorFaces = org.tumorFaces;
    }
    const Mat4f pc = s.poseCv();
    for (int c = 0; c < 4; ++c) for (int r = 0; r < 3; ++r) out.pose0.at(r, c) = pc.at(r, c) * f;
    out.compat = mm::CompatTable::identity(kClasses);
    return true;
}

mm::Settings mmSettingsFromStage2(const Stage2Session& s)
{
    mm::Settings S;
    S.trialSeed = s.inputs().seed;
    S.fullRmseThreads = s.inputs().threads;
    return S;
}

bool runMmRefine(const mm::Problem& P, const mm::Settings& S, int sessions,
                 const std::function<void(const mm::SessionLine&)>& cb, std::atomic<bool>* cancel,
                 MmRefineResult& out, const std::string& stlPath, const std::vector<uint32_t>* tumorFaces, float originalLiverDiagMm)
{
    const auto t0 = Clock::now();
    out = MmRefineResult();
    try {
        mm::Engine E(P, S);
        if (!E.ok()) { out.err = E.error(); return false; }
        out.a0 = E.cloudScale0(); out.sceneDiagMm = E.sceneDiagMm();
        out.trajectory = E.run(sessions, cb, cancel);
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
    out.seconds = secondsSince(t0);
    return out.ok;
}

}
}

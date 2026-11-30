#include "engine/Target.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace cmdr {

bool loadDepthMetricBin(const std::string& path, DepthBin& out)
{
    return depthexport::loadDepthMetricBin(path, out);
}

bool loadMaskPng(const std::string& path, int& W, int& H, std::vector<uint8_t>& mask255)
{
    int ch = 0;
    unsigned char* raw = stbi_load(path.c_str(), &W, &H, &ch, 1);
    if (!raw) return false;
    mask255.resize((size_t)W * H);
    for (size_t i = 0; i < mask255.size(); ++i) mask255[i] = (raw[i] > 127) ? 255 : 0;
    stbi_image_free(raw);
    return true;
}

bool parseDatasetK(const std::string& path, Intrinsics& K)
{
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    std::getline(f, line);
    double fx, fy, cx, cy; int W, H;

    if (std::sscanf(line.c_str(), "%lf %lf %lf %lf %d %d", &fx, &fy, &cx, &cy, &W, &H) != 6 &&
        std::sscanf(line.c_str(), "%lf,%lf,%lf,%lf,%d,%d", &fx, &fy, &cx, &cy, &W, &H) != 6)
        return false;
    K = Intrinsics{};
    K.fx = (float)fx; K.fy = (float)fy; K.cx = (float)cx; K.cy = (float)cy;
    K.width = W; K.height = H;
    K.name = "dataset";
    return true;
}

bool loadIntrinsicsTxt(const std::string& path, Intrinsics& K)
{
    return Reg3DCustom::loadCameraIntrinsics(path, K);
}

namespace {

std::vector<uint8_t> dilateMaskLocal(const std::vector<uint8_t>& mask, int width, int height, int radius)
{
    if (radius <= 0) return mask;
    std::vector<uint8_t> tmp(mask.size(), 0), out(mask.size(), 0);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            uint8_t v = 0;
            int x0 = std::max(0, x - radius), x1 = std::min(width - 1, x + radius);
            for (int xx = x0; xx <= x1; ++xx)
                if (mask[y * width + xx]) { v = 255; break; }
            tmp[y * width + x] = v;
        }
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            uint8_t v = 0;
            int y0 = std::max(0, y - radius), y1 = std::min(height - 1, y + radius);
            for (int yy = y0; yy <= y1; ++yy)
                if (tmp[yy * width + x]) { v = 255; break; }
            out[y * width + x] = v;
        }
    return out;
}
}

Mesh exportDepthToObjRoundtrip(const DepthBin& depth, const std::vector<uint8_t>& mask255,
                               const Intrinsics& K, const std::string& outObjPath, const Config& cfg)
{

    objexp::ObjExportOptions o;
    o.projection     = objexp::Projection::PinholeMetric;
    o.intrinsics.fx  = K.fx; o.intrinsics.fy = K.fy;
    o.intrinsics.cx  = K.cx; o.intrinsics.cy = K.cy;
    o.depthScale     = 1.0f;
    o.flipY          = cfg.flipY;
    o.zMode          = objexp::ZMode::Metric;
    o.skirtThreshold = cfg.skirtThreshold;
    o.writeTexture   = false;
    img::Image rgb(depth.width, depth.height, 3);
    const std::vector<uint8_t> maskDil = dilateMaskLocal(mask255, depth.width, depth.height, cfg.maskDilate);
    if (!objexp::saveMaskedMeshObj(outObjPath, rgb, depth.depth, maskDil, o))
        throw std::runtime_error("saveMaskedMeshObj failed: " + outObjPath);
    return loadCanonicalObj(outObjPath);
}

Mesh loadCanonicalObj(const std::string& objPath)
{
    return mCutMesh().loadMeshFromFile(objPath.c_str());
}

CleanupStats meshCleanup(Mesh& screenMesh, const Config& cfg)
{
    return Reg3DCustom::cleanupOBJMesh(screenMesh, cfg.silhouetteCos, cfg.longEdgeMultiplier,
                                       cfg.degenerateAreaEps, cfg.componentMinRatio);
}

bool computeBoundaryMap(const std::string& maskPngPath, const Config& cfg, BoundaryMapStats* stats)
{
    g_maskKeepLargestOnly = cfg.maskKeepLargest;

    std::ostringstream cap;
    std::streambuf* old = std::cout.rdbuf(cap.rdbuf());
    const bool ok = loadMaskAndComputeBoundaryMap(maskPngPath);
    std::cout.rdbuf(old);
    std::cout << cap.str();
    if (!ok) return false;
    if (stats) {
        *stats = BoundaryMapStats{};
        stats->width  = g_boundaryDistMap.width;
        stats->height = g_boundaryDistMap.height;
        for (float d : g_boundaryDistMap.data)
            if (d == 0.0f) stats->boundaryPixels++;
        stats->keepLargestSkipped = !cfg.maskKeepLargest;

        {
            int W = 0, H = 0; std::vector<uint8_t> m;
            if (loadMaskPng(maskPngPath, W, H, m))
                for (uint8_t v : m) if (v) stats->foregroundPixels++;
        }
        std::istringstream is(cap.str());
        std::string line;
        while (std::getline(is, line)) {
            int n = 0;
            if (line.find("[MaskCleanup] hole fill:") != std::string::npos &&
                std::sscanf(line.c_str(), "[MaskCleanup] hole fill: %d", &n) == 1) stats->holeFilled = n;
            const size_t d = line.find("): dropped ");
            if (line.find("occupancy filter") != std::string::npos && d != std::string::npos &&
                std::sscanf(line.c_str() + d, "): dropped %d", &n) == 1) stats->occDropped = n;
        }
    }
    return true;
}

bool loadLabelMap(const std::string& labelPngPath, LabelMapStats* stats)
{
    if (!loadTargetLabelMap(labelPngPath)) return false;
    if (stats) {
        *stats = LabelMapStats{};
        for (uint8_t v : g_targetLabelMap.data) {
            if (v < kNumClasses) stats->counts[v]++; else stats->unlabeled++;
        }
    }
    return true;
}

std::shared_ptr<Cloud> extractTarget(Mesh& screenMesh, const Intrinsics& Kobj,
                                     const Config& cfg, ExtractStats* stats)
{
    if (screenMesh.mNormals.size() != screenMesh.mVertices.size())
        Reg3DCustom::computeVertexNormalsFromFaces(screenMesh);
    return Reg3DCustom::extractTargetFromOBJ(screenMesh, Kobj, cfg.ySign, cfg.zNear, cfg.zFar, stats);
}

void mirrorX(Mesh& screenMesh, Cloud& cloud)
{
    Reg3DCustom::mirrorMeshAndCloudX(screenMesh, cloud);
}

float sceneDiag(const Mesh& mirroredScreenMesh, const Config& cfg)
{
    return std::max(Reg3DCustom::computeMeshDiag(mirroredScreenMesh), cfg.sceneDiagMin);
}

Aabb computeAabb(const std::vector<float>& verts)
{

    Aabb a;
    const int nV = (int)(verts.size() / 3);
    Vec3 mn( FLT_MAX,  FLT_MAX,  FLT_MAX);
    Vec3 mx(-FLT_MAX, -FLT_MAX, -FLT_MAX);
    Vec3 sum_all(0.0f);
    for (int i = 0; i < nV; i++) {
        Vec3 p(verts[i*3], verts[i*3+1], verts[i*3+2]);
        mn = glm::min(mn, p);
        mx = glm::max(mx, p);
        sum_all += p;
    }
    a.mn = mn; a.mx = mx;
    a.center = 0.5f * (mn + mx);
    a.mean   = (nV > 0) ? sum_all / (float)nV : Vec3(0.0f);
    a.diag   = glm::length(mx - mn);
    a.n      = nV;
    a.valid  = (nV >= 3) && (a.diag > 1e-9f);
    return a;
}

void labelHistogram(const std::vector<uint8_t>& labels, std::array<int, kNumClasses>& counts, int& unlabeled)
{
    counts.fill(0); unlabeled = 0;
    for (uint8_t v : labels) { if (v < kNumClasses) counts[v]++; else unlabeled++; }
}

bool loadOrgans(const std::string& modelDir, OrganSet& out, float& originalLiverDiagMm, std::string* err, const std::vector<uint8_t>* labelsOverride, const std::string& tumorOverride, bool noTumor)
{
    static const char* kNames[kNumOrgans] = { "liver.obj", "portal.obj", "vein.obj", "tumor.obj", "segment.obj", "gb.obj" };
    std::string dir = modelDir;
    if (!dir.empty() && dir.back() != '/' && dir.back() != '\\') dir += '/';
    for (int i = 0; i < kNumOrgans; ++i) {
        if (noTumor && i == TUMOR) { out.mesh[i] = Mesh(); out.present[i] = false; continue; }
        out.mesh[i]    = mCutMesh().loadMeshFromFile((dir + kNames[i]).c_str());
        out.present[i] = !out.mesh[i].mVertices.empty();
    }
    if (!out.present[LIVER]) { if (err) *err = "liver.obj missing in " + dir; return false; }
    originalLiverDiagMm = computeAabb(out.liver().mVertices).diag;

    if (!tumorOverride.empty()) { out.mesh[TUMOR] = mCutMesh().loadMeshFromFile(tumorOverride.c_str()); out.present[TUMOR] = !out.mesh[TUMOR].mVertices.empty(); }
    if (labelsOverride && !labelsOverride->empty()) {
        const size_t nV0 = out.liver().mVertices.size() / 3;
        if (labelsOverride->size() != nV0) { if (err) *err = "labels_region size " + std::to_string(labelsOverride->size()) + " != liver verts " + std::to_string(nV0); return false; }
        out.liverLabels = *labelsOverride;
        return true;
    }

    std::ifstream f(dir + "liver_labels.txt");
    if (!f) { if (err) *err = "liver_labels.txt missing in " + dir; return false; }
    std::vector<uint8_t> lab;
    std::string line; long bad = 0;
    while (std::getline(f, line)) {
        size_t a = line.find_first_not_of(" \t\r\n");
        if (a == std::string::npos || line[a] == '#') continue;
        char* end = nullptr;
        long v = std::strtol(line.c_str() + a, &end, 10);
        if (end == line.c_str() + a || v < 0 || v >= kNumClasses) { bad++; continue; }
        lab.push_back((uint8_t)v);
    }
    const size_t nV = out.liver().mVertices.size() / 3;
    if (bad || lab.size() != nV) {
        if (err) *err = "liver_labels.txt rejected (bad=" + std::to_string(bad) + ", n=" + std::to_string(lab.size()) + ", verts=" + std::to_string(nV) + ")";
        return false;
    }
    out.liverLabels = std::move(lab);
    return true;
}

Mat4 prealign(OrganSet& organs, const Mesh& mirroredScreenMesh, const Config& cfg, PrealignStats* stats)
{
    std::vector<mCutMesh*> sources;
    for (int i = 0; i < kNumOrgans; ++i) sources.push_back(organs.present[i] ? &organs.mesh[i] : nullptr);
    if (stats) {
        stats->srcDiag = Reg3DCustom::computeMeshDiag(organs.liver());
        stats->tgtDiag = Reg3DCustom::computeMeshDiag(mirroredScreenMesh);
        float s = stats->tgtDiag / stats->srcDiag;
        if (std::abs(s - 1.0f) < cfg.prealignMinScaleChange) s = 1.0f;
        stats->s = s;
        Vec3 sc(0.0f); int valid = 0;
        for (auto* m : sources) if (m && !m->mVertices.empty()) { sc += Reg3DCustom::computeMeshCenter(*m); valid++; }
        stats->srcCenter = (valid > 0) ? sc / (float)valid : Vec3(0.0f);
        stats->tgtCenter = Reg3DCustom::computeMeshCenter(mirroredScreenMesh);
    }
    Mat4 T = Reg3DCustom::prealignSourceToTarget(sources, mirroredScreenMesh, cfg.prealignMinScaleChange);
    if (stats) stats->T = T;
    return T;
}

OrganSnapshot snapshotOrgans(const OrganSet& organs)
{
    OrganSnapshot s;
    for (int i = 0; i < kNumOrgans; ++i) { s.vertices[i] = organs.mesh[i].mVertices; s.normals[i] = organs.mesh[i].mNormals; }
    return s;
}

void restoreOrgans(OrganSet& organs, const OrganSnapshot& snap)
{
    for (int i = 0; i < kNumOrgans; ++i) { organs.mesh[i].mVertices = snap.vertices[i]; organs.mesh[i].mNormals = snap.normals[i]; }
}

GeometricLabels geometricLabels(const Mesh& prealignedLiver, float originalLiverDiagMm, const Config& cfg)
{
    GeometricLabels g;
    g.region = LiverRegionLabel::labelVertices(prealignedLiver, cfg.rimTargetMm, cfg.regionSmoothIters, originalLiverDiagMm);
    g.lr     = LiverLeftRightLabel::labelVertices(prealignedLiver, cfg.lrPureFrac, cfg.lrFullFrac, cfg.lrFlipManual);
    g.cc     = LiverCranioCaudalLabel::labelVertices(prealignedLiver, g.region, g.lr, cfg.ccFlipManual);
    return g;
}

InitRotationResult applyInitRotationPreset(OrganSet& organs, const OrganSnapshot& initial,
                                           const GeometricLabels& labels, const Aabb& targetAabb,
                                           const Config& cfg)
{

    if (cfg.quadrantMask != LiverLeftRightLabel::QUAD_ALL)
        throw std::logic_error("applyInitRotationPreset: only QUAD_ALL (0x0F) is supported");

    restoreOrgans(organs, initial);
    if (!organs.present[LIVER] || organs.liver().mVertices.empty())
        throw std::runtime_error("applyInitRotationPreset: liver unavailable");
    if (!labels.lr.valid() || !labels.cc.valid())
        throw std::runtime_error("applyInitRotationPreset: LR/CC labels invalid (identity in AAA, not reproduced)");

    const auto preset = static_cast<RegistrationData::InitRotPreset>(cfg.initRotPreset);
    InitRotationResult r;

    r.centroid = computeMeshCentroidFromVertices(organs.liver().mVertices);

    const Aabb srcFull = computeAabb(initial.vertices[LIVER]);

    float     scale_factor = 1.0f;
    glm::vec3 t_pos(0.0f);
    const std::vector<float>& V0 = initial.vertices[LIVER];
    if (srcFull.valid && targetAabb.valid && srcFull.diag > 1e-9f && !V0.empty()) {
        scale_factor = 1.0f;
        const glm::mat4 M_rot = getPresetRotation(preset, r.centroid, labels.lr.d_lr, labels.cc.d_cc,
                                                  1.0f, glm::vec3(0.0f));
        const int nV = (int)(V0.size() / 3);
        glm::vec3 new_mn( FLT_MAX,  FLT_MAX,  FLT_MAX);
        glm::vec3 new_mx(-FLT_MAX, -FLT_MAX, -FLT_MAX);
        int n_used = 0;
        for (int i = 0; i < nV; i++) {
            glm::vec3 p0(V0[i*3], V0[i*3+1], V0[i*3+2]);
            glm::vec3 q  = glm::vec3(M_rot * glm::vec4(p0, 1.0f));
            new_mn = glm::min(new_mn, q);
            new_mx = glm::max(new_mx, q);
            n_used++;
        }
        if (n_used > 0) {
            r.rotatedAabb.mn     = new_mn;
            r.rotatedAabb.mx     = new_mx;
            r.rotatedAabb.center = 0.5f * (new_mn + new_mx);
            r.rotatedAabb.diag   = glm::length(new_mx - new_mn);
            r.rotatedAabb.n      = n_used;
            r.rotatedAabb.valid  = true;
            glm::vec3 src_rotated_scaled = (r.rotatedAabb.center - r.centroid) * scale_factor + r.centroid;
            t_pos = targetAabb.center - src_rotated_scaled;
        } else {
            std::cerr << "[InitRot] rotated AABB: no vertices used; falling back to t_pos=0" << std::endl;
        }
    } else {
        std::cerr << "[InitRot] AABB invalid (src.valid=" << srcFull.valid << " tgt_full.valid=" << targetAabb.valid
                  << "); falling back to scale=1, no translation." << std::endl;
    }
    r.scale = scale_factor;
    r.tPos  = t_pos;

    char buf[512];
    std::snprintf(buf, sizeof(buf),
        "[InitRot/PreApply] BEFORE transform:\n"
        "    centroid (rotation pivot) = (%.5f,%.5f,%.5f)\n"
        "    src_subset.center (orig AABB midpoint) = (%.5f,%.5f,%.5f)  diag=%.5f\n"
        "    rotated AABB (real vertices, n=%d): min=(%.5f,%.5f,%.5f)  max=(%.5f,%.5f,%.5f)  center=(%.5f,%.5f,%.5f)\n"
        "    target_full.center = (%.5f,%.5f,%.5f)  diag=%.5f\n"
        "    computed: scale=%.5f  t_pos=(%.5f,%.5f,%.5f)",
        r.centroid.x, r.centroid.y, r.centroid.z,
        srcFull.center.x, srcFull.center.y, srcFull.center.z, srcFull.diag,
        r.rotatedAabb.n, r.rotatedAabb.mn.x, r.rotatedAabb.mn.y, r.rotatedAabb.mn.z,
        r.rotatedAabb.mx.x, r.rotatedAabb.mx.y, r.rotatedAabb.mx.z,
        r.rotatedAabb.center.x, r.rotatedAabb.center.y, r.rotatedAabb.center.z,
        targetAabb.center.x, targetAabb.center.y, targetAabb.center.z, targetAabb.diag,
        scale_factor, t_pos.x, t_pos.y, t_pos.z);
    std::cout << buf << std::endl;

    r.R = getPresetRotation(preset, r.centroid, labels.lr.d_lr, labels.cc.d_cc, scale_factor, t_pos);
    for (int i = 0; i < kNumOrgans; ++i)
        if (organs.present[i])
            applyMatrixToMeshVerticesAndNormals(&organs.mesh[i], r.R);

    std::snprintf(buf, sizeof(buf),
        "[InitRot] applied: preset=%s  mask=Q:ALL (0xf)  scale=%.5f  t_pos=(%.5f,%.5f,%.5f)  d_lr=[%.5f,%.5f,%.5f]  d_cc=[%.5f,%.5f,%.5f]",
        RegistrationData::presetName(preset), scale_factor, t_pos.x, t_pos.y, t_pos.z,
        labels.lr.d_lr.x, labels.lr.d_lr.y, labels.lr.d_lr.z, labels.cc.d_cc.x, labels.cc.d_cc.y, labels.cc.d_cc.z);
    std::cout << buf << std::endl;

    {
        const Aabb post = computeAabb(organs.liver().mVertices);
        const glm::vec3 err = post.center - targetAabb.center;
        const float err_dist = glm::length(err);
        std::snprintf(buf, sizeof(buf),
            "[InitRot/PostApply] post-transform AABB center = (%.5f,%.5f,%.5f)  error vector = (%.5f,%.5f,%.5f)  |err|=%.5f%s",
            post.center.x, post.center.y, post.center.z, err.x, err.y, err.z, err_dist,
            err_dist < 1e-4f ? "  [OK: subset AABB center == target center]" : "  [WARN: mismatch]");
        std::cout << buf << std::endl;
    }
    return r;
}

std::vector<Vec3> toVec3(const std::vector<float>& flat)
{
    std::vector<Vec3> v;
    v.reserve(flat.size() / 3);
    for (size_t i = 0; i + 2 < flat.size(); i += 3) v.emplace_back(flat[i], flat[i+1], flat[i+2]);
    return v;
}

VoxelSession voxelizeSession(const std::vector<Vec3>& liverVerts, const std::vector<Vec3>& targetPoints,
                             const std::vector<uint8_t>& liverLabels, const std::vector<uint8_t>& targetLabels,
                             float sceneDiag, const Config& cfg)
{
    VoxelSession s;
    const float srcVoxel = (cfg.srcVoxelRatio > 0.0f) ? (cfg.srcVoxelRatio * sceneDiag) : 0.0f;
    const float tgtVoxel = (cfg.tgtVoxelRatio > 0.0f) ? (cfg.tgtVoxelRatio * sceneDiag) : 0.0f;
    s.voxelSize = srcVoxel;
    CmaesRefine::voxel_downsample_v3(liverVerts,   srcVoxel, s.srcVoxel);
    CmaesRefine::voxel_downsample_v3(targetPoints, tgtVoxel, s.tgtVoxel);
    s.voxelToOrig  = CmaesRefineV3R::build_voxel_to_orig(liverVerts, s.srcVoxel);
    s.labSrcVoxel  = CmaesRefineV3R::derive_label_src_voxel(liverLabels, s.voxelToOrig);
    s.labTgtVoxel  = CmaesRefineV3R::derive_label_tgt_voxel(targetPoints, targetLabels, s.tgtVoxel);

    s.subsetIdxVoxel = CmaesRefineV3R::filter_by_quadrant(s.voxelToOrig, {}, {}, cfg.quadrantMask);

    bool srcHas[kNumClasses] = {false};
    for (int vi : s.subsetIdxVoxel) {
        const uint8_t c = s.labSrcVoxel[(size_t)vi];
        if (c < kNumClasses && ((cfg.labelParticipate >> c) & 1u)) srcHas[c] = true;
    }
    for (uint8_t v : s.labTgtVoxel) {
        if (v >= kNumClasses) { s.gateDropUnlabelled++; continue; }
        if (!((cfg.labelParticipate >> v) & 1u) || !srcHas[v]) { s.gateDropNoSrcClass++; continue; }
        s.gateKeep++;
    }
    labelHistogram(s.labSrcVoxel, s.srcHist, s.srcUnlabeled);
    labelHistogram(s.labTgtVoxel, s.tgtHist, s.tgtUnlabeled);
    return s;
}

namespace {

namespace fs = std::filesystem;

using Toks = std::vector<std::string>;

bool parseHist(const std::string& line, size_t from, std::array<int, kNumClasses>& counts, int& unlabeled)
{
    counts.fill(0); unlabeled = 0;
    bool found = false;
    std::istringstream is(line.substr(from));
    std::string tok;
    while (is >> tok) {
        const size_t c = tok.find(':');
        if (c == std::string::npos) continue;
        const std::string k = tok.substr(0, c), v = tok.substr(c + 1);
        if (k.size() == 1 && k[0] >= '0' && k[0] < '0' + kNumClasses) { counts[k[0] - '0'] = std::atoi(v.c_str()); found = true; }
        else if (k == "unlabeled" || k == "unlab") { unlabeled = std::atoi(v.c_str()); found = true; }
    }
    return found;
}

float tolPrinted(const std::string& tok)
{
    if (tok.find_first_of("eE") != std::string::npos) return 0.0f;
    const size_t d = tok.find('.');
    const int decimals = (d == std::string::npos) ? 0 : (int)(tok.size() - d - 1);
    return 0.6f * std::pow(10.0f, (float)-decimals);
}

std::string f5(float v, int prec = 5) { char b[64]; std::snprintf(b, sizeof(b), "%.*f", prec, v); return b; }
std::string v5(const Vec3& v, int prec = 5) { return "(" + f5(v.x, prec) + "," + f5(v.y, prec) + "," + f5(v.z, prec) + ")"; }
std::string histStr(const std::array<int, kNumClasses>& h, int u)
{
    std::string s;
    for (int c = 0; c < kNumClasses; ++c) s += std::to_string(c) + ":" + std::to_string(h[c]) + " ";
    return s + "u:" + std::to_string(u);
}

struct Rep {
    SelfTestReport& r;
    void add(const char* stage, const std::string& name, const std::string& ref, const std::string& got, const std::string& tol, bool pass) {
        SelfTestItem it; it.stage = stage; it.name = name; it.ref = ref; it.got = got; it.tolerance = tol; it.pass = pass; r.items.push_back(it);
    }
    void skip(const char* stage, const std::string& name, const std::string& got) {
        SelfTestItem it; it.stage = stage; it.name = name; it.ref = "(absent)"; it.got = got; it.tolerance = "-"; it.skipped = true; r.items.push_back(it);
    }
    void I(const char* stage, const std::string& name, const Toks& toks, size_t k, long long got) {
        if (k >= toks.size()) { skip(stage, name, std::to_string(got)); return; }
        const long long ref = std::atoll(toks[k].c_str());
        add(stage, name, std::to_string(ref), std::to_string(got), "exact", ref == got);
    }
    void F(const char* stage, const std::string& name, const Toks& toks, size_t k, float got) {
        if (k >= toks.size()) { skip(stage, name, f5(got, 7)); return; }
        const float ref = (float)std::atof(toks[k].c_str());
        float tol = tolPrinted(toks[k]);
        std::string tolS;
        if (tol <= 0.0f) { tol = 1e-5f * std::fabs(ref); tolS = "rel 1e-5"; } else { tolS = "abs " + f5(tol, 7) + " (printed)"; }
        add(stage, name, toks[k], f5(got, 7), tolS, std::fabs(ref - got) <= tol);
    }
    void V(const char* stage, const std::string& name, const Toks& toks, const Vec3& got) {
        if (toks.size() < 3) { skip(stage, name, v5(got)); return; }
        bool ok = true; std::string refS = "(";
        for (int c = 0; c < 3; ++c) {
            const float ref = (float)std::atof(toks[c].c_str());
            ok &= std::fabs(ref - got[c]) <= tolPrinted(toks[c]);
            refS += toks[c] + (c < 2 ? "," : ")");
        }
        add(stage, name, refS, v5(got), "abs (printed)", ok);
    }
    void H(const char* stage, const std::string& name, const std::string* line, const char* key,
           const std::array<int, kNumClasses>& got, int gotUnlab) {
        std::array<int, kNumClasses> ref{}; int refU = 0; bool found = false;
        if (line) { const size_t p = line->find(key); if (p != std::string::npos) found = parseHist(*line, p + std::strlen(key), ref, refU); }
        if (!found) { skip(stage, name, histStr(got, gotUnlab)); return; }
        add(stage, name, histStr(ref, refU), histStr(got, gotUnlab), "exact", (ref == got) && (refU == gotUnlab));
    }
};

}

bool applyBatchLineToConfig(const std::string& refLogPath, Config& cfg, std::string* summary)
{
    std::ifstream f(refLogPath);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("[Batch] patient=", 0) != 0) continue;
        int    orient = cfg.initRotPreset, maskIslands = cfg.maskKeepLargest ? 0 : 1; unsigned quad = cfg.quadrantMask;
        float  compRatio = cfg.componentMinRatio, degenEps = cfg.degenerateAreaEps, zNear = cfg.zNear, zFar = cfg.zFar;
        auto get = [&](const char* key, const char* fmt, void* dst) {
            const size_t p = line.find(key);
            if (p != std::string::npos) std::sscanf(line.c_str() + p + std::strlen(key), fmt, dst);
        };
        get(" orient=", "%d", &orient); get(" quad=0x", "%x", &quad); get(" compRatio=", "%f", &compRatio);
        get(" maskIslands=", "%d", &maskIslands); get(" degenEps=", "%f", &degenEps); get(" zNear=", "%f", &zNear); get(" zFar=", "%f", &zFar);
        cfg.initRotPreset     = orient;
        cfg.quadrantMask      = (uint8_t)quad;
        cfg.componentMinRatio = compRatio;
        cfg.maskKeepLargest   = (maskIslands == 0);
        cfg.degenerateAreaEps = degenEps;
        cfg.zNear = zNear; cfg.zFar = zFar;
        if (summary) {
            std::ostringstream o;
            o << "orient=" << orient << " (" << RegistrationData::presetName((RegistrationData::InitRotPreset)orient) << ")"
              << " quad=0x" << std::hex << quad << std::dec << " compRatio=" << compRatio
              << " maskIslands=" << maskIslands << " degenEps=" << degenEps << " zNear=" << zNear << " zFar=" << zFar;
            *summary = o.str();
        }
        return true;
    }
    return false;
}

int SelfTestReport::failures() const { int n = 0; for (const auto& i : items) if (!i.skipped && !i.pass) ++n; return n; }
int SelfTestReport::passes()   const { int n = 0; for (const auto& i : items) if (!i.skipped &&  i.pass) ++n; return n; }

}

#include "engine/Validate.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <random>
#include <omp.h>

namespace fs = std::filesystem;

namespace cmdr {

static bool parseStage(const std::string& s, Stage& out)
{
    if (s == "E0") out = Stage::E0; else if (s == "E1") out = Stage::E1; else if (s == "E1p" || s == "E1'") out = Stage::E1p;
    else if (s == "E2") out = Stage::E2; else if (s == "E3") out = Stage::E3; else if (s == "E4") out = Stage::E4;
    else if (s == "E5") out = Stage::E5; else if (s == "E6") out = Stage::E6; else return false;
    return true;
}

bool parseArgs(int argc, char** argv, ValidateArgs& a, std::string& err)
{
    bool haveValidate = false;
    int  presetOverride = -1;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto next = [&](std::string& dst) { if (i + 1 >= argc) { err = "missing value for " + k; return false; } dst = argv[++i]; return true; };
        std::string v;
        if (k == "--validate") {
            if (i + 3 >= argc) { err = "--validate needs <pt> <frame> <seed>"; return false; }
            a.patient = argv[++i]; a.frame = std::atoi(argv[++i]); a.seed = (uint32_t)std::strtoul(argv[++i], nullptr, 10);
            haveValidate = true;
        }
        else if (k == "--scratch") { if (!next(v)) return false; a.scratchDir = v; }
        else if (k == "--dataset") { if (!next(v)) return false; a.datasetDir = v; }
        else if (k == "--reflog")  { if (!next(v)) return false; a.refLog = v; }
        else if (k == "--refstl")  { if (!next(v)) return false; a.refStl = v; }
        else if (k == "--out")     { if (!next(v)) return false; a.outDir = v; }
        else if (k == "--until")   { if (!next(v)) return false; if (!parseStage(v, a.until)) { err = "bad --until " + v; return false; } }
        else if (k == "--threads") { if (!next(v)) return false; a.threads = std::atoi(v.c_str()); }
        else if (k == "--sessions"){ if (!next(v)) return false; a.cfg.ctrlGCount = std::atoi(v.c_str()); }
        else if (k == "--preset")  { if (!next(v)) return false; presetOverride = std::atoi(v.c_str()); }
        else if (k == "--e6")      a.e6 = true;
        else if (k == "--e6-poses"){ if (!next(v)) return false; a.e6Poses = std::atoi(v.c_str()); }
        else if (k == "--regen-obj") a.useArchivedObj = false;
        else if (k == "--verbatim-driver") a.verbatimDriver = true;
        else if (k == "--verbatim-run") setRunOneImpl(1);
        else { err = "unknown argument " + k; return false; }
    }
    if (!haveValidate) { err = "--validate is required"; return false; }
    if (a.scratchDir.empty() || a.datasetDir.empty() || a.outDir.empty()) { err = "--scratch/--dataset/--out are required"; return false; }
    a.cfg.trialSeed = a.seed;
    if (a.threads > 0) a.cfg.fullRmseThreads = a.threads;

    if (!a.refLog.empty()) {
        std::string summary;
        if (applyBatchLineToConfig(a.refLog, a.cfg, &summary)) std::cout << "[Validate] recorded flags from reflog: " << summary << std::endl;
        else std::cout << "[Validate] warning: no \"[Batch] patient=\" line in the reflog; using Config defaults (orient=" << a.cfg.initRotPreset << ")" << std::endl;
    }
    if (presetOverride >= 0) { a.cfg.initRotPreset = presetOverride; std::cout << "[Validate] --preset " << presetOverride << " overrides the reflog" << std::endl; }
    return true;
}

namespace {

bool vec3After(const std::string& line, const char* key, Vec3& v)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return false;
    float x, y, z;
    if (std::sscanf(line.c_str() + pos + std::strlen(key), "%f%*[, ]%f%*[, ]%f", &x, &y, &z) != 3) return false;
    v = Vec3(x, y, z);
    return true;
}
bool floatAfter(const std::string& line, const char* key, float& f)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return false;
    return std::sscanf(line.c_str() + pos + std::strlen(key), "%f", &f) == 1;
}
bool intAfter(const std::string& line, const char* key, int& n)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return false;
    return std::sscanf(line.c_str() + pos + std::strlen(key), "%d", &n) == 1;
}
bool uintAfter(const std::string& line, const char* key, uint32_t& n)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return false;
    unsigned u;
    if (std::sscanf(line.c_str() + pos + std::strlen(key), "%u", &u) != 1) return false;
    n = u; return true;
}
std::string trimLeft(const std::string& s)
{
    const size_t p = s.find_first_not_of(" \t");
    return p == std::string::npos ? std::string() : s.substr(p);
}

int histAfter(const std::string& line, const char* key, std::array<int, kNumClasses>& hist)
{
    const size_t pos = line.find(key);
    if (pos == std::string::npos) return 0;
    const char* s = line.c_str() + pos + std::strlen(key);
    int parsed = 0;
    for (int c = 0; c < kNumClasses; ++c) {
        char tag[8]; std::snprintf(tag, sizeof(tag), "%d:", c);
        const char* q = std::strstr(s, tag);
        if (!q) continue;

        if (q != s && q[-1] != ' ') { continue; }
        int n; if (std::sscanf(q + 2, "%d", &n) == 1) { hist[c] = n; ++parsed; }
    }
    return parsed;
}

}

bool parseReferenceLog(const std::string& path, ReferenceLog& ref, std::string& err)
{
    std::ifstream f(path);
    if (!f) { err = "cannot open reference log " + path; return false; }
    ref.path = path;
    std::string line;
    int      session = 0;
    bool     haveSeeds = false; uint32_t pendOuter = 0, pendBase = 0;
    bool     doneSeen1 = false;
    bool     haveVoxelSize = false, haveSrcHist = false, haveTgtHist = false, haveSrcVox = false, haveTgtVox = false;
    bool     haveGate = false, haveSubset = false, haveStart = false, haveBestFull1 = false, haveLabelLine = false;
    int      lastMetricsMatched = 0;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string t = trimLeft(line);

        if (t.rfind("[MeshLoad] ", 0) == 0 && t.find("pc_metric_pinhole_masked.obj") != std::string::npos) {
            int v, fc; if (std::sscanf(t.c_str() + t.find("V:"), "V:%d F:%d", &v, &fc) == 2) { ref.objVerts = v; ref.objFaces = fc; }
        } else if (t.rfind("[MeshCleanup] triangles ", 0) == 0) {
            int a, b; if (std::sscanf(t.c_str(), "[MeshCleanup] triangles %d -> %d", &a, &b) == 2) ref.cleanTrisAfter = b;
            const size_t vp = t.find("vertices ");
            if (vp != std::string::npos && std::sscanf(t.c_str() + vp, "vertices %d -> %d", &a, &b) == 2) ref.cleanVertsAfter = b;
        } else if (t.rfind("[MeshCleanup]   degenerate", 0) == 0) {
            intAfter(t, ": ", ref.cleanDegenerate);
        } else if (t.rfind("[MeshCleanup]   silhouette", 0) == 0) {
            intAfter(t, ": ", ref.cleanSilhouette);
        } else if (t.rfind("[MaskCleanup] occupancy filter", 0) == 0) {
            intAfter(t, "dropped ", ref.occDropped);
        } else if (t.rfind("[Boundary] Map computed:", 0) == 0) {
            intAfter(t, "boundary_pixels=", ref.boundaryPixels);
        } else if (t.rfind("[extractTargetFromOBJ] kept=", 0) == 0) {
            std::sscanf(t.c_str(), "[extractTargetFromOBJ] kept=%d  z_filtered=%d  out_of_frame=%d  out_of_mask=%d  (total=%d",
                        &ref.kept, &ref.zFiltered, &ref.outOfFrame, &ref.outOfMask, &ref.total);
        } else if (t.rfind("[TargetAABB] full :", 0) == 0) {
            vec3After(t, "c_aabb=(", ref.targetCenter); floatAfter(t, "diag=", ref.targetDiag);
        } else if (t.rfind("[SourceAABB] full :", 0) == 0) {
            vec3After(t, "c_aabb=(", ref.sourceAabbCenter); floatAfter(t, "diag=", ref.sourceAabbDiag);
        }

        else if (t.rfind("[prealignSourceToTarget] s=", 0) == 0) {
            std::sscanf(t.c_str(), "[prealignSourceToTarget] s=%f  (srcDiag=%f -> tgtDiag=%f)", &ref.prealignS, &ref.srcDiagMm, &ref.tgtDiag);
            vec3After(t, "srcCenter=(", ref.srcCenter); vec3After(t, "tgtCenter=(", ref.tgtCenter);
        } else if (t.rfind("[ManualLabel] loaded", 0) == 0 && t.find("n=") != std::string::npos) {
            histAfter(t, "n=", ref.liverLabelHist);
        } else if (t.rfind("[Region] core=", 0) == 0) {
            std::sscanf(t.c_str(), "[Region] core=%d  rim=%d  post=%d", &ref.regionCore, &ref.regionRim, &ref.regionPost);
        } else if (t.rfind("[LR] vertex counts:", 0) == 0) {
            std::sscanf(t.c_str(), "[LR] vertex counts: PURE_R=%d  BOUNDARY=%d  PURE_L=%d", &ref.lrPureR, &ref.lrBoundary, &ref.lrPureL);
        } else if (t.rfind("[CC] cranial=", 0) == 0) {
            std::sscanf(t.c_str(), "[CC] cranial=%d  caudal=%d", &ref.ccCranial, &ref.ccCaudal);
        } else if (t.rfind("[InitRot] applied:", 0) == 0) {
            vec3After(t, "d_lr=[", ref.dLr); vec3After(t, "d_cc=[", ref.dCc);
        } else if (t.rfind("centroid (rotation pivot) = (", 0) == 0) {
            vec3After(t, "= (", ref.initCentroid);
        } else if (t.rfind("computed: scale=", 0) == 0) {
            vec3After(t, "t_pos=(", ref.initTPos);
        }

        else if (t.rfind("src 0:", 0) == 0 && !haveLabelLine) {

            std::array<int, kNumClasses> h{}; if (histAfter(t, "src ", h) == kNumClasses && ref.liverLabelHist[0] == 0) ref.liverLabelHist = h;
        } else if (t.rfind("tgt 0:", 0) == 0 && !haveLabelLine) {
            if (histAfter(t, "tgt ", ref.labelHist) == kNumClasses) { intAfter(t, "unlabeled:", ref.labelUnlabeled); haveLabelLine = true; }
        } else if (t.rfind("[Custom] VoxelDownSample:", 0) == 0 && !haveVoxelSize) {
            if (floatAfter(t, "(voxel=", ref.voxelSize)) haveVoxelSize = true;
        } else if (t.rfind("[V3R session/Time] voxel src (", 0) == 0) {
            int from, to;
            if (std::sscanf(t.c_str(), "[V3R session/Time] voxel src (%d->%d)", &from, &to) == 2) {
                ref.srcVoxelsPerSession.push_back(to);
                if (!haveSrcVox) { ref.srcVoxels = to; haveSrcVox = true; }
            }
        } else if (t.rfind("[V3R session/Time] voxel tgt (", 0) == 0 && !haveTgtVox) {
            int from, to;
            if (std::sscanf(t.c_str(), "[V3R session/Time] voxel tgt (%d->%d)", &from, &to) == 2) { ref.tgtVoxels = to; haveTgtVox = true; }
        } else if (t.rfind("src(voxel) 0:", 0) == 0 && !haveSrcHist) {
            if (histAfter(t, "src(voxel) ", ref.srcVoxelHist) == kNumClasses) haveSrcHist = true;
        } else if (t.rfind("tgt(voxel) 0:", 0) == 0 && !haveTgtHist) {
            if (histAfter(t, "tgt(voxel) ", ref.tgtVoxelHist) == kNumClasses) haveTgtHist = true;
        } else if (t.rfind("[V3R-W] HARD GATE budget:", 0) == 0 && !haveGate) {
            if (std::sscanf(t.c_str(), "[V3R-W] HARD GATE budget: keep=%d  drop_unlabelled=%d  drop_no_src_class=%d",
                            &ref.gateKeep, &ref.gateDropUnlab, &ref.gateDropNoSrc) == 3) haveGate = true;
        } else if (t.rfind("[V3R] quadrant_mask=", 0) == 0 && !haveSubset) {
            if (intAfter(t, "subset_size=", ref.subsetSize)) haveSubset = true;
        }

        else if (t.rfind("[Ctrl+G] start RMSE=", 0) == 0 && !haveStart) {
            if (std::sscanf(t.c_str(), "[Ctrl+G] start RMSE=%f  init_matched=%d", &ref.rmseBefore1, &ref.initMatched1) == 2) haveStart = true;
        } else if (t.rfind("[V3R] Run ", 0) == 0 && session == 0) {
            int k = 0;
            if (t.find("/10") != std::string::npos) {
                if (std::sscanf(t.c_str(), "[V3R] Run %d/10", &k) == 1 && k >= 1 && k <= kNumStarts) {
                    RefRun& r = ref.runs1[k - 1];
                    r.isLocal = (t.find("Local") != std::string::npos);
                    float s0 = 0.0f; if (floatAfter(t, "sigma0=", s0)) r.sigma0 = s0;
                    uintAfter(t, "cma_seed=", r.cmaSeed);
                }
            } else if (t.find("inner=") != std::string::npos && t.find("gens=") != std::string::npos) {
                float inner; int gens;
                if (std::sscanf(t.c_str(), "[V3R] Run %d  inner=%f  gens=%d", &k, &inner, &gens) == 3 && k >= 1 && k <= kNumStarts) {
                    RefRun& r = ref.runs1[k - 1];
                    r.inner = inner; r.gens = gens;
                    const size_t sp = t.find("stop=");
                    if (sp != std::string::npos) r.stop = t.substr(sp + 5);
                }
            }
        } else if (t.rfind("[V3R/D'] Run ", 0) == 0 && session == 0) {
            int k; float inner, full;
            if (std::sscanf(t.c_str(), "[V3R/D'] Run %d  inner=%f  full=%f", &k, &inner, &full) == 3 && k >= 1 && k <= kNumStarts)
                ref.runs1[k - 1].full = full;
        } else if (t.rfind("[V3R/D'] top-", 0) == 0 && t.find("best_run=") != std::string::npos && !haveBestFull1) {
            const size_t bp = t.find("best_run=");
            ref.bestRun1 = (t.compare(bp + 9, 4, "none") == 0) ? -1 : std::atoi(t.c_str() + bp + 9) - 1;
            floatAfter(t, "best_full=", ref.bestFull1);
            haveBestFull1 = true;
        } else if (t.rfind("[V3R] === BIPOP-CMA-ES V3R DONE", 0) == 0) {
            if (session == 0) doneSeen1 = true;
        } else if (t.rfind("[Metrics] matched=", 0) == 0) {
            int m; if (std::sscanf(t.c_str(), "[Metrics] matched=%d", &m) == 1) {
                lastMetricsMatched = m;
                if (doneSeen1 && session == 0) { ref.matchedAfter1 = m; doneSeen1 = false; }
            }
        }

        else if (t.rfind("[Seed Ctrl+G]", 0) == 0) {
            if (uintAfter(t, "outer=", pendOuter) && uintAfter(t, "base=", pendBase)) haveSeeds = true;
        } else if (t.rfind("[Ctrl+G] Best:", 0) == 0) {
            BestLine bl; bl.session = ++session; bl.callIdx = (uint32_t)(session - 1);
            float a, b, c; int gens; char runbuf[16] = {0};
            if (std::sscanf(t.c_str(), "[Ctrl+G] Best: %f -> %f (delta=%f)  best_run=%15s  total_gens=%d", &a, &b, &c, runbuf, &gens) == 5) {
                bl.rmseBefore = a; bl.rmseAfter = b; bl.totalGens = gens;
                bl.bestRun = (std::string(runbuf) == "none") ? -1 : std::atoi(runbuf) - 1;
                bl.improved = bl.bestRun >= 0;
            }
            if (haveSeeds) { bl.outerSeed = pendOuter; bl.cmaBase = pendBase; haveSeeds = false; }
            if (session - 1 < (int)ref.srcVoxelsPerSession.size()) bl.srcVoxels = ref.srcVoxelsPerSession[session - 1];
            bl.tgtVoxels = ref.tgtVoxels;
            if (session == 1) ref.rmseAfter1 = bl.rmseAfter;
            ref.sessions.push_back(bl);
        }

        else if (t.rfind("[TumorExport] liverDiam=", 0) == 0) {
            float num; if (floatAfter(t, "num=", num)) {}
            floatAfter(t, "den=", ref.exportDen); floatAfter(t, "SCALE=", ref.exportScale);
        } else if (t.rfind("Successfully exported STL file:", 0) == 0) {
            intAfter(t, "triangles=", ref.exportTris);
        }
    }
    if (!ref.sessions.empty()) ref.finalRmse = ref.sessions.back().rmseAfter;
    ref.finalMatched = lastMetricsMatched;
    const size_t p1 = path.find("_s"); if (p1 != std::string::npos) ref.trialSeed = (uint32_t)std::strtoul(path.c_str() + p1 + 2, nullptr, 10);
    return true;
}

static std::string joinPath(const std::string& a, const std::string& b)
{
    return (fs::path(a) / b).string();
}

bool prepare(const ValidateArgs& a, Prepared& p, std::string& err)
{
    const Config& cfg = a.cfg;
    char frameDir[16]; std::snprintf(frameDir, sizeof(frameDir), "%06d", a.frame);

    if (!parseDatasetK(joinPath(joinPath(a.datasetDir, frameDir), "K.txt"), p.Kdataset)) { err = "K.txt"; return false; }
    if (!loadIntrinsicsTxt(joinPath(a.scratchDir, "intrinsics.txt"), p.Kobj)) p.Kobj = p.Kdataset;

    if (a.useArchivedObj) {
        p.screenMesh = loadCanonicalObj(joinPath(a.scratchDir, "pc_metric_pinhole_masked.obj"));
    } else {
        DepthBin db; int W = 0, H = 0; std::vector<uint8_t> mask;
        if (!cmdr::loadDepthMetricBin(joinPath(a.scratchDir, "depth_metric.bin"), db)) { err = "depth_metric.bin"; return false; }
        if (!loadMaskPng(joinPath(a.scratchDir, "segmentation_mask.png"), W, H, mask) || W != db.width || H != db.height) { err = "segmentation_mask.png"; return false; }
        fs::create_directories(a.outDir);
        p.screenMesh = exportDepthToObjRoundtrip(db, mask, p.Kdataset, joinPath(a.outDir, "pc_metric_pinhole_masked.obj"), cfg);
    }
    if (p.screenMesh.mVertices.empty()) { err = "screen mesh empty"; return false; }

    p.cleanup = meshCleanup(p.screenMesh, cfg);
    if (!computeBoundaryMap(joinPath(a.scratchDir, "segmentation_mask.png"), cfg, &p.boundary)) { err = "boundary map"; return false; }
    if (!loadLabelMap(joinPath(a.scratchDir, "label_map.png"), &p.labelMap)) { err = "label_map.png"; return false; }
    p.target = extractTarget(p.screenMesh, p.Kobj, cfg, &p.extract);
    if (!p.target || p.target->empty()) { err = "target cloud empty"; return false; }
    mirrorX(p.screenMesh, *p.target);
    p.sceneDiag  = sceneDiag(p.screenMesh, cfg);
    p.targetAabb = computeAabb(p.screenMesh.mVertices);
    p.scale      = makeSceneScale(p.sceneDiag, cfg);

    if (!loadOrgans(joinPath(a.datasetDir, "model"), p.organs, p.originalLiverDiagMm, &err)) return false;
    prealign(p.organs, p.screenMesh, cfg, &p.prealign);
    p.initialSnapshot = snapshotOrgans(p.organs);
    p.labels  = geometricLabels(p.organs.liver(), p.originalLiverDiagMm, cfg);
    p.initRot = applyInitRotationPreset(p.organs, p.initialSnapshot, p.labels, p.targetAabb, cfg);
    return true;
}

namespace {

void skipRow(ValidationReport& rep, Stage s, const std::string& name, const std::string& note = "-")
{
    CheckRow r; r.stage = s; r.name = name; r.ref = note; r.tolerance = "-"; r.skipped = true; rep.rows.push_back(r);
}

std::string cell(std::string v)
{
    for (char& c : v) if (c == 10 || c == 13 || c == '|') c = ' ';
    while (!v.empty() && v.back() == ' ') v.pop_back();
    return v;
}
bool addRow(ValidationReport& rep, Stage s, const std::string& name, const std::string& ref,
            const std::string& got, const std::string& tol, bool pass)
{
    CheckRow r; r.stage = s; r.name = cell(name); r.ref = cell(ref); r.got = cell(got); r.tolerance = cell(tol); r.pass = pass; rep.rows.push_back(r);
    return pass;
}

bool rowInt(ValidationReport& rep, Stage s, const std::string& name, int ref, int got)
{
    return addRow(rep, s, name, std::to_string(ref), std::to_string(got), "exact", ref == got);
}
bool rowAbs(ValidationReport& rep, Stage s, const std::string& name, float ref, float got, float tol, int prec = 7)
{
    std::ostringstream t; t << "abs " << tol;
    return addRow(rep, s, name, fmtF(ref, prec), fmtF(got, prec), t.str(), nearAbs(ref, got, tol));
}
bool rowVec(ValidationReport& rep, Stage s, const std::string& name, const Vec3& ref, const Vec3& got, float tol)
{
    std::ostringstream t; t << "abs " << tol;
    const bool ok = nearAbs(ref.x, got.x, tol) && nearAbs(ref.y, got.y, tol) && nearAbs(ref.z, got.z, tol);
    return addRow(rep, s, name, fmtV(ref), fmtV(got), t.str(), ok);
}
std::string histStr(const std::array<int, kNumClasses>& h)
{
    std::ostringstream o; for (int c = 0; c < kNumClasses; ++c) o << (c ? " " : "") << c << ":" << h[c]; return o.str();
}
bool rowHist(ValidationReport& rep, Stage s, const std::string& name, const std::array<int, kNumClasses>& ref,
             const std::array<int, kNumClasses>& got)
{
    return addRow(rep, s, name, histStr(ref), histStr(got), "exact", ref == got);
}
std::string stopPrefix(const std::string& s) { const size_t c = s.find(':'); return c == std::string::npos ? s : s.substr(0, c); }

constexpr float kTol5 = 6e-6f;
constexpr float kTol6 = 1e-6f;

}

bool evaluateE0(const Prepared& p, const ReferenceLog& ref, ValidationReport& rep)
{
    bool ok = true;
    if (ref.objVerts == 0) { skipRow(rep, Stage::E0, "obj V/F", "not in log"); }
    else {
        ok &= rowInt(rep, Stage::E0, "obj vertices", ref.objVerts, (int)p.cleanup.verticesBefore);
        ok &= rowInt(rep, Stage::E0, "obj faces",    ref.objFaces, (int)p.cleanup.trianglesBefore);
    }
    ok &= rowInt(rep, Stage::E0, "cleanup degenerate", ref.cleanDegenerate, p.cleanup.degenerateRemoved);
    ok &= rowInt(rep, Stage::E0, "cleanup silhouette", ref.cleanSilhouette, p.cleanup.silhouetteRemoved);
    ok &= rowInt(rep, Stage::E0, "cleanup verts after", ref.cleanVertsAfter, (int)p.cleanup.verticesAfter);
    ok &= rowInt(rep, Stage::E0, "cleanup tris after",  ref.cleanTrisAfter,  (int)p.cleanup.trianglesAfter);
    if (p.boundary.boundaryPixels > 0) ok &= rowInt(rep, Stage::E0, "boundary pixels", ref.boundaryPixels, p.boundary.boundaryPixels);
    else skipRow(rep, Stage::E0, "boundary pixels", "Owner A: not captured yet (DU prints only)");
    if (p.boundary.occDropped > 0 || ref.occDropped == 0) ok &= rowInt(rep, Stage::E0, "occupancy dropped", ref.occDropped, p.boundary.occDropped);
    else skipRow(rep, Stage::E0, "occupancy dropped", "Owner A: not captured yet (DU prints only)");
    return ok;
}

bool evaluateE1(const Prepared& p, const ReferenceLog& ref, ValidationReport& rep)
{
    bool ok = true;
    ok &= rowInt(rep, Stage::E1, "kept",         ref.kept,       (int)p.target->size());
    ok &= rowInt(rep, Stage::E1, "z_filtered",   ref.zFiltered,  p.extract.z_filtered);
    ok &= rowInt(rep, Stage::E1, "out_of_frame", ref.outOfFrame, p.extract.out_of_frame);
    ok &= rowInt(rep, Stage::E1, "out_of_mask",  ref.outOfMask,  p.extract.out_of_mask);
    std::array<int, kNumClasses> hist{}; int unl = 0;
    labelHistogram(p.target->labels, hist, unl);
    ok &= rowHist(rep, Stage::E1, "cloud label hist", ref.labelHist, hist);
    ok &= rowInt(rep, Stage::E1, "cloud unlabeled", ref.labelUnlabeled, unl);
    ok &= rowVec(rep, Stage::E1, "target AABB center (mirrored)", ref.targetCenter, p.targetAabb.center, kTol5);
    ok &= rowAbs(rep, Stage::E1, "target AABB diag = sceneDiag", ref.targetDiag, p.sceneDiag, kTol5);
    return ok;
}

bool evaluateE1p(const Prepared& p, const ReferenceLog& ref, ValidationReport& rep)
{
    bool ok = true;
    ok &= rowAbs(rep, Stage::E1p, "prealign s",       ref.prealignS, p.prealign.s, kTol5);
    ok &= rowAbs(rep, Stage::E1p, "prealign srcDiag", ref.srcDiagMm, p.prealign.srcDiag, kTol5);
    ok &= rowAbs(rep, Stage::E1p, "prealign tgtDiag", ref.tgtDiag,   p.prealign.tgtDiag, kTol5);
    ok &= rowVec(rep, Stage::E1p, "prealign srcCenter", ref.srcCenter, p.prealign.srcCenter, kTol5);
    ok &= rowVec(rep, Stage::E1p, "prealign tgtCenter", ref.tgtCenter, p.prealign.tgtCenter, kTol5);
    ok &= rowAbs(rep, Stage::E1p, "originalLiverDiagMm", ref.srcDiagMm, p.originalLiverDiagMm, kTol5);
    const Aabb src = computeAabb(p.initialSnapshot.vertices[LIVER]);
    ok &= rowVec(rep, Stage::E1p, "source AABB center", ref.sourceAabbCenter, src.center, kTol5);
    ok &= rowAbs(rep, Stage::E1p, "source AABB diag",   ref.sourceAabbDiag,   src.diag,   kTol5);
    std::array<int, kNumClasses> lh{}; int unl = 0;
    labelHistogram(p.organs.liverLabels, lh, unl);
    ok &= rowHist(rep, Stage::E1p, "liver label hist", ref.liverLabelHist, lh);
    ok &= rowInt(rep, Stage::E1p, "region core", ref.regionCore, p.labels.region.n_anterior);
    ok &= rowInt(rep, Stage::E1p, "region rim",  ref.regionRim,  p.labels.region.n_rim);
    ok &= rowInt(rep, Stage::E1p, "region post", ref.regionPost, p.labels.region.n_posterior);
    ok &= rowVec(rep, Stage::E1p, "d_lr", ref.dLr, p.labels.lr.d_lr, kTol5);
    ok &= rowInt(rep, Stage::E1p, "LR PURE_R",   ref.lrPureR,    p.labels.lr.n_pure_right);
    ok &= rowInt(rep, Stage::E1p, "LR BOUNDARY", ref.lrBoundary, p.labels.lr.n_boundary);
    ok &= rowInt(rep, Stage::E1p, "LR PURE_L",   ref.lrPureL,    p.labels.lr.n_pure_left);
    ok &= rowVec(rep, Stage::E1p, "d_cc", ref.dCc, p.labels.cc.d_cc, kTol5);
    ok &= rowInt(rep, Stage::E1p, "CC cranial", ref.ccCranial, p.labels.cc.n_cranial);
    ok &= rowInt(rep, Stage::E1p, "CC caudal",  ref.ccCaudal,  p.labels.cc.n_caudal);
    ok &= rowVec(rep, Stage::E1p, "init centroid", ref.initCentroid, p.initRot.centroid, kTol5);
    ok &= rowVec(rep, Stage::E1p, "init t_pos",    ref.initTPos,     p.initRot.tPos,     kTol5);

    const Aabb post = computeAabb(p.organs.liver().mVertices);
    ok &= rowVec(rep, Stage::E1p, "post-init liver AABB center == target", p.targetAabb.center, post.center, 1e-5f);
    return ok;
}

bool evaluateE5(const std::vector<BestLine>& traj, const ExportStats& exp, const ReferenceLog& ref, ValidationReport& rep)
{
    bool ok = true;
    ok &= rowInt(rep, Stage::E5, "session count", (int)ref.sessions.size(), (int)traj.size());
    const size_t n = std::min(traj.size(), ref.sessions.size());
    int firstDiv = -1, nBad = 0, nSeedBad = 0, nVoxBad = 0;
    for (size_t i = 0; i < n; ++i) {
        const BestLine& r = ref.sessions[i]; const BestLine& g = traj[i];
        const bool rowOk = (g.bestRun == r.bestRun) && (g.totalGens == r.totalGens)
                         && nearAbs(r.rmseBefore, g.rmseBefore, kTol6) && nearAbs(r.rmseAfter, g.rmseAfter, kTol6);
        const bool seedOk = (r.outerSeed == 0) || (r.outerSeed == g.outerSeed && r.cmaBase == g.cmaBase);
        const bool voxOk  = (r.srcVoxels == 0) || (r.srcVoxels == g.srcVoxels);
        if (!rowOk && firstDiv < 0) firstDiv = (int)i;
        nBad += !rowOk; nSeedBad += !seedOk; nVoxBad += !voxOk;
        if (!rowOk || !seedOk || !voxOk || i < 8 || i == 17 || i == 38 || i + 1 == n) {
            std::ostringstream rs, gs;
            rs << "run=" << (r.bestRun < 0 ? std::string("none") : std::to_string(r.bestRun + 1)) << " gens=" << r.totalGens
               << " " << fmtF(r.rmseBefore) << "->" << fmtF(r.rmseAfter) << " vox=" << r.srcVoxels;
            gs << "run=" << (g.bestRun < 0 ? std::string("none") : std::to_string(g.bestRun + 1)) << " gens=" << g.totalGens
               << " " << fmtF(g.rmseBefore) << "->" << fmtF(g.rmseAfter) << " vox=" << g.srcVoxels;
            addRow(rep, Stage::E5, "session " + std::to_string(i + 1), rs.str(), gs.str(), "exact/abs 1e-6", rowOk && seedOk && voxOk);
        }
        ok &= rowOk && seedOk && voxOk;
    }
    ok &= addRow(rep, Stage::E5, "first divergence (session)", "none", firstDiv < 0 ? "none" : std::to_string(firstDiv + 1), "exact", firstDiv < 0);
    ok &= rowInt(rep, Stage::E5, "diverging sessions", 0, nBad);
    ok &= rowInt(rep, Stage::E5, "seed mismatches", 0, nSeedBad);
    ok &= rowInt(rep, Stage::E5, "src voxel count mismatches", 0, nVoxBad);

    if (ref.exportTris > 0) ok &= rowInt(rep, Stage::E5, "export triangles", ref.exportTris, exp.triangles);
    if (ref.exportScale > 0.0f) {
        ok &= addRow(rep, Stage::E5, "export SCALE", fmtF(ref.exportScale, 2), fmtF(exp.scale, 7), "rel 1e-2 (log %.2g)", nearRel(ref.exportScale, exp.scale, 1e-2f));
        ok &= addRow(rep, Stage::E5, "export den (liver AABB diag)", fmtF(ref.exportDen, 2), fmtF(exp.scaleDen, 7), "rel 1e-2 (log %.2g)", nearRel(ref.exportDen, exp.scaleDen, 1e-2f));
    }
    return ok;
}

bool nearAbs(float ref, float got, float tol) { return std::fabs(ref - got) <= tol; }
bool nearRel(float ref, float got, float tol) { return std::fabs(ref - got) <= tol * std::max(std::fabs(ref), 1e-30f); }
std::string fmtF(float v, int prec) { std::ostringstream o; o << std::setprecision(prec) << v; return o.str(); }
std::string fmtV(const Vec3& v, int prec) { std::ostringstream o; o << std::fixed << std::setprecision(prec) << "(" << v.x << "," << v.y << "," << v.z << ")"; return o.str(); }

bool readBinaryStl(const std::string& path, std::vector<float>& tris, std::string* header)
{
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char hdr[80]; f.read(hdr, 80);
    uint32_t n = 0; f.read(reinterpret_cast<char*>(&n), 4);
    if (!f) return false;
    if (header) *header = std::string(hdr, hdr + 80);
    tris.resize((size_t)n * 9);
    for (uint32_t i = 0; i < n; ++i) {
        float rec[12]; uint16_t attr;
        f.read(reinterpret_cast<char*>(rec), 48); f.read(reinterpret_cast<char*>(&attr), 2);
        if (!f) return false;
        for (int j = 0; j < 9; ++j) tris[(size_t)i * 9 + j] = rec[3 + j];
    }
    return true;
}

StlBytes compareStlBytes(const std::string& a, const std::string& b)
{
    StlBytes r;
    std::ifstream fa(a, std::ios::binary), fb(b, std::ios::binary);
    if (!fa || !fb) return r;
    std::vector<char> da((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
    std::vector<char> db((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
    r.ok = true; r.sizeA = (long long)da.size(); r.sizeB = (long long)db.size();
    const size_t n = std::min(da.size(), db.size());
    for (size_t i = 0; i < n; ++i) if (da[i] != db[i]) { r.firstDiff = (long long)i; break; }
    if (r.firstDiff < 0 && da.size() != db.size()) r.firstDiff = (long long)n;
    return r;
}

StlDiff compareStl(const std::string& a, const std::string& b)
{
    StlDiff d;
    std::vector<float> ta, tb;
    if (!readBinaryStl(a, ta) || !readBinaryStl(b, tb)) return d;
    d.ok = true;
    d.trisA = (int)(ta.size() / 9); d.trisB = (int)(tb.size() / 9);
    const size_t n = std::min(ta.size(), tb.size());
    for (size_t i = 0; i < n; i += 3) {
        const float dx = std::fabs(ta[i] - tb[i]), dy = std::fabs(ta[i+1] - tb[i+1]), dz = std::fabs(ta[i+2] - tb[i+2]);
        d.maxAbs = std::max(d.maxAbs, std::max(dx, std::max(dy, dz)));
        if (dx == 0.0f && dy == 0.0f && dz == 0.0f) d.exactEqual++;
    }
    return d;
}

}
